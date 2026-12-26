#!/usr/bin/env python3
"""一键运行全流水线：仿真数据 -> 预测验证 -> 库存优化 -> 回测 -> 归因/微调数据 -> 看板。

用法：python3 run_pipeline.py
全部数据为仿真数据。产物写入 data/ outputs/ finetune/ 与 dashboard.html。
"""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.attribution import build_instruction_dataset, template_attribution, write_jsonl
from src.validator import parse_engine_values, validate_generation
from src.backtest import iso_compare, run_backtest, run_fairness_sweep
from src.data_gen import generate_demand
from src.dashboard import build_dashboard
from src.inventory import build_replenishment_plan, classify_abc_xyz
from src.models import SeriesData, final_forecast, rolling_validation, select_backtest_variant
from src.quality import check_forecast, check_sales

ROOT = Path(__file__).resolve().parent
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger("pipeline")
plt.rcParams["font.family"] = ["PingFang SC", "Hiragino Sans GB", "STHeiti",
                              "Microsoft YaHei", "Noto Sans CJK SC",
                              "Noto Sans CJK JP", "Arial Unicode MS", "DejaVu Sans"]  # 跨平台中文字体回退
plt.rcParams["axes.unicode_minus"] = False


def save_chart(fig, name: str) -> None:
    fig.tight_layout()
    fig.savefig(ROOT / "assets" / name, dpi=150)
    plt.close(fig)
    log.info("图表 assets/%s", name)



def load_eval_attributions(limit: int = 3) -> list[dict]:
    """自动注入微调验收生成示例（finetune/eval_results.json）。

    兼容旧结构（list）与新结构（{metrics, results, ...}）。按 training.paradigm
    标注新/旧范式，覆盖该文件即自动更新看板。
    """
    path = ROOT / "finetune" / "eval_results.json"
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return []
    rows = data.get("results", []) if isinstance(data, dict) else data
    out = []
    for r in rows[:limit]:
        text = r.get("generated") or r.get("output") or ""
        if not text:
            continue
        inp = str(r.get("input", ""))[:40]
        paradigm = (data.get("training") or {}).get("paradigm", "") if isinstance(data, dict) else ""
        label = "第二轮QLoRA新范式（引擎给数字）" if paradigm.startswith("engine_numbers") else "上一轮旧范式"
        out.append({"title": f"微调模型生成（{label}）· {inp}",
                    "text": text})
    return out


def main() -> None:
    t0 = time.time()
    cfg = json.loads((ROOT / "config" / "config.json").read_text(encoding="utf-8"))
    for d in ["data", "outputs", "finetune", "assets"]:
        (ROOT / d).mkdir(exist_ok=True)

    log.info("[1/7] 生成仿真数据")
    skus, suppliers, sales = generate_demand(cfg)
    quality = {"sales": check_sales(sales, cfg)}
    assert quality["sales"]["通过"], quality
    skus.to_csv(ROOT / "data" / "sku_master.csv", index=False)
    suppliers.to_csv(ROOT / "data" / "suppliers.csv", index=False)
    sales.to_csv(ROOT / "data" / "daily_demand_inventory.csv", index=False)

    log.info("[2/7] ABC/XYZ 分类")
    abc_xyz = classify_abc_xyz(sales, skus)
    abc_xyz.to_csv(ROOT / "outputs" / "abc_xyz.csv", index=False)

    log.info("[3/7] 预测验证（前4原点选优/校准，第5原点纯测试）")
    sd = SeriesData(sales, skus)
    _abc_cache: dict[str, dict[str, str]] = {}

    def abc_as_of(origin_index, origin_date):
        """ABC 分层只用原点当日及以前数据（验证/校准分组防全期泄漏）。"""
        key = str(pd.Timestamp(origin_date).date())
        if key not in _abc_cache:
            a = classify_abc_xyz(sales[sales["date"] <= origin_date], skus)
            _abc_cache[key] = dict(zip(a.sku_id, a.abc))
        return _abc_cache[key]

    val = rolling_validation(sd, cfg, abc_as_of)
    val["summary"].to_csv(ROOT / "outputs" / "model_comparison.csv", index=False)
    val["test_summary"].to_csv(ROOT / "outputs" / "model_test_comparison.csv", index=False)
    val["by_origin"].to_csv(ROOT / "outputs" / "model_by_origin.csv", index=False)
    val["by_abc"].to_csv(ROOT / "outputs" / "model_by_abc.csv", index=False)
    val["test_by_abc"].to_csv(ROOT / "outputs" / "model_test_by_abc.csv", index=False)
    val["importance"].to_csv(ROOT / "outputs" / "feature_importance.csv", index=False)
    val["loss_comparison"].to_csv(ROOT / "outputs" / "loss_comparison.csv", index=False)
    val["interval_by_origin"].to_csv(ROOT / "outputs" / "interval_by_origin.csv", index=False)
    val["interval_by_abc"].to_csv(ROOT / "outputs" / "interval_by_abc.csv", index=False)
    val["test_interval_by_abc"].to_csv(ROOT / "outputs" / "interval_test_by_abc.csv", index=False)
    val["residual_sigma"].to_csv(ROOT / "outputs" / "residual_sigma.csv", index=False)
    log.info("选优原点 %s；纯测试原点 %s；部署变体 %s",
             val["selection_origins"], val["test_origin"], val["selected_hgb_variant"])

    log.info("[4/7] 未来30天预测（点预测+P10/P90）")
    forecast = final_forecast(sd, cfg, hgb_variant=val["selected_hgb_variant"],
                              conformal_corrections=val["conformal_corrections"],
                              abc_map=abc_as_of)
    quality["forecast"] = check_forecast(forecast, cfg)
    assert quality["forecast"]["通过"], quality
    forecast.to_csv(ROOT / "outputs" / "forecast_30d.csv", index=False)

    log.info("[5/7] 库存优化与补货计划")
    plan = build_replenishment_plan(sales, skus, suppliers, forecast, abc_xyz, cfg,
                                   residual_sigma=val["residual_sigma"])
    plan = plan.merge(abc_xyz[["sku_id", "annual_value"]], on="sku_id")
    plan.to_csv(ROOT / "outputs" / "replenishment_plan.csv", index=False)

    log.info("[6/7] 策略回测 + 蒙特卡洛多情景")
    # 回测 ABC 由 run_backtest 内部只用回测前历史重算（不传全期 abc_xyz）；
    # 冻结回测变体。仅使用在回测首日之前已获得全部标签的选优窗口。
    bt_selection = select_backtest_variant(
        val["by_origin"], sd.dates[-cfg["inventory"]["backtest_days"]],
        cfg["forecast"]["horizon"])
    log.info("回测独立选模 %s", bt_selection)
    # 初始化继承回测前在手+在途快照
    backtest = run_backtest(sd, skus, suppliers, cfg, sales=sales,
                            hgb_variant=bt_selection["variant"])
    backtest.to_csv(ROOT / "outputs" / "backtest_scenarios.csv", index=False)
    # 公平性对照：基准情景扫安全库存倍数，同满足率/同库存插值比较
    fairness = run_fairness_sweep(sd, skus, suppliers, cfg, sales=sales,
                                  hgb_variant=bt_selection["variant"])
    fairness.to_csv(ROOT / "outputs" / "fairness_sweep.csv", index=False)
    fairness_iso = iso_compare(fairness)
    log.info("公平性对照（同满足率库存差 %.2f%% / 同库存满足率差 %.2fpp）",
             fairness_iso["iso_fill_inventory_diff_pct"] or float("nan"),
             fairness_iso["iso_inventory_fill_diff_pp"] or float("nan"))

    log.info("[7/7] 归因示例 + 微调指令数据 + 看板 + 图表")
    attributions = load_eval_attributions()
    top_warn = plan[plan["warning"] != "正常"].head(6)
    attributions += [{"title": f"{r['sku_id']} {r['sku_name']} · {r['warehouse']} · {r['warning']}（规则模板）",
                      "text": template_attribution(r, cfg)} for _, r in top_warn.iterrows()]

    inst, inst_stats = build_instruction_dataset(plan, cfg)
    rng_split = inst.sample(frac=1.0, random_state=cfg["seed"]).reset_index(drop=True)
    n_val = int(len(rng_split) * cfg["finetune"]["val_ratio"])
    write_jsonl(rng_split.iloc[n_val:], ROOT / "finetune" / "train.jsonl")
    write_jsonl(rng_split.iloc[:n_val], ROOT / "finetune" / "val.jsonl")
    inst_stats.update({"train_n": int(len(rng_split) - n_val), "val_n": n_val})
    (ROOT / "finetune" / "dataset_stats.json").write_text(
        json.dumps(inst_stats, ensure_ascii=False, indent=2), encoding="utf-8")
    sample = rng_split.head(10)
    check_md = ["# 微调指令数据抽检记录（10条，程序化校验）", "",
                "校验方法：逐条用 src/validator.py 解析 input 中引擎计算结果（SS/ROP/订至水平/",
                "建议量），与 output 引用数字及决策方向逐项比对；任一不一致即断言失败、流水线中止。",
                "新范式：引擎算数字、LLM 只做归因，标签与优化层公式同源。", ""]
    n_pass = 0
    for i, r in enumerate(sample.itertuples(), 1):
        engine = parse_engine_values(r.input)
        assert engine, f"样本{i} input 未解析到引擎计算结果"
        # OOD 样本默认严格拦截生成；标签本身校验时关闭严格拦截，只验数字与决策
        res = validate_generation(r.output, engine, strict_ood=False)
        assert res["numeric_ok"] and res["decision"]["ok"], (i, res["reasons"])
        n_pass += 1
        checks = "；".join(f"{k}={'✓' if v['ok'] else '✗'}" for k, v in res["checks"].items())
        check_md += [f"## 样本{i}（情景：{r.scenario}）", f"- 输入：{r.input}", f"- 输出：{r.output}",
                     f"- 程序校验：{checks}；决策一致 ✓", ""]
    check_md.insert(4, f"结果：{n_pass}/10 通过程序化校验。\n")
    (ROOT / "finetune" / "抽检记录.md").write_text("\n".join(check_md), encoding="utf-8")

    base = backtest[backtest["scenario"] == "基准"].set_index("strategy")
    metrics = {
        "as_of": str(sales["date"].max().date()),
        "n_sku": int(len(skus)), "n_warehouse": len(cfg["data"]["warehouses"]),
        "n_series": int(sales.groupby(["sku_id", "warehouse"]).ngroups),
        "n_days": int(sales["date"].nunique()),
        "best_model": val["best_model"],
        "best_wape": float(val["summary"].iloc[0]["WAPE"]),
        "model_summary": val["summary"].round(4).to_dict("records"),
        "interval_coverage": round(val["interval_coverage_p10_p90"], 4),
        "high_risk_count": int((plan["stockout_risk"] == "高").sum()),
        "obsolete_count": int(plan["warning"].str.contains("呆滞").sum()),
        "suggested_order_value": float((plan["suggested_qty"] * plan["unit_cost"]).sum()),
        "mc_reps": cfg["inventory"]["monte_carlo_reps"],
        "backtest_base": {
            "opt_fill": float(base.loc["HGB滚动预测+优化策略", "fill_rate"]),
            "opt_inv": float(base.loc["HGB滚动预测+优化策略", "avg_inventory"]),
            "opt_turn": float(base.loc["HGB滚动预测+优化策略", "turnover_days"]),
            "hist_fill": float(base.loc["历史均值+优化策略", "fill_rate"]),
            "hist_inv": float(base.loc["历史均值+优化策略", "avg_inventory"]),
            "hist_turn": float(base.loc["历史均值+优化策略", "turnover_days"]),
            "fix_fill": float(base.loc["固定21天", "fill_rate"]),
            "fix_inv": float(base.loc["固定21天", "avg_inventory"]),
            "fix_turn": float(base.loc["固定21天", "turnover_days"]),
            "opt_fill_a": float(base.loc["HGB滚动预测+优化策略", "fill_rate_a"]),
            "hist_fill_a": float(base.loc["历史均值+优化策略", "fill_rate_a"]),
            "fix_fill_a": float(base.loc["固定21天", "fill_rate_a"]),
            "opt_fill_value": float(base.loc["HGB滚动预测+优化策略", "fill_rate_value"]),
            "hist_fill_value": float(base.loc["历史均值+优化策略", "fill_rate_value"]),
            "fix_fill_value": float(base.loc["固定21天", "fill_rate_value"]),
        },
        "selected_hgb_variant": val["selected_hgb_variant"],
        "backtest_hgb_variant": bt_selection["variant"],
        "backtest_selection": bt_selection,
        "promo_feature_basis": "364天前同期代理（预测时可得信息，训练/验证/未来/回测同口径）",
        "safety_stock_basis": "保护期L+R: SS=Z*sqrt((L+R)*sigma_d^2+mu_d^2*sigma_L^2)",
        "fairness_sweep": fairness.round(4).to_dict("records"),
        "fairness_iso": fairness_iso,
        "validation_protocol": val["validation_protocol"],
        "selection_model_summary": val["selection_summary"].round(4).to_dict("records"),
        "test_model_summary": val["test_summary"].round(4).to_dict("records"),
        "selection_interval": val["selection_interval"],
        "test_interval": val["test_interval"],
        "loss_comparison": val["loss_comparison"].round(4).to_dict("records"),
        "interval_coverage_raw": round(val["interval_coverage_raw"], 4),
        "interval_coverage_calibrated": round(val["interval_coverage_calibrated"], 4),
        "backtest": backtest.round(4).to_dict("records"),
        "quality": quality, "instruction_stats": inst_stats,
        "abc_xyz_counts": abc_xyz["abc_xyz"].value_counts().sort_index().to_dict(),
        "runtime_sec": round(time.time() - t0, 1),
    }
    (ROOT / "outputs" / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    (ROOT / "dashboard.html").write_text(
        build_dashboard(metrics, plan, forecast, sales, attributions), encoding="utf-8")

    # 图表
    fig, ax = plt.subplots(figsize=(8, 4.2))
    s = val["summary"]
    lc = val["loss_comparison"]
    sel_rows = lc[lc["selected"]] if "selected" in lc.columns else lc.iloc[0:0]
    deployed_model = sel_rows.iloc[0]["model"] if len(sel_rows) else val["best_model"]
    bar_colors = [
        "#2563eb" if m == deployed_model else ("#38bdf8" if m == val["best_model"] else "#94a3b8")
        for m in s["model"]
    ]
    ax.barh(s["model"], s["WAPE"] * 100, color=bar_colors)
    ax.set_xlabel("WAPE %（前4选优原点均值，越小越好）"); ax.set_title("模型对比：前4原点选优（蓝=部署变体，浅蓝=最低WAPE；第5原点纯测试）")
    for i, (m, v) in enumerate(zip(s["model"], s["WAPE"] * 100)):
        lbl = f"{v:.1f}%（部署）" if m == deployed_model else f"{v:.1f}%"
        ax.text(v + 0.3, i, lbl, va="center")
    ax.set_xlim(0, max(s["WAPE"] * 100) * 1.18)
    save_chart(fig, "model_comparison.png")

    fig, ax = plt.subplots(figsize=(8, 4.6))
    imp = val["importance"].head(12).iloc[::-1]
    ax.barh(imp["feature"], imp["importance"], color="#2563eb")
    ax.set_xlabel("置换重要性（MAE增量）"); ax.set_title("特征重要性（梯度提升HGB）")
    save_chart(fig, "feature_importance.png")

    top = plan.sort_values("annual_value", ascending=False).iloc[0]
    h = sales[(sales.sku_id == top.sku_id) & (sales.warehouse == top.warehouse)].tail(90)
    f = forecast[(forecast.sku_id == top.sku_id) & (forecast.warehouse == top.warehouse)]
    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.plot(h["date"], h["demand"], label="历史需求", color="#2563eb")
    ax.plot(f["date"], f["forecast"], label="未来30天预测", color="#d97706")
    ax.fill_between(f["date"], f["p10"], f["p90"], color="#d97706", alpha=0.2, label="P10–P90区间")
    ax.set_title(f"预测示例 {top.sku_id} {top.sku_name} · {top.warehouse}（仿真）")
    ax.legend(); fig.autofmt_xdate()
    save_chart(fig, "forecast_example.png")

    fig, axes = plt.subplots(1, 2, figsize=(9, 4.2))
    bt = backtest[backtest["scenario"] == "基准"]
    colors = ["#94a3b8", "#38bdf8", "#2563eb"][:len(bt)]
    axes[0].bar(bt["strategy"], bt["fill_rate"] * 100, color=colors)
    axes[0].set_ylabel("满足率 %"); axes[0].set_title("基准情景满足率（仿真回测）")
    axes[0].set_ylim(min(90, bt["fill_rate"].min() * 100 - 2), 100)
    axes[1].bar(bt["strategy"], bt["avg_inventory"] / 10000, color=colors)
    axes[1].set_ylabel("平均库存金额（万元）"); axes[1].set_title("基准情景平均库存（仿真回测）")
    save_chart(fig, "backtest_base.png")

    log.info("全部完成，耗时 %.1fs。最优模型 %s WAPE=%.3f", time.time() - t0,
             val["best_model"], metrics["best_wape"])


if __name__ == "__main__":
    main()
