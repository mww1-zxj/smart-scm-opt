"""补货归因：规则模板（微调前）+ LoRA 指令数据构造。

当前归因文本由规则模板生成，明确标注为模板示例；GPU 阶段用本模块构造的
约500条指令数据微调 Qwen2.5-7B-Instruct 后替换。指令数据由规则引擎从
仿真补货计划批量生成：对计划行做情景扰动（库存水位、交期延迟、促销），
再用与优化层完全一致的公式重算决策，保证标签与业务规则自洽。
"""
from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd

from .inventory import order_up_to, reorder_point, round_order_qty, safety_stock

INSTRUCTION = ("你是供应链计划助手。根据给定的 SKU 库存状态、需求预测与供应商交期，"
               "给出补货决策，并用业务语言解释理由、风险与下一步动作。数字须与输入一致，不得编造。")


def template_attribution(r: pd.Series) -> str:
    """单行补货计划 -> 归因文本（模板示例，待微调模型替换）。"""
    if r["suggested_qty"] > 0:
        decision = f"建议立即订货 {int(r['suggested_qty'])} 件"
    elif r["cover_days"] > 90:
        decision = "建议暂停订货，优先清仓"
    else:
        decision = "本周期不订货，继续观察"
    risk = {"高": "在手库存不足以覆盖交期内需求，缺货风险高",
            "中": "库存位置已低于再订货点，交期波动可能导致缺货",
            "低": "库存水位健康"}[r["stockout_risk"]]
    if r["cover_days"] > 90:
        risk += f"；覆盖天数{round(r['cover_days'])}天，呆滞金额约{round(r['stock_value'])}元"
    if r["suggested_qty"] > 0:
        nxt = "下单后跟踪供应商确认与到货时间"
    elif r["cover_days"] <= 90:
        nxt = "下个复核周期（7天后）重新评估"
    else:
        nxt = "安排促销/调拨，冻结该 SKU 新订单"
    return (f"【模板示例】决策：{decision}。理由：{r['reason']}。"
            f"风险：{risk}。下一步：{nxt}。")


def _make_example(r: pd.Series, rng: np.random.Generator, cfg: dict) -> dict:
    scen = rng.choice(["正常补货", "缺货风险", "呆滞清仓", "交期延迟", "促销备货", "间歇需求"],
                      p=[0.3, 0.2, 0.15, 0.15, 0.12, 0.08])
    mu = float(r["mu_d"] * rng.uniform(0.8, 1.25))
    sigma = float(r["sigma_d"] * rng.uniform(0.85, 1.2))
    lead_mean = float(r["lead_time_mean"])
    lead_std = float(r["lead_time_std"])
    promo_days = int(r["promo_days_30d"])
    if scen == "交期延迟":
        lead_mean *= rng.uniform(1.4, 1.9)
        lead_std *= rng.uniform(1.3, 1.8)
    if scen == "促销备货":
        promo_days = int(rng.integers(5, 12))
        mu *= rng.uniform(1.15, 1.4)
    ss = safety_stock(mu, sigma, lead_mean, lead_std, float(r["service_level"]))
    rop = reorder_point(mu, lead_mean, ss)
    s_level = order_up_to(mu, lead_mean, cfg["inventory"]["review_period_days"], ss)
    if scen == "缺货风险":
        on_hand = mu * lead_mean * rng.uniform(0.2, 0.8)
    elif scen == "呆滞清仓":
        on_hand = mu * rng.uniform(100, 200)
    elif scen == "间歇需求":
        on_hand = mu * rng.uniform(40, 90)
    else:
        on_hand = mu * rng.uniform(5, 35)
    pipeline = float(rng.choice([0, 0, mu * rng.uniform(3, 10)]))
    qty = round_order_qty(s_level - on_hand - pipeline, int(r["moq"]), int(r["pack_size"]))
    cover = on_hand / max(mu, 1e-6)
    if qty > 0:
        decision = f"立即订货 {qty} 件"
        why = (f"库存位置{round(on_hand + pipeline)}件低于订至水平{round(s_level)}件；"
               f"{r['abc']}类服务水平{int(r['service_level'] * 100)}%对应安全库存{round(ss)}件，"
               f"再订货点{round(rop)}件")
    elif cover > 90:
        decision = "暂停订货，促销清仓"
        why = f"在手{round(on_hand)}件可售约{round(cover)}天，远超90天呆滞线，继续订货只会放大呆滞金额"
    else:
        decision = "本周期不订货"
        why = f"库存位置{round(on_hand + pipeline)}件高于订至水平{round(s_level)}件，水位充足"
    risk_parts = []
    if on_hand < mu * lead_mean:
        risk_parts.append("在手不足以覆盖交期内需求，存在缺货风险")
    if scen == "交期延迟":
        risk_parts.append(f"供应商交期已拉长至约{lead_mean:.1f}天，需确认到货承诺")
    if promo_days >= 5:
        risk_parts.append(f"未来30天{promo_days}天促销，需求可能超预测上界")
    if r["xyz"] == "Z":
        risk_parts.append("该 SKU 为间歇需求（Z类），预测不确定性高，订货宜保守")
    if not risk_parts:
        risk_parts.append("风险可控，按周复核即可")
    if qty > 0:
        nxt = "下单并跟踪到货"
    elif cover > 90:
        nxt = "冻结新订单并安排清仓"
    else:
        nxt = "7天后复核"
    inp = (f"{r["sku_id"]}（{r['category']}，{r['abc_xyz']}类，{r['warehouse']}）；"
           f"日均需求预测{mu:.1f}件，需求标准差{sigma:.1f}；在手库存{round(on_hand)}件，在途{round(pipeline)}件；"
           f"供应商交期{lead_mean:.1f}±{lead_std:.1f}天，准时率{r['on_time_rate']:.0%}；"
           f"服务水平{int(r['service_level'] * 100)}%，MOQ {int(r['moq'])}件，包装规格{int(r['pack_size'])}件；"
           f"未来30天促销{promo_days}天。情景：{scen}。")
    out = f"决策：{decision}。理由：{why}。风险：{'；'.join(risk_parts)}。下一步：{nxt}。"
    return {"instruction": INSTRUCTION, "input": inp, "output": out, "scenario": scen}


def build_instruction_dataset(plan: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, dict]:
    rng = np.random.default_rng(cfg["seed"] + 7)
    n_target = cfg["finetune"]["n_examples"]
    examples, seen = [], set()
    attempts = 0
    while len(examples) < n_target and attempts < n_target * 20:
        attempts += 1
        r = plan.iloc[rng.integers(len(plan))]
        ex = _make_example(r, rng, cfg)
        key = hashlib.md5(ex["input"].encode()).hexdigest()
        if key in seen:
            continue
        seen.add(key)
        examples.append(ex)
    df = pd.DataFrame(examples)
    df["input_len"] = df["input"].str.len()
    df["output_len"] = df["output"].str.len()
    stats = {"n": int(len(df)), "dedup_attempts": int(attempts),
             "input_len_mean": round(float(df["input_len"].mean()), 1),
             "input_len_min": int(df["input_len"].min()), "input_len_max": int(df["input_len"].max()),
             "output_len_mean": round(float(df["output_len"].mean()), 1),
             "output_len_min": int(df["output_len"].min()), "output_len_max": int(df["output_len"].max()),
             "scenario_counts": {str(k): int(v) for k, v in df["scenario"].value_counts().items()}}
    return df, stats


def write_jsonl(df: pd.DataFrame, path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for r in df.itertuples():
            f.write(json.dumps({"instruction": r.instruction, "input": r.input, "output": r.output},
                               ensure_ascii=False) + "\n")
