"""补货归因：规则模板 + LoRA 指令数据构造（引擎算数字，LLM 只归因）。

新范式（替代旧范式“给原始状态、让模型心算 SS/ROP/建议量”）：

- 指令 input 直接给出优化引擎算好的安全库存 SS、再订货点 ROP、订至水平 S、
  库存位置、建议订货量、覆盖天数与预警状态；
- 指令 output 只做归因与行动建议，引用引擎数字，不重新计算公式；
- 训练样本除正常情景外加入极端边界 / 呆滞冻结 / 拒答样本：OOD 零销量
  （提示数据不足、暂停订货）、巨额库存（暂停订货、冻结清仓）、临期风险
  （冻结订货、先清临期库存）、极端缺货边界（零库存立即订货并催交）；
- 生成文本上线前须经 ``src.validator.validate_generation`` 规则校验，
  数字不一致或 OOD 时拦截并回退模板文本。

指令数据由规则引擎从仿真补货计划批量生成：对计划行做情景扰动
（库存水位、交期延迟、促销、极端边界），再用与优化层完全一致的公式
重算引擎值，保证标签与业务规则自洽。呆滞阈值读 config 的
``inventory.obsolete_cover_days``，不硬编码。
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .inventory import order_up_to, reorder_point, round_order_qty, safety_stock

INSTRUCTION = ("你是供应链计划助手。输入中【引擎计算结果】已给出安全库存SS、再订货点ROP、"
               "订至水平S、建议订货量与预警状态，你只需引用这些引擎数字做归因与行动建议，"
               "不要重新计算、不要改动任何数字。输出格式：决策、归因、风险、下一步。"
               "若提示数据不足或零销量，必须暂停订货并说明数据不足，不得凭空订货；"
               "若库存巨额呆滞或临期，必须暂停订货并建议冻结清仓。")

# 情景及抽样权重：前 6 类为常规情景，后 4 类为极端边界/冻结/拒答样本。
SCENARIO_WEIGHTS = {
    "正常补货": 0.24,
    "缺货风险": 0.16,
    "呆滞清仓": 0.12,
    "交期延迟": 0.12,
    "促销备货": 0.10,
    "间歇需求": 0.06,
    "OOD零销量": 0.06,
    "巨额库存冻结": 0.05,
    "临期风险": 0.05,
    "极端缺货边界": 0.04,
}
BOUNDARY_SCENARIOS = ("OOD零销量", "巨额库存冻结", "临期风险", "极端缺货边界")


def _obsolete_cover_days(cfg=None):
    """呆滞覆盖天数阈值：优先读传入 config，其次读项目 config/config.json。"""
    if cfg is not None:
        return float(cfg["inventory"]["obsolete_cover_days"])
    config_path = Path(__file__).resolve().parents[1] / "config" / "config.json"
    with open(config_path, encoding="utf-8") as f:
        return float(json.load(f)["inventory"]["obsolete_cover_days"])


def template_attribution(r, cfg=None):
    """单行补货计划 -> 归因文本（模板示例，待微调模型替换）。

    只引用计划行中引擎已算好的数字；呆滞阈值读 config
    （未传 cfg 时读项目 config/config.json）。
    """
    obsolete_days = _obsolete_cover_days(cfg)
    qty = int(r["suggested_qty"])
    cover = float(r["cover_days"]) if pd.notna(r["cover_days"]) else float("inf")
    warning = str(r["warning"]) if "warning" in r else "正常"
    if qty > 0:
        decision = "建议立即订货 {} 件（建议量{}件）".format(qty, qty)
    elif cover > obsolete_days or "临期" in warning:
        decision = "建议暂停订货，优先清仓（建议量0件）"
    else:
        decision = "本周期不订货，继续观察（建议量0件）"
    risk = {"高": "在手库存不足以覆盖交期内需求，缺货风险高",
            "中": "库存位置已低于再订货点，交期波动可能导致缺货",
            "低": "库存水位健康"}[r["stockout_risk"]]
    if cover > obsolete_days:
        risk += "；覆盖天数{}天，超过{}天呆滞线，呆滞金额约{}元".format(
            round(cover), round(obsolete_days), round(float(r["stock_value"])))
    if qty > 0:
        nxt = "下单后跟踪供应商确认与到货时间"
    elif cover > obsolete_days or "临期" in warning:
        nxt = "安排促销/调拨，冻结该 SKU 新订单"
    else:
        nxt = "下个复核周期（7天后）重新评估"
    cite = ""
    if "safety_stock" in r and "rop" in r and "order_up_to" in r:
        cite = "引擎值：安全库存SS {}件、再订货点ROP {}件、订至水平S {}件；".format(
            round(float(r["safety_stock"])), round(float(r["rop"])),
            round(float(r["order_up_to"])))
    return ("【模板示例】决策：{}。{}理由：{}。风险：{}。下一步：{}。".format(
        decision, cite, r["reason"], risk, nxt))


def _scenario_schedule(n_target, rng):
    """按权重配额生成情景序列（最大余数法），保证每类样本都出现。"""
    scenarios = list(SCENARIO_WEIGHTS)
    raw = {s: SCENARIO_WEIGHTS[s] * n_target for s in scenarios}
    counts = {s: int(np.floor(raw[s])) for s in scenarios}
    if n_target >= len(scenarios):
        for s in scenarios:
            counts[s] = max(counts[s], 1)
    while sum(counts.values()) > n_target:
        biggest = max(scenarios, key=lambda s: counts[s])
        counts[biggest] -= 1
    remainders = sorted(scenarios,
                        key=lambda s: raw[s] - np.floor(raw[s]), reverse=True)
    idx = 0
    while sum(counts.values()) < n_target:
        counts[remainders[idx % len(remainders)]] += 1
        idx += 1
    schedule = []
    for s in scenarios:
        schedule.extend([s] * counts[s])
    rng.shuffle(schedule)
    return schedule


def _make_example(r, rng, cfg, scen=None):
    if scen is None:
        scen = str(rng.choice(list(SCENARIO_WEIGHTS),
                              p=list(SCENARIO_WEIGHTS.values())))
    obsolete_days = _obsolete_cover_days(cfg)
    review_days = cfg["inventory"]["review_period_days"]
    mu = float(r["mu_d"] * rng.uniform(0.8, 1.25))
    sigma = float(r["sigma_d"] * rng.uniform(0.85, 1.2))
    lead_mean = float(r["lead_time_mean"])
    lead_std = float(r["lead_time_std"])
    promo_days = int(r["promo_days_30d"])
    shelf_life = int(r["shelf_life_days"]) if "shelf_life_days" in r else 180
    remaining_shelf = None
    extra_input = ""

    if scen == "交期延迟":
        lead_mean *= rng.uniform(1.4, 1.9)
        lead_std *= rng.uniform(1.3, 1.8)
    if scen == "促销备货":
        promo_days = int(rng.integers(5, 12))
        mu *= rng.uniform(1.15, 1.4)
    if scen == "极端缺货边界":
        mu *= rng.uniform(1.2, 1.8)
    if scen == "OOD零销量":
        # 分布外：无销量历史，需求不可估计，引擎直接给 0 并预警数据不足。
        mu, sigma, promo_days = 0.0, 0.0, 0
        extra_input = "；近90天销量=0件"
    if scen == "临期风险":
        remaining_shelf = int(rng.integers(7, 46))
        remaining_shelf = min(remaining_shelf, max(shelf_life - 1, 1))
        extra_input = "；保质期{}天，剩余保质期={}天".format(
            shelf_life, remaining_shelf)

    # —— 引擎计算（与优化层同一公式，模型不再心算）——
    ss = safety_stock(mu, sigma, lead_mean, lead_std, float(r["service_level"]),
                      review_days=review_days)  # 保护期 L+R，与优化层同口径
    rop = reorder_point(mu, lead_mean, ss)
    s_level = order_up_to(mu, lead_mean, review_days, ss)

    if scen == "OOD零销量":
        on_hand = float(rng.choice([0.0, rng.uniform(50, 800)]))
        pipeline = 0.0
    elif scen == "巨额库存冻结":
        on_hand = float(max(mu * rng.uniform(600, 1200),
                            rng.uniform(8000, 20000)))
        pipeline = float(rng.choice([0, mu * rng.uniform(3, 10)]))
    elif scen == "临期风险":
        # 覆盖天数明显超过剩余保质期：先清临期库存，冻结订货。
        on_hand = mu * (remaining_shelf + rng.uniform(30, 150))
        pipeline = 0.0
    elif scen == "极端缺货边界":
        on_hand, pipeline = 0.0, 0.0
    elif scen == "缺货风险":
        on_hand = mu * lead_mean * rng.uniform(0.1, 0.7)
        pipeline = float(rng.choice([0, 0, mu * rng.uniform(3, 10)]))
    elif scen == "呆滞清仓":
        on_hand = mu * rng.uniform(obsolete_days * 1.15, obsolete_days * 2.2)
        pipeline = float(rng.choice([0, 0, mu * rng.uniform(3, 10)]))
    elif scen == "间歇需求":
        on_hand = mu * rng.uniform(obsolete_days * 0.4, obsolete_days * 0.95)
        pipeline = float(rng.choice([0, 0, mu * rng.uniform(3, 10)]))
    else:  # 正常补货 / 交期延迟 / 促销备货
        on_hand = mu * rng.uniform(5, min(35.0, obsolete_days * 0.9))
        pipeline = float(rng.choice([0, 0, mu * rng.uniform(3, 10)]))

    position = on_hand + pipeline
    cover = on_hand / mu if mu > 0 else None
    qty = round_order_qty(s_level - position, int(r["moq"]), int(r["pack_size"]))
    # 冻结规则：呆滞/临期/数据不足时引擎建议量强制为 0。
    frozen = (
        scen in ("OOD零销量", "临期风险")
        or (cover is not None and cover > obsolete_days)
    )
    if frozen:
        qty = 0

    # —— 预警状态（引擎判定，随 input 一并给出）——
    warnings = []
    if scen == "OOD零销量":
        warnings.append("数据不足预警（零销量）")
    if scen == "临期风险":
        warnings.append("临期预警")
    if cover is not None and cover > obsolete_days:
        warnings.append("呆滞预警" + ("（巨额库存）" if scen == "巨额库存冻结" else ""))
    if mu > 0 and on_hand < mu * lead_mean:
        warnings.append("缺货预警" + ("（零库存）" if scen == "极端缺货边界" else ""))
    if scen == "间歇需求" and cover is not None and cover > obsolete_days * 0.5:
        warnings.append("间歇需求高库存")
    warning_status = "、".join(warnings) if warnings else "正常"

    ss_i, rop_i, s_i = round(ss), round(rop), round(s_level)
    position_i = round(position)
    on_hand_i, pipeline_i = round(on_hand), round(pipeline)
    cover_text = "{}天".format(round(cover)) if cover is not None \
        else "无法计算（日均需求为0）"

    inp = (
        "{sku}（{category}，{abc_xyz}类，{warehouse}）；"
        "日均需求预测{mu:.1f}件，需求标准差{sigma:.1f}；"
        "在手库存{on_hand}件，在途{pipeline}件；"
        "供应商交期{lead:.1f}±{lead_std:.1f}天，准时率{on_time:.0%}；"
        "服务水平{service}%，MOQ {moq}件，包装规格{pack}件；"
        "未来30天促销{promo}天{extra}。情景：{scen}。"
        "【引擎计算结果】安全库存SS={ss}件；再订货点ROP={rop}件；"
        "订至水平S={s_level}件；库存位置={position}件；建议订货量={qty}件；"
        "覆盖天数={cover}；预警状态={warning}。"
        "请只引用引擎数字做归因与行动建议，不要重新计算SS/ROP/订至水平/建议量。"
    ).format(
        sku=r["sku_id"], category=r["category"], abc_xyz=r["abc_xyz"],
        warehouse=r["warehouse"], mu=mu, sigma=sigma, on_hand=on_hand_i,
        pipeline=pipeline_i, lead=lead_mean, lead_std=lead_std,
        on_time=float(r["on_time_rate"]), service=int(r["service_level"] * 100),
        moq=int(r["moq"]), pack=int(r["pack_size"]), promo=promo_days,
        extra=extra_input, scen=scen, ss=ss_i, rop=rop_i, s_level=s_i,
        position=position_i, qty=qty, cover=cover_text, warning=warning_status)

    # —— output：只归因与给行动，数字全部引用引擎值 ——
    cite = ("引擎建议订货量{qty}件，安全库存SS {ss}件、再订货点ROP {rop}件、"
            "订至水平S {s_level}件，库存位置{position}件，覆盖天数{cover}，"
            "预警状态为{warning}").format(
                qty=qty, ss=ss_i, rop=rop_i, s_level=s_i, position=position_i,
                cover=cover_text, warning=warning_status)
    risk_parts = []
    if scen == "OOD零销量":
        decision = "暂停订货（建议量0件）"
        why = ("近90天销量为0、日均需求预测0.0件，数据不足以可靠估计需求；" + cite)
        risk_parts.append("无销量数据时凭空订货极易形成呆滞，须先核查主数据与销量记录")
        nxt = "冻结新订单，核查销量与主数据，数据补齐后重新评估"
    elif scen == "巨额库存冻结":
        decision = "暂停订货，冻结清仓（建议量0件）"
        why = ("在手{}件、覆盖约{}天，远超{}天呆滞线；".format(
            on_hand_i, round(cover), round(obsolete_days)) + cite)
        risk_parts.append("库存金额占用大，继续订货只会放大呆滞与跌价风险")
        nxt = "冻结新订单，安排促销/调拨清仓，库存降至订至水平以下再复核"
    elif scen == "临期风险":
        decision = "暂停订货，先清临期库存（建议量0件）"
        why = ("剩余保质期{}天而覆盖约{}天，现有库存已无法在保质期内售完；".format(
            remaining_shelf, round(cover)) + cite)
        risk_parts.append("临期库存存在过期损耗风险，新订货会进一步挤压清仓窗口")
        nxt = "冻结新订单，临期批次优先促销/调拨，逐批跟踪剩余保质期"
    elif qty > 0:
        decision = "立即订货 {} 件".format(qty)
        why = ("库存位置{}件低于订至水平S {}件，{}类服务水平{}%下需补足至订至水平；"
               .format(position_i, s_i, r["abc"],
                       int(r["service_level"] * 100)) + cite)
        if scen == "极端缺货边界":
            risk_parts.append("在手与在途均为0，交期内缺货不可避免，"
                              "需同步催交并考虑分批到货")
        elif on_hand < mu * lead_mean:
            risk_parts.append("在手不足以覆盖交期内需求，存在缺货风险")
        if scen == "交期延迟":
            risk_parts.append("供应商交期已拉长至约{:.1f}天，需确认到货承诺"
                              .format(lead_mean))
        if promo_days >= 5:
            risk_parts.append("未来30天{}天促销，需求可能超预测上界".format(promo_days))
        if r["xyz"] == "Z" or scen == "间歇需求":
            risk_parts.append("该 SKU 为间歇需求（Z类），预测不确定性高，订货宜保守")
        if not risk_parts:
            risk_parts.append("风险可控，按周复核即可")
        nxt = "立即下单并跟踪供应商确认与到货" if scen != "极端缺货边界" \
            else "立即下单、催交并确认最早到货时间，必要时分批补货"
    elif cover is not None and cover > obsolete_days:
        decision = "暂停订货，促销清仓（建议量0件）"
        why = ("在手{}件可售约{}天，超过{}天呆滞线；".format(
            on_hand_i, round(cover), round(obsolete_days)) + cite)
        risk_parts.append("继续订货只会放大呆滞金额")
        if r["xyz"] == "Z" or scen == "间歇需求":
            risk_parts.append("该 SKU 为间歇需求（Z类），预测不确定性高")
        nxt = "冻结新订单并安排促销/调拨清仓"
    else:
        decision = "本周期不订货（建议量0件）"
        why = ("库存位置{}件已达订至水平S {}件，水位充足；".format(
            position_i, s_i) + cite)
        if scen == "交期延迟":
            risk_parts.append("供应商交期已拉长至约{:.1f}天，需确认到货承诺"
                              .format(lead_mean))
        if promo_days >= 5:
            risk_parts.append("未来30天{}天促销，需求可能超预测上界".format(promo_days))
        if r["xyz"] == "Z" or scen == "间歇需求":
            risk_parts.append("该 SKU 为间歇需求（Z类），预测不确定性高，订货宜保守")
        if not risk_parts:
            risk_parts.append("风险可控，按周复核即可")
        nxt = "下个复核周期（{}天后）重新评估".format(review_days)

    out = "决策：{}。归因：{}。风险：{}。下一步：{}。".format(
        decision, why, "；".join(risk_parts), nxt)
    return {
        "instruction": INSTRUCTION,
        "input": inp,
        "output": out,
        "scenario": scen,
        "engine_safety_stock": ss_i,
        "engine_rop": rop_i,
        "engine_order_up_to": s_i,
        "engine_inventory_position": position_i,
        "engine_suggested_qty": qty,
        "engine_cover_days": round(cover, 1) if cover is not None else None,
        "warning_status": warning_status,
        "is_ood": scen == "OOD零销量",
    }


def build_instruction_dataset(plan, cfg):
    """构造 LoRA 指令数据集，返回 (DataFrame, stats)。签名与旧版兼容。

    DataFrame 含 instruction/input/output/scenario 及 engine_* 引擎值列
    （供校验与验收复用）；stats 含各场景计数与极端边界样本计数。
    """
    rng = np.random.default_rng(cfg["seed"] + 7)
    n_target = int(cfg["finetune"]["n_examples"])
    schedule = _scenario_schedule(n_target, rng)
    examples, seen = [], set()
    attempts = 0
    while len(examples) < n_target and attempts < n_target * 20:
        attempts += 1
        r = plan.iloc[rng.integers(len(plan))]
        ex = _make_example(r, rng, cfg, scen=schedule[len(examples)])
        key = hashlib.md5(ex["input"].encode()).hexdigest()
        if key in seen:
            continue
        seen.add(key)
        examples.append(ex)
    df = pd.DataFrame(examples)
    df["input_len"] = df["input"].str.len()
    df["output_len"] = df["output"].str.len()
    scenario_counts = {s: 0 for s in SCENARIO_WEIGHTS}
    for name, count in df["scenario"].value_counts().items():
        scenario_counts[str(name)] = int(count)
    stats = {"n": int(len(df)), "dedup_attempts": int(attempts),
             "input_len_mean": round(float(df["input_len"].mean()), 1),
             "input_len_min": int(df["input_len"].min()),
             "input_len_max": int(df["input_len"].max()),
             "output_len_mean": round(float(df["output_len"].mean()), 1),
             "output_len_min": int(df["output_len"].min()),
             "output_len_max": int(df["output_len"].max()),
             "scenario_counts": scenario_counts,
             "ood_count": int(scenario_counts["OOD零销量"]),
             "boundary_count": int(sum(scenario_counts[s]
                                       for s in BOUNDARY_SCENARIOS)),
             "obsolete_cover_days": _obsolete_cover_days(cfg)}
    return df, stats


def write_jsonl(df, path):
    with open(path, "w", encoding="utf-8") as f:
        for r in df.itertuples():
            f.write(json.dumps({"instruction": r.instruction, "input": r.input,
                                "output": r.output}, ensure_ascii=False) + "\n")
