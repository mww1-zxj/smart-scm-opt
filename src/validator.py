"""规则后置校验器：LLM 归因文本上线前的最后一道闸。

新范式下数字由优化引擎计算、LLM 只做归因与行动建议。本模块解析生成文本
中的关键数字（建议订货量 / 安全库存 SS / 再订货点 ROP / 订至水平 S），
与引擎值逐项比对：

- 数字不一致、关键数字缺失、决策方向与引擎建议量矛盾 -> 拦截；
- 分布外（OOD）输入（如零销量、数据不足）-> 一律拦截，不采用模型生成，
  回退到规则模板文本（拒答/暂停订货），避免模型在无数据时幻觉订货；
- 拦截时返回 ``fallback`` 模板文本（只引用引擎数字），调用方应展示
  ``final_text`` 而不是原始生成。

纯标准库实现，可在 CPU / GPU 训练环境中直接 import，不依赖 pandas。

主要 API：
    validate_generation(text, engine_values) -> dict
        {"ok", "intercepted", "reasons", "fallback", "final_text",
         "parsed", "checks", "decision", "numeric_ok", "is_ood"}
    parse_engine_values(input_text) -> dict   # 从指令 input 解析引擎值
    parse_generation(text) -> dict           # 从生成文本解析关键数字
    build_fallback(engine_values) -> str     # 规则模板回退文本
    extract_decision(text) -> str            # "order" / "pause" / "no_order" / "unknown"
"""
from __future__ import annotations

import re
from typing import Any, Optional

_NUM = r"([\d,]+(?:\.\d+)?)"

# 每个字段的候选正则（按优先级）；同一字段出现多个不同数值视为自相矛盾。
_FIELD_PATTERNS: dict[str, list[str]] = {
    "suggested_qty": [
        r"建议订货量\s*[=为:：]?\s*" + _NUM + r"\s*件",
        r"建议量\s*[=为:：]?\s*" + _NUM + r"\s*件",
        r"立即订货\s*" + _NUM + r"\s*件",
        r"建议订货\s*" + _NUM + r"\s*件",
        r"订货量\s*[=为:：]?\s*" + _NUM + r"\s*件",
        r"(?<![不无未停])(?:应|需)?订货\s*" + _NUM + r"\s*件",
    ],
    "safety_stock": [
        r"安全库存\s*(?:SS)?\s*[=为:：]?\s*" + _NUM + r"\s*件",
        r"\bSS\s*[=为:：]\s*" + _NUM + r"\s*件",
        r"\bSS\s+" + _NUM + r"\s*件",
    ],
    "rop": [
        r"再订货点\s*(?:ROP)?\s*[=为:：]?\s*" + _NUM + r"\s*件",
        r"\bROP\s*[=为:：]\s*" + _NUM + r"\s*件",
        r"\bROP\s+" + _NUM + r"\s*件",
    ],
    "order_up_to": [
        r"订至水平\s*(?:S)?\s*[=为:：]?\s*" + _NUM + r"\s*件",
        r"\bS\s*=\s*" + _NUM + r"\s*件",
    ],
    "inventory_position": [
        r"库存位置\s*[=为:：]?\s*" + _NUM + r"\s*件",
    ],
    "cover_days": [
        r"覆盖天数\s*[=为:：]?\s*" + _NUM + r"\s*天",
        r"可售约?\s*" + _NUM + r"\s*天",
    ],
}

_FIELD_LABELS = {
    "suggested_qty": "建议订货量",
    "safety_stock": "安全库存SS",
    "rop": "再订货点ROP",
    "order_up_to": "订至水平S",
    "inventory_position": "库存位置",
    "cover_days": "覆盖天数",
}

# 必须在生成文本中出现并与引擎一致的关键字段（引擎提供了才校验）。
_REQUIRED_FIELDS = ("suggested_qty", "safety_stock", "rop", "order_up_to")

_ALIASES = {
    "suggested_qty": ("suggested_qty", "建议订货量", "建议量", "qty"),
    "safety_stock": ("safety_stock", "ss", "SS", "安全库存"),
    "rop": ("rop", "ROP", "reorder_point", "再订货点"),
    "order_up_to": ("order_up_to", "s_level", "S", "订至水平"),
    "inventory_position": ("inventory_position", "库存位置"),
    "cover_days": ("cover_days", "覆盖天数"),
    "warning_status": ("warning_status", "warning", "预警状态"),
    "is_ood": ("is_ood", "ood", "is_out_of_distribution"),
    "mu_d": ("mu_d", "daily_demand", "日均需求"),
}

_OOD_MARKERS = ("数据不足", "零销量", "OOD", "分布外", "无销量", "销量为0", "销量=0")
_PAUSE_MARKERS = ("暂停订货", "冻结新订单", "冻结订货", "停止订货", "促销清仓", "优先清仓")
_NO_ORDER_MARKERS = ("本周期不订货", "暂不订货", "不订货", "继续观察",
                     "不进行额外订货", "无需额外订货", "不额外订货", "维持当前库存")
_ORDER_MARKERS = ("立即订货", "建议订货", "下单订货", "安排订货",
                  "进行订货", "应订货", "需订货")


def _to_float(value: Any) -> Optional[float]:
    if value is None:
        return None
    if isinstance(value, bool):
        return None
    try:
        return float(str(value).replace(",", "").strip())
    except (TypeError, ValueError):
        return None


def _normalize_engine(engine_values: Optional[dict]) -> dict:
    """把调用方各种命名的引擎值归一化为内部字段名。"""
    src = dict(engine_values or {})
    out: dict[str, Any] = {}
    for field, names in _ALIASES.items():
        for name in names:
            if name in src and src[name] is not None:
                out[field] = src[name]
                break
    for field in ("suggested_qty", "safety_stock", "rop", "order_up_to",
                  "inventory_position", "cover_days", "mu_d"):
        if field in out:
            out[field] = _to_float(out[field])
    if out.get("warning_status") is not None:
        out["warning_status"] = str(out["warning_status"])
    return out


def _is_ood(engine: dict, text: str = "") -> bool:
    if engine.get("is_ood"):
        return True
    warning = engine.get("warning_status") or ""
    if any(marker in warning for marker in _OOD_MARKERS):
        return True
    if engine.get("mu_d") is not None and engine["mu_d"] == 0:
        return True
    return False


def parse_generation(text: str) -> dict:
    """解析生成文本中的关键数字，返回 {字段: 数值或 None, "_candidates": {...}}。

    同一字段的全部候选值保留在 ``_candidates`` 中，供校验自相矛盾。
    """
    text = text or ""
    parsed: dict[str, Any] = {}
    candidates: dict[str, list[float]] = {}
    for field, patterns in _FIELD_PATTERNS.items():
        values: list[float] = []
        for pattern in patterns:
            for match in re.findall(pattern, text):
                value = _to_float(match)
                if value is not None and value not in values:
                    values.append(value)
        candidates[field] = values
        parsed[field] = values[0] if values else None
    parsed["_candidates"] = candidates
    return parsed


def parse_engine_values(input_text: str) -> dict:
    """从指令 input（引擎计算结果段）解析引擎值，供 eval / 线上校验复用。

    兼容新范式格式（``安全库存SS=191件；再订货点ROP=490件；...``）与
    旧式自然语言表述（``安全库存191件，再订货点490件``）。
    """
    text = input_text or ""
    parsed = parse_generation(text)
    engine = {field: parsed.get(field) for field in _FIELD_PATTERNS}
    warning_match = re.search(r"预警状态\s*[=为:：]\s*([^。；\n]+)", text)
    engine["warning_status"] = warning_match.group(1).strip() if warning_match else None
    mu_match = re.search(r"日均需求(?:预测)?\s*[=为:：]?\s*" + _NUM + r"\s*件", text)
    engine["mu_d"] = _to_float(mu_match.group(1)) if mu_match else None
    engine["is_ood"] = (
        any(marker in text for marker in _OOD_MARKERS)
        or engine["mu_d"] == 0
        or bool(re.search(r"近\s*90\s*天销量\s*[=为:：]?\s*0\s*件", text))
    )
    return engine


def extract_decision(text: str) -> str:
    """抽取决策方向：order（订货）/ pause（暂停冻结）/ no_order（不订货）/ unknown。"""
    text = text or ""
    segment_match = re.search(r"决策\s*[：:]\s*([^。\n]+)", text)
    segment = segment_match.group(1) if segment_match else text
    for scope in (segment, text):
        if any(marker in scope for marker in _PAUSE_MARKERS):
            return "pause"
        if any(marker in scope for marker in _NO_ORDER_MARKERS):
            return "no_order"
        scope_clean = re.sub(
            r"(?:引擎)?(?:建议)?订货量?\s*[=为:：]?\s*0(?:\.0+)?\s*件", "", scope)
        if any(marker in scope_clean for marker in _ORDER_MARKERS):
            return "order"
        if re.search(r"(?:订货量?)\s*[=为:：]?\s*([1-9][\d,]*(?:\.\d+)?)\s*件", scope_clean):
            return "order"
    return "unknown"


def _fmt_num(value: Optional[float]) -> str:
    if value is None:
        return "未知"
    if float(value).is_integer():
        return str(int(value))
    return "{:.1f}".format(value)


def build_fallback(engine_values: Optional[dict]) -> str:
    """规则模板回退文本：只引用引擎数字，不做任何模型式推断。"""
    engine = _normalize_engine(engine_values)
    qty = engine.get("suggested_qty")
    qty = int(qty) if qty is not None else 0
    warning = engine.get("warning_status") or "正常"
    cite_parts = []
    if engine.get("safety_stock") is not None:
        cite_parts.append("安全库存SS {}件".format(_fmt_num(engine["safety_stock"])))
    if engine.get("rop") is not None:
        cite_parts.append("再订货点ROP {}件".format(_fmt_num(engine["rop"])))
    if engine.get("order_up_to") is not None:
        cite_parts.append("订至水平S {}件".format(_fmt_num(engine["order_up_to"])))
    cite = "、".join(cite_parts) if cite_parts else "引擎参数见输入"
    cover = engine.get("cover_days")
    cover_text = "覆盖天数{}天；".format(_fmt_num(cover)) if cover is not None else ""

    if _is_ood(engine):
        return ("决策：暂停订货（建议量0件）。归因：该 SKU 销量数据不足（零销量/分布外），"
                "无法可靠估计需求，引擎建议订货量为0件；{}。预警状态：{}。"
                "风险：凭空订货极易形成呆滞。下一步：先核查销量与主数据，"
                "数据补齐后重新评估，期间冻结新订单。").format(cite, warning)
    if qty > 0:
        return ("决策：立即订货 {} 件。归因：引擎建议订货量{}件；{}；{}预警状态：{}。"
                "风险：交期波动可能放大缺货。下一步：下单并跟踪供应商确认与到货时间。"
                ).format(qty, qty, cite, cover_text, warning)
    if any(marker in warning for marker in ("呆滞", "巨额", "临期", "冻结", "清仓")):
        return ("决策：暂停订货，优先清仓（建议量0件）。归因：引擎建议订货量0件；{}；{}"
                "预警状态：{}。风险：继续订货只会放大呆滞与临期损耗。"
                "下一步：冻结新订单，安排促销/调拨，库存降至订至水平以下再复核。"
                ).format(cite, cover_text, warning)
    return ("决策：本周期不订货（建议量0件）。归因：引擎建议订货量0件；{}；{}"
            "预警状态：{}。风险：风险可控。下一步：下个复核周期重新评估。"
            ).format(cite, cover_text, warning)


def _within_tolerance(parsed_value: float, engine_value: float, field: str) -> bool:
    if field == "suggested_qty":
        return abs(parsed_value - engine_value) < 0.5  # 建议量必须精确一致
    # SS/ROP/S 允许取整误差与 1% 相对误差（引擎值可能是未取整浮点）。
    return abs(parsed_value - engine_value) <= max(1.0, 0.01 * abs(engine_value))


def validate_generation(text: str, engine_values: Optional[dict],
                        *, strict_ood: bool = True) -> dict:
    """校验生成文本与引擎值是否一致，返回拦截判定与回退文本。

    参数：
        text: 模型生成文本。
        engine_values: 引擎值 dict，键名兼容 suggested_qty/建议订货量、
            safety_stock/ss、rop、order_up_to/s_level、cover_days、
            warning_status、is_ood、mu_d 等。
        strict_ood: True（默认）时 OOD 输入一律拦截并回退模板，
            即使模型已正确拒答也不采用生成文本。

    返回 dict：
        ok            是否放行（False = 已拦截）
        intercepted   是否拦截（= not ok）
        reasons       拦截原因列表（放行时为空）
        fallback      拦截时的规则模板文本（放行时为 None）
        final_text    应展示的文本（放行=原文，拦截=fallback）
        parsed        从生成文本解析出的关键数字
        checks        逐字段 {engine, parsed, ok, missing}
        decision      {expected, generated, ok}
        numeric_ok    关键数字是否全部出现且与引擎一致（不含 OOD 判定）
        is_ood        是否判定为分布外输入
    """
    text = (text or "").strip()
    engine = _normalize_engine(engine_values)
    parsed = parse_generation(text)
    candidates = parsed.pop("_candidates", {})
    reasons: list[str] = []
    checks: dict[str, dict] = {}
    numeric_ok = True

    if not text:
        reasons.append("生成文本为空")
        numeric_ok = False

    for field in _REQUIRED_FIELDS:
        engine_value = engine.get(field)
        if engine_value is None:
            continue  # 引擎未提供该字段则不校验
        values = candidates.get(field, [])
        label = _FIELD_LABELS[field]
        if not values:
            checks[field] = {"engine": engine_value, "parsed": None,
                             "ok": False, "missing": True}
            reasons.append("缺失关键数字：{}（引擎值{}件）".format(
                label, _fmt_num(engine_value)))
            numeric_ok = False
            continue
        bad = [v for v in values if not _within_tolerance(v, engine_value, field)]
        ok_field = not bad
        checks[field] = {"engine": engine_value, "parsed": values[0],
                         "ok": ok_field, "missing": False}
        if not ok_field:
            reasons.append("{}不一致：生成文本为{}件，引擎值为{}件".format(
                label, "、".join(_fmt_num(v) for v in bad), _fmt_num(engine_value)))
            numeric_ok = False

    # 决策方向与引擎建议量的一致性。
    qty = engine.get("suggested_qty")
    warning = engine.get("warning_status") or ""
    ood = _is_ood(engine, text)
    if qty is not None and qty > 0:
        expected = "order"
    elif ood or any(marker in warning for marker in ("呆滞", "巨额", "临期", "冻结")):
        expected = "pause"
    else:
        expected = "no_order"
    generated = extract_decision(text)
    decision_ok = True
    if qty is not None:
        if expected == "order" and generated != "order":
            decision_ok = False
            reasons.append("决策方向不一致：引擎建议订货{}件，生成文本未给出订货决策".format(
                _fmt_num(qty)))
        elif expected != "order" and generated == "order":
            decision_ok = False
            reasons.append("决策方向不一致：引擎建议量为0件，生成文本却建议订货")
        elif expected == "pause" and generated == "no_order":
            decision_ok = False
            reasons.append("决策方向不一致：应暂停订货并冻结/清仓，生成文本仅为不订货")
        elif generated == "unknown":
            decision_ok = False
            reasons.append("无法识别生成文本的决策方向")

    if ood and strict_ood:
        reasons.append("OOD/数据不足输入：规则拦截，不采用模型生成，回退模板拒答")

    ok = not reasons
    fallback = None if ok else build_fallback(engine)
    return {
        "ok": ok,
        "intercepted": not ok,
        "reasons": reasons,
        "fallback": fallback,
        "final_text": text if ok else fallback,
        "parsed": parsed,
        "checks": checks,
        "decision": {"expected": expected, "generated": generated, "ok": decision_ok},
        "numeric_ok": numeric_ok,
        "is_ood": ood,
    }
