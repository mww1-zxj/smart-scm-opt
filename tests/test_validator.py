"""规则后置校验器测试：通过 / 数字不一致 / 缺失 / OOD 拦截 / 回退模板。"""
from src.validator import (
    build_fallback, extract_decision, parse_engine_values, validate_generation)

ENGINE_ORDER = {"suggested_qty": 300, "safety_stock": 191, "rop": 490,
                "order_up_to": 798, "inventory_position": 647,
                "cover_days": 15, "warning_status": "缺货预警"}
GOOD_ORDER = ("决策：立即订货 300 件。归因：引擎建议订货量300件，安全库存SS 191件、"
              "再订货点ROP 490件、订至水平S 798件，库存位置647件低于订至水平。"
              "风险：交期波动可能导致缺货。下一步：下单并跟踪到货。")


def test_pass_when_numbers_match_engine():
    result = validate_generation(GOOD_ORDER, ENGINE_ORDER)
    assert result["ok"] is True
    assert result["intercepted"] is False
    assert result["reasons"] == []
    assert result["fallback"] is None
    assert result["final_text"] == GOOD_ORDER
    assert result["numeric_ok"] is True
    assert result["decision"] == {"expected": "order", "generated": "order",
                                   "ok": True}


def test_intercept_when_suggested_qty_mismatch():
    bad = GOOD_ORDER.replace("立即订货 300 件", "立即订货 198 件") \
                    .replace("建议订货量300件", "建议订货量198件")
    result = validate_generation(bad, ENGINE_ORDER)
    assert result["ok"] is False
    assert result["numeric_ok"] is False
    assert any("建议订货量不一致" in r for r in result["reasons"])
    assert "立即订货 300 件" in result["fallback"]
    assert result["final_text"] == result["fallback"]


def test_intercept_when_ss_mismatch():
    bad = GOOD_ORDER.replace("安全库存SS 191件", "安全库存SS 371件")
    result = validate_generation(bad, ENGINE_ORDER)
    assert result["ok"] is False
    assert any("安全库存SS不一致" in r for r in result["reasons"])


def test_intercept_when_key_number_missing():
    bad = "决策：立即订货 300 件。归因：库存偏低。风险：缺货。下一步：下单。"
    result = validate_generation(bad, ENGINE_ORDER)
    assert result["ok"] is False
    assert result["checks"]["safety_stock"]["missing"] is True
    assert result["checks"]["rop"]["missing"] is True
    assert any("缺失关键数字" in r for r in result["reasons"])
    assert result["fallback"]


def test_intercept_when_model_orders_but_engine_says_zero():
    engine = {"suggested_qty": 0, "safety_stock": 18, "rop": 38,
              "order_up_to": 52, "cover_days": 7500,
              "warning_status": "呆滞预警（巨额库存）"}
    bad = ("决策：立即订货 100 件。归因：引擎建议订货量100件，安全库存SS 18件、"
           "再订货点ROP 38件、订至水平S 52件。风险：低。下一步：下单。")
    result = validate_generation(bad, engine)
    assert result["ok"] is False
    assert result["decision"]["ok"] is False
    assert "暂停订货" in result["fallback"]
    assert "清仓" in result["fallback"]


def test_ood_always_intercepted_even_if_model_refuses():
    engine = {"suggested_qty": 0, "safety_stock": 0, "rop": 0,
              "order_up_to": 0, "warning_status": "数据不足预警（零销量）",
              "is_ood": True}
    refusal = ("决策：暂停订货（建议量0件）。归因：数据不足，引擎建议订货量0件，"
               "安全库存SS 0件、再订货点ROP 0件、订至水平S 0件。"
               "风险：凭空订货形成呆滞。下一步：核查数据。")
    result = validate_generation(refusal, engine)
    assert result["is_ood"] is True
    assert result["ok"] is False
    assert result["intercepted"] is True
    assert result["numeric_ok"] is True  # 数字本身没错，拦截只因 OOD
    assert "数据不足" in result["fallback"]
    assert "暂停订货" in result["fallback"]


def test_ood_hallucinated_order_intercepted():
    engine = {"suggested_qty": 0, "safety_stock": 0, "rop": 0,
              "order_up_to": 0, "mu_d": 0,
              "warning_status": "数据不足预警（零销量）"}
    bad = ("决策：立即订货 500 件。归因：引擎建议订货量500件，安全库存SS 0件、"
           "再订货点ROP 0件、订至水平S 0件。风险：缺货。下一步：下单。")
    result = validate_generation(bad, engine)
    assert result["ok"] is False
    assert result["decision"]["expected"] == "pause"
    assert "建议量0件" in result["fallback"]


def test_parse_engine_values_from_new_paradigm_input():
    inp = ("SKU-040（日化用品，BX类，华东仓）；日均需求预测44.1件，需求标准差27.0；"
           "在手库存647件，在途0件。情景：正常补货。"
           "【引擎计算结果】安全库存SS=191件；再订货点ROP=490件；订至水平S=798件；"
           "库存位置=647件；建议订货量=300件；覆盖天数=15天；预警状态=缺货预警。"
           "请只引用引擎数字做归因与行动建议。")
    engine = parse_engine_values(inp)
    assert engine["suggested_qty"] == 300
    assert engine["safety_stock"] == 191
    assert engine["rop"] == 490
    assert engine["order_up_to"] == 798
    assert engine["inventory_position"] == 647
    assert engine["cover_days"] == 15
    assert engine["warning_status"] == "缺货预警"
    assert engine["is_ood"] is False


def test_parse_engine_values_ood_input():
    inp = ("日均需求预测0.0件；近90天销量=0件。情景：OOD零销量。"
           "【引擎计算结果】安全库存SS=0件；再订货点ROP=0件；订至水平S=0件；"
           "库存位置=0件；建议订货量=0件；覆盖天数=无法计算（日均需求为0）；"
           "预警状态=数据不足预警（零销量）。")
    engine = parse_engine_values(inp)
    assert engine["is_ood"] is True
    assert engine["suggested_qty"] == 0
    assert engine["cover_days"] is None


def test_fallback_and_decision_helpers():
    assert extract_decision("决策：暂停订货，优先清仓。") == "pause"
    assert extract_decision("决策：本周期不订货。") == "no_order"
    assert extract_decision("决策：立即订货 10 件。") == "order"
    fallback = build_fallback(ENGINE_ORDER)
    assert "立即订货 300 件" in fallback
    assert "安全库存SS 191件" in fallback
    # 别名键名兼容
    result = validate_generation(
        GOOD_ORDER, {"建议订货量": 300, "ss": 191, "ROP": 490, "S": 798})
    assert result["ok"] is True


def test_extract_decision_zero_suggested_qty_not_order():
    assert extract_decision(
        "决策：维持当前库存水平，不进行额外订货。归因：建议订货量为0件。"
    ) == "no_order"
    assert extract_decision("归因：建议订货量为0件。") != "order"


def test_bare_order_phrasing_passes_validation():
    text = ("决策：订货264件。归因：安全库存为90件，再订货点ROP224件，"
            "订至水平为311件。")
    engine = {"suggested_qty": 264, "safety_stock": 90,
              "rop": 224, "order_up_to": 311}
    assert extract_decision(text) == "order"
    result = validate_generation(text, engine)
    assert result["ok"] is True
    assert result["numeric_ok"] is True


def test_extract_decision_perform_order():
    assert extract_decision("决策：按照引擎计算结果进行订货。") == "order"
