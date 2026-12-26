import math

import pytest

from src.inventory import (order_up_to, reorder_point, round_order_qty,
                           safety_stock, z_value)


def test_z_value_known_levels():
    assert z_value(0.95) == pytest.approx(1.6449, abs=1e-3)
    assert z_value(0.90) == pytest.approx(1.2816, abs=1e-3)
    assert z_value(0.85) == pytest.approx(1.0364, abs=1e-3)


def test_z_value_rejects_bad_level():
    with pytest.raises(ValueError):
        z_value(0.4)


def test_safety_stock_formula():
    # SS = Z * sqrt(L*sigma_d^2 + mu^2*sigma_L^2)
    expected = z_value(0.95) * math.sqrt(7 * 10 ** 2 + 50 ** 2 * 2 ** 2)
    assert safety_stock(50, 10, 7, 2, 0.95) == pytest.approx(expected)


def test_safety_stock_increases_with_service_level():
    assert safety_stock(50, 10, 7, 2, 0.95) > safety_stock(50, 10, 7, 2, 0.85)


def test_rop_and_order_up_to():
    assert reorder_point(50, 7, 100) == 450
    assert order_up_to(50, 7, 7, 100) == 800


def test_round_order_qty_moq_and_pack():
    assert round_order_qty(0, 100, 12) == 0
    assert round_order_qty(-5, 100, 12) == 0
    assert round_order_qty(30, 100, 12) == 108  # 满足MOQ并按包装取整
    assert round_order_qty(250, 100, 12) == 252


# ---- 两年重做新增：风险排序/在途判定/残差sigma/年化/保质期 ----
import numpy as np
import pandas as pd

from src.inventory import (RISK_RANK, build_replenishment_plan,
                           cap_order_qty_by_shelf_life, classify_abc_xyz)

CFG = {"inventory": {"review_period_days": 7, "obsolete_cover_days": 90,
                     "service_level": {"A": 0.95, "B": 0.90, "C": 0.85},
                     "shelf_life_warn_ratio": 0.8}}


def _plan_fixture(specs):
    """specs: list of dict(mu, on_hand, pipeline, shelf, moq, pack, lead, abc)"""
    sales_rows, fc_rows, sku_rows, sup_rows, abc_rows = [], [], [], [], []
    dates = pd.date_range("2026-01-01", periods=100, freq="D")
    for i, sp in enumerate(specs):
        sku = f"SKU-{i:03d}"
        for j, d in enumerate(dates):
            sales_rows.append({"date": d, "sku_id": sku, "warehouse": "华北仓",
                               "demand": sp["mu"],
                               "on_hand": sp["on_hand"] if j == 99 else sp["mu"] * 20,
                               "pipeline": sp["pipeline"] if j == 99 else 0})
        for h in range(30):
            fc_rows.append({"sku_id": sku, "warehouse": "华北仓",
                            "forecast": float(sp["mu"]), "promo": 0})
        sku_rows.append({"sku_id": sku, "sku_name": sku, "category": "饮料",
                         "unit_cost": 10.0, "supplier_id": f"SUP-{i}",
                         "moq": sp.get("moq", 100), "pack_size": sp.get("pack", 1),
                         "shelf_life_days": sp.get("shelf", 365)})
        sup_rows.append({"supplier_id": f"SUP-{i}", "supplier_name": f"S{i}",
                         "lead_time_mean": float(sp.get("lead", 7)),
                         "lead_time_std": 0.0, "on_time_rate": 0.95})
        abc = sp.get("abc", "B")
        abc_rows.append({"sku_id": sku, "abc": abc, "xyz": "X", "abc_xyz": abc + "X"})
    return (pd.DataFrame(sales_rows), pd.DataFrame(sku_rows), pd.DataFrame(sup_rows),
            pd.DataFrame(fc_rows), pd.DataFrame(abc_rows))


def test_risk_rank_mapping_and_sort_order_with_pipeline():
    assert RISK_RANK == {"高": 0, "中": 1, "低": 2}
    specs = [
        {"mu": 10, "on_hand": 1000, "pipeline": 0},    # 低
        {"mu": 10, "on_hand": 10, "pipeline": 100},    # 中：在手<交期需求但在途可覆盖（旧逻辑误判高）
        {"mu": 10, "on_hand": 0, "pipeline": 10},      # 高：在手+在途<交期需求70
    ]
    plan = build_replenishment_plan(*_plan_fixture(specs), CFG)
    assert list(plan["stockout_risk"]) == ["高", "中", "低"]
    mid = plan[plan["sku_id"] == "SKU-001"].iloc[0]
    assert mid["stockout_risk"] == "中"


def test_residual_sigma_used_with_fallback_label():
    specs = [{"mu": 10, "on_hand": 500, "pipeline": 0},
             {"mu": 10, "on_hand": 500, "pipeline": 0}]
    args = _plan_fixture(specs)
    residual = pd.DataFrame([{"sku_id": "SKU-000", "warehouse": "华北仓",
                              "residual_sigma": 3.0}])
    plan = build_replenishment_plan(*args, CFG, residual_sigma=residual)
    by_sku = plan.set_index("sku_id")
    assert by_sku.loc["SKU-000", "sigma_d"] == 3.0
    assert by_sku.loc["SKU-000", "sigma_source"] == "预测残差"
    assert by_sku.loc["SKU-001", "sigma_source"] == "历史需求(回退)"
    # 无残差参数时全部回退且标注口径
    plan2 = build_replenishment_plan(*args, CFG)
    assert (plan2["sigma_source"] == "历史需求(回退)").all()
    # dict 形式也可接线
    plan3 = build_replenishment_plan(*args, CFG,
                                     residual_sigma={("SKU-001", "华北仓"): 5.0})
    assert plan3.set_index("sku_id").loc["SKU-001", "sigma_d"] == 5.0


def test_annual_value_annualized_365():
    dates = pd.date_range("2025-01-01", periods=730, freq="D")
    sales = pd.DataFrame({"date": list(dates) * 2,
                          "sku_id": ["SKU-A"] * 730 + ["SKU-B"] * 730,
                          "warehouse": "华北仓", "demand": [10] * 730 + [5] * 730})
    skus = pd.DataFrame([{"sku_id": "SKU-A", "unit_cost": 2.0},
                         {"sku_id": "SKU-B", "unit_cost": 2.0}])
    out = classify_abc_xyz(sales, skus).set_index("sku_id")
    assert out.loc["SKU-A", "annual_value"] == pytest.approx(10 * 365 * 2)  # 不是两年总量
    assert out.loc["SKU-B", "annual_value"] == pytest.approx(5 * 365 * 2)


def test_shelf_life_cap_unit():
    # 保质期可售量 10*20=200，位置0：订270被封顶到200（包装10）
    assert cap_order_qty_by_shelf_life(270, 10, 20, 0, 100, 10) == 200
    # 可售量不足 MOQ：不订
    assert cap_order_qty_by_shelf_life(500, 1, 90, 0, 500, 1) == 0
    # 未超上限不改
    assert cap_order_qty_by_shelf_life(150, 10, 90, 0, 100, 10) == 150
    assert cap_order_qty_by_shelf_life(0, 10, 90, 0, 100, 10) == 0


def test_shelf_life_warning_and_order_cap_in_plan():
    specs = [
        {"mu": 10, "on_hand": 1000, "pipeline": 0, "shelf": 90},   # 覆盖100天>保质期90
        {"mu": 10, "on_hand": 80 * 10, "pipeline": 0, "shelf": 90},  # 覆盖80天>0.8*90
        {"mu": 1, "on_hand": 0, "pipeline": 0, "shelf": 90, "moq": 500},  # 可售90<MOQ
    ]
    plan = build_replenishment_plan(*_plan_fixture(specs), CFG).set_index("sku_id")
    assert "临期预警" in plan.loc["SKU-000", "warning"]
    assert "保质期关注" in plan.loc["SKU-001", "warning"]
    slow = plan.loc["SKU-002"]
    assert slow["suggested_qty"] == 0 and slow["capped_by_shelf_life"]
    assert slow["shelf_cap_qty"] == pytest.approx(90)
    assert "保质期" in slow["reason"]
    # 所有建议量都不超过保质期可售上限
    assert (plan["suggested_qty"] <= plan["shelf_cap_qty"] + 1e-9).all()


def test_safety_stock_protection_period_L_plus_R():
    # 周期复核保护期：SS = Z*sqrt((L+R)*sigma_d^2 + mu^2*sigma_L^2)
    expected = z_value(0.95) * math.sqrt((7 + 7) * 10 ** 2 + 50 ** 2 * 2 ** 2)
    assert safety_stock(50, 10, 7, 2, 0.95, review_days=7) == pytest.approx(expected)
    # 保护期 SS 严格大于旧版仅交期口径（review_days=0 退化为旧公式）
    assert safety_stock(50, 10, 7, 2, 0.95, review_days=7) > safety_stock(50, 10, 7, 2, 0.95)
