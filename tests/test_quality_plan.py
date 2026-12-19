"""quality 校验与补货计划表结构测试（小规模构造数据）。"""
import copy
import json
from pathlib import Path

import pandas as pd

from src.data_gen import generate_demand
from src.inventory import build_replenishment_plan, classify_abc_xyz
from src.quality import check_forecast, check_sales

ROOT = Path(__file__).resolve().parents[1]


def _small_cfg():
    cfg = json.loads((ROOT / "config" / "config.json").read_text(encoding="utf-8"))
    cfg = copy.deepcopy(cfg)
    cfg["data"]["n_days"] = 200
    cfg["data"]["n_sku"] = 10
    return cfg


def test_check_sales_pass_and_fail():
    cfg = _small_cfg()
    skus, suppliers, sales = generate_demand(cfg)
    assert check_sales(sales, cfg)["通过"]
    bad = sales.copy()
    bad.loc[bad.index[0], "demand"] = -1
    assert not check_sales(bad, cfg)["通过"]


def test_check_forecast_interval_inversion():
    cfg = _small_cfg()
    fc = pd.DataFrame({
        "date": pd.date_range("2027-01-01", periods=30),
        "forecast": [10.0] * 30, "p10": [5.0] * 30, "p90": [15.0] * 30})
    assert check_forecast(fc, cfg)["通过"]
    fc.loc[0, "p90"] = 1.0
    assert not check_forecast(fc, cfg)["通过"]


def test_replenishment_plan_structure_and_risk_order():
    cfg = _small_cfg()
    skus, suppliers, sales = generate_demand(cfg)
    abc_xyz = classify_abc_xyz(sales, skus)
    last = sales["date"].max()
    fc_rows = []
    for (sku, wh), g in sales.groupby(["sku_id", "warehouse"]):
        for h in range(1, 31):
            fc_rows.append({"sku_id": sku, "warehouse": wh,
                            "date": last + pd.Timedelta(days=h),
                            "forecast": float(g["demand"].tail(28).mean()),
                            "p10": 0.0, "p90": 0.0, "promo": 0})
    forecast = pd.DataFrame(fc_rows)
    plan = build_replenishment_plan(sales, skus, suppliers, forecast, abc_xyz, cfg)
    assert len(plan) == 10 * 3
    for col in ["safety_stock", "rop", "suggested_qty", "stockout_risk",
                "warning", "sigma_source", "shelf_cap_qty"]:
        assert col in plan.columns
    assert (plan["suggested_qty"] >= 0).all()
    rank = {"高": 0, "中": 1, "低": 2}
    ranks = plan["stockout_risk"].map(rank).tolist()
    assert ranks == sorted(ranks), "风险排序须为高>中>低"
