import json
from pathlib import Path

from src.data_gen import generate_demand

ROOT = Path(__file__).resolve().parents[1]


def _small_cfg():
    cfg = json.loads((ROOT / "config" / "config.json").read_text(encoding="utf-8"))
    cfg["data"]["n_days"] = 120
    return cfg


def test_data_generation_reproducible():
    cfg = _small_cfg()
    _, _, a = generate_demand(cfg)
    _, _, b = generate_demand(cfg)
    assert a["demand"].equals(b["demand"])
    assert a["on_hand"].equals(b["on_hand"])


def test_data_shape_and_sanity():
    cfg = _small_cfg()
    skus, suppliers, sales = generate_demand(cfg)
    assert len(skus) == 80
    assert sales.groupby(["sku_id", "warehouse"]).ngroups == 240
    assert sales["date"].nunique() == 120
    assert (sales["demand"] >= 0).all()
    assert (sales["sales"] <= sales["demand"]).all()
    assert sales.isna().sum().sum() == 0
    assert suppliers["lead_time_mean"].between(3, 12).all()


def test_config_two_years_and_seasonal_origins():
    cfg = json.loads((ROOT / "config" / "config.json").read_text(encoding="utf-8"))
    assert cfg["data"]["n_days"] == 730
    assert cfg["data"]["n_sku"] * len(cfg["data"]["warehouses"]) * 730 == 175200
    offsets = cfg["forecast"]["validation_origins_offset"]
    assert 4 <= len(offsets) <= 6
    # 预测窗（原点后30天）覆盖四季：730天自2025-01-01起
    import pandas as pd
    dates = pd.date_range(cfg["data"]["start_date"], periods=730, freq="D")
    window_months = {dates[729 - off + 15].month for off in offsets}
    assert window_months & {12, 1, 2} and window_months & {3, 4, 5}
    assert window_months & {6, 7, 8} and window_months & {9, 10, 11}


def test_round_up_moq_pack():
    from src.data_gen import round_up_moq_pack
    assert round_up_moq_pack(0, 500, 24) == 0
    assert round_up_moq_pack(-10, 500, 24) == 0
    assert round_up_moq_pack(14, 500, 24) == 504   # 抬到 MOQ 再按包装取整（原死分支从不抬）
    assert round_up_moq_pack(600, 500, 24) == 600
    assert round_up_moq_pack(601, 500, 24) == 624


def _simulate(demand_per_day, n=14, moq=500, pack=24, lead_mean=30.0):
    import numpy as np
    import pandas as pd
    from src.data_gen import simulate_inventory
    sales = pd.DataFrame({
        "date": pd.date_range("2025-01-01", periods=n, freq="D"),
        "sku_id": "SKU-001", "warehouse": "华北仓",
        "demand": [demand_per_day] * n})
    skus = pd.DataFrame([{"sku_id": "SKU-001", "profile": "stable",
                          "supplier_id": "SUP-01", "moq": moq, "pack_size": pack}])
    sup_map = pd.DataFrame([{"supplier_id": "SUP-01", "lead_time_mean": lead_mean,
                             "lead_time_std": 0.01}]).set_index("supplier_id")
    return simulate_inventory(sales, skus, sup_map, np.random.default_rng(0))


def test_simulate_inventory_moq_applied_and_pipeline_includes_today_order():
    out = _simulate(demand_per_day=1)  # 原始需求量远小于 MOQ
    # 第7天（i=6）下单后 pipeline 应含当天订单且满足 MOQ（原时序当天不计、MOQ 不抬）
    assert out["pipeline"].iloc[6] == 504


def test_simulate_inventory_last_day_order_not_dropped():
    out = _simulate(demand_per_day=100, n=14)  # i=13 为最后一天且是下单日，交期30天
    # 最后一天下单到货超出期末，仍须计入在途（原 `i+lead<n` 直接丢弃）
    assert out["pipeline"].iloc[-1] > out["pipeline"].iloc[6] > 0
