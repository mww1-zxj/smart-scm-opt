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
