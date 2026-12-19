"""新范式指令数据测试：引擎给数字、极端边界/拒答样本、config 阈值、签名兼容。"""
import json

import pandas as pd

from src.attribution import (
    BOUNDARY_SCENARIOS, build_instruction_dataset, template_attribution,
    write_jsonl)
from src.validator import parse_engine_values, validate_generation


def _plan(n=12):
    rows = []
    for i in range(n):
        rows.append({
            "sku_id": "SKU-{:03d}".format(i + 1),
            "category": "休闲食品", "abc": "A", "xyz": "X", "abc_xyz": "AX",
            "warehouse": "华东仓", "mu_d": 30.0 + i, "sigma_d": 12.0,
            "lead_time_mean": 8.0, "lead_time_std": 2.0, "promo_days_30d": 2,
            "service_level": 0.95, "moq": 50, "pack_size": 6,
            "on_time_rate": 0.93, "shelf_life_days": 180,
        })
    return pd.DataFrame(rows)


def _cfg(n_examples=200, obsolete=90):
    return {"seed": 20261219,
            "finetune": {"n_examples": n_examples, "val_ratio": 0.1},
            "inventory": {"review_period_days": 7,
                          "obsolete_cover_days": obsolete}}


def test_input_carries_engine_values_and_output_cites_them():
    df, stats = build_instruction_dataset(_plan(), _cfg())
    assert stats["n"] == 200
    for _, row in df.iterrows():
        # input 直接给引擎算好的 SS/ROP/订至水平/建议量/预警状态
        assert "【引擎计算结果】" in row["input"]
        assert "安全库存SS=" in row["input"]
        assert "再订货点ROP=" in row["input"]
        assert "订至水平S=" in row["input"]
        assert "建议订货量=" in row["input"]
        assert "预警状态=" in row["input"]
        assert "不要重新计算" in row["input"]
        # output 引用引擎数字，与 input 解析值一致（不心算）
        engine = parse_engine_values(row["input"])
        assert engine["suggested_qty"] == row["engine_suggested_qty"]
        assert engine["safety_stock"] == row["engine_safety_stock"]
        result = validate_generation(row["output"], engine)
        assert result["numeric_ok"] is True, (row["scenario"], result["reasons"])
        if row["is_ood"]:
            assert result["intercepted"] is True  # OOD 按设计拦截回退
        else:
            assert result["ok"] is True, (row["scenario"], result["reasons"])


def test_boundary_and_refusal_scenarios_present_with_counts():
    df, stats = build_instruction_dataset(_plan(), _cfg())
    counts = stats["scenario_counts"]
    for scen in BOUNDARY_SCENARIOS:
        assert counts[scen] > 0, scen
    assert stats["ood_count"] == counts["OOD零销量"]
    assert stats["boundary_count"] == sum(counts[s] for s in BOUNDARY_SCENARIOS)

    ood = df[df["scenario"] == "OOD零销量"]
    assert (ood["engine_suggested_qty"] == 0).all()
    assert ood["output"].str.contains("数据不足").all()
    assert ood["output"].str.contains("暂停订货").all()

    giant = df[df["scenario"] == "巨额库存冻结"]
    assert (giant["engine_suggested_qty"] == 0).all()
    assert giant["output"].str.contains("暂停订货").all()
    assert giant["output"].str.contains("清仓").all()

    expiry = df[df["scenario"] == "临期风险"]
    assert (expiry["engine_suggested_qty"] == 0).all()
    assert expiry["input"].str.contains("剩余保质期").all()
    assert expiry["output"].str.contains("临期").all()

    extreme = df[df["scenario"] == "极端缺货边界"]
    assert (extreme["engine_suggested_qty"] > 0).all()
    assert extreme["output"].str.contains("立即订货").all()


def test_obsolete_threshold_read_from_config():
    # 阈值改小后，呆滞样本覆盖天数应随 config 走（>30 而非硬编码 >90 逻辑）
    df, stats = build_instruction_dataset(_plan(), _cfg(obsolete=30))
    assert stats["obsolete_cover_days"] == 30
    stale = df[df["scenario"] == "呆滞清仓"]
    assert (stale["engine_cover_days"] > 30).all()
    assert stale["output"].str.contains("30天呆滞线").all()
    assert (stale["engine_suggested_qty"] == 0).all()


def test_signature_compat_and_write_jsonl(tmp_path):
    df, stats = build_instruction_dataset(_plan(), _cfg(n_examples=50))
    assert {"instruction", "input", "output", "scenario"} <= set(df.columns)
    path = tmp_path / "train.jsonl"
    write_jsonl(df, path)
    lines = path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 50
    first = json.loads(lines[0])
    assert set(first) == {"instruction", "input", "output"}
    assert "引擎" in first["instruction"]


def test_template_attribution_cites_engine_and_config():
    row = pd.Series({
        "suggested_qty": 0, "cover_days": 150.0, "warning": "呆滞预警",
        "stockout_risk": "低", "stock_value": 12000.0,
        "safety_stock": 100.0, "rop": 300.0, "order_up_to": 500.0,
        "reason": "库存覆盖过高",
    })
    text = template_attribution(row, _cfg(obsolete=90))
    assert "暂停订货" in text
    assert "安全库存SS 100件" in text
    assert "90天呆滞线" in text
