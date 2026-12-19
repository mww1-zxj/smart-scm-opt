"""回测重构验收测试（评审 C1-C4）：三组对照、无上帝视角、无未来泄漏。

小规模构造数据：6 SKU x 2 仓 x 260 天，回测期 56 天、reps=2。
"""
import copy

import numpy as np
import pandas as pd
import pytest

from src.backtest import (SCENARIOS, STRATEGIES, STRATEGY_HGB, STRATEGY_HIST,
                          _LeadEstimator, _build_meta, _derive_abc, _simulate,
                          run_backtest)
from src.models import SeriesData

N_DAYS, BACKTEST_DAYS = 260, 56
START = N_DAYS - BACKTEST_DAYS


def make_data():
    rng = np.random.default_rng(7)
    dates = pd.date_range("2025-01-01", periods=N_DAYS, freq="D")
    skus = pd.DataFrame({
        "sku_id": [f"SKU-{i}" for i in range(6)],
        "category": ["食品"] * 3 + ["日化"] * 3,
        "price": [10.0, 20.0, 15.0, 30.0, 12.0, 25.0],
        "unit_cost": [6.0, 12.0, 9.0, 18.0, 7.0, 15.0],
        "supplier_id": ["SUP-1", "SUP-2"] * 3,
        "moq": [10] * 6,
        "pack_size": [5] * 6,
    })
    suppliers = pd.DataFrame({
        "supplier_id": ["SUP-1", "SUP-2"],
        "lead_time_mean": [4.0, 6.0],
        "lead_time_std": [1.0, 1.5],
        "on_time_rate": [0.9, 0.85],
    })
    rows = []
    for i, sku in enumerate(skus["sku_id"]):
        for wh in ["仓A", "仓B"]:
            base = 8 + 4 * i
            dow_factor = 1 + 0.3 * np.sin(2 * np.pi * dates.dayofweek / 7)
            promo = (rng.random(N_DAYS) < 0.05).astype(int)
            lam = base * dow_factor * (1 + 0.5 * promo)
            demand = rng.poisson(lam)
            rows.append(pd.DataFrame({
                "date": dates, "sku_id": sku, "warehouse": wh,
                "demand": demand, "promo": promo,
                "discount": promo * 0.2, "on_hand": base * 14,
            }))
    sales = pd.concat(rows, ignore_index=True)
    sd = SeriesData(sales, skus)
    cfg = {"seed": 42,
           "forecast": {"horizon": 30, "min_history": 120, "train_origin_step": 14},
           "inventory": {"backtest_days": BACKTEST_DAYS, "review_period_days": 7,
                         "monte_carlo_reps": 2,
                         "service_level": {"A": 0.95, "B": 0.90, "C": 0.85}}}
    return sd, skus, suppliers, cfg


@pytest.fixture(scope="module")
def data():
    return make_data()


def test_three_strategies_columns_and_reps_from_cfg(data):
    sd, skus, suppliers, cfg = data
    out = run_backtest(sd, skus, suppliers, cfg)  # 任务签名 (sd, skus, suppliers, cfg)
    assert list(out.columns) == ["scenario", "strategy", "fill_rate",
                                 "stockout_series_days", "avg_inventory",
                                 "turnover_days", "obsolete_share",
                                 "lost_sales", "orders"]
    assert len(out) == len(SCENARIOS) * len(STRATEGIES) == 12
    assert set(out["strategy"]) == set(STRATEGIES)
    assert set(out["scenario"]) == set(SCENARIOS)
    assert out["fill_rate"].between(0, 1).all()
    assert (out["avg_inventory"] > 0).all()


def test_old_pipeline_signature_still_works(data):
    sd, skus, suppliers, cfg = data
    abc = _derive_abc(sd, skus)
    out = run_backtest(sd, skus, suppliers, abc, cfg)
    assert len(out) == 12


@pytest.mark.parametrize("policy", [STRATEGY_HIST, STRATEGY_HGB])
def test_no_future_leakage_tamper(data, policy):
    """C4：篡改 t>=35 的未来需求（已实现矩阵 + sd 原始未来段）后，
    t<=28 的早期决策（target/qty/mu/sigma/估计交期）必须完全不变；
    且 HGB 训练目标日严格早于复核日（C1）。"""
    sd, skus, suppliers, cfg = data
    meta = _build_meta(sd, skus, suppliers, _derive_abc(sd, skus))
    rng = np.random.default_rng(3)
    demand = rng.poisson(15, size=(len(sd.series), BACKTEST_DAYS)).astype(float)
    _, dec_base = _simulate(sd, meta, cfg, SCENARIOS["基准"], policy,
                            np.random.default_rng(11), demand_override=demand,
                            return_decisions=True)

    sd_tampered = copy.copy(sd)
    sd_tampered.demand = sd.demand.copy()
    sd_tampered.demand[:, START + 35:] = 9999.0  # 篡改原始未来需求
    demand_tampered = demand.copy()
    demand_tampered[:, 35:] = 9999.0             # 篡改未来已实现需求
    _, dec_tampered = _simulate(sd_tampered, meta, cfg, SCENARIOS["基准"], policy,
                                np.random.default_rng(11),
                                demand_override=demand_tampered,
                                return_decisions=True)

    early_base = [d for d in dec_base if d["t"] <= 28]
    early_tamp = [d for d in dec_tampered if d["t"] <= 28]
    assert len(early_base) == len(early_tamp) == 5
    for a, b in zip(early_base, early_tamp):
        for key in ["target", "qty", "mu", "sigma", "lead_est_mean", "lead_est_std"]:
            np.testing.assert_allclose(a[key], b[key], rtol=0, atol=1e-9,
                                       err_msg=f"{policy} t={a['t']} {key} 受未来篡改影响")
    if policy == STRATEGY_HGB:
        for d in dec_base:
            assert d["max_train_target"] is not None
            assert d["max_train_target"] < d["review_day"]


def test_lead_estimator_no_god_view(data):
    """C2：估计交期初始=基准交期（未被情景缩放）；延迟情景下首个决策与
    基准情景完全一致，之后仅靠实际到货记录逐步上修。"""
    sd, skus, suppliers, cfg = data
    meta = _build_meta(sd, skus, suppliers, _derive_abc(sd, skus))
    base_lead = meta["lead_time_mean"].values.astype(float)

    est = _LeadEstimator(base_lead, meta["lead_time_std"].values.astype(float))
    np.testing.assert_allclose(est.mean, base_lead)  # 结构性断言：初始=基准

    demand = np.full((len(sd.series), BACKTEST_DAYS), 15.0)
    decs = {}
    for name in ["基准", "交期延迟+50%"]:
        _, decs[name] = _simulate(sd, meta, cfg, SCENARIOS[name], STRATEGY_HIST,
                                  np.random.default_rng(5), demand_override=demand,
                                  return_decisions=True)
    first_base, first_delay = decs["基准"][0], decs["交期延迟+50%"][0]
    np.testing.assert_allclose(first_delay["lead_est_mean"], base_lead)
    np.testing.assert_allclose(first_delay["target"], first_base["target"])
    # 到货变慢后估计被实际记录拉高（学到了，但不是一开始就知道）
    assert decs["交期延迟+50%"][-1]["lead_est_mean"].mean() > base_lead.mean() + 0.3


def test_scenario_demand_window_updates(data):
    """C3：mu 估计窗口 = 历史 + 情景已实现需求拼接后按时点切片。
    历史恒定 10、情景已实现恒定 30 时，t=28 的 90 天窗口含 62 天历史
    + 28 天已实现，mu 应为 (62*10+28*30)/90。"""
    sd, skus, suppliers, cfg = data
    sd_flat = copy.copy(sd)
    sd_flat.demand = np.full_like(sd.demand, 10.0)
    meta = _build_meta(sd, skus, suppliers, _derive_abc(sd, skus))
    demand = np.full((len(sd.series), BACKTEST_DAYS), 30.0)
    _, dec = _simulate(sd_flat, meta, cfg, SCENARIOS["需求+20%"], STRATEGY_HIST,
                       np.random.default_rng(5), demand_override=demand,
                       return_decisions=True)
    at28 = [d for d in dec if d["t"] == 28][0]
    np.testing.assert_allclose(at28["mu"], (62 * 10 + 28 * 30) / 90, rtol=1e-9)
    # t=0 尚无已实现需求，mu 纯历史
    np.testing.assert_allclose(dec[0]["mu"], 10.0, rtol=1e-9)
