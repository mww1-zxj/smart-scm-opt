"""回测重构验收测试（评审 C1-C4）：三组对照、无上帝视角、无未来泄漏。

小规模构造数据：6 SKU x 2 仓 x 260 天，回测期 56 天、reps=2。
"""
import copy

import numpy as np
import pandas as pd
import pytest

from src.backtest import (METRIC_COLS, SCENARIOS, STRATEGIES, STRATEGY_FIXED,
                          STRATEGY_HGB, STRATEGY_HIST, _LeadEstimator,
                          _build_meta, _derive_abc, _initial_pipeline_schedule,
                          _mu_from_pred, _residual_sigma, _resolve_variant,
                          _simulate, iso_compare, run_backtest,
                          run_fairness_sweep)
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
                                 "fill_rate_a", "fill_rate_value",
                                 "stockout_series_days", "avg_inventory",
                                 "turnover_days", "obsolete_share",
                                 "lost_sales", "orders"]
    assert METRIC_COLS == list(out.columns[2:])
    assert len(out) == len(SCENARIOS) * len(STRATEGIES) == 12
    assert set(out["strategy"]) == set(STRATEGIES)
    assert set(out["scenario"]) == set(SCENARIOS)
    assert out["fill_rate"].between(0, 1).all()
    # A 类 / 金额加权满足率：三策略 x 四情景每行都有且在 [0,1]
    assert out["fill_rate_a"].between(0, 1).all()
    assert out["fill_rate_value"].between(0, 1).all()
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


def test_abc_only_pre_backtest_history(data):
    """ABC 泄漏修复：分档只用 demand[:, :START]；篡改回测期需求不改变
    分档与首日决策，run_backtest 传入错误 abc_xyz 也不影响结果。"""
    sd, skus, suppliers, cfg = data
    abc_base = _derive_abc(sd, skus, start=0, end=START)
    sd_tampered = copy.copy(sd)
    sd_tampered.demand = sd.demand.copy()
    sd_tampered.demand[:, START:] = 99999.0  # 回测期需求全篡改
    abc_tamp = _derive_abc(sd_tampered, skus, start=0, end=START)
    pd.testing.assert_frame_equal(
        abc_base.sort_values("sku_id").reset_index(drop=True),
        abc_tamp.sort_values("sku_id").reset_index(drop=True))
    # 年化口径：annual_value = 窗口需求金额 x 365 / 窗口天数
    cost = skus.set_index("sku_id")["unit_cost"]
    expect = (pd.Series(sd.demand[:, :START].sum(1))
              .groupby(sd.series["sku_id"].values).sum() * cost * 365.0 / START)
    got = abc_base.set_index("sku_id")["annual_value"]
    np.testing.assert_allclose(got.loc[expect.index], expect)

    # 首日决策不变（同一已实现需求、同一随机流）
    demand = np.full((len(sd.series), BACKTEST_DAYS), 15.0)
    decs = []
    for sd_x, abc_x in [(sd, abc_base), (sd_tampered, abc_tamp)]:
        meta = _build_meta(sd_x, skus, suppliers, abc_x)
        _, dec = _simulate(sd_x, meta, cfg, SCENARIOS["基准"], STRATEGY_HIST,
                           np.random.default_rng(5), demand_override=demand,
                           return_decisions=True)
        decs.append(dec[0])
    for key in ["target", "qty", "mu", "sigma"]:
        np.testing.assert_allclose(decs[0][key], decs[1][key], rtol=0, atol=1e-9)

    # run_backtest 硬保证：传入全错的 abc_xyz 与不传结果完全一致
    cfg1 = copy.deepcopy(cfg)
    cfg1["inventory"]["monte_carlo_reps"] = 1
    wrong = abc_base.copy()
    wrong["abc"] = "C"  # 全错分档
    out_none = run_backtest(sd, skus, suppliers, cfg1)
    out_wrong = run_backtest(sd, skus, suppliers, wrong, cfg1)
    pd.testing.assert_frame_equal(out_none, out_wrong)


def test_mu_from_pred_exact_fractional_days():
    """HGB mu 精确分数天口径：demand_LR 逐日求和 + 分数天插值。"""
    pred = np.array([[10.0, 20.0, 30.0, 40.0, 50.0]])
    # L=1.5, R=1 -> L+R=2.5 天：10+20+0.5*30=45，mu=18
    # （旧 ceil 口径取前 3 天均值 =20，不一致）
    np.testing.assert_allclose(_mu_from_pred(pred, np.array([1.5]), 1), [18.0])
    # 整数天：L=2, R=1 -> (10+20+30)/3=20
    np.testing.assert_allclose(_mu_from_pred(pred, np.array([2.0]), 1), [20.0])
    # 恒定预测时与旧口径一致：mu 恒等于该常数
    flat = np.full((2, 30), 12.0)
    np.testing.assert_allclose(
        _mu_from_pred(flat, np.array([4.3, 10.9]), 7), [12.0, 12.0])
    # L+R 超出 horizon：超出部分按最后一步外推，不截断
    # L=6.5, R=1 -> 7.5 天：sum(pred)=150 + 2.5*50=275，mu=275/7.5
    np.testing.assert_allclose(
        _mu_from_pred(pred, np.array([6.5]), 1), [275.0 / 7.5])
    # mu*(L+R) 恰等于累计需求（target 的 mu 分量口径）
    mu = _mu_from_pred(pred, np.array([1.5]), 1)
    np.testing.assert_allclose(mu * 2.5, [45.0])


def test_decision_diagnostics_and_new_metrics(data):
    """决策日志诊断字段齐全且可分解 target；新满足率指标口径正确。"""
    sd, skus, suppliers, cfg = data
    meta = _build_meta(sd, skus, suppliers,
                       _derive_abc(sd, skus, start=0, end=START))
    demand = np.full((len(sd.series), BACKTEST_DAYS), 15.0)
    for policy in [STRATEGY_FIXED, STRATEGY_HIST, STRATEGY_HGB]:
        metrics, dec = _simulate(sd, meta, cfg, SCENARIOS["基准"], policy,
                                 np.random.default_rng(5),
                                 demand_override=demand, return_decisions=True)
        for key in ["fill_rate", "fill_rate_a", "fill_rate_value"]:
            assert 0.0 <= metrics[key] <= 1.0, (policy, key)
        d0 = dec[0]
        for key in ["mu_hist", "sigma_hist", "safety_stock", "mu_component",
                    "position", "stock", "in_pipeline"]:
            assert key in d0 and d0[key].shape == (len(sd.series),), (policy, key)
        np.testing.assert_allclose(
            d0["mu_component"] + d0["safety_stock"], d0["target"], rtol=1e-9)
        np.testing.assert_allclose(
            d0["stock"] + d0["in_pipeline"], d0["position"], rtol=1e-9)
        if policy == STRATEGY_FIXED:
            np.testing.assert_allclose(d0["safety_stock"], 0.0)
        else:
            np.testing.assert_allclose(
                d0["mu_component"],
                d0["mu"] * (d0["lead_est_mean"] + 7), rtol=1e-9)
    # 金额加权/A 类口径：库存无限时三者均为 1
    m = _simulate(sd, meta, cfg, SCENARIOS["基准"], STRATEGY_HIST,
                  np.random.default_rng(5), demand_override=demand,
                  initial_stock=np.full(len(sd.series), 1e9))
    assert m["fill_rate"] == m["fill_rate_a"] == m["fill_rate_value"] == 1.0


def test_residual_sigma_shrinkage_is_scale_relative_not_pooled_absolute():
    """残差 sigma 收缩先验须按序列量级缩放，不得用跨序列池化绝对值。

    构造低量级序列（均值10、残差sigma约2）与高量级序列（均值200、
    残差sigma约40）：池化绝对 sigma 约28，旧口径会把低量级序列 sigma
    抬到约17（地板效应）；相对量级收缩后应仍在个位数。
    """
    rng = np.random.default_rng(0)
    horizon = 18
    actual = np.column_stack([np.full(horizon, 10.0), np.full(horizon, 200.0)])
    resid = np.column_stack([rng.normal(0, 2, horizon), rng.normal(0, 40, horizon)])
    sigma = _residual_sigma(resid, actual)
    assert sigma[0] < 5.0, sigma
    assert sigma[1] > 20.0, sigma
    # 同相对波动时 sigma 应近似同比例（20 倍量级 -> 约 20 倍 sigma）
    assert 8 < sigma[1] / sigma[0] < 40


def test_backtest_hgb_variant_defaults_to_poisson_deployment():
    """回测 HGB 与部署选优同口径：缺省 Poisson，显式参数优先，
    旧 hgb_ensemble 开关仍可切回集成作对照。"""
    assert _resolve_variant({"inventory": {}}) == "poisson"
    assert _resolve_variant({"inventory": {"hgb_variant": "poisson"}}) == "poisson"
    assert _resolve_variant({"inventory": {"hgb_ensemble": True}}) == "ensemble"
    assert _resolve_variant({"inventory": {}}, "ensemble") == "ensemble"


def test_initial_pipeline_inherited_and_conserved(data):
    """初始化继承在途：总量守恒拆批次到货；首周期库存位置含在途，
    订货量相应减少（旧版只继承在手会重复订货）。"""
    sd, skus, suppliers, cfg = data
    meta = _build_meta(sd, skus, suppliers,
                       _derive_abc(sd, skus, start=0, end=START))
    pipe_qty = np.full(len(sd.series), 700.0)
    sched = _initial_pipeline_schedule(
        pipe_qty, meta["lead_time_mean"].values.astype(float))
    total = sum(q.sum() for lst in sched.values() for _, q in lst)
    assert total == pytest.approx(pipe_qty.sum())
    demand = np.full((len(sd.series), BACKTEST_DAYS), 15.0)
    stock0 = np.full(len(sd.series), 100.0)
    _, dec_no = _simulate(sd, meta, cfg, SCENARIOS["基准"], STRATEGY_HIST,
                          np.random.default_rng(5), initial_stock=stock0,
                          demand_override=demand, return_decisions=True)
    _, dec_pipe = _simulate(sd, meta, cfg, SCENARIOS["基准"], STRATEGY_HIST,
                            np.random.default_rng(5), initial_stock=stock0,
                            demand_override=demand, return_decisions=True,
                            initial_pipeline=pipe_qty)
    # 首决策库存位置 = 在手（含首批到货）+ 剩余在途 = 100+700
    np.testing.assert_allclose(dec_pipe[0]["position"], 800.0)
    assert (dec_pipe[0]["qty"] <= dec_no[0]["qty"]).all()
    assert dec_pipe[0]["qty"].sum() < dec_no[0]["qty"].sum()


def test_backtest_ss_uses_protection_period(data):
    """回测 SS 保护期 L+R：与公式逐值核对，且大于旧仅 L 口径。"""
    from src.inventory import z_value
    sd, skus, suppliers, cfg = data
    meta = _build_meta(sd, skus, suppliers,
                       _derive_abc(sd, skus, start=0, end=START))
    demand = np.full((len(sd.series), BACKTEST_DAYS), 15.0)
    _, dec = _simulate(sd, meta, cfg, SCENARIOS["基准"], STRATEGY_HIST,
                       np.random.default_rng(5), demand_override=demand,
                       return_decisions=True)
    d0 = dec[0]
    z = np.array([z_value(cfg["inventory"]["service_level"][a])
                  for a in meta["abc"]])
    expect = z * np.sqrt((d0["lead_est_mean"] + 7) * d0["sigma"] ** 2
                         + d0["mu"] ** 2 * d0["lead_est_std"] ** 2)
    np.testing.assert_allclose(d0["safety_stock"], expect, rtol=1e-9)
    old = z * np.sqrt(d0["lead_est_mean"] * d0["sigma"] ** 2
                      + d0["mu"] ** 2 * d0["lead_est_std"] ** 2)
    assert (d0["safety_stock"] > old).all()


def test_fairness_sweep_and_iso_compare(data):
    """公平性扫描：两策略同倍数网格；iso 插值同满足率/同库存可算，
    倍数 1.0 锚点与单点差一致。"""
    sd, skus, suppliers, cfg = data
    cfg1 = copy.deepcopy(cfg)
    cfg1["inventory"]["monte_carlo_reps"] = 1
    sweep = run_fairness_sweep(sd, skus, suppliers, cfg1,
                               multipliers=(0.0, 1.0, 2.0))
    assert set(sweep["strategy"]) == {STRATEGY_HIST, STRATEGY_HGB}
    assert set(sweep["ss_multiplier"]) == {0.0, 1.0, 2.0}
    assert len(sweep) == 6
    iso = iso_compare(sweep)
    assert iso["anchor_ss_multiplier"] == 1.0
    assert iso["point_fill_diff_pp"] == pytest.approx(
        (iso["hgb_fill_rate"] - iso["hist_fill_rate"]) * 100)
    # 插值结果要么在对方曲线范围内给出，要么明确 None（不外推）
    for key in ("iso_fill_inventory_diff_pct", "iso_inventory_fill_diff_pp"):
        assert iso[key] is None or np.isfinite(iso[key])
