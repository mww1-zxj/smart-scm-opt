"""防时间泄漏测试：任意时点 T 的决策不得使用 T 之后的数据。

方法：篡改原点之后的需求（放大 100 倍），原点特征、基线预测、训练样本
与模型预测必须逐值不变；conformal 校准集只含评估原点当日及以前已实现
的实际值（原点间隔小于预测窗时也成立）。
验证协议：前 n-1 个原点选优/校准、最后 1 个纯测试——篡改 test 原点
实际需求，selected variant / loss_comparison / conformal_corrections /
residual_sigma / selection 指标逐值不变，只有 test 指标变化；test 区间
校准样本只来自 selection 原点。
"""
import copy

import numpy as np
import pandas as pd

from src.models import (SeriesData, _train_origins, baseline_forecasts,
                        build_samples, fit_hgb_variant, predict_variant,
                        rolling_validation)


def _sd(n_days=300, n_sku=4, seed=3):
    rng = np.random.default_rng(seed)
    skus = pd.DataFrame([{"sku_id": f"SKU-{i:03d}", "category": "饮料",
                          "price": 10.0 + i} for i in range(n_sku)])
    dates = pd.date_range("2025-01-01", periods=n_days, freq="D")
    rows = []
    for i in range(n_sku):
        for wh in ("华北仓", "华东仓"):
            rows.append(pd.DataFrame({
                "date": dates, "sku_id": f"SKU-{i:03d}", "warehouse": wh,
                "demand": rng.poisson(30 + 5 * i, size=n_days),
                "promo": 0, "discount": 0.0}))
    return SeriesData(pd.concat(rows, ignore_index=True), skus)


def _tampered_after(sd, origin):
    sd2 = copy.deepcopy(sd)
    sd2.demand[:, origin + 1:] = sd2.demand[:, origin + 1:] * 100 + 999
    return sd2


def test_origin_features_ignore_future_demand():
    sd = _sd()
    origin = 200
    X1, y1, _ = build_samples(sd, [origin], 30)
    X2, y2, _ = build_samples(_tampered_after(sd, origin), [origin], 30)
    assert np.array_equal(X1, X2)          # 特征不变
    assert not np.array_equal(y1, y2)      # 目标确实被篡改（测试有效性）


def test_baselines_and_model_prediction_ignore_future_demand():
    sd = _sd()
    origin, horizon = 200, 30
    sd2 = _tampered_after(sd, origin)
    for name, pred in baseline_forecasts(sd, origin, horizon).items():
        assert np.array_equal(pred, baseline_forecasts(sd2, origin, horizon)[name])
    train_origins = _train_origins(origin, horizon, min_history=120, step=14)
    assert max(train_origins) + horizon <= origin  # 训练目标日不晚于原点
    Xtr1, ytr1, _ = build_samples(sd, train_origins, horizon)
    Xtr2, ytr2, _ = build_samples(sd2, train_origins, horizon)
    assert np.array_equal(Xtr1, Xtr2) and np.array_equal(ytr1, ytr2)
    Xva1, _, _ = build_samples(sd, [origin], horizon)
    Xva2, _, _ = build_samples(sd2, [origin], horizon)
    for variant in ("ensemble", "poisson"):
        m1 = fit_hgb_variant(Xtr1, ytr1, variant, max_iter=30)
        m2 = fit_hgb_variant(Xtr2, ytr2, variant, max_iter=30)
        assert np.allclose(predict_variant(m1, Xva1, variant),
                           predict_variant(m2, Xva2, variant))


def test_conformal_calibration_time_separated_even_when_origins_overlap():
    # 原点间隔 15 天 < 预测窗 30 天：第二个原点的校准集只能含其当日及以前
    # 已实现的实际值，即首个原点预测窗的前 15 天，而不是全部 30 天。
    sd = _sd(n_days=400)
    cfg = {"seed": 7, "forecast": {"horizon": 30, "min_history": 120,
                                   "train_origin_step": 14,
                                   "validation_origins_offset": [45, 30],
                                   "hgb_max_iter": 20, "hgb_quantile_max_iter": 20,
                                   "conformal_alpha": 0.2,
                                   "conformal_min_calibration": 50}}
    abc_map = {f"SKU-{i:03d}": "B" for i in range(4)}
    val = rolling_validation(sd, cfg, abc_map, variants=("ensemble",))
    ibo = val["interval_by_origin"]
    # 第 1 原点 selection、第 2 原点 test；test 校准集只含 selection 分数中
    # 实际值日期 <= test 原点的部分（15 天 x 8 条序列）
    assert list(ibo["split"]) == ["selection", "test"]
    assert ibo["n_calibration"].iloc[0] == 0
    assert ibo["n_calibration"].iloc[1] == 15 * 8
    assert val["test_interval"]["n_calibration"] == 15 * 8
    # 传给 final_forecast 的校正表用全部 selection 分数（30 天 x 8），不含 test
    assert val["conformal_n_calibration"] == 30 * 8


def test_tampering_test_origin_does_not_change_selection_or_calibration():
    # 5 原点协议（前 4 selection 选优/校准，第 5 纯 test）：篡改第 5 原点
    # 实际需求，选优/校准/残差/selection 指标逐值不变，test 指标必须变。
    sd = _sd(n_days=400, n_sku=3)  # 6 条序列，每原点 180 个样本
    cfg = {"seed": 7, "forecast": {"horizon": 30, "min_history": 90,
                                   "train_origin_step": 21,
                                   "validation_origins_offset": [150, 120, 90, 60, 30],
                                   "hgb_max_iter": 15, "hgb_quantile_max_iter": 15,
                                   "conformal_alpha": 0.2,
                                   "conformal_min_calibration": 50}}
    abc_map = {f"SKU-{i:03d}": "ABC"[i % 3] for i in range(3)}
    val = rolling_validation(sd, cfg, abc_map)
    proto = val["validation_protocol"]
    assert proto["n_selection_origins"] == 4 and proto["n_test_origins"] == 1
    assert list(val["loss_comparison"]["n_origins"]) == [4, 4]
    # 校准样本来源：selection 顺序校准 0/180/360/540，test 只用前 4 原点 720
    ibo = val["interval_by_origin"]
    assert list(ibo["split"]) == ["selection"] * 4 + ["test"]
    assert list(ibo["n_calibration"]) == [0, 180, 360, 540, 720]
    assert val["test_interval"]["n_calibration"] == 720
    assert val["conformal_n_calibration"] == 720  # 不含 test 的 180 条
    assert val["conformal_calibration_origins"] == val["selection_origins"]
    assert 0 <= val["selection_interval"]["coverage_calibrated"] <= 1
    assert 0 <= val["test_interval"]["coverage_calibrated"] <= 1

    sd2 = _tampered_after(sd, proto["test_origin_index"])
    val2 = rolling_validation(sd2, cfg, abc_map)
    # 选优/校准/残差/selection 指标/重要性逐值不变
    assert val2["selected_hgb_variant"] == val["selected_hgb_variant"]
    assert val2["best_model"] == val["best_model"]
    for key in ("loss_comparison", "selection_summary", "summary", "by_abc",
                "interval_by_abc", "conformal_corrections", "residual_sigma",
                "importance"):
        pd.testing.assert_frame_equal(val2[key], val[key], obj=key)
    assert val2["selection_interval"] == val["selection_interval"]
    assert val2["interval_coverage_calibrated"] == val["interval_coverage_calibrated"]
    assert val2["conformal_n_calibration"] == val["conformal_n_calibration"]
    # test 指标确实被篡改影响（测试有效性），且 test 区间宽度/校准量不变
    assert (val2["test_summary"]["MAE"] > val["test_summary"]["MAE"]).all()
    assert val2["test_interval"]["coverage_calibrated"] < val["test_interval"]["coverage_calibrated"]
    assert val2["test_interval"]["n_calibration"] == 720
    assert val2["test_interval"]["width_calibrated"] == val["test_interval"]["width_calibrated"]


def test_promo_feature_is_364d_proxy_not_actual_future_promo():
    """促销口径统一：特征 promo/discount 用目标日 364 天前同期代理，
    篡改目标日实际促销不改变 X；代理值本身可核对。"""
    from src.models import FEATURE_NAMES, PROMO_PROXY_LAG
    sd = _sd(n_days=500)
    rng = np.random.default_rng(9)
    sd.promo = (rng.random(sd.promo.shape) < 0.2).astype(float)
    sd.discount = sd.promo * 0.25
    origin = 460
    X1, _, meta = build_samples(sd, [origin], 30)
    sd2 = copy.deepcopy(sd)
    sd2.promo[:, origin + 1:] = 1.0 - sd2.promo[:, origin + 1:]
    sd2.discount[:, origin + 1:] = 0.99
    X2, _, _ = build_samples(sd2, [origin], 30)
    assert np.array_equal(X1, X2)  # 实际未来促销不进特征
    pi = FEATURE_NAMES.index("promo")
    # 第 1 步目标日 origin+1，代理为 origin+1-364 日实际促销
    n_series = len(sd.series)
    np.testing.assert_allclose(X1[:n_series, pi],
                               sd.promo[:, origin + 1 - PROMO_PROXY_LAG])
    np.testing.assert_allclose(meta["promo"].values[:n_series],
                               sd.promo[:, origin + 1 - PROMO_PROXY_LAG])
