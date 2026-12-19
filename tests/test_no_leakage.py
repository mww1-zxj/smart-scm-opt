"""防时间泄漏测试：任意时点 T 的决策不得使用 T 之后的数据。

方法：篡改原点之后的需求（放大 100 倍），原点特征、基线预测、训练样本
与模型预测必须逐值不变；conformal 校准集只含评估原点当日及以前已实现
的实际值（原点间隔小于预测窗时也成立）。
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
    assert ibo["n_calibration"].iloc[0] == 0
    assert ibo["n_calibration"].iloc[1] == 15 * 8  # 15 天 x 8 条序列
