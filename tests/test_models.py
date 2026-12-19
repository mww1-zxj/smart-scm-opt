import numpy as np

from src.models import baseline_forecasts, metrics


def test_metrics_perfect_prediction():
    y = np.array([10.0, 20.0, 30.0])
    m = metrics(y, y)
    assert m["MAE"] == 0 and m["WAPE"] == 0 and m["Bias"] == 0


def test_metrics_wape():
    y = np.array([100.0, 100.0])
    m = metrics(y, np.array([110.0, 90.0]))
    assert m["MAE"] == 10
    assert abs(m["WAPE"] - 0.1) < 1e-9


class _FakeSD:
    def __init__(self):
        rng = np.random.default_rng(0)
        self.demand = rng.poisson(50, size=(5, 200)).astype(float)
        import pandas as pd
        self.dates = pd.date_range("2025-01-01", periods=200, freq="D")
        self.series = pd.DataFrame({"sku_id": [f"S{i}" for i in range(5)],
                                    "warehouse": ["华北仓"] * 5})


def test_baselines_shape_and_nonnegative():
    sd = _FakeSD()
    out = baseline_forecasts(sd, origin=199, horizon=30)
    assert set(out) == {"移动平均MA28", "季节朴素", "指数平滑SES"}
    for pred in out.values():
        assert pred.shape == (5, 30)
        assert (pred >= 0).all()


# ---- 两年重做新增：categorical/Poisson/conformal/ABC Bias/自适应历史 ----
import pandas as pd

from src.models import (CATEGORICAL_FEATURES, FEATURE_NAMES, SeriesData,
                        _conformal_quantile, _train_origins,
                        apply_conformal_corrections, final_forecast,
                        fit_conformal_corrections, fit_hgb_variant,
                        predict_variant, rolling_validation)


def _synthetic_sd(n_days=400, n_sku=6, seed=1):
    rng = np.random.default_rng(seed)
    cats = ["饮料", "休闲食品", "日化用品"]
    skus = pd.DataFrame([{"sku_id": f"SKU-{i:03d}", "category": cats[i % 3],
                          "price": 10.0 + i} for i in range(n_sku)])
    dates = pd.date_range("2025-01-01", periods=n_days, freq="D")
    rows = []
    for i in range(n_sku):
        for wh, f in [("华北仓", 1.0), ("华东仓", 1.3)]:
            lam = (20 + 10 * i) * f * (1 + 0.3 * np.sin(2 * np.pi * dates.dayofyear / 365))
            rows.append(pd.DataFrame({
                "date": dates, "sku_id": f"SKU-{i:03d}", "warehouse": wh,
                "demand": rng.poisson(lam), "promo": 0, "discount": 0.0}))
    return SeriesData(pd.concat(rows, ignore_index=True), skus)


def _small_cfg(offsets=(90, 30)):
    return {"seed": 7, "forecast": {"horizon": 30, "min_history": 120,
                                    "train_origin_step": 14,
                                    "validation_origins_offset": list(offsets),
                                    "hgb_max_iter": 30, "hgb_quantile_max_iter": 30,
                                    "conformal_alpha": 0.2,
                                    "conformal_min_calibration": 50}}


def test_categorical_features_are_category_and_warehouse():
    names = [FEATURE_NAMES[i] for i in CATEGORICAL_FEATURES]
    assert names == ["category_code", "warehouse_code"]


def test_metrics_bias_pct():
    m = metrics(np.array([100.0, 100.0]), np.array([110.0, 110.0]))
    assert m["Bias"] == 10 and abs(m["BiasPct"] - 0.1) < 1e-9


def test_poisson_variant_predicts_nonnegative():
    sd = _synthetic_sd(n_days=200)
    from src.models import build_samples
    X, y, _ = build_samples(sd, [100, 114, 128], 30)
    model = fit_hgb_variant(X, y, "poisson", max_iter=30)
    pred = predict_variant(model, X, "poisson")
    assert pred.shape == y.shape and (pred >= 0).all() and np.isfinite(pred).all()


def test_conformal_quantile_and_corrections_fallback():
    scores = np.arange(1, 101, dtype=float)
    # ceil(101*0.8)=81 -> 第81小 = 81
    assert _conformal_quantile(scores, 0.2) == 81
    cal = pd.DataFrame({"abc": ["A"] * 100 + ["C"] * 10,
                        "horizon": [3] * 110, "score": list(scores) + [5.0] * 10})
    corr = fit_conformal_corrections(cal, alpha=0.2, min_calibration=50)
    keys = set(zip(corr["abc"], corr["horizon_bucket"]))
    assert ("A", "1-7") in keys and ("ALL", "1-7") in keys and ("ALL", "ALL") in keys
    assert ("C", "1-7") not in keys  # 样本不足不单独校准，走 ALL 兜底
    lo, hi = apply_conformal_corrections(
        np.array([10.0, 10.0]), np.array([20.0, 20.0]),
        np.array(["A", "C"]), np.array([3, 3]), corr)
    assert lo[0] == 0 and hi[0] == 20 + 81       # A 组校正 81，下界截断到 0
    assert hi[1] > 20                            # C 组用 ALL 兜底校正


def test_train_origins_adaptive_short_history():
    origins = _train_origins(origin=100, horizon=30, min_history=120, step=14)
    assert origins and max(origins) + 30 <= 100 and min(origins) >= 28
    origins = _train_origins(origin=699, horizon=30, min_history=120, step=14)
    assert min(origins) == 120 and max(origins) + 30 <= 699


def test_final_forecast_short_history_no_395_assumption():
    sd = _synthetic_sd(n_days=200)  # 远小于旧代码隐含的 395 天
    fc = final_forecast(sd, _small_cfg())
    assert len(fc) == 12 * 30 and (fc["p90"] >= fc["p10"]).all()
    assert not fc["interval_calibrated"].any()
    corr = pd.DataFrame([{"abc": "ALL", "horizon_bucket": "ALL",
                          "correction": 5.0, "n_calibration": 100}])
    fc2 = final_forecast(sd, _small_cfg(), hgb_variant="poisson",
                         conformal_corrections=corr,
                         abc_map={f"SKU-{i:03d}": "B" for i in range(6)})
    assert fc2["interval_calibrated"].all()
    assert (fc2["p90"] - fc2["p10"]).mean() > (fc["p90"] - fc["p10"]).mean()


def test_rolling_validation_loss_comparison_conformal_and_residuals():
    sd = _synthetic_sd(n_days=400)
    abc_map = {f"SKU-{i:03d}": "ABC"[i % 3] for i in range(6)}
    val = rolling_validation(sd, _small_cfg(), abc_map)
    lc = val["loss_comparison"]
    assert set(lc["variant"]) == {"ensemble", "poisson"}
    assert lc["selected"].sum() == 1
    assert val["selected_hgb_variant"] == lc.loc[lc["selected"], "variant"].iloc[0]
    assert lc.iloc[0]["selection_score"] <= lc.iloc[1]["selection_score"]
    assert np.allclose(lc["selection_score"], lc["WAPE"] + lc["BiasPct"].abs())
    # 首个原点无校准集，第二个原点用首个原点分数校准
    ibo = val["interval_by_origin"]
    assert list(ibo["calibrated"]) == [False, True]
    assert ibo["n_calibration"].iloc[0] == 0
    assert ibo["n_calibration"].iloc[1] == 12 * 30
    assert 0 <= val["interval_coverage_calibrated"] <= 1
    # ABC 分拆 Bias 与残差 sigma
    assert {"Bias", "BiasPct"} <= set(val["by_abc"].columns)
    assert set(val["by_abc"]["abc"]) == {"A", "B", "C"}
    assert len(val["residual_sigma"]) == 12
    assert (val["residual_sigma"]["residual_sigma"] > 0).all()
    assert len(val["conformal_corrections"]) > 0
    assert len(val["validation_origins"]) == 2
