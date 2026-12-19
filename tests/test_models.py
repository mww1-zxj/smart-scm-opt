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
    # 2 原点新语义：第 1 个 selection（选优/校准），第 2 个纯 test
    sd = _synthetic_sd(n_days=400)
    abc_map = {f"SKU-{i:03d}": "ABC"[i % 3] for i in range(6)}
    val = rolling_validation(sd, _small_cfg(), abc_map)
    lc = val["loss_comparison"]
    assert set(lc["variant"]) == {"ensemble", "poisson"}
    assert lc["selected"].sum() == 1
    assert val["selected_hgb_variant"] == lc.loc[lc["selected"], "variant"].iloc[0]
    assert lc.iloc[0]["selection_score"] <= lc.iloc[1]["selection_score"]
    assert np.allclose(lc["selection_score"], lc["WAPE"] + lc["BiasPct"].abs())
    assert list(lc["n_origins"]) == [1, 1]  # 只用 selection 原点选优
    # 协议元数据与 split 列
    proto = val["validation_protocol"]
    assert proto["n_origins"] == 2 and proto["n_selection_origins"] == 1
    assert proto["n_test_origins"] == 1
    assert proto["selection_origins"] == val["validation_origins"][:1]
    assert proto["test_origin"] == val["validation_origins"][-1] == val["test_origin"]
    assert proto["abc_map_mode"] == "legacy_dict"
    assert list(val["by_origin"]["split"].unique()) == ["selection", "test"]
    assert set(val["detail"]["split"]) == {"selection", "test"}
    # summary/best_model 只用 selection：与 selection 原点行逐模型一致
    pd.testing.assert_frame_equal(val["summary"], val["selection_summary"])
    sel_rows = val["by_origin"][val["by_origin"]["split"] == "selection"]
    merged = val["summary"].merge(sel_rows, on="model", suffixes=("", "_sel"))
    assert np.allclose(merged["WAPE"], merged["WAPE_sel"])
    assert val["best_model"] == val["summary"].iloc[0]["model"]
    # test_summary：5 模型在 test 原点的指标，只报告不选优
    ts = val["test_summary"]
    assert len(ts) == 5 and set(ts["origin_date"]) == {val["test_origin"]}
    assert list(ts["n"]) == [12 * 30] * 5
    assert {"MAE", "RMSE", "WAPE", "Bias", "BiasPct"} <= set(ts.columns)
    test_rows = val["by_origin"][val["by_origin"]["split"] == "test"]
    merged = ts.merge(test_rows, on="model", suffixes=("", "_test"))
    assert np.allclose(merged["MAE"], merged["MAE_test"])
    # selection 首个原点无校准集，test 用 selection 分数校准
    ibo = val["interval_by_origin"]
    assert list(ibo["split"]) == ["selection", "test"]
    assert list(ibo["calibrated"]) == [False, True]
    assert ibo["n_calibration"].iloc[0] == 0
    assert ibo["n_calibration"].iloc[1] == 12 * 30
    # 旧覆盖率键为 selection 口径：selection 无已校准原点 -> calibrated 为 NaN，
    # p10_p90 回退 selection 原始覆盖率；test 覆盖率单独报
    si, ti = val["selection_interval"], val["test_interval"]
    assert si["n"] == 12 * 30 and si["n_calibrated"] == 0
    assert np.isnan(si["coverage_calibrated"]) and np.isnan(val["interval_coverage_calibrated"])
    assert val["interval_coverage_raw"] == si["coverage_raw"]
    assert val["interval_coverage_p10_p90"] == si["coverage_raw"]
    assert ti["n"] == 12 * 30 and ti["n_calibrated"] == 12 * 30
    assert ti["n_calibration"] == 12 * 30  # 校准样本只来自 selection 原点
    assert 0 <= ti["coverage_raw"] <= 1 and 0 <= ti["coverage_calibrated"] <= 1
    assert ti["width_raw"] > 0 and ti["width_calibrated"] > 0
    # ABC 分拆 Bias 与残差 sigma 均只用 selection；test 分拆单独报
    assert {"Bias", "BiasPct"} <= set(val["by_abc"].columns)
    assert set(val["by_abc"]["abc"]) == {"A", "B", "C"}
    assert (val["by_abc"].groupby("model")["n"].sum() == 12 * 30).all()
    assert (val["test_by_abc"].groupby("model")["n"].sum() == 12 * 30).all()
    assert len(val["residual_sigma"]) == 12
    assert (val["residual_sigma"]["residual_sigma"] > 0).all()
    assert list(val["residual_sigma"]["residual_n"]) == [30] * 12  # 仅 selection 1 原点
    # conformal 校正表只由 selection 分数拟合（360 条，不含 test 的 360 条）
    assert len(val["conformal_corrections"]) > 0
    assert val["conformal_n_calibration"] == 12 * 30
    assert val["conformal_calibration_origins"] == val["selection_origins"]
    all_row = val["conformal_corrections"].query("abc == 'ALL' and horizon_bucket == 'ALL'")
    assert all_row["n_calibration"].iloc[0] == 12 * 30
    assert len(val["validation_origins"]) == 2


def test_rolling_validation_requires_at_least_two_origins():
    import pytest
    sd = _synthetic_sd(n_days=400)
    with pytest.raises(ValueError, match="至少需要 2 个原点"):
        rolling_validation(sd, _small_cfg(offsets=(30,)), {})
    with pytest.raises(ValueError, match="不能重复"):
        rolling_validation(sd, _small_cfg(offsets=(30, 30)), {})


def test_resolve_abc_map_forms():
    import pytest
    from src.models import _abc_map_mode, _resolve_abc_map
    d = pd.Timestamp("2026-01-31")
    # 旧形态 {sku: abc} 兼容
    assert _abc_map_mode({"SKU-000": "A"}) == "legacy_dict"
    assert _resolve_abc_map({"SKU-000": "A"}, 0, d) == {"SKU-000": "A"}
    # 按原点 dict {日期字符串: {sku: abc}}，缺键报错不静默回退
    per_origin = {"2026-01-31": {"SKU-000": "B"}}
    assert _abc_map_mode(per_origin) == "per_origin"
    assert _resolve_abc_map(per_origin, 4, d) == {"SKU-000": "B"}
    with pytest.raises(ValueError, match="缺少原点"):
        _resolve_abc_map(per_origin, 0, pd.Timestamp("2025-12-31"))
    # callable(origin_index, origin_date)；final_forecast 时 origin_index=None
    calls = []
    fn = lambda i, dt: calls.append((i, dt)) or {"SKU-000": "C"}  # noqa: E731
    assert _abc_map_mode(fn) == "callable"
    assert _resolve_abc_map(fn, 2, d) == {"SKU-000": "C"}
    assert _resolve_abc_map(fn, None, d) == {"SKU-000": "C"}
    assert calls == [(2, d), (None, d)]
    assert _resolve_abc_map(None, 0, d) == {}
    with pytest.raises(TypeError):
        _resolve_abc_map(["SKU-000"], 0, d)


def test_rolling_validation_abc_map_callable_per_origin():
    # abc_map 按原点调用：每原点一份分层，detail/by_abc/test_by_abc 用对应原点 abc
    sd = _synthetic_sd(n_days=300, n_sku=3)  # 6 条序列
    calls = []

    def abc_fn(origin_index, origin_date):
        calls.append((origin_index, str(origin_date.date())))
        return {f"SKU-{i:03d}": "ABC"[(i + origin_index) % 3] for i in range(3)}

    cfg = _small_cfg(offsets=(90, 60, 30))
    cfg["forecast"]["hgb_max_iter"] = 15
    cfg["forecast"]["hgb_quantile_max_iter"] = 15
    val = rolling_validation(sd, cfg, abc_fn, variants=("ensemble",))
    assert [c[0] for c in calls] == [0, 1, 2]
    assert [c[1] for c in calls] == val["validation_origins"]
    assert val["validation_protocol"]["abc_map_mode"] == "callable"
    assert val["validation_protocol"]["n_selection_origins"] == 2
    assert list(val["loss_comparison"]["n_origins"]) == [2]
    detail = val["detail"]
    for origin_index, origin_date in enumerate(val["validation_origins"]):
        got = (detail[detail["origin_date"] == origin_date]
               .drop_duplicates(["sku_id", "abc"])
               .set_index("sku_id")["abc"].to_dict())
        assert got == {f"SKU-{i:03d}": "ABC"[(i + origin_index) % 3] for i in range(3)}
    # test_by_abc 用 test 原点（下标 2）分层：SKU-000 -> C
    test_detail = detail[detail["split"] == "test"]
    assert set(test_detail.loc[test_detail["sku_id"] == "SKU-000", "abc"]) == {"C"}
    assert set(val["test_by_abc"]["abc"]) == {"A", "B", "C"}
    # test 校准样本 = 前 2 个 selection 原点全部已实现分数
    assert list(val["interval_by_origin"]["n_calibration"]) == [0, 6 * 30, 2 * 6 * 30]
    assert val["test_interval"]["n_calibration"] == 2 * 6 * 30
    assert val["conformal_n_calibration"] == 2 * 6 * 30
