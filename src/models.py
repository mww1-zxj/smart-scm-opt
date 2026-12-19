"""销量预测：直接多步预测 + 滚动时间切分验证。

本机未装 LightGBM/XGBoost，按方案替代为 sklearn HistGradientBoostingRegressor
（同为直方图梯度提升，接口可平滑换回 LightGBM）。对比模型：
  1. 移动平均 MA28（朴素基线）
  2. 季节朴素（上周同日滚动）
  3. 指数平滑 SES + 星期季节指数
  4. HistGradientBoosting 两种损失变体对比选优：
     - ensemble：平方损失 + 绝对损失等权集成（原方案）
     - poisson：Poisson 损失（计数需求的自然选择，预测均值）
     category/warehouse 以 categorical_features 原生类别特征进入 HGB，
     不再当作有序数值切分。
验证方式：config 可配的多个滚动原点（默认 5 个、预测窗覆盖四季）、
每原点预测未来 30 天；训练样本的预测目标日严格不晚于原点，特征只用
原点及以前的需求（促销/折扣为事先已知的计划协变量），杜绝时间泄漏，
见 tests/test_no_leakage.py。
预测区间：P10/P90 分位数模型 + Split Conformal（CQR）校准——按
ABC x 步长桶（1-7/8-14/15+ 天）用更早原点的样本外残差校准当前原点，
校准集与评估集时间上严格分离（只用评估原点当日及以前已实现的实际值），
名义覆盖率 80%（config forecast.conformal_alpha 可配）。
"""
from __future__ import annotations

import logging
import math

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance

log = logging.getLogger(__name__)

FEATURE_NAMES = ["horizon", "dow", "month", "is_weekend", "promo", "discount",
                 "sin_annual", "cos_annual", "mean7", "mean28", "mean90", "std28",
                 "sum7", "trend_ratio", "same_dow_mean", "max28", "category_code",
                 "warehouse_code", "log_price"]
# category/warehouse 为无序类别，声明为 HGB 原生类别特征（编码 0..k-1）
CATEGORICAL_FEATURES = [FEATURE_NAMES.index("category_code"),
                        FEATURE_NAMES.index("warehouse_code")]

HGB_VARIANTS = ("ensemble", "poisson")
VARIANT_MODEL_NAMES = {"ensemble": "梯度提升HGB", "poisson": "梯度提升HGB-Poisson"}


def horizon_bucket(h: int) -> str:
    """步长桶：预测误差随步长增长，conformal 按桶分别校准。"""
    if h <= 7:
        return "1-7"
    if h <= 14:
        return "8-14"
    return "15+"


class SeriesData:
    """把长表整理成 [序列, 天] 矩阵，便于向量化构造样本。"""

    def __init__(self, sales: pd.DataFrame, skus: pd.DataFrame):
        self.dates = pd.DatetimeIndex(sorted(sales["date"].unique()))
        self.series = (sales[["sku_id", "warehouse"]].drop_duplicates()
                       .sort_values(["sku_id", "warehouse"]).reset_index(drop=True))
        key = list(zip(self.series["sku_id"], self.series["warehouse"]))
        pos = {k: i for i, k in enumerate(key)}
        date_pos = {d: i for i, d in enumerate(self.dates)}
        n, t = len(key), len(self.dates)
        self.demand = np.zeros((n, t)); self.promo = np.zeros((n, t)); self.discount = np.zeros((n, t))
        rows = sales.assign(si=[pos[k] for k in zip(sales["sku_id"], sales["warehouse"])],
                            ti=sales["date"].map(date_pos))
        self.demand[rows["si"], rows["ti"]] = rows["demand"]
        self.promo[rows["si"], rows["ti"]] = rows["promo"]
        self.discount[rows["si"], rows["ti"]] = rows["discount"]
        sku_map = skus.set_index("sku_id")
        cats = sorted(skus["category"].unique()); whs = sorted(self.series["warehouse"].unique())
        self.categories = cats; self.warehouses = whs
        self.cat_code = np.array([cats.index(sku_map.loc[s, "category"]) for s in self.series["sku_id"]], dtype=float)
        self.wh_code = np.array([whs.index(w) for w in self.series["warehouse"]], dtype=float)
        self.log_price = np.log([sku_map.loc[s, "price"] for s in self.series["sku_id"]]).astype(float)
        self.n_days = t


def _origin_stats(sd: SeriesData, origin: int) -> dict[str, np.ndarray]:
    """原点特征统计：只用 origin 当日及以前的需求（防时间泄漏的核心）。"""
    hist = sd.demand[:, :origin + 1]
    mean7 = hist[:, -7:].mean(1); mean28 = hist[:, -28:].mean(1); mean90 = hist[:, -90:].mean(1)
    return {"mean7": mean7, "mean28": mean28, "mean90": mean90,
            "std28": hist[:, -28:].std(1), "sum7": hist[:, -7:].sum(1),
            "trend_ratio": mean7 / np.maximum(mean28, 1e-6), "max28": hist[:, -28:].max(1)}


def build_samples(sd: SeriesData, origins: list[int], horizon: int,
                  future_promo: np.ndarray | None = None,
                  future_discount: np.ndarray | None = None,
                  future_dates: pd.DatetimeIndex | None = None) -> tuple[np.ndarray, np.ndarray | None, pd.DataFrame]:
    """构造 (原点, 步长) 样本。future_* 仅最终预测时传入（未来促销计划）。

    防泄漏约定：任一样本的特征只依赖原点当日及以前的需求历史，以及目标日
    的日历与促销计划（promo/discount 视为事先已知的计划协变量）；目标日
    需求只进 y，不进 X。篡改原点之后的需求，X 不变（tests/test_no_leakage.py）。
    """
    xs, ys, meta = [], [], []
    for origin in origins:
        if not 0 <= origin < sd.n_days:
            raise ValueError(f"原点越界: {origin} (n_days={sd.n_days})")
        stats = _origin_stats(sd, origin)
        for h in range(1, horizon + 1):
            ti = origin + h
            if ti < sd.n_days:
                date = sd.dates[ti]; promo = sd.promo[:, ti]; disc = sd.discount[:, ti]
                y = sd.demand[:, ti]
            else:
                fi = ti - sd.n_days
                if future_dates is None or future_promo is None or future_discount is None:
                    raise ValueError("目标日超出历史范围时必须传入 future_dates/promo/discount")
                date = future_dates[fi]; promo = future_promo[:, fi]; disc = future_discount[:, fi]
                y = None
            dow = date.dayofweek
            same_dow = sd.demand[:, [origin - ((origin - ti) % 7) - 7 * k for k in range(4)]].mean(1) \
                if origin >= 28 else stats["mean28"]
            cols = [np.full(len(sd.series), h), np.full(len(sd.series), dow),
                    np.full(len(sd.series), date.month), np.full(len(sd.series), int(dow >= 5)),
                    promo, disc,
                    np.full(len(sd.series), np.sin(2 * np.pi * date.dayofyear / 365)),
                    np.full(len(sd.series), np.cos(2 * np.pi * date.dayofyear / 365)),
                    stats["mean7"], stats["mean28"], stats["mean90"], stats["std28"],
                    stats["sum7"], stats["trend_ratio"], same_dow, stats["max28"],
                    sd.cat_code, sd.wh_code, sd.log_price]
            xs.append(np.column_stack(cols))
            if y is not None:
                ys.append(y)
            meta.append(pd.DataFrame({"origin": origin, "horizon": h, "date": date,
                                      "sku_id": sd.series["sku_id"], "warehouse": sd.series["warehouse"],
                                      "promo": promo.astype(int)}))
    X = np.vstack(xs)
    y = np.concatenate(ys) if ys else None
    return X, y, pd.concat(meta, ignore_index=True)


def _hgb(**kw) -> HistGradientBoostingRegressor:
    params = dict(max_iter=400, learning_rate=0.06, max_leaf_nodes=31,
                  min_samples_leaf=40, l2_regularization=0.1, early_stopping=False,
                  categorical_features=CATEGORICAL_FEATURES,
                  random_state=20261219)
    params.update(kw)
    return HistGradientBoostingRegressor(**params)


def _hgb_iters(cfg: dict) -> tuple[int, int]:
    """(点预测迭代数, 分位数迭代数)；config 可选覆盖，默认 400/300。"""
    fc = cfg.get("forecast", {})
    return int(fc.get("hgb_max_iter", 400)), int(fc.get("hgb_quantile_max_iter", 300))


def fit_hgb_ensemble(X: np.ndarray, y: np.ndarray, max_iter: int = 400):
    """平方损失（保均值/低偏差）+ 绝对损失（保中位数/抗过离散噪声）等权集成。"""
    return (_hgb(max_iter=max_iter).fit(X, y),
            _hgb(loss="absolute_error", max_iter=max_iter).fit(X, y))


def predict_ensemble(models, X: np.ndarray) -> np.ndarray:
    return np.clip(0.5 * models[0].predict(X) + 0.5 * models[1].predict(X), 0, None)


def fit_hgb_variant(X: np.ndarray, y: np.ndarray, variant: str = "ensemble",
                    max_iter: int = 400):
    """训练一种 HGB 损失变体：ensemble 返回模型元组，poisson 返回单模型。"""
    if variant == "ensemble":
        return fit_hgb_ensemble(X, y, max_iter=max_iter)
    if variant == "poisson":
        return _hgb(loss="poisson", max_iter=max_iter).fit(X, np.clip(y, 0, None))
    raise ValueError(f"未知 HGB 变体: {variant}（可选 {HGB_VARIANTS}）")


def predict_variant(models, X: np.ndarray, variant: str = "ensemble") -> np.ndarray:
    if variant == "ensemble":
        return predict_ensemble(models, X)
    if variant == "poisson":
        return np.clip(models.predict(X), 0, None)
    raise ValueError(f"未知 HGB 变体: {variant}（可选 {HGB_VARIANTS}）")


def baseline_forecasts(sd: SeriesData, origin: int, horizon: int) -> dict[str, np.ndarray]:
    """三个基线在单个原点的 [序列, 步长] 预测（只用原点及以前数据）。"""
    hist = sd.demand[:, :origin + 1]
    ma28 = np.repeat(hist[:, -28:].mean(1, keepdims=True), horizon, axis=1)
    # 季节朴素：重复最后一周
    last_week = hist[:, -7:]
    seasonal_naive = np.column_stack([last_week[:, (h - 1) % 7] for h in range(1, horizon + 1)])
    # SES + 星期季节指数
    dow_hist = sd.dates[:origin + 1].dayofweek.values
    overall = hist.mean(1, keepdims=True)
    seasonal_idx = np.ones((len(sd.series), 7))
    for d in range(7):
        seasonal_idx[:, d] = hist[:, dow_hist == d].mean(1) / np.maximum(overall[:, 0], 1e-6)
    deseas = hist / seasonal_idx[:, dow_hist]
    level = deseas[:, 0].copy(); alpha = 0.15
    for t in range(1, deseas.shape[1]):
        level = alpha * deseas[:, t] + (1 - alpha) * level
    origin_dow = sd.dates[origin].dayofweek
    ses = np.column_stack([level * seasonal_idx[:, (origin_dow + h) % 7]
                           for h in range(1, horizon + 1)])
    return {"移动平均MA28": ma28, "季节朴素": seasonal_naive, "指数平滑SES": ses}


def metrics(y: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    err = pred - y
    total = float(np.sum(y))
    return {"MAE": float(np.mean(np.abs(err))), "RMSE": float(np.sqrt(np.mean(err ** 2))),
            "WAPE": float(np.sum(np.abs(err)) / total) if total else float("nan"),
            "Bias": float(np.mean(err)),
            "BiasPct": float(np.sum(err) / total) if total else float("nan")}


def _train_origins(origin: int, horizon: int, min_history: int, step: int) -> list[int]:
    """训练原点（目标日不晚于 origin）按可用历史自适应，不假设总天数。

    历史充足时从 min_history 起；不足时自动前移起点（至少留 28 天特征窗），
    保证短历史也能训练，而不是写死 n_days 下限。
    """
    last = origin - horizon
    if last < 28:
        raise ValueError(f"历史太短无法训练: origin={origin}, horizon={horizon}，至少需要 {horizon + 28} 天")
    start = min(min_history, max(28, last - 4 * step))
    return list(range(start, last + 1, step))


def _conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """Split conformal 有限样本修正分位数：ceil((n+1)(1-alpha))/n 水平。"""
    s = np.sort(np.asarray(scores, dtype=float))
    if len(s) == 0:
        return 0.0
    k = int(math.ceil((len(s) + 1) * (1 - alpha)))
    return float(s[min(k, len(s)) - 1])


def fit_conformal_corrections(calibration: pd.DataFrame, alpha: float = 0.2,
                              min_calibration: int = 200) -> pd.DataFrame:
    """由校准集 CQR 分数算校正量表。

    calibration 需含 abc / horizon / score 三列（score = max(p10-y, y-p90)）。
    返回 DataFrame[abc, horizon_bucket, correction, n_calibration]，含
    (ABC, 桶) 分组行（样本 >= min_calibration 才出）、("ALL", 桶) 与
    ("ALL", "ALL") 兜底行；应用时按 分组 -> ALL桶 -> 全局 逐级回退。
    """
    rows = []
    if calibration is None or len(calibration) == 0:
        return pd.DataFrame(rows, columns=["abc", "horizon_bucket", "correction", "n_calibration"])
    cal = calibration.assign(horizon_bucket=[horizon_bucket(int(h)) for h in calibration["horizon"]])
    for (abc, bucket), g in cal.groupby(["abc", "horizon_bucket"]):
        if len(g) >= min_calibration:
            rows.append({"abc": abc, "horizon_bucket": bucket,
                         "correction": _conformal_quantile(g["score"].values, alpha),
                         "n_calibration": len(g)})
    for bucket, g in cal.groupby("horizon_bucket"):
        rows.append({"abc": "ALL", "horizon_bucket": bucket,
                     "correction": _conformal_quantile(g["score"].values, alpha),
                     "n_calibration": len(g)})
    rows.append({"abc": "ALL", "horizon_bucket": "ALL",
                 "correction": _conformal_quantile(cal["score"].values, alpha),
                 "n_calibration": len(cal)})
    return pd.DataFrame(rows, columns=["abc", "horizon_bucket", "correction", "n_calibration"])


def apply_conformal_corrections(p10: np.ndarray, p90: np.ndarray, abc: np.ndarray,
                                horizon: np.ndarray,
                                corrections: pd.DataFrame | None) -> tuple[np.ndarray, np.ndarray]:
    """把校正量加到分位数区间上：[p10-q, p90+q]，下界截断到 0。"""
    p10 = np.asarray(p10, dtype=float).copy(); p90 = np.asarray(p90, dtype=float).copy()
    if corrections is None or len(corrections) == 0:
        return np.clip(p10, 0, None), np.maximum(p90, np.clip(p10, 0, None))
    lookup = {(r.abc, r.horizon_bucket): r.correction for r in corrections.itertuples()}
    q = np.array([lookup.get((a, horizon_bucket(int(h))),
                             lookup.get(("ALL", horizon_bucket(int(h))),
                                        lookup.get(("ALL", "ALL"), 0.0)))
                  for a, h in zip(abc, horizon)])
    lo = np.clip(p10 - q, 0, None)
    hi = np.maximum(p90 + q, lo)
    return lo, hi


def rolling_validation(sd: SeriesData, cfg: dict, abc_map: dict[str, str],
                       variants: tuple[str, ...] = HGB_VARIANTS) -> dict:
    """多滚动原点验证基线与 HGB 损失变体（Poisson vs 平方+绝对集成）并选优。

    原点由 cfg forecast.validation_origins_offset 配置（距期末天数，默认
    5 个原点、预测窗覆盖四季）。区间用更早原点的样本外分数做 split
    conformal 校准（校准实际值日期 <= 当前原点，时间上严格分离；首个
    原点无校准集，只报原始分位数覆盖率）。

    返回 dict（旧键保持兼容，新增键供 coordinator 落盘/接线）：
      summary / by_origin / by_abc（含 Bias 与 BiasPct）/ best_model /
      interval_coverage_p10_p90（校准后覆盖率，校准原点上池化；无校准原点
      时回退原始覆盖率）/ importance / detail（HGB 行含 p10_raw/p90_raw/
      p10/p90 校准区间）
      loss_comparison：变体对比表 [variant, model, MAE, RMSE, WAPE, Bias,
        BiasPct, selection_score, n_origins, selected]，按各原点指标均值；
        选优准则 selection_score = WAPE + |BiasPct|（补货场景系统性偏差
        直接转化为库存偏差，只看 WAPE 会选中有偏模型；同一验证集上选优
        存在选择偏差，见白皮书局限）。summary/best_model 仍按 WAPE 排名。
      selected_hgb_variant："ensemble" 或 "poisson"，传给 final_forecast
      interval_by_origin / interval_by_abc：原始 vs 校准覆盖率与区间宽度
        （校准列只含已校准原点，原始列含全部原点，宽度不可直接跨列比）
      interval_coverage_raw / interval_coverage_calibrated
      conformal_corrections：用全部验证原点分数拟合的校正表，传给
        final_forecast 给未来区间校准（验证窗实际值在最终原点前均已实现）
      residual_sigma：选中变体样本外残差标准差 [sku_id, warehouse,
        residual_sigma, residual_bias, residual_n]，传给
        inventory.build_replenishment_plan(residual_sigma=...)
      validation_origins：原点日期列表（字符串）
    """
    fc = cfg["forecast"]; horizon = fc["horizon"]
    alpha = float(fc.get("conformal_alpha", 0.2))
    min_cal = int(fc.get("conformal_min_calibration", 200))
    max_iter, q_iter = _hgb_iters(cfg)
    origins = sorted(sd.n_days - 1 - off for off in fc["validation_origins_offset"])
    all_rows, detail_frames, interval_rows = [], [], []
    cal_frames: list[pd.DataFrame] = []
    last = {}
    for origin in origins:
        train_origins = _train_origins(origin, horizon, fc["min_history"], fc["train_origin_step"])
        Xtr, ytr, _ = build_samples(sd, train_origins, horizon)
        Xva, yva, meta = build_samples(sd, [origin], horizon)
        meta = meta.copy()
        meta["abc"] = meta["sku_id"].map(abc_map).fillna("ALL")
        variant_models, preds = {}, {}
        for variant in variants:
            variant_models[variant] = fit_hgb_variant(Xtr, ytr, variant, max_iter=max_iter)
            preds[VARIANT_MODEL_NAMES[variant]] = predict_variant(
                variant_models[variant], Xva, variant).reshape(horizon, -1).T
        preds.update(baseline_forecasts(sd, origin, horizon))
        y_mat = sd.demand[:, origin + 1:origin + 1 + horizon]

        # 分位数原始区间 + split conformal 校准（只用已实现实际值的更早原点分数）
        q_models = {a: _hgb(loss="quantile", quantile=a, max_iter=q_iter).fit(Xtr, ytr)
                    for a in (0.1, 0.9)}
        p10_raw = np.clip(q_models[0.1].predict(Xva), 0, None)
        p90_raw = np.maximum(np.clip(q_models[0.9].predict(Xva), 0, None), p10_raw)
        cal = (pd.concat(cal_frames, ignore_index=True) if cal_frames
               else pd.DataFrame(columns=["abc", "horizon", "score", "date"]))
        cal = cal[cal["date"] <= sd.dates[origin]]  # 校准集与评估集时间分离的硬约束
        corrections = fit_conformal_corrections(cal, alpha=alpha, min_calibration=min_cal)
        calibrated = len(cal) > 0
        p10, p90 = apply_conformal_corrections(p10_raw, p90_raw, meta["abc"].values,
                                               meta["horizon"].values, corrections)
        interval_rows.append({
            "origin_date": str(sd.dates[origin].date()), "calibrated": calibrated,
            "n_calibration": int(len(cal)),
            "coverage_raw": float(np.mean((yva >= p10_raw) & (yva <= p90_raw))),
            "coverage_calibrated": float(np.mean((yva >= p10) & (yva <= p90))) if calibrated else np.nan,
            "width_raw": float(np.mean(p90_raw - p10_raw)),
            "width_calibrated": float(np.mean(p90 - p10)) if calibrated else np.nan,
            "nominal_coverage": 1 - alpha,
        })
        # 本原点分数进入校准池，供更晚原点使用（自身不校准自身）
        cal_frames.append(pd.DataFrame({
            "abc": meta["abc"].values, "horizon": meta["horizon"].values,
            "score": np.maximum(p10_raw - yva, yva - p90_raw), "date": meta["date"].values}))

        for name, p in preds.items():
            m = metrics(y_mat.ravel(), p.ravel())
            all_rows.append({"origin_date": str(sd.dates[origin].date()), "model": name, **m})
            detail = meta.copy(); detail["model"] = name
            detail["actual"] = yva; detail["pred"] = p.T.ravel()
            if name in VARIANT_MODEL_NAMES.values():
                detail["p10_raw"], detail["p90_raw"] = p10_raw, p90_raw
                detail["p10"], detail["p90"] = p10, p90
                detail["calibrated"] = calibrated
            else:
                detail["p10_raw"] = detail["p90_raw"] = detail["p10"] = detail["p90"] = np.nan
                detail["calibrated"] = False
            detail_frames.append(detail)
        last = {"variant_models": variant_models, "Xva": Xva, "yva": yva, "meta": meta,
                "origin": origin}
        log.info("验证原点 %s 完成", sd.dates[origin].date())

    by_origin = pd.DataFrame(all_rows)
    summary = (by_origin.groupby("model")[["MAE", "RMSE", "WAPE", "Bias", "BiasPct"]].mean()
               .sort_values("WAPE").reset_index())
    best_model = summary.iloc[0]["model"]

    # 损失变体对比选优：selection_score = WAPE + |BiasPct| 最小者胜（并列保留 ensemble）。
    # 只按 WAPE 选优的风险：绝对损失分量拉低中位数，WAPE 略优但系统性低估，
    # 对补货是直接的库存偏差，故偏差与精度同权计入。
    variant_names = [VARIANT_MODEL_NAMES[v] for v in variants]
    loss_comparison = (by_origin[by_origin["model"].isin(variant_names)]
                       .groupby("model")[["MAE", "RMSE", "WAPE", "Bias", "BiasPct"]].mean()
                       .reset_index())
    loss_comparison["variant"] = loss_comparison["model"].map(
        {v: k for k, v in VARIANT_MODEL_NAMES.items()})
    loss_comparison["selection_score"] = loss_comparison["WAPE"] + loss_comparison["BiasPct"].abs()
    loss_comparison["n_origins"] = len(origins)
    loss_comparison = loss_comparison.sort_values(
        ["selection_score", "variant"],
        key=lambda s: s.map({"ensemble": 0, "poisson": 1}) if s.name == "variant" else s
    ).reset_index(drop=True)
    selected_variant = str(loss_comparison.iloc[0]["variant"])
    loss_comparison["selected"] = loss_comparison["variant"] == selected_variant
    loss_comparison = loss_comparison[["variant", "model", "MAE", "RMSE", "WAPE",
                                       "Bias", "BiasPct", "selection_score",
                                       "n_origins", "selected"]]
    log.info("HGB 损失变体选优: %s（对比见 loss_comparison）", selected_variant)

    detail = pd.concat(detail_frames, ignore_index=True)
    by_abc_rows = []
    for (model, abc), g in detail.groupby(["model", "abc"]):
        by_abc_rows.append({"model": model, "abc": abc, "n": len(g),
                            **metrics(g["actual"].values, g["pred"].values)})
    by_abc = pd.DataFrame(by_abc_rows).sort_values(["model", "abc"]).reset_index(drop=True)

    interval_by_origin = pd.DataFrame(interval_rows)
    sel_detail = detail[detail["model"] == VARIANT_MODEL_NAMES[selected_variant]]
    interval_abc_rows = []
    for abc, g in sel_detail.groupby("abc"):
        gc = g[g["calibrated"]]
        interval_abc_rows.append({
            "abc": abc, "n": len(g),
            "coverage_raw": float(np.mean((g["actual"] >= g["p10_raw"]) & (g["actual"] <= g["p90_raw"]))),
            "coverage_calibrated": (float(np.mean((gc["actual"] >= gc["p10"]) & (gc["actual"] <= gc["p90"])))
                                    if len(gc) else np.nan),
            "width_raw": float(np.mean(g["p90_raw"] - g["p10_raw"])),
            "width_calibrated": float(np.mean(gc["p90"] - gc["p10"])) if len(gc) else np.nan,
            "nominal_coverage": 1 - alpha,
        })
    interval_by_abc = pd.DataFrame(interval_abc_rows)
    coverage_raw = float(np.mean((sel_detail["actual"] >= sel_detail["p10_raw"])
                                 & (sel_detail["actual"] <= sel_detail["p90_raw"])))
    cal_detail = sel_detail[sel_detail["calibrated"]]
    coverage_cal = (float(np.mean((cal_detail["actual"] >= cal_detail["p10"])
                                  & (cal_detail["actual"] <= cal_detail["p90"])))
                    if len(cal_detail) else float("nan"))

    # 选中变体的样本外残差标准差（供库存安全库存 sigma_d 使用）
    resid = sel_detail.assign(residual=sel_detail["actual"] - sel_detail["pred"])
    residual_sigma = (resid.groupby(["sku_id", "warehouse"])["residual"]
                      .agg(residual_sigma="std", residual_bias="mean", residual_n="size")
                      .reset_index())
    residual_sigma["residual_sigma"] = residual_sigma["residual_sigma"].fillna(0.0)

    # 全部验证分数拟合的校正表，供 final_forecast 校准未来区间
    all_cal = pd.concat(cal_frames, ignore_index=True) if cal_frames else pd.DataFrame(
        columns=["abc", "horizon", "score", "date"])
    conformal_corrections = fit_conformal_corrections(all_cal, alpha=alpha, min_calibration=min_cal)

    rep_model = last["variant_models"][selected_variant]
    if selected_variant == "ensemble":
        rep_model = rep_model[0]  # 特征重要性以平方损失模型为代表
    rng = np.random.default_rng(cfg["seed"])
    idx = rng.choice(len(last["Xva"]), size=min(3000, len(last["Xva"])), replace=False)
    perm = permutation_importance(rep_model, last["Xva"][idx], last["yva"][idx],
                                  n_repeats=3, random_state=cfg["seed"], scoring="neg_mean_absolute_error")
    importance = (pd.DataFrame({"feature": FEATURE_NAMES, "importance": perm.importances_mean})
                  .sort_values("importance", ascending=False).reset_index(drop=True))

    return {"summary": summary, "by_origin": by_origin, "by_abc": by_abc,
            "best_model": best_model,
            "interval_coverage_p10_p90": coverage_cal if len(cal_detail) else coverage_raw,
            "interval_coverage_raw": coverage_raw,
            "interval_coverage_calibrated": coverage_cal,
            "importance": importance, "detail": detail,
            "loss_comparison": loss_comparison,
            "selected_hgb_variant": selected_variant,
            "interval_by_origin": interval_by_origin,
            "interval_by_abc": interval_by_abc,
            "conformal_corrections": conformal_corrections,
            "residual_sigma": residual_sigma,
            "validation_origins": [str(sd.dates[o].date()) for o in origins]}


def final_forecast(sd: SeriesData, cfg: dict, hgb_variant: str | None = None,
                   conformal_corrections: pd.DataFrame | None = None,
                   abc_map: dict[str, str] | None = None) -> pd.DataFrame:
    """全量训练 HGB 点预测 + P10/P90，预测未来 horizon 天。

    训练原点与未来促销代理均按可用历史自适应，不假设 n_days 下限：
    历史 >= 365+horizon 天时促销计划用去年同期代理；更短时用最近 horizon
    天的促销形态代理；历史不足 horizon 天时促销置 0。
    hgb_variant：rolling_validation 选出的变体（None 时读 cfg
    forecast.hgb_variant，再缺省 ensemble，保持旧调用兼容）。
    conformal_corrections：rolling_validation 返回的校正表，传入则
    p10/p90 为校准后区间（abc_map 提供 ABC 分组，缺省用 ALL 兜底行）；
    不传则为原始分位数区间。输出含 interval_calibrated 列标注口径。
    """
    fc = cfg["forecast"]; horizon = fc["horizon"]
    variant = hgb_variant or fc.get("hgb_variant", "ensemble")
    max_iter, q_iter = _hgb_iters(cfg)
    origin = sd.n_days - 1
    train_origins = _train_origins(origin, horizon, fc["min_history"], fc["train_origin_step"])
    Xtr, ytr, _ = build_samples(sd, train_origins, horizon)
    future_dates = pd.date_range(sd.dates[-1] + pd.Timedelta(days=1), periods=horizon, freq="D")
    if sd.n_days >= 365 + horizon:
        future_promo = sd.promo[:, sd.n_days - 365:sd.n_days - 365 + horizon]
        future_disc = sd.discount[:, sd.n_days - 365:sd.n_days - 365 + horizon]
    elif sd.n_days > horizon:
        future_promo = sd.promo[:, -horizon:]
        future_disc = sd.discount[:, -horizon:]
    else:
        future_promo = np.zeros((len(sd.series), horizon))
        future_disc = np.zeros((len(sd.series), horizon))
    Xf, _, meta = build_samples(sd, [origin], horizon, future_promo, future_disc, future_dates)
    point = fit_hgb_variant(Xtr, ytr, variant, max_iter=max_iter)
    meta["forecast"] = predict_variant(point, Xf, variant)
    for a, col in [(0.1, "p10"), (0.9, "p90")]:
        q = _hgb(loss="quantile", quantile=a, max_iter=q_iter).fit(Xtr, ytr)
        meta[col] = np.clip(q.predict(Xf), 0, None)
    meta["p90"] = np.maximum(meta["p90"], meta["p10"])
    calibrated = conformal_corrections is not None and len(conformal_corrections) > 0
    if calibrated:
        abc = (meta["sku_id"].map(abc_map).fillna("ALL").values if abc_map
               else np.full(len(meta), "ALL"))
        meta["p10"], meta["p90"] = apply_conformal_corrections(
            meta["p10"].values, meta["p90"].values, abc, meta["horizon"].values,
            conformal_corrections)
    meta["interval_calibrated"] = bool(calibrated)
    meta["forecast"] = meta["forecast"].round(2)
    return meta[["date", "sku_id", "warehouse", "horizon", "promo", "forecast",
                 "p10", "p90", "interval_calibrated"]]
