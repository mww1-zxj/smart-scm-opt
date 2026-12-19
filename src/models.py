"""销量预测：直接多步预测 + 滚动时间切分验证。

本机未装 LightGBM/XGBoost，按方案替代为 sklearn HistGradientBoostingRegressor
（同为直方图梯度提升，接口可平滑换回 LightGBM）。对比模型：
  1. 移动平均 MA28（朴素基线）
  2. 季节朴素（上周同日滚动）
  3. 指数平滑 SES + 星期季节指数
  4. HistGradientBoosting（梯度提升）
验证方式：3 个滚动原点、每原点预测未来30天，训练样本的预测目标日
严格不晚于原点，杜绝随机切分的时间泄漏。另训练 P10/P90 分位数模型给预测区间。
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance

log = logging.getLogger(__name__)

FEATURE_NAMES = ["horizon", "dow", "month", "is_weekend", "promo", "discount",
                 "sin_annual", "cos_annual", "mean7", "mean28", "mean90", "std28",
                 "sum7", "trend_ratio", "same_dow_mean", "max28", "category_code",
                 "warehouse_code", "log_price"]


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
        self.cat_code = np.array([cats.index(sku_map.loc[s, "category"]) for s in self.series["sku_id"]], dtype=float)
        self.wh_code = np.array([whs.index(w) for w in self.series["warehouse"]], dtype=float)
        self.log_price = np.log([sku_map.loc[s, "price"] for s in self.series["sku_id"]]).astype(float)
        self.n_days = t


def _origin_stats(sd: SeriesData, origin: int) -> dict[str, np.ndarray]:
    hist = sd.demand[:, :origin + 1]
    mean7 = hist[:, -7:].mean(1); mean28 = hist[:, -28:].mean(1); mean90 = hist[:, -90:].mean(1)
    return {"mean7": mean7, "mean28": mean28, "mean90": mean90,
            "std28": hist[:, -28:].std(1), "sum7": hist[:, -7:].sum(1),
            "trend_ratio": mean7 / np.maximum(mean28, 1e-6), "max28": hist[:, -28:].max(1)}


def build_samples(sd: SeriesData, origins: list[int], horizon: int,
                  future_promo: np.ndarray | None = None,
                  future_discount: np.ndarray | None = None,
                  future_dates: pd.DatetimeIndex | None = None) -> tuple[np.ndarray, np.ndarray | None, pd.DataFrame]:
    """构造 (原点, 步长) 样本。future_* 仅最终预测时传入（未来促销计划）。"""
    xs, ys, meta = [], [], []
    for origin in origins:
        stats = _origin_stats(sd, origin)
        for h in range(1, horizon + 1):
            ti = origin + h
            if ti < sd.n_days:
                date = sd.dates[ti]; promo = sd.promo[:, ti]; disc = sd.discount[:, ti]
                y = sd.demand[:, ti]
            else:
                fi = ti - sd.n_days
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
                  random_state=20261219)
    params.update(kw)
    return HistGradientBoostingRegressor(**params)


def fit_hgb_ensemble(X: np.ndarray, y: np.ndarray):
    """平方损失（保均值/低偏差）+ 绝对损失（保中位数/抗过离散噪声）等权集成。

    组合方式在滚动验证上选定（单平方损失 WAPE 更高且正偏差明显）；
    存在验证集选择偏差，真实落地应另留测试集确认（见白皮书局限）。
    """
    return (_hgb().fit(X, y), _hgb(loss="absolute_error").fit(X, y))


def predict_ensemble(models, X: np.ndarray) -> np.ndarray:
    return np.clip(0.5 * models[0].predict(X) + 0.5 * models[1].predict(X), 0, None)


def baseline_forecasts(sd: SeriesData, origin: int, horizon: int) -> dict[str, np.ndarray]:
    """三个基线在单个原点的 [序列, 步长] 预测。"""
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
    return {"MAE": float(np.mean(np.abs(err))), "RMSE": float(np.sqrt(np.mean(err ** 2))),
            "WAPE": float(np.sum(np.abs(err)) / np.sum(y)), "Bias": float(np.mean(err))}


def rolling_validation(sd: SeriesData, cfg: dict, abc_map: dict[str, str]) -> dict:
    """3 个滚动原点验证 4 个模型；返回指标、逐原点明细、最优模型与特征重要性。"""
    fc = cfg["forecast"]; horizon = fc["horizon"]
    origins = [sd.n_days - 1 - off for off in fc["validation_origins_offset"]]
    all_rows, detail_frames = [], []
    last = {}
    for origin in origins:
        train_origins = list(range(fc["min_history"], origin - horizon + 1, fc["train_origin_step"]))
        Xtr, ytr, _ = build_samples(sd, train_origins, horizon)
        Xva, yva, meta = build_samples(sd, [origin], horizon)
        models = fit_hgb_ensemble(Xtr, ytr)
        model = models[0]  # 特征重要性以平方损失模型为代表
        preds = {"梯度提升HGB": predict_ensemble(models, Xva).reshape(horizon, -1).T}
        preds.update(baseline_forecasts(sd, origin, horizon))
        y_mat = sd.demand[:, origin + 1:origin + 1 + horizon]
        for name, p in preds.items():
            m = metrics(y_mat.ravel(), p.ravel())
            all_rows.append({"origin_date": str(sd.dates[origin].date()), "model": name, **m})
            detail = meta.copy(); detail["model"] = name
            detail["actual"] = yva; detail["pred"] = p.T.ravel()
            detail_frames.append(detail)
        last = {"model": model, "Xva": Xva, "yva": yva, "meta": meta, "origin": origin,
                "Xtr": Xtr, "ytr": ytr}
        log.info("验证原点 %s 完成", sd.dates[origin].date())

    by_origin = pd.DataFrame(all_rows)
    summary = (by_origin.groupby("model")[["MAE", "RMSE", "WAPE", "Bias"]].mean()
               .sort_values("WAPE").reset_index())
    best_model = summary.iloc[0]["model"]

    detail = pd.concat(detail_frames, ignore_index=True)
    detail["abc"] = detail["sku_id"].map(abc_map)
    by_abc = (detail.groupby(["model", "abc"])
              .apply(lambda g: pd.Series(metrics(g["actual"].values, g["pred"].values)))
              .reset_index())

    # 分位数区间：在最后一个原点上评估覆盖率
    q_models = {}
    for alpha in (0.1, 0.9):
        q_models[alpha] = _hgb(loss="quantile", quantile=alpha, max_iter=300).fit(last["Xtr"], last["ytr"])
    p10 = np.clip(q_models[0.1].predict(last["Xva"]), 0, None)
    p90 = np.maximum(np.clip(q_models[0.9].predict(last["Xva"]), 0, None), p10)
    coverage = float(np.mean((last["yva"] >= p10) & (last["yva"] <= p90)))

    rng = np.random.default_rng(cfg["seed"])
    idx = rng.choice(len(last["Xva"]), size=min(3000, len(last["Xva"])), replace=False)
    perm = permutation_importance(last["model"], last["Xva"][idx], last["yva"][idx],
                                  n_repeats=3, random_state=cfg["seed"], scoring="neg_mean_absolute_error")
    importance = (pd.DataFrame({"feature": FEATURE_NAMES, "importance": perm.importances_mean})
                  .sort_values("importance", ascending=False).reset_index(drop=True))

    return {"summary": summary, "by_origin": by_origin, "by_abc": by_abc,
            "best_model": best_model, "interval_coverage_p10_p90": coverage,
            "importance": importance, "detail": detail}


def final_forecast(sd: SeriesData, cfg: dict) -> pd.DataFrame:
    """全量训练 HGB 点预测 + P10/P90，预测未来30天（促销计划=去年同期计划代理）。"""
    fc = cfg["forecast"]; horizon = fc["horizon"]
    origin = sd.n_days - 1
    train_origins = list(range(fc["min_history"], origin - horizon + 1, fc["train_origin_step"]))
    Xtr, ytr, _ = build_samples(sd, train_origins, horizon)
    future_dates = pd.date_range(sd.dates[-1] + pd.Timedelta(days=1), periods=horizon, freq="D")
    future_promo = sd.promo[:, sd.n_days - 365:sd.n_days - 365 + horizon]
    future_disc = sd.discount[:, sd.n_days - 365:sd.n_days - 365 + horizon]
    Xf, _, meta = build_samples(sd, [origin], horizon, future_promo, future_disc, future_dates)
    point = fit_hgb_ensemble(Xtr, ytr)
    meta["forecast"] = predict_ensemble(point, Xf)
    for alpha, col in [(0.1, "p10"), (0.9, "p90")]:
        q = _hgb(loss="quantile", quantile=alpha, max_iter=300).fit(Xtr, ytr)
        meta[col] = np.clip(q.predict(Xf), 0, None)
    meta["p90"] = np.maximum(meta["p90"], meta["p10"])
    meta["forecast"] = meta["forecast"].round(2)
    return meta[["date", "sku_id", "warehouse", "horizon", "promo", "forecast", "p10", "p90"]]
