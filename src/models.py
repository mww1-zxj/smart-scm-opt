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
验证协议：config 可配的多个滚动原点（默认 5 个、预测窗覆盖四季）、
每原点预测未来 30 天；前 n-1 个原点（默认前 4 个）为 selection，
用于选优（Poisson vs ensemble、best_model）/conformal 校准/
residual_sigma/特征重要性，最后 1 个原点为 test，只报告测试指标、
不参与任何选优与校准。训练样本的预测目标日严格不晚于原点，特征只用
原点及以前的需求（目标日促销/折扣未知，用 364 天前同期值代理，
与 final_forecast / 回测预测同一口径，均为预测时点可得信息；
旧版验证用目标日实际促销，属已知未来促销假设，指标偏乐观，已统一）；ABC 分层可按
原点传参（callable 或 {原点日期: {sku: abc}}），避免全期分层泄漏，
杜绝时间泄漏，见 tests/test_no_leakage.py。
预测区间：P10/P90 分位数模型 + Split Conformal（CQR）校准——按
ABC x 步长桶（1-7/8-14/15+ 天）用更早 selection 原点的样本外残差
校准当前原点（test 原点同理，只用 selection 分数），校准集与评估集
时间上严格分离（只用评估原点当日及以前已实现的实际值），
名义覆盖率 80%（config forecast.conformal_alpha 可配）。
"""
from __future__ import annotations

import logging
import math
from collections.abc import Mapping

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
# 促销代理滞后天数：目标日促销在预测时点未知，统一用 364 天前
# （52 周整、同星期）同期促销/折扣代理。训练样本、滚动验证、
# final_forecast、回测预测四处共用此口径（预测时点可得信息）。
PROMO_PROXY_LAG = 364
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

    防泄漏约定：任一样本的特征只依赖原点当日及以前的需求历史与目标日
    日历；目标日实际促销/折扣在预测时点未知，特征中的 promo/discount
    一律用 PROMO_PROXY_LAG（364）天前同期值代理（ti-364 <= origin，
    预测时可得；历史不足 364 天时置 0），meta 的 promo 列亦为代理值。
    目标日需求只进 y，不进 X。篡改原点之后的需求或实际促销，X 不变
    （tests/test_no_leakage.py）。future_* 分支同理：调用方传入的须是
    代理促销（final_forecast / 回测均按 364 天前同期构造）。
    """
    xs, ys, meta = [], [], []
    for origin in origins:
        if not 0 <= origin < sd.n_days:
            raise ValueError(f"原点越界: {origin} (n_days={sd.n_days})")
        stats = _origin_stats(sd, origin)
        for h in range(1, horizon + 1):
            ti = origin + h
            if ti < sd.n_days:
                date = sd.dates[ti]
                # 目标日实际促销预测时未知：用 364 天前同期代理（可得信息）
                lag = ti - PROMO_PROXY_LAG
                if lag >= 0:
                    promo = sd.promo[:, lag]; disc = sd.discount[:, lag]
                else:
                    promo = np.zeros(len(sd.series)); disc = np.zeros(len(sd.series))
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


def _abc_map_mode(abc_map) -> str:
    """识别 abc_map 传参形态：none / callable / per_origin / legacy_dict。"""
    if abc_map is None:
        return "none"
    if callable(abc_map):
        return "callable"
    if isinstance(abc_map, Mapping):
        if any(isinstance(v, Mapping) for v in abc_map.values()):
            return "per_origin"
        return "legacy_dict"
    raise TypeError(
        "abc_map 须为 None、{sku_id: abc} dict、{原点日期字符串: {sku_id: abc}} "
        f"dict 或 callable(origin_index, origin_date) -> dict，收到 {type(abc_map).__name__}")


def _resolve_abc_map(abc_map, origin_index: int | None,
                     origin_date: pd.Timestamp) -> dict[str, str]:
    """把 abc_map 解析为某个原点的 {sku_id: abc}。

    三种形态（防 ABC 全期分层泄漏，见 rolling_validation 文档）：
      - callable(origin_index, origin_date) -> {sku_id: abc}：每原点调用一次，
        origin_date 为 pd.Timestamp；final_forecast 调用时 origin_index=None、
        origin_date 为最终原点日期。调用方须只用 origin_date 及以前的数据计算。
      - {原点日期字符串 "YYYY-MM-DD": {sku_id: abc}}：按原点日期取对应分层，
        缺该原点的键直接报错（不静默回退到全期分层）。
      - {sku_id: abc}（旧形态，向后兼容）：所有原点共用同一分层，调用方须
        自行保证口径（若用全期数据算出，验证期分层存在泄漏）。
    None / 空 dict 返回 {}，上层统一填 "ALL"。
    """
    mode = _abc_map_mode(abc_map)
    if mode == "none":
        return {}
    if mode == "callable":
        resolved = abc_map(origin_index, origin_date)
        if not isinstance(resolved, Mapping):
            raise TypeError(
                f"abc_map callable 须返回 {{sku_id: abc}} dict，收到 {type(resolved).__name__}")
        return dict(resolved)
    if mode == "per_origin":
        key = origin_date.strftime("%Y-%m-%d")
        normalized = {}
        for k, v in abc_map.items():
            if not isinstance(v, Mapping):
                continue
            date_key = k[:10] if isinstance(k, str) else pd.Timestamp(k).strftime("%Y-%m-%d")
            normalized[date_key] = v
        if key not in normalized:
            raise ValueError(
                f"abc_map 缺少原点 {key} 的分层（可用键: {sorted(normalized)}）；"
                "每个验证原点都须提供该原点及以前数据算出的 abc_map")
        return dict(normalized[key])
    return dict(abc_map)


def _by_abc(detail: pd.DataFrame) -> pd.DataFrame:
    """detail 子集（单一 split）按 model x abc 汇总指标（含 Bias/BiasPct）。"""
    rows = []
    for (model, abc), g in detail.groupby(["model", "abc"]):
        rows.append({"model": model, "abc": abc, "n": len(g),
                     **metrics(g["actual"].values, g["pred"].values)})
    return pd.DataFrame(rows).sort_values(["model", "abc"]).reset_index(drop=True)


def _interval_by_abc(sel_detail: pd.DataFrame, alpha: float) -> pd.DataFrame:
    """选中变体 detail 子集（单一 split）按 abc 汇总原始/校准区间覆盖率与宽度。

    校准列只含已校准原点的行，原始列含该 split 全部行，两列分母不同、
    宽度不可直接跨列比（与旧口径一致）。
    """
    rows = []
    for abc, g in sel_detail.groupby("abc"):
        gc = g[g["calibrated"]]
        rows.append({
            "abc": abc, "n": len(g),
            "coverage_raw": float(np.mean((g["actual"] >= g["p10_raw"]) & (g["actual"] <= g["p90_raw"]))),
            "coverage_calibrated": (float(np.mean((gc["actual"] >= gc["p10"]) & (gc["actual"] <= gc["p90"])))
                                    if len(gc) else np.nan),
            "width_raw": float(np.mean(g["p90_raw"] - g["p10_raw"])),
            "width_calibrated": float(np.mean(gc["p90"] - gc["p10"])) if len(gc) else np.nan,
            "nominal_coverage": 1 - alpha,
        })
    return pd.DataFrame(rows)


def _interval_summary(sel_detail: pd.DataFrame, interval_by_origin: pd.DataFrame,
                      alpha: float, split: str, origin_dates: list[str]) -> dict:
    """单个 split 的区间汇总（选中变体、池化）：raw 含全部原点，calibrated
    只含已校准原点。n_calibration_by_origin 记录每原点校准时实际用的
    校准样本数（时间分离过滤后），供审计校准集来源。"""
    gc = sel_detail[sel_detail["calibrated"]]
    return {
        "split": split,
        "origin_dates": list(origin_dates),
        "nominal_coverage": 1 - alpha,
        "conformal_alpha": alpha,
        "n": int(len(sel_detail)),
        "coverage_raw": float(np.mean((sel_detail["actual"] >= sel_detail["p10_raw"])
                                      & (sel_detail["actual"] <= sel_detail["p90_raw"]))),
        "width_raw": float(np.mean(sel_detail["p90_raw"] - sel_detail["p10_raw"])),
        "n_calibrated": int(len(gc)),
        "coverage_calibrated": (float(np.mean((gc["actual"] >= gc["p10"]) & (gc["actual"] <= gc["p90"])))
                                if len(gc) else float("nan")),
        "width_calibrated": float(np.mean(gc["p90"] - gc["p10"])) if len(gc) else float("nan"),
        "n_calibration_by_origin": {
            str(r.origin_date): int(r.n_calibration)
            for r in interval_by_origin.itertuples()},
    }


def rolling_validation(sd: SeriesData, cfg: dict, abc_map=None,
                       variants: tuple[str, ...] = HGB_VARIANTS) -> dict:
    """滚动原点验证：前 n-1 个原点选优/校准，最后 1 个原点纯测试。

    协议（selection / test 严格分离，至少 2 个原点；本项目 config
    validation_origins_offset=[365, 275, 185, 95, 30] 共 5 原点，
    前 4 个为 selection、第 5 个为 test）：
      - selection 原点：Poisson vs ensemble 选优、best_model、conformal
        校准、residual_sigma、特征重要性（用最后一个 selection 原点的
        模型与数据）全部只用 selection 原点。selection 内 conformal 仍
        顺序校准：第 k 个 selection 原点只用更早 selection 原点、且实际值
        日期 <= 当前原点的样本外分数（首个 selection 原点无校准集）。
      - test 原点（最后 1 个）：只产出测试指标，绝不参与选优/校准/
        residual_sigma/重要性。test 区间校准表只由 selection 原点分数
        （且实际值日期 <= test 原点）拟合；test 自身分数不进任何校准池。
      - conformal_corrections（传给 final_forecast）只由全部 selection
        原点分数拟合（其实际值在最终原点前均已实现），不含 test 分数。
      - 篡改 test 原点之后的需求，selected variant / loss_comparison /
        conformal_corrections / residual_sigma / selection 指标逐值不变，
        只有 test 指标变化（tests/test_no_leakage.py）。

    abc_map 防分层泄漏：ABC 若用全期数据算出，验证期分组就用了未来信息。
    推荐按原点传参，使每个原点用「该原点及以前」数据算出的分层：
      - callable(origin_index, origin_date) -> {sku_id: abc}，如
        lambda i, d: dict(zip((a := classify_abc_xyz(
            sales[sales["date"] <= d], skus)).sku_id, a.abc))
        （origin_date 为 pd.Timestamp，origin_index 从 0 起、test 原点为
        最后一个下标）；
      - {原点日期字符串 "YYYY-MM-DD": {sku_id: abc}}，每原点一份；
      - {sku_id: abc} 旧形态仍兼容（所有原点共用），但调用方须自行保证
        口径——全期分层即验证期泄漏，本函数无法替调用方核实。
    detail / by_abc / test_by_abc / conformal 分组均使用对应原点的 abc。

    返回 dict（旧键保留兼容，但语义改为 selection 口径）：
      summary（= selection_summary）/ best_model / by_abc /
      interval_by_abc / interval_coverage_p10_p90（selection 校准后覆盖率，
      无已校准 selection 原点时回退 selection 原始覆盖率）/
      interval_coverage_raw / interval_coverage_calibrated（均为 selection）/
      importance（最后 selection 原点）/ loss_comparison（selection，
      n_origins = selection 原点数）/ selected_hgb_variant /
      conformal_corrections（selection 分数拟合）/ residual_sigma
      （selection 残差）/ by_origin / detail / interval_by_origin
      （含全部原点，带 split 列 selection/test）/ validation_origins。
      新增键：validation_protocol（selection/test 原点日期与用途、
      abc_map 形态）/ selection_summary / test_summary（全部模型在 test
      原点的 MAE/RMSE/WAPE/Bias/BiasPct）/ test_by_abc /
      selection_interval / test_interval（raw/calibrated 覆盖率、宽度、
      n、n_calibrated、每原点校准样本数；test_interval 另有
      n_calibration）/ selection_interval_by_abc / test_interval_by_abc /
      selection_by_origin / test_by_origin / selection_origins /
      test_origin / conformal_calibration_origins /
      conformal_n_calibration。
    """
    fc = cfg["forecast"]; horizon = fc["horizon"]
    alpha = float(fc.get("conformal_alpha", 0.2))
    min_cal = int(fc.get("conformal_min_calibration", 200))
    max_iter, q_iter = _hgb_iters(cfg)
    origins = sorted(sd.n_days - 1 - off for off in fc["validation_origins_offset"])
    if len(origins) < 2:
        raise ValueError(
            f"验证协议至少需要 2 个原点（前 n-1 个选优/校准、最后 1 个纯测试），"
            f"收到 {len(origins)} 个: validation_origins_offset={fc['validation_origins_offset']}")
    if len(set(origins)) != len(origins):
        raise ValueError(
            f"validation_origins_offset 不能重复（原点须互不相同）: {fc['validation_origins_offset']}")
    selection_origins, test_origin = origins[:-1], origins[-1]
    selection_dates = [str(sd.dates[o].date()) for o in selection_origins]
    test_date = str(sd.dates[test_origin].date())
    abc_mode = _abc_map_mode(abc_map)
    if abc_mode == "legacy_dict":
        log.warning("abc_map 为旧形态 {sku_id: abc}，所有原点共用同一分层；"
                    "若该分层用全期数据算出，验证期分组存在泄漏，"
                    "建议改传 callable 或 {原点日期: {sku_id: abc}} 按原点分层")
    all_rows, detail_frames, interval_rows = [], [], []
    cal_frames: list[pd.DataFrame] = []  # 只装 selection 原点分数，test 永不入池
    last_selection = {}
    for origin_index, origin in enumerate(origins):
        split = "test" if origin_index == len(origins) - 1 else "selection"
        origin_date = sd.dates[origin]
        train_origins = _train_origins(origin, horizon, fc["min_history"], fc["train_origin_step"])
        Xtr, ytr, _ = build_samples(sd, train_origins, horizon)
        Xva, yva, meta = build_samples(sd, [origin], horizon)
        meta = meta.copy()
        meta["abc"] = meta["sku_id"].map(
            _resolve_abc_map(abc_map, origin_index, origin_date)).fillna("ALL")
        meta["split"] = split
        meta["origin_date"] = str(origin_date.date())
        variant_models, preds = {}, {}
        for variant in variants:
            variant_models[variant] = fit_hgb_variant(Xtr, ytr, variant, max_iter=max_iter)
            preds[VARIANT_MODEL_NAMES[variant]] = predict_variant(
                variant_models[variant], Xva, variant).reshape(horizon, -1).T
        preds.update(baseline_forecasts(sd, origin, horizon))
        y_mat = sd.demand[:, origin + 1:origin + 1 + horizon]

        # 分位数原始区间 + split conformal 校准。校准池只含更早 selection
        # 原点分数，再按实际值日期 <= 当前原点过滤（时间分离硬约束）；
        # test 原点的校准表因此只由 selection 分数拟合。
        q_models = {a: _hgb(loss="quantile", quantile=a, max_iter=q_iter).fit(Xtr, ytr)
                    for a in (0.1, 0.9)}
        p10_raw = np.clip(q_models[0.1].predict(Xva), 0, None)
        p90_raw = np.maximum(np.clip(q_models[0.9].predict(Xva), 0, None), p10_raw)
        cal = (pd.concat(cal_frames, ignore_index=True) if cal_frames
               else pd.DataFrame(columns=["abc", "horizon", "score", "date"]))
        cal = cal[cal["date"] <= origin_date]
        corrections = fit_conformal_corrections(cal, alpha=alpha, min_calibration=min_cal)
        calibrated = len(cal) > 0
        p10, p90 = apply_conformal_corrections(p10_raw, p90_raw, meta["abc"].values,
                                               meta["horizon"].values, corrections)
        interval_rows.append({
            "origin_date": str(origin_date.date()), "split": split,
            "origin_index": origin_index, "calibrated": calibrated,
            "n_calibration": int(len(cal)),
            "coverage_raw": float(np.mean((yva >= p10_raw) & (yva <= p90_raw))),
            "coverage_calibrated": float(np.mean((yva >= p10) & (yva <= p90))) if calibrated else np.nan,
            "width_raw": float(np.mean(p90_raw - p10_raw)),
            "width_calibrated": float(np.mean(p90 - p10)) if calibrated else np.nan,
            "nominal_coverage": 1 - alpha,
        })
        if split == "selection":
            # 本 selection 原点分数进入校准池，供更晚 selection 原点与
            # test 原点使用（自身不校准自身）；test 分数不入池。
            cal_frames.append(pd.DataFrame({
                "abc": meta["abc"].values, "horizon": meta["horizon"].values,
                "score": np.maximum(p10_raw - yva, yva - p90_raw), "date": meta["date"].values}))
            last_selection = {"variant_models": variant_models, "Xva": Xva, "yva": yva,
                              "meta": meta, "origin": origin}

        for name, p in preds.items():
            m = metrics(y_mat.ravel(), p.ravel())
            all_rows.append({"origin_date": str(origin_date.date()), "split": split,
                             "origin_index": origin_index, "model": name, **m})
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
        log.info("验证原点 %s（%s）完成", origin_date.date(), split)

    by_origin = pd.DataFrame(all_rows)
    selection_by_origin = by_origin[by_origin["split"] == "selection"].reset_index(drop=True)
    test_by_origin = by_origin[by_origin["split"] == "test"].reset_index(drop=True)
    # summary / best_model 只用 selection 原点（test 不参与排名选优）
    selection_summary = (selection_by_origin
                         .groupby("model")[["MAE", "RMSE", "WAPE", "Bias", "BiasPct"]].mean()
                         .sort_values("WAPE").reset_index())
    summary = selection_summary.copy()
    best_model = selection_summary.iloc[0]["model"]

    # 损失变体对比选优（只用 selection）：selection_score = WAPE + |BiasPct|
    # 最小者胜（并列保留 ensemble）。只按 WAPE 选优的风险：绝对损失分量拉低
    # 中位数，WAPE 略优但系统性低估，对补货是直接的库存偏差，故偏差与精度
    # 同权计入。test 原点指标只报告、不参与此选择。
    variant_names = [VARIANT_MODEL_NAMES[v] for v in variants]
    loss_comparison = (selection_by_origin[selection_by_origin["model"].isin(variant_names)]
                       .groupby("model")[["MAE", "RMSE", "WAPE", "Bias", "BiasPct"]].mean()
                       .reset_index())
    loss_comparison["variant"] = loss_comparison["model"].map(
        {v: k for k, v in VARIANT_MODEL_NAMES.items()})
    loss_comparison["selection_score"] = loss_comparison["WAPE"] + loss_comparison["BiasPct"].abs()
    loss_comparison["n_origins"] = len(selection_origins)
    loss_comparison = loss_comparison.sort_values(
        ["selection_score", "variant"],
        key=lambda s: s.map({"ensemble": 0, "poisson": 1}) if s.name == "variant" else s
    ).reset_index(drop=True)
    selected_variant = str(loss_comparison.iloc[0]["variant"])
    loss_comparison["selected"] = loss_comparison["variant"] == selected_variant
    loss_comparison = loss_comparison[["variant", "model", "MAE", "RMSE", "WAPE",
                                       "Bias", "BiasPct", "selection_score",
                                       "n_origins", "selected"]]
    log.info("HGB 损失变体选优（selection %d 原点）: %s（对比见 loss_comparison）",
             len(selection_origins), selected_variant)

    detail = pd.concat(detail_frames, ignore_index=True)
    sel_detail_all = detail[detail["split"] == "selection"]
    test_detail_all = detail[detail["split"] == "test"]
    by_abc = _by_abc(sel_detail_all)
    test_by_abc = _by_abc(test_detail_all)

    # test 指标只报告：模型顺序与 selection_summary 对齐，不按 test 排名
    model_order = {m: i for i, m in enumerate(selection_summary["model"])}
    test_counts = test_detail_all.groupby("model").size()
    test_summary = test_by_origin.copy()
    test_summary["n"] = test_summary["model"].map(test_counts).astype(int)
    test_summary = (test_summary
                    .sort_values("model", key=lambda s: s.map(model_order))
                    .reset_index(drop=True)
                    [["model", "origin_date", "n", "MAE", "RMSE", "WAPE", "Bias", "BiasPct"]])

    interval_by_origin = pd.DataFrame(interval_rows)
    sel_detail = sel_detail_all[sel_detail_all["model"] == VARIANT_MODEL_NAMES[selected_variant]]
    test_detail = test_detail_all[test_detail_all["model"] == VARIANT_MODEL_NAMES[selected_variant]]
    interval_by_abc = _interval_by_abc(sel_detail, alpha)
    test_interval_by_abc = _interval_by_abc(test_detail, alpha)
    selection_interval = _interval_summary(
        sel_detail, interval_by_origin[interval_by_origin["split"] == "selection"],
        alpha, "selection", selection_dates)
    test_interval = _interval_summary(
        test_detail, interval_by_origin[interval_by_origin["split"] == "test"],
        alpha, "test", [test_date])
    test_interval["origin_date"] = test_date
    # test 校准样本数：只来自 selection 原点且实际值日期 <= test 原点
    test_interval["n_calibration"] = int(
        interval_by_origin.loc[interval_by_origin["split"] == "test", "n_calibration"].iloc[0])
    coverage_raw = selection_interval["coverage_raw"]
    coverage_cal = selection_interval["coverage_calibrated"]

    # 选中变体的样本外残差标准差（只用 selection，供库存安全库存 sigma_d）
    resid = sel_detail.assign(residual=sel_detail["actual"] - sel_detail["pred"])
    residual_sigma = (resid.groupby(["sku_id", "warehouse"])["residual"]
                      .agg(residual_sigma="std", residual_bias="mean", residual_n="size")
                      .reset_index())
    residual_sigma["residual_sigma"] = residual_sigma["residual_sigma"].fillna(0.0)

    # 校正表只由全部 selection 原点分数拟合，供 final_forecast 校准未来
    # 区间；test 分数不参与（否则未来区间的校准口径会被 test 污染，
    # 且 test 覆盖率的「纯测试」语义被破坏）。
    all_cal = pd.concat(cal_frames, ignore_index=True) if cal_frames else pd.DataFrame(
        columns=["abc", "horizon", "score", "date"])
    conformal_corrections = fit_conformal_corrections(all_cal, alpha=alpha, min_calibration=min_cal)

    # 特征重要性用最后一个 selection 原点的模型与数据，不用 test
    rep_model = last_selection["variant_models"][selected_variant]
    if selected_variant == "ensemble":
        rep_model = rep_model[0]  # 特征重要性以平方损失模型为代表
    rng = np.random.default_rng(cfg["seed"])
    idx = rng.choice(len(last_selection["Xva"]),
                     size=min(3000, len(last_selection["Xva"])), replace=False)
    perm = permutation_importance(rep_model, last_selection["Xva"][idx],
                                  last_selection["yva"][idx],
                                  n_repeats=3, random_state=cfg["seed"],
                                  scoring="neg_mean_absolute_error")
    importance = (pd.DataFrame({"feature": FEATURE_NAMES, "importance": perm.importances_mean})
                  .sort_values("importance", ascending=False).reset_index(drop=True))

    validation_protocol = {
        "protocol": "selection_then_held_out_test",
        "n_origins": len(origins),
        "n_selection_origins": len(selection_origins),
        "n_test_origins": 1,
        "selection_origins": selection_dates,
        "test_origin": test_date,
        "test_origins": [test_date],
        "selection_origin_indices": [int(o) for o in selection_origins],
        "test_origin_index": int(test_origin),
        "selection_purpose": "选优（Poisson vs ensemble、best_model）、conformal 校准、"
                             "residual_sigma、特征重要性",
        "test_purpose": "纯测试评估，只报告指标；不参与选优、conformal 校准、"
                        "residual_sigma 与特征重要性",
        "horizon": horizon,
        "conformal_alpha": alpha,
        "nominal_coverage": 1 - alpha,
        "abc_map_mode": abc_mode,
        "abc_map_note": ("legacy_dict：所有原点共用同一分层，调用方须保证口径，"
                         "全期分层即验证期泄漏"
                         if abc_mode == "legacy_dict" else
                         "按原点解析分层，调用方须保证每个原点只用该原点及以前数据计算"),
    }

    return {"summary": summary, "selection_summary": selection_summary,
            "test_summary": test_summary,
            "by_origin": by_origin, "selection_by_origin": selection_by_origin,
            "test_by_origin": test_by_origin,
            "by_abc": by_abc, "test_by_abc": test_by_abc,
            "best_model": best_model,
            "interval_coverage_p10_p90": (coverage_cal
                                          if selection_interval["n_calibrated"] else coverage_raw),
            "interval_coverage_raw": coverage_raw,
            "interval_coverage_calibrated": coverage_cal,
            "selection_interval": selection_interval,
            "test_interval": test_interval,
            "importance": importance, "detail": detail,
            "loss_comparison": loss_comparison,
            "selected_hgb_variant": selected_variant,
            "interval_by_origin": interval_by_origin,
            "interval_by_abc": interval_by_abc,
            "selection_interval_by_abc": interval_by_abc.copy(),
            "test_interval_by_abc": test_interval_by_abc,
            "conformal_corrections": conformal_corrections,
            "conformal_calibration_origins": selection_dates,
            "conformal_n_calibration": int(len(all_cal)),
            "residual_sigma": residual_sigma,
            "validation_protocol": validation_protocol,
            "selection_origins": selection_dates,
            "test_origin": test_date,
            "validation_origins": selection_dates + [test_date]}


def final_forecast(sd: SeriesData, cfg: dict, hgb_variant: str | None = None,
                   conformal_corrections: pd.DataFrame | None = None,
                   abc_map=None) -> pd.DataFrame:
    """全量训练 HGB 点预测 + P10/P90，预测未来 horizon 天。

    训练原点与未来促销代理均按可用历史自适应，不假设 n_days 下限：
    未来促销用 PROMO_PROXY_LAG（364）天前同期代理（与训练/验证样本
    特征同一口径）；历史不足 364 天时促销置 0。
    hgb_variant：rolling_validation 在 selection 原点选出的变体（None 时
    读 cfg forecast.hgb_variant，再缺省 ensemble，保持旧调用兼容）。
    conformal_corrections：rolling_validation 返回的校正表（只由 selection
    原点分数拟合，不含 test 分数；调用方不要另行用 test 分数拟合传入），
    传入则 p10/p90 为校准后区间，不传则为原始分位数区间。输出含
    interval_calibrated 列标注口径。
    abc_map：与 rolling_validation 相同的三种形态（见 _resolve_abc_map）；
    最终原点为历史最后一天，用截至最终原点的全历史分层合法。callable
    形态以 abc_map(None, 最终原点日期) 调用；{原点日期: {...}} 形态须含
    最终原点日期键；{sku_id: abc} 旧形态直接使用。缺省用 ALL 兜底行。
    """
    fc = cfg["forecast"]; horizon = fc["horizon"]
    variant = hgb_variant or fc.get("hgb_variant", "ensemble")
    max_iter, q_iter = _hgb_iters(cfg)
    origin = sd.n_days - 1
    train_origins = _train_origins(origin, horizon, fc["min_history"], fc["train_origin_step"])
    Xtr, ytr, _ = build_samples(sd, train_origins, horizon)
    future_dates = pd.date_range(sd.dates[-1] + pd.Timedelta(days=1), periods=horizon, freq="D")
    if sd.n_days >= PROMO_PROXY_LAG:
        # 目标日 n_days+h-1 的代理为其 364 天前，即下标 n_days-364+h-1
        future_promo = sd.promo[:, sd.n_days - PROMO_PROXY_LAG:
                                sd.n_days - PROMO_PROXY_LAG + horizon]
        future_disc = sd.discount[:, sd.n_days - PROMO_PROXY_LAG:
                                  sd.n_days - PROMO_PROXY_LAG + horizon]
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
        origin_abc = _resolve_abc_map(abc_map, None, sd.dates[-1])
        abc = meta["sku_id"].map(origin_abc).fillna("ALL").values
        meta["p10"], meta["p90"] = apply_conformal_corrections(
            meta["p10"].values, meta["p90"].values, abc, meta["horizon"].values,
            conformal_corrections)
    meta["interval_calibrated"] = bool(calibrated)
    meta["forecast"] = meta["forecast"].round(2)
    return meta[["date", "sku_id", "warehouse", "horizon", "promo", "forecast",
                 "p10", "p90", "interval_calibrated"]]


def select_backtest_variant(by_origin, start_date, horizon):
    """Freeze the loss using only fully realized, pre-simulation folds.

    Deployment uses its own later selection window. Exclude incomplete
    horizons even if the origin itself is strictly before the first review.
    """
    start = pd.Timestamp(start_date).normalize()
    horizon = int(horizon)
    if horizon < 1:
        raise ValueError("Expected a positive forecast horizon")
    names = {v: k for k, v in VARIANT_MODEL_NAMES.items()}
    dates = pd.to_datetime(by_origin["origin_date"]).dt.normalize()
    usable = (by_origin["split"].eq("selection") & by_origin["model"].isin(names)
              & ((dates + pd.Timedelta(days=horizon)) < start))
    folds = by_origin.loc[usable, ["model", "WAPE", "BiasPct"]].copy()
    folds["date"] = dates[usable]
    if folds.empty or not np.isfinite(folds[["WAPE", "BiasPct"]]).all().all():
        raise ValueError("No valid pre-backtest model comparison")
    if (folds.duplicated(["date", "model"]).any()
            or not folds.groupby("date").size().eq(len(names)).all()):
        raise ValueError("Each pre-backtest origin needs one result per variant")
    scores = {}
    for name, part in folds.groupby("model"):
        scores[names[name]] = float(part.WAPE.mean() + abs(part.BiasPct.mean()))
    return {
        "start_date": str(start.date()),
        "horizon": horizon,
        "selection_origins": sorted(set(folds.date.dt.strftime("%Y-%m-%d"))),
        "latest_target_date": str((folds.date.max() + pd.Timedelta(days=horizon)).date()),
        "scores": scores,
        "variant": min(scores, key=lambda v: (scores[v], v)),
    }
