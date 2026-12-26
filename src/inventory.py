"""库存优化：ABC/XYZ 分类、安全库存、再订货点、补货建议与双向预警。

公式（需求与交期双波动，周期复核保护期口径）：
  安全库存 SS = Z x sqrt((L+R) x sigma_d^2 + mu_d^2 x sigma_L^2)
  再订货点 ROP = mu_d x L + SS（预警线，非周期复核的订货触发点）
  订至水平 S = mu_d x (L + R) + SS        （R 为复核周期，天）
  假设：周期复核下一次订货须覆盖到下个复核点下单到货为止，保护期
  为 L+R 而非仅交期 L，故需求波动项按 (L+R) 天累计（日需求近似
  独立同分布、sigma_d 为日预测残差标准差）；交期波动项仍为
  mu_d^2 x sigma_L^2（交期随机性只作用于在途订单本身）。
  旧版只按 L 天算需求波动，系统性低估 SS（评审 P2 已修正）。
  建议订货量 = max(0, S - 在手 - 在途)，向上取整到包装规格并满足 MOQ，
               且不超过保质期内可售量（mu_d x shelf_life - 库存位置）
其中 mu_d 为未来预测日均需求；sigma_d 优先用样本外预测残差标准差
（build_replenishment_plan 的 residual_sigma 参数），无残差数据时回退
近 90 天历史需求标准差，并在 sigma_source 列标注口径——历史需求波动
含季节/促销等可预测成分，会高估安全库存，残差口径更贴近预测不确定性。
L/sigma_L 为交期均值/标准差，Z 为服务水平对应的标准正态分位数。
服务水平分档：A类95% / B类90% / C类85%
（A类占价值大头、缺货代价高，给更高服务水平；C类压库存）。

缺货风险判定（考虑在途 pipeline）：
  高：库存位置（在手+在途）< 交期内预期需求 mu_d x L，在途也补不上；
  中：库存位置 < ROP，或在手 < mu_d x L 但在途可覆盖（到货前仍可能短缺）；
  低：其余。
结果按风险 高>中>低 显式排序（RISK_RANK 映射，不依赖汉字字典序）。
"""
from __future__ import annotations

from statistics import NormalDist

import numpy as np
import pandas as pd

_NORM = NormalDist()

# 风险排序显式映射：高最优先（汉字字典序 低<中<高 恰好相反，不能靠 sort_values 裸排）
RISK_RANK = {"高": 0, "中": 1, "低": 2}

SIGMA_SOURCE_RESIDUAL = "预测残差"
SIGMA_SOURCE_HISTORY = "历史需求(回退)"


def z_value(service_level: float) -> float:
    if not 0.5 < service_level < 1.0:
        raise ValueError(f"服务水平须在 (0.5, 1) 内: {service_level}")
    return _NORM.inv_cdf(service_level)


def safety_stock(mu_d: float, sigma_d: float, lead_mean: float, lead_std: float,
                 service_level: float, review_days: float = 0.0) -> float:
    """保护期 (L+R) 安全库存：SS = Z*sqrt((L+R)*sigma_d^2 + mu_d^2*sigma_L^2)。

    review_days 为复核周期 R（周期复核必填，如 7）；缺省 0 退化为
    连续复核口径（仅交期 L），仅供对照/兼容，生产调用须传 R。
    """
    var = (lead_mean + review_days) * sigma_d ** 2 + mu_d ** 2 * lead_std ** 2
    return z_value(service_level) * float(np.sqrt(max(var, 0.0)))


def reorder_point(mu_d: float, lead_mean: float, ss: float) -> float:
    return mu_d * lead_mean + ss


def order_up_to(mu_d: float, lead_mean: float, review_days: float, ss: float) -> float:
    return mu_d * (lead_mean + review_days) + ss


def round_order_qty(raw_qty: float, moq: int, pack_size: int) -> int:
    if raw_qty <= 0:
        return 0
    qty = int(np.ceil(raw_qty / pack_size) * pack_size)
    if qty < moq:
        qty = int(np.ceil(moq / pack_size) * pack_size)
    return qty


def cap_order_qty_by_shelf_life(qty: int, mu_d: float, shelf_life_days: float,
                                inventory_position: float, moq: int, pack_size: int) -> int:
    """保质期订货上限：订后库存位置不得超过保质期内可售量 mu_d x shelf_life。

    超限时向下取整到包装规格；压到 MOQ 以下则本周期不订（订 MOQ 会超保质期可售量）。
    假设在手/在途与新订货同批龄期口径粗算（无批次效期数据时的保守近似）。
    """
    if qty <= 0:
        return 0
    cap = mu_d * shelf_life_days - inventory_position
    if qty <= cap:
        return int(qty)
    capped = int(np.floor(max(cap, 0.0) / pack_size) * pack_size)
    return capped if capped >= moq else 0


def classify_abc_xyz(sales: pd.DataFrame, skus: pd.DataFrame,
                     annualize_days: float = 365.0) -> pd.DataFrame:
    """ABC 按年化需求金额（需求x成本，年化到 365 天）累计占比 70%/90%；
    XYZ 按日需求变异系数（X<0.6 稳定 / Y 0.6-0.9 波动 / Z>=0.9 间歇）。

    annual_value = 观测期需求金额 x annualize_days / 观测天数，两年数据下
    不再把两年总量误标为年金额（ABC 占比对缩放不敏感，金额口径本身要对）。
    """
    cost = skus.set_index("sku_id")["unit_cost"]
    observed_days = max(int(sales["date"].nunique()), 1)
    annual = sales.groupby("sku_id")["demand"].sum() * cost * (annualize_days / observed_days)
    annual = annual.sort_values(ascending=False)
    cum_share = annual.cumsum() / annual.sum()
    abc = pd.cut(cum_share, bins=[-0.01, 0.70, 0.90, 1.01], labels=["A", "B", "C"]).astype(str)

    # XYZ 用日需求变异系数（周聚合会平滑间歇性）；按 SKU-仓库算后取 SKU 中位数
    stats = sales.groupby(["sku_id", "warehouse"])["demand"].agg(["mean", "std"]).fillna(0)
    series_cv = (stats["std"] / stats["mean"].replace(0, np.nan)).rename("cv").reset_index()
    cv = series_cv.groupby("sku_id")["cv"].median()
    xyz = pd.cut(cv, bins=[-0.01, 0.6, 0.9, np.inf], labels=["X", "Y", "Z"]).astype(str)

    out = pd.DataFrame({"sku_id": annual.index, "annual_value": annual.values})
    out["abc"] = out["sku_id"].map(abc)
    out["xyz"] = out["sku_id"].map(xyz)
    out["daily_cv"] = out["sku_id"].map(cv).round(3)
    out["abc_xyz"] = out["abc"] + out["xyz"]
    return out


def _normalize_residual_sigma(residual_sigma) -> pd.DataFrame | None:
    """把 residual_sigma 统一成 DataFrame[sku_id, warehouse, residual_sigma]。

    接受：DataFrame（含 residual_sigma 或 sigma_residual 列）、
    {(sku_id, warehouse): 值} dict、MultiIndex(sku_id, warehouse) Series。
    """
    if residual_sigma is None:
        return None
    if isinstance(residual_sigma, dict):
        rows = [{"sku_id": k[0], "warehouse": k[1], "residual_sigma": float(v)}
                for k, v in residual_sigma.items()]
        return pd.DataFrame(rows, columns=["sku_id", "warehouse", "residual_sigma"])
    if isinstance(residual_sigma, pd.Series):
        df = residual_sigma.rename("residual_sigma").reset_index()
        df.columns = ["sku_id", "warehouse", "residual_sigma"]
        return df
    df = residual_sigma.copy()
    if "residual_sigma" not in df.columns and "sigma_residual" in df.columns:
        df = df.rename(columns={"sigma_residual": "residual_sigma"})
    missing = {"sku_id", "warehouse", "residual_sigma"} - set(df.columns)
    if missing:
        raise ValueError(f"residual_sigma 缺少列: {sorted(missing)}")
    return df[["sku_id", "warehouse", "residual_sigma"]]


def build_replenishment_plan(sales: pd.DataFrame, skus: pd.DataFrame, suppliers: pd.DataFrame,
                             forecast: pd.DataFrame, abc_xyz: pd.DataFrame, cfg: dict,
                             residual_sigma=None) -> pd.DataFrame:
    """基于未来30天预测，逐 SKU-仓库生成补货建议（带可解释理由）与双向预警。

    residual_sigma（可选）：样本外预测残差标准差，格式见 _normalize_residual_sigma；
    传入则 sigma_d 用残差口径，缺失/非正的行逐行回退历史口径并在 sigma_source 标注。
    新增列：sigma_hist（历史口径备查）、sigma_source、shelf_cap_qty（保质期可售
    上限内最多可订量）、capped_by_shelf_life（建议量是否被保质期上限压低）。
    """
    inv_cfg = cfg["inventory"]
    review = inv_cfg["review_period_days"]
    service = inv_cfg["service_level"]
    shelf_warn_ratio = float(inv_cfg.get("shelf_life_warn_ratio", 0.8))
    last_date = sales["date"].max()
    recent = sales[sales["date"] > last_date - pd.Timedelta(days=90)]
    sigma_hist = recent.groupby(["sku_id", "warehouse"])["demand"].std().rename("sigma_hist")
    recent_mean = recent.groupby(["sku_id", "warehouse"])["demand"].mean().rename("recent_mean")
    last_state = (sales.sort_values("date").groupby(["sku_id", "warehouse"]).tail(1)
                  [["sku_id", "warehouse", "on_hand", "pipeline"]])
    fc = forecast.groupby(["sku_id", "warehouse"])["forecast"].mean().rename("mu_d")
    fc_total = forecast.groupby(["sku_id", "warehouse"])["forecast"].sum().rename("forecast_30d")
    promo_days = forecast.groupby(["sku_id", "warehouse"])["promo"].sum().rename("promo_days_30d")

    df = (last_state.merge(fc, on=["sku_id", "warehouse"]).merge(fc_total, on=["sku_id", "warehouse"])
          .merge(promo_days, on=["sku_id", "warehouse"]).merge(sigma_hist, on=["sku_id", "warehouse"])
          .merge(recent_mean, on=["sku_id", "warehouse"])
          .merge(skus[["sku_id", "sku_name", "category", "unit_cost", "supplier_id", "moq", "pack_size", "shelf_life_days"]], on="sku_id")
          .merge(suppliers, on="supplier_id")
          .merge(abc_xyz[["sku_id", "abc", "xyz", "abc_xyz"]], on="sku_id"))
    res = _normalize_residual_sigma(residual_sigma)
    if res is not None:
        df = df.merge(res, on=["sku_id", "warehouse"], how="left")
    else:
        df["residual_sigma"] = np.nan
    use_residual = df["residual_sigma"].notna() & (df["residual_sigma"] > 0)
    df["sigma_d"] = np.where(use_residual, df["residual_sigma"], df["sigma_hist"].fillna(0.0))
    df["sigma_source"] = np.where(use_residual, SIGMA_SOURCE_RESIDUAL, SIGMA_SOURCE_HISTORY)

    df["service_level"] = df["abc"].map(service)
    df["safety_stock"] = [safety_stock(r.mu_d, r.sigma_d, r.lead_time_mean, r.lead_time_std,
                                       r.service_level, review_days=review)
                          for r in df.itertuples()]
    df["rop"] = reorder_point(df["mu_d"], df["lead_time_mean"], df["safety_stock"])
    df["order_up_to"] = order_up_to(df["mu_d"], df["lead_time_mean"], review, df["safety_stock"])
    df["inventory_position"] = df["on_hand"] + df["pipeline"]
    raw_qty = [round_order_qty(r.order_up_to - r.inventory_position, r.moq, r.pack_size)
               for r in df.itertuples()]
    df["shelf_cap_qty"] = np.maximum(df["mu_d"] * df["shelf_life_days"] - df["inventory_position"], 0.0)
    df["suggested_qty"] = [cap_order_qty_by_shelf_life(q, r.mu_d, r.shelf_life_days,
                                                       r.inventory_position, r.moq, r.pack_size)
                           for q, r in zip(raw_qty, df.itertuples())]
    df["capped_by_shelf_life"] = df["suggested_qty"] < pd.Series(raw_qty, index=df.index)
    df["cover_days"] = df["on_hand"] / df["mu_d"].replace(0, np.nan)
    df["stock_value"] = df["on_hand"] * df["unit_cost"]

    def risk(r) -> str:
        lead_demand = r.mu_d * r.lead_time_mean
        if r.inventory_position < lead_demand:  # 在手+在途都不够交期内需求
            return "高"
        if r.inventory_position < r.rop or r.on_hand < lead_demand:
            return "中"  # 在途可覆盖但到货前在手不足，或低于含安全库存的再订货点
        return "低"

    def warning(r) -> str:
        tags = []
        if np.isfinite(r.cover_days) and r.cover_days > r.shelf_life_days:
            tags.append("临期预警")  # 按当前需求售完前已超过保质期
        elif np.isfinite(r.cover_days) and r.cover_days > shelf_warn_ratio * r.shelf_life_days:
            tags.append("保质期关注")
        if r.cover_days > inv_cfg["obsolete_cover_days"]:
            tags.append("呆滞预警")
        if r.stockout_risk == "高":
            tags.append("缺货预警")
        if r.xyz == "Z" and r.cover_days > 45:
            tags.append("间歇需求高库存")
        return "；".join(tags) if tags else "正常"

    def reason(r) -> str:
        parts = [f"{r.abc}类服务水平{int(r.service_level * 100)}%，安全库存{round(r.safety_stock)}件"
                 f"（sigma口径：{r.sigma_source}）",
                 f"交期{r.lead_time_mean:.1f}±{r.lead_time_std:.1f}天（准时率{r.on_time_rate:.0%}）",
                 f"在手{round(r.on_hand)}件可售{round(r.cover_days) if np.isfinite(r.cover_days) else '∞'}天"]
        if r.pipeline > 0:
            parts.append(f"在途{round(r.pipeline)}件，库存位置{round(r.inventory_position)}件")
        if np.isfinite(r.cover_days) and r.cover_days > r.shelf_life_days:
            parts.append(f"覆盖天数超过保质期{r.shelf_life_days}天，临期风险")
        if r.promo_days_30d > 0:
            parts.append(f"未来30天按去年同期代理预计{int(r.promo_days_30d)}天促销"
                         "（代理口径，非已知促销计划）")
        if r.suggested_qty > 0:
            parts.append(f"库存位置低于订至水平，建议订{r.suggested_qty}件")
            if r.capped_by_shelf_life:
                parts.append("建议量已按保质期可售量封顶")
        elif r.capped_by_shelf_life:
            parts.append("保质期可售量不足MOQ，本周期不订货")
        elif r.cover_days > inv_cfg["obsolete_cover_days"]:
            parts.append("库存覆盖过高，建议暂停订货并促销清仓")
        else:
            parts.append("库存位置充足，本周期不订货")
        return "；".join(parts)

    df["stockout_risk"] = df.apply(risk, axis=1)
    df["warning"] = df.apply(warning, axis=1)
    df["reason"] = df.apply(reason, axis=1)
    numeric = df.select_dtypes(include=[float]).columns
    df[numeric] = df[numeric].round(2)
    df["_risk_rank"] = df["stockout_risk"].map(RISK_RANK)
    return (df.sort_values(["_risk_rank", "suggested_qty"], ascending=[True, False])
            .drop(columns="_risk_rank").reset_index(drop=True))
