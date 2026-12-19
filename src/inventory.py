"""库存优化：ABC/XYZ 分类、安全库存、再订货点、补货建议与双向预警。

公式（需求与交期双波动）：
  安全库存 SS = Z x sqrt(L x sigma_d^2 + mu_d^2 x sigma_L^2)
  再订货点 ROP = mu_d x L + SS
  订至水平 S = mu_d x (L + R) + SS        （R 为复核周期，天）
  建议订货量 = max(0, S - 在手 - 在途)，向上取整到包装规格并满足 MOQ
其中 mu_d/sigma_d 为日需求均值/标准差，L/sigma_L 为交期均值/标准差，
Z 为服务水平对应的标准正态分位数。服务水平分档：A类95% / B类90% / C类85%
（A类占价值大头、缺货代价高，给更高服务水平；C类压库存）。
"""
from __future__ import annotations

from statistics import NormalDist

import numpy as np
import pandas as pd

_NORM = NormalDist()


def z_value(service_level: float) -> float:
    if not 0.5 < service_level < 1.0:
        raise ValueError(f"服务水平须在 (0.5, 1) 内: {service_level}")
    return _NORM.inv_cdf(service_level)


def safety_stock(mu_d: float, sigma_d: float, lead_mean: float, lead_std: float,
                 service_level: float) -> float:
    var = lead_mean * sigma_d ** 2 + mu_d ** 2 * lead_std ** 2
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


def classify_abc_xyz(sales: pd.DataFrame, skus: pd.DataFrame) -> pd.DataFrame:
    """ABC 按年需求金额（需求x成本）累计占比 70%/90%；XYZ 按日需求变异系数（X<0.6 稳定 / Y 0.6-0.9 波动 / Z>=0.9 间歇）。"""
    cost = skus.set_index("sku_id")["unit_cost"]
    annual = sales.groupby("sku_id")["demand"].sum() * cost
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


def build_replenishment_plan(sales: pd.DataFrame, skus: pd.DataFrame, suppliers: pd.DataFrame,
                             forecast: pd.DataFrame, abc_xyz: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """基于未来30天预测，逐 SKU-仓库生成补货建议（带可解释理由）与双向预警。"""
    inv_cfg = cfg["inventory"]
    review = inv_cfg["review_period_days"]
    service = inv_cfg["service_level"]
    last_date = sales["date"].max()
    recent = sales[sales["date"] > last_date - pd.Timedelta(days=90)]
    sigma_d = recent.groupby(["sku_id", "warehouse"])["demand"].std().rename("sigma_d")
    recent_mean = recent.groupby(["sku_id", "warehouse"])["demand"].mean().rename("recent_mean")
    last_state = (sales.sort_values("date").groupby(["sku_id", "warehouse"]).tail(1)
                  [["sku_id", "warehouse", "on_hand", "pipeline"]])
    fc = forecast.groupby(["sku_id", "warehouse"])["forecast"].mean().rename("mu_d")
    fc_total = forecast.groupby(["sku_id", "warehouse"])["forecast"].sum().rename("forecast_30d")
    promo_days = forecast.groupby(["sku_id", "warehouse"])["promo"].sum().rename("promo_days_30d")

    df = (last_state.merge(fc, on=["sku_id", "warehouse"]).merge(fc_total, on=["sku_id", "warehouse"])
          .merge(promo_days, on=["sku_id", "warehouse"]).merge(sigma_d, on=["sku_id", "warehouse"])
          .merge(recent_mean, on=["sku_id", "warehouse"])
          .merge(skus[["sku_id", "sku_name", "category", "unit_cost", "supplier_id", "moq", "pack_size", "shelf_life_days"]], on="sku_id")
          .merge(suppliers, on="supplier_id")
          .merge(abc_xyz[["sku_id", "abc", "xyz", "abc_xyz"]], on="sku_id"))
    df["service_level"] = df["abc"].map(service)
    df["safety_stock"] = [safety_stock(r.mu_d, r.sigma_d, r.lead_time_mean, r.lead_time_std, r.service_level)
                          for r in df.itertuples()]
    df["rop"] = reorder_point(df["mu_d"], df["lead_time_mean"], df["safety_stock"])
    df["order_up_to"] = order_up_to(df["mu_d"], df["lead_time_mean"], review, df["safety_stock"])
    df["inventory_position"] = df["on_hand"] + df["pipeline"]
    df["suggested_qty"] = [round_order_qty(r.order_up_to - r.inventory_position, r.moq, r.pack_size)
                           for r in df.itertuples()]
    df["cover_days"] = df["on_hand"] / df["mu_d"].replace(0, np.nan)
    df["stock_value"] = df["on_hand"] * df["unit_cost"]

    def risk(r) -> str:
        if r.on_hand < r.mu_d * r.lead_time_mean:
            return "高"
        if r.inventory_position < r.rop:
            return "中"
        return "低"

    def warning(r) -> str:
        tags = []
        if r.cover_days > inv_cfg["obsolete_cover_days"]:
            tags.append("呆滞预警")
        if r.stockout_risk == "高":
            tags.append("缺货预警")
        if r.xyz == "Z" and r.cover_days > 45:
            tags.append("间歇需求高库存")
        return "；".join(tags) if tags else "正常"

    def reason(r) -> str:
        parts = [f"{r.abc}类服务水平{int(r.service_level * 100)}%，安全库存{round(r.safety_stock)}件",
                 f"交期{r.lead_time_mean:.1f}±{r.lead_time_std:.1f}天（准时率{r.on_time_rate:.0%}）",
                 f"在手{round(r.on_hand)}件可售{round(r.cover_days) if np.isfinite(r.cover_days) else '∞'}天"]
        if r.promo_days_30d > 0:
            parts.append(f"未来30天有{int(r.promo_days_30d)}天促销，预测已含促销提升")
        if r.suggested_qty > 0:
            parts.append(f"库存位置低于订至水平，建议订{r.suggested_qty}件")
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
    return df.sort_values(["stockout_risk", "suggested_qty"], ascending=[True, False]).reset_index(drop=True)
