"""策略回测 + 蒙特卡洛多情景仿真（全部为仿真回测，非真实经营结果）。

对比两种补货策略，在最后120天真实（仿真）需求序列上滚动模拟：
  - 优化策略：周复核、订至水平 S = mu(L+R)+SS，SS 按 ABC 服务水平分档，
    mu/sigma 只用复核时点之前的历史估计（无未来信息泄漏）。
  - 固定策略：周复核、固定订至 21 天均量，不分 ABC、无安全库存概念。
情景：基准 / 需求+20% / 交期延迟（均值+50%）/ 促销 surge（促销日需求+40%）。
每情景蒙特卡洛重复（需求泊松重抽 + 交期随机），两策略同种子配对比较。
指标：满足率（服务水平）、缺货序列天数、平均库存金额、周转天数、
呆滞金额占比（期末覆盖>90天的库存金额占比）、损失销量、订货次数。
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from .inventory import z_value
from .models import SeriesData

log = logging.getLogger(__name__)

SCENARIOS = {
    "基准": {"demand_mult": 1.0, "lead_mult": 1.0, "promo_mult": 1.0},
    "需求+20%": {"demand_mult": 1.2, "lead_mult": 1.0, "promo_mult": 1.0},
    "交期延迟+50%": {"demand_mult": 1.0, "lead_mult": 1.5, "promo_mult": 1.0},
    "促销surge": {"demand_mult": 1.0, "lead_mult": 1.0, "promo_mult": 1.4},
}


def _simulate(sd: SeriesData, meta: pd.DataFrame, cfg: dict, scenario: dict,
              policy: str, rng: np.random.Generator,
              initial_stock: np.ndarray | None = None) -> dict[str, float]:
    days = cfg["inventory"]["backtest_days"]
    review = cfg["inventory"]["review_period_days"]
    start = sd.n_days - days
    base_demand = sd.demand[:, start:] * scenario["demand_mult"]
    base_demand = base_demand * np.where(sd.promo[:, start:] > 0, scenario["promo_mult"], 1.0)
    demand = rng.poisson(np.maximum(base_demand, 0)).astype(float)
    lead_mean = meta["lead_time_mean"].values * scenario["lead_mult"]
    lead_std = meta["lead_time_std"].values * scenario["lead_mult"]
    cost = meta["unit_cost"].values
    moq = meta["moq"].values.astype(float); pack = meta["pack_size"].values.astype(float)
    z = np.array([z_value(cfg["inventory"]["service_level"][a]) for a in meta["abc"]])

    mu0 = sd.demand[:, start - 90:start].mean(1)
    stock = initial_stock.copy() if initial_stock is not None else mu0 * 14
    pipeline: dict[int, np.ndarray] = {}
    sold_total = lost_total = stockout_days = orders = 0.0
    inv_value_sum = 0.0
    sold_value_total = 0.0
    obsolete_value_sum = 0.0
    for t in range(days):
        stock = stock + pipeline.pop(t, 0.0)
        d = demand[:, t]
        sold = np.minimum(d, stock)
        lost = d - sold
        stock -= sold
        sold_total += sold.sum(); lost_total += lost.sum()
        sold_value_total += float((sold * cost).sum())
        stockout_days += int((lost > 0).sum())
        inv_value_sum += float((stock * cost).sum())
        mu_now = sd.demand[:, max(0, start + t - 90):start + t].mean(1) if t > 0 else mu0
        obsolete_value_sum += float((stock * cost)[stock > 90 * np.maximum(mu_now, 1e-6)].sum())
        if t % review == 0 and t + review < days:
            hist = sd.demand[:, max(0, start + t - 90):start + t]
            mu = hist.mean(1); sigma = hist.std(1)
            in_pipeline = sum(pipeline.values()) if pipeline else 0.0
            position = stock + in_pipeline
            if policy == "优化策略":
                ss = z * np.sqrt(lead_mean * sigma ** 2 + mu ** 2 * lead_std ** 2)
                target = mu * (lead_mean + review) + ss
            else:
                target = mu * 21
            raw = np.maximum(target - position, 0)
            qty = np.ceil(raw / pack) * pack
            qty = np.where((qty > 0) & (qty < moq), np.ceil(moq / pack) * pack, qty)
            orders += int((qty > 0).sum())
            leads = np.clip(np.round(rng.normal(lead_mean, lead_std)), 1, 60).astype(int)
            for lead in np.unique(leads[qty > 0]):
                arrive = t + int(lead)
                if arrive < days:
                    add = np.where((leads == lead) & (qty > 0), qty, 0.0)
                    pipeline[arrive] = pipeline.get(arrive, 0.0) + add
    avg_inv_value = inv_value_sum / days
    daily_cogs = sold_value_total / days if sold_value_total > 0 else np.nan
    # 周转天数 = 平均库存金额 / 日均出库金额（出库按单位成本计）
    # 呆滞金额占比：回测期内日均呆滞库存金额（覆盖>90天）/ 日均库存金额
    obsolete_share = float((obsolete_value_sum / days) / max(avg_inv_value, 1e-6))
    return {"满足率": float(sold_total / max(sold_total + lost_total, 1e-6)),
            "缺货序列天数": float(stockout_days),
            "平均库存金额": float(avg_inv_value),
            "周转天数": float(avg_inv_value / daily_cogs) if daily_cogs else np.nan,
            "呆滞金额占比": obsolete_share,
            "损失销量": float(lost_total),
            "订货次数": float(orders)}


def run_backtest(sd: SeriesData, skus: pd.DataFrame, suppliers: pd.DataFrame,
                 abc_xyz: pd.DataFrame, cfg: dict,
                 sales: pd.DataFrame | None = None) -> pd.DataFrame:
    meta = (sd.series.merge(skus[["sku_id", "unit_cost", "supplier_id", "moq", "pack_size"]], on="sku_id")
            .merge(suppliers, on="supplier_id")
            .merge(abc_xyz[["sku_id", "abc", "annual_value"]], on="sku_id"))
    assert len(meta) == len(sd.series)
    rows = []
    reps = cfg["inventory"]["monte_carlo_reps"]
    initial_stock = None
    if sales is not None:
        start_date = sd.dates[sd.n_days - cfg["inventory"]["backtest_days"]]
        snap = (sales[sales["date"] < start_date].sort_values("date")
                .groupby(["sku_id", "warehouse"]).tail(1)
                .set_index(["sku_id", "warehouse"])["on_hand"])
        initial_stock = np.array([snap.loc[(r.sku_id, r.warehouse)] for r in sd.series.itertuples()],
                                 dtype=float)
    for scen_name, scen in SCENARIOS.items():
        for policy in ["优化策略", "固定策略"]:
            for rep in range(reps):
                rng = np.random.default_rng(cfg["seed"] + rep)  # 两策略同种子配对
                m = _simulate(sd, meta, cfg, scen, policy, rng, initial_stock)
                rows.append({"情景": scen_name, "策略": policy, "rep": rep, **m})
        log.info("回测情景 %s 完成（%d reps）", scen_name, reps)
    detail = pd.DataFrame(rows)
    summary = (detail.groupby(["情景", "策略"])
               [["满足率", "缺货序列天数", "平均库存金额", "周转天数", "呆滞金额占比", "损失销量", "订货次数"]]
               .mean().round(4).reset_index())
    return summary
