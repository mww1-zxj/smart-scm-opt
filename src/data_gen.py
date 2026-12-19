"""仿真供应链数据生成（固定随机种子，可复现）。

生成逻辑（全部为仿真假设，不冒充真实企业数据）：
- 80 个 SKU x 3 个仓库 = 240 条 SKU-仓库序列，730 天（两年）日粒度，约 17.5 万行。
- 需求 = 基准量 x 趋势 x 年季节性 x 星期效应 x 促销提升 x 随机噪声
  （Gamma-Poisson 混合，近似负二项分布，刻画零售需求的过离散特征）。
- 部分 SKU 为衰退型（呆滞风险）、部分为间歇型（XYZ 的 Z 类）、部分为成长型。
- 10 家供应商，各有交期均值/波动/准时率；SKU 绑定供应商、MOQ、包装规格。
- 历史库存用简单策略模拟流转，产生在手库存、缺货与损失销量记录。
  仿真中保留真实需求 demand 字段：预测以需求为目标，避免缺货删失偏差；
  真实落地时需用销量 + 缺货标记做删失修正（见白皮书局限部分）。
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

CATEGORY_PARAMS = {
    # 类别: (基准日需求中位数, 年季节振幅, 季节峰值月, 周末效应, 价格区间)
    "休闲食品": (45, 0.25, 1, 1.25, (6, 30)),
    "饮料": (70, 0.45, 7, 1.20, (3, 15)),
    "日化用品": (30, 0.15, 11, 1.10, (10, 60)),
    "粮油调味": (25, 0.20, 1, 1.08, (8, 50)),
    "母婴用品": (20, 0.12, 6, 1.05, (30, 150)),
}
WAREHOUSE_FACTOR = {"华北仓": 1.0, "华东仓": 1.25, "华南仓": 0.85}
SKU_NAME_PARTS = {
    "休闲食品": ["坚果礼盒", "薯片组合装", "牛肉干", "海苔脆片", "果干什锦", "饼干礼包", "辣条分享装", "瓜子炒货", "巧克力", "糖果罐装", "膨化食品", "豆干零食", "山楂制品", "枣夹核桃", "鱿鱼丝", "话梅"],
    "饮料": ["无糖茶饮", "气泡水", "果汁饮料", "电解质水", "咖啡饮料", "椰子水", "酸梅汤", "功能饮料", "矿泉水整箱", "豆奶", "凉茶", "苏打水", "果味汽水", "燕麦奶", "柠檬茶", "植物蛋白饮"],
    "日化用品": ["洗衣液", "洗发水", "沐浴露", "牙膏套装", "抽纸整箱", "湿巾", "洗洁精", "护手霜", "防晒霜", "洗手液", "垃圾袋", "保鲜膜", "洁厕液", "柔顺剂", "面膜", "身体乳"],
    "粮油调味": ["花生油", "大米", "生抽酱油", "老抽", "香醋", "火锅底料", "挂面", "面粉", "白砂糖", "食盐", "蚝油", "辣椒酱", "芝麻油", "杂粮礼盒", "料酒", "鸡精"],
    "母婴用品": ["婴儿纸尿裤", "婴儿湿巾", "奶粉", "辅食泥", "婴儿洗发沐浴", "奶瓶", "婴儿洗衣液", "拉拉裤", "米粉", "婴儿面霜", "防溢乳垫", "婴儿棉柔巾", "学饮杯", "婴儿护臀膏", "孕妇奶粉", "儿童牙膏"],
}


def generate_suppliers(rng: np.random.Generator, n: int = 10) -> pd.DataFrame:
    rows = []
    for i in range(n):
        lead_mean = float(rng.uniform(3, 12))
        lead_std = float(lead_mean * rng.uniform(0.15, 0.45))
        rows.append({
            "supplier_id": f"SUP-{i + 1:02d}",
            "supplier_name": f"供应商{chr(65 + i)}（仿真）",
            "lead_time_mean": round(lead_mean, 2),
            "lead_time_std": round(lead_std, 2),
            "on_time_rate": round(float(np.clip(1 - lead_std / (lead_mean * 2.2), 0.72, 0.98)), 3),
        })
    return pd.DataFrame(rows)


def generate_skus(rng: np.random.Generator, categories: list[str], suppliers: pd.DataFrame, n_sku: int = 80) -> pd.DataFrame:
    rows = []
    per_cat = n_sku // len(categories)
    idx = 0
    for cat in categories:
        base_med, _, _, _, (p_lo, p_hi) = CATEGORY_PARAMS[cat]
        names = SKU_NAME_PARTS[cat]
        for j in range(per_cat):
            idx += 1
            price = float(np.round(rng.uniform(p_lo, p_hi), 2))
            cost = float(np.round(price * rng.uniform(0.55, 0.78), 2))
            profile = rng.choice(["stable", "growing", "declining", "intermittent"], p=[0.55, 0.18, 0.15, 0.12])
            rows.append({
                "sku_id": f"SKU-{idx:03d}",
                "sku_name": f"{names[j % len(names)]}{j // len(names) + 1 if j >= len(names) else ''}（仿真）",
                "category": cat,
                "price": price,
                "unit_cost": cost,
                "base_demand": float(base_med * rng.lognormal(0, 0.55)),
                "profile": profile,
                "trend_monthly": float({"stable": rng.normal(0, 0.005), "growing": rng.uniform(0.015, 0.04),
                                        "declining": rng.uniform(-0.045, -0.015), "intermittent": rng.normal(0, 0.01)}[profile]),
                "supplier_id": suppliers.iloc[rng.integers(len(suppliers))]["supplier_id"],
                "moq": int(rng.choice([50, 100, 200, 300, 500])),
                "pack_size": int(rng.choice([1, 6, 12, 24])),
                "shelf_life_days": int(rng.choice([90, 180, 270, 365, 540])),
            })
    return pd.DataFrame(rows)


def generate_demand(cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """返回 (sku主数据, 供应商, 日粒度需求/库存流转表)。"""
    rng = np.random.default_rng(cfg["seed"])
    d = cfg["data"]
    suppliers = generate_suppliers(rng)
    skus = generate_skus(rng, d["categories"], suppliers, d["n_sku"])
    dates = pd.date_range(d["start_date"], periods=d["n_days"], freq="D")
    sup_map = suppliers.set_index("supplier_id")

    frames = []
    for _, sku in skus.iterrows():
        _, amp, peak_month, weekend_eff, _ = CATEGORY_PARAMS[sku["category"]]
        phase = rng.uniform(-0.4, 0.4)
        for wh, wh_factor in WAREHOUSE_FACTOR.items():
            t = np.arange(d["n_days"])
            trend = (1 + sku["trend_monthly"]) ** (t / 30.0)
            seasonal = 1 + amp * np.sin(2 * np.pi * ((dates.dayofyear.values - (peak_month - 1) * 30) / 365.0) + phase)
            dow = dates.dayofweek.values
            dow_eff = np.where(dow >= 5, weekend_eff, np.where(dow == 0, 0.92, 1.0))
            # 促销：每条序列每年随机 6-10 个促销窗口（按天数缩放），3-7 天，提升 30%-90%
            promo = np.zeros(d["n_days"], dtype=int)
            discount = np.zeros(d["n_days"])
            n_promo = max(1, int(round(rng.integers(6, 11) * d["n_days"] / 365.0)))
            for _ in range(n_promo):
                start = int(rng.integers(0, max(1, d["n_days"] - 7)))
                length = int(rng.integers(3, 8))
                promo[start:start + length] = 1
                discount[start:start + length] = rng.uniform(0.1, 0.35)
            promo_eff = 1 + promo * (0.3 + discount * 1.8)
            lam = sku["base_demand"] * wh_factor * trend * seasonal * dow_eff * promo_eff
            if sku["profile"] == "intermittent":
                lam = lam * (rng.random(d["n_days"]) < 0.45) * 2.0
            # Gamma-Poisson 过离散噪声
            lam_noisy = rng.gamma(shape=6.0, scale=lam / 6.0)
            demand = rng.poisson(lam_noisy)
            frames.append(pd.DataFrame({
                "date": dates, "sku_id": sku["sku_id"], "warehouse": wh,
                "category": sku["category"], "demand": demand.astype(int),
                "promo": promo, "discount": np.round(discount, 3),
                "price": np.round(sku["price"] * (1 - discount), 2),
            }))
    sales = pd.concat(frames, ignore_index=True)
    sales = simulate_inventory(sales, skus, sup_map, rng)
    log.info("仿真数据生成: %d SKU, %d 序列, %d 行, %s ~ %s",
             len(skus), sales.groupby(['sku_id', 'warehouse']).ngroups, len(sales),
             sales['date'].min().date(), sales['date'].max().date())
    return skus, suppliers, sales


def round_up_moq_pack(qty: float, moq: int, pack_size: int) -> float:
    """订货量取整：qty<=0 不订；否则至少 MOQ 且向上取整到包装规格整数倍。"""
    if qty <= 0:
        return 0.0
    qty = max(float(qty), float(moq))
    return float(np.ceil(qty / pack_size) * pack_size)


def simulate_inventory(sales: pd.DataFrame, skus: pd.DataFrame, sup_map: pd.DataFrame,
                       rng: np.random.Generator) -> pd.DataFrame:
    """历史库存流转：简单周补货策略，产生 on_hand / sales / lost_sales / stockout。

    时序约定（pipeline 列口径）：每天先到货、再满足需求、最后下单；
    pipeline[i] 为第 i 天下单后的在途总量（含当天新单、不含当天已到货）。
    到货日超出仿真期末的订单仍计入 pipeline，不漏计。
    """
    sku_map = skus.set_index("sku_id")
    out = []
    for (sku_id, wh), g in sales.sort_values("date").groupby(["sku_id", "warehouse"], sort=False):
        sku = sku_map.loc[sku_id]
        sup = sup_map.loc[sku["supplier_id"]]
        demand = g["demand"].values.astype(float)
        n = len(demand)
        on_hand = np.zeros(n); sold = np.zeros(n); lost = np.zeros(n); inbound = np.zeros(n)
        pipeline: dict[int, float] = {}
        bulk_stock: dict[int, float] = {}
        stock = float(np.mean(demand[:30]) * 14)
        # 历史批量采购/大促备货遗留：衰退与间歇型 SKU 在后半程（约 55%/75%/92% 处）
        # 有概率大批到货，形成真实的呆滞库存场景（仿真假设，README 已声明）
        if sku["profile"] in ("declining", "intermittent"):
            for bulk_day in sorted({int(n * f) for f in (0.55, 0.75, 0.92)}):
                if bulk_day < n and rng.random() < 0.55:
                    qty_bulk = float(np.mean(demand[max(0, bulk_day - 30):bulk_day])
                                     * rng.uniform(70, 140))
                    bulk_stock[bulk_day] = bulk_stock.get(bulk_day, 0.0) + qty_bulk
        for i in range(n):
            stock += pipeline.pop(i, 0.0) + bulk_stock.pop(i, 0.0)
            sold[i] = min(demand[i], stock)
            lost[i] = demand[i] - sold[i]
            stock -= sold[i]
            on_hand[i] = stock
            if i % 7 == 6:  # 每周补货：补到 21 天均量（历史简单策略），满足 MOQ 与包装规格
                target = np.mean(demand[max(0, i - 27):i + 1]) * 21
                qty = round_up_moq_pack(target - stock - sum(pipeline.values()),
                                        int(sku["moq"]), int(sku["pack_size"]))
                if qty > 0:
                    lead = max(1, int(round(rng.normal(sup["lead_time_mean"], sup["lead_time_std"]))))
                    # 到货日可超出期末：订单仍是在途，计入 pipeline 不漏计
                    pipeline[i + lead] = pipeline.get(i + lead, 0.0) + qty
            inbound[i] = sum(pipeline.values())  # 当天下单后的在途总量
        g = g.assign(sales=sold.astype(int), lost_sales=lost.astype(int),
                     on_hand=np.round(on_hand, 1), pipeline=np.round(inbound, 1),
                     stockout=(lost > 0).astype(int))
        out.append(g)
    return pd.concat(out, ignore_index=True).sort_values(["date", "sku_id", "warehouse"]).reset_index(drop=True)
