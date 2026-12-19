"""数据质量校验：流水线每步产出先校验再落盘，校验报告写入 outputs/。"""
from __future__ import annotations

import pandas as pd


def check_sales(sales: pd.DataFrame, cfg: dict) -> dict:
    d = cfg["data"]
    expected_series = d["n_sku"] * len(d["warehouses"])
    checks = {
        "行数": int(len(sales)),
        "序列数": int(sales.groupby(["sku_id", "warehouse"]).ngroups),
        "期望序列数": expected_series,
        "天数": int(sales["date"].nunique()),
        "期望天数": d["n_days"],
        "缺失值总数": int(sales.isna().sum().sum()),
        "需求负数行": int((sales["demand"] < 0).sum()),
        "销量超过需求行": int((sales["sales"] > sales["demand"]).sum()),
        "在手库存负数行": int((sales["on_hand"] < -1e-6).sum()),
        "重复主键行": int(sales.duplicated(["date", "sku_id", "warehouse"]).sum()),
        "缺货率(序列天)": round(float(sales["stockout"].mean()), 4),
    }
    checks["通过"] = bool(checks["序列数"] == expected_series and checks["天数"] == d["n_days"]
                          and checks["缺失值总数"] == 0 and checks["需求负数行"] == 0
                          and checks["销量超过需求行"] == 0 and checks["重复主键行"] == 0)
    return checks


def check_forecast(forecast: pd.DataFrame, cfg: dict) -> dict:
    checks = {
        "预测行数": int(len(forecast)),
        "预测天数": int(forecast["date"].nunique()),
        "期望天数": cfg["forecast"]["horizon"],
        "负预测行": int((forecast["forecast"] < 0).sum()),
        "区间倒挂行(p90<p10)": int((forecast["p90"] < forecast["p10"]).sum()),
        "缺失值总数": int(forecast.isna().sum().sum()),
    }
    checks["通过"] = bool(checks["预测天数"] == cfg["forecast"]["horizon"]
                          and checks["负预测行"] == 0 and checks["区间倒挂行(p90<p10)"] == 0
                          and checks["缺失值总数"] == 0)
    return checks
