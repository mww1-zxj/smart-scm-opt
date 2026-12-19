"""Streamlit 交互看板（可选）：streamlit run app.py

数据来自流水线产物 outputs/。未装 streamlit 时请直接打开 dashboard.html（免安装）。
全部为仿真数据。
"""
import json
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title="智能供应链计划系统（仿真）", layout="wide")
st.title("智能供应链计划系统")
st.caption("销量预测 → 安全库存优化 → 大模型补货归因 ｜ 全部为仿真数据，不代表任何真实企业")

metrics = json.loads((ROOT / "outputs" / "metrics.json").read_text(encoding="utf-8"))
plan = pd.read_csv(ROOT / "outputs" / "replenishment_plan.csv")
forecast = pd.read_csv(ROOT / "outputs" / "forecast_30d.csv", parse_dates=["date"])

c1, c2, c3, c4 = st.columns(4)
c1.metric("选优集最优 WAPE（前4原点）", f"{metrics['best_wape'] * 100:.1f}%", metrics["best_model"])
c2.metric("P10–P90 校准覆盖率（选优集）", f"{metrics['interval_coverage'] * 100:.0f}%")
c3.metric("高缺货风险", f"{metrics['high_risk_count']} 条")
c4.metric("呆滞预警", f"{metrics['obsolete_count']} 条")

tab1, tab2, tab3 = st.tabs(["预测", "预警与补货", "模型对比"])
with tab1:
    keys = (forecast["sku_id"] + " · " + forecast["warehouse"]).unique()
    sel = st.selectbox("选择 SKU-仓库", keys)
    sku, wh = sel.split(" · ")
    f = forecast[(forecast.sku_id == sku) & (forecast.warehouse == wh)].set_index("date")
    st.line_chart(f[["forecast", "p10", "p90"]])
with tab2:
    wh_sel = st.multiselect("仓库", sorted(plan.warehouse.unique()), default=sorted(plan.warehouse.unique()))
    risk_sel = st.multiselect("缺货风险", ["高", "中", "低"], default=["高", "中", "低"])
    view = plan[plan.warehouse.isin(wh_sel) & plan.stockout_risk.isin(risk_sel)]
    st.dataframe(view[["sku_id", "sku_name", "warehouse", "abc_xyz", "mu_d", "on_hand",
                       "cover_days", "safety_stock", "rop", "suggested_qty",
                       "stockout_risk", "warning", "reason"]], use_container_width=True)
with tab3:
    st.dataframe(pd.DataFrame(metrics["model_summary"]), use_container_width=True)
    st.caption("前 4 个滚动原点选优/校准，第 5 个原点为纯测试集；训练目标日严格不晚于原点，无时间泄漏。")
