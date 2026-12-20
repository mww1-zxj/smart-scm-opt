"""静态 HTML 看板生成：无外部依赖、无 CDN，双击 dashboard.html 即可演示。

五区：总览 / 预测 / 预警 / 补货 / AI归因（模板示例）。筛选器（仓库/品类/ABC/搜索）
与 SKU 预测曲线切换均为原生 JS，数据由流水线导出内嵌。
"""
from __future__ import annotations

import json
import math

import pandas as pd


def build_dashboard(metrics: dict, plan: pd.DataFrame, forecast: pd.DataFrame,
                    sales: pd.DataFrame, attributions: list[dict]) -> str:
    # 每条序列历史最近90天总需求（用于曲线）+ 未来30天预测
    hist = (sales.groupby(["sku_id", "warehouse", "date"])["demand"].sum().reset_index())
    top_series = (plan.sort_values("annual_value" if "annual_value" in plan else "stock_value",
                                  ascending=False).head(40)[["sku_id", "warehouse"]])
    series_data = {}
    for r in top_series.itertuples():
        key = f"{r.sku_id}|{r.warehouse}"
        h = hist[(hist.sku_id == r.sku_id) & (hist.warehouse == r.warehouse)].tail(90)
        f = forecast[(forecast.sku_id == r.sku_id) & (forecast.warehouse == r.warehouse)]
        series_data[key] = {
            "hist_dates": [str(d.date()) for d in h["date"]], "hist": h["demand"].tolist(),
            "fc_dates": [str(d.date()) for d in f["date"]],
            "fc": [round(float(x), 1) for x in f["forecast"]],
            "p10": [round(float(x), 1) for x in f["p10"]],
            "p90": [round(float(x), 1) for x in f["p90"]],
        }
    plan_cols = ["sku_id", "sku_name", "category", "warehouse", "abc_xyz", "mu_d", "on_hand",
                 "cover_days", "safety_stock", "rop", "suggested_qty", "stockout_risk",
                 "warning", "stock_value", "reason"]
    payload = {"metrics": metrics, "plan": plan[plan_cols].to_dict("records"),
               "series": series_data, "attributions": attributions}
    data_json = json.dumps(_sanitize(payload), ensure_ascii=False, allow_nan=False)
    return _TEMPLATE.replace("__DATA_JSON__", data_json)


def _sanitize(obj):
    """NaN/Inf -> None，保证内嵌 JSON 合法（mu_d=0 时 cover_days 可能为 NaN）。"""
    if isinstance(obj, dict):
        return {k: _sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize(v) for v in obj]
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


_TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>智能供应链计划系统 · 演示看板（仿真数据）</title>
<style>
:root{--bg:#0f172a;--card:#1e293b;--ink:#e2e8f0;--mut:#94a3b8;--acc:#38bdf8;--ok:#34d399;--warn:#fbbf24;--bad:#f87171}
*{box-sizing:border-box}body{margin:0;font-family:"PingFang SC","Microsoft YaHei",sans-serif;background:var(--bg);color:var(--ink)}
header{padding:22px 28px 8px}h1{margin:0;font-size:24px}.sub{color:var(--mut);font-size:13px;margin-top:6px}
nav{display:flex;gap:8px;padding:14px 28px;flex-wrap:wrap}
nav button{background:var(--card);color:var(--ink);border:1px solid #334155;border-radius:999px;padding:7px 16px;cursor:pointer;font-size:14px}
nav button.on{background:var(--acc);color:#082f49;font-weight:700}
main{padding:0 28px 36px}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:14px}
.card{background:var(--card);border:1px solid #334155;border-radius:14px;padding:16px}
.kpi{font-size:28px;font-weight:800;color:var(--acc)}.lab{color:var(--mut);font-size:13px;margin-top:4px}
table{width:100%;border-collapse:collapse;font-size:13px}th,td{padding:7px 8px;border-bottom:1px solid #334155;text-align:left}
th{color:var(--mut)}select,input{background:#0b1220;color:var(--ink);border:1px solid #334155;border-radius:8px;padding:7px 10px}
.filters{display:flex;gap:10px;flex-wrap:wrap;margin:14px 0}.tag{padding:2px 8px;border-radius:999px;font-size:12px}
.hi{background:#7f1d1d;color:#fecaca}.mid{background:#713f12;color:#fde68a}.lo{background:#064e3b;color:#a7f3d0}
section{display:none}section.on{display:block}canvas{width:100%;height:340px;background:#0b1220;border-radius:12px}
.note{color:var(--mut);font-size:12px;line-height:1.7}.attr{border-left:3px solid var(--acc);padding:10px 14px;margin:12px 0;background:#16213a;border-radius:0 10px 10px 0;font-size:14px;line-height:1.8}
</style></head><body>
<header><h1>智能供应链计划系统</h1>
<div class="sub">销量预测 → 安全库存优化 → 大模型补货归因 ｜ 全部为仿真数据，不代表任何真实企业 ｜ 数据截至 <span id="asof"></span></div></header>
<nav>
<button data-t="overview" class="on">总览</button><button data-t="forecast">预测</button>
<button data-t="warning">预警</button><button data-t="replenish">补货</button><button data-t="ai">AI归因</button>
</nav>
<main>
<section id="overview" class="on"><div class="grid" id="kpis"></div>
<div class="card" style="margin-top:14px"><h3>模型对比（前4原点选优均值；第5原点为纯测试集，WAPE越小越好）</h3><div id="modelTable"></div>
<p class="note" id="btNote"></p></div></section>

<section id="forecast"><div class="filters"><select id="seriesSel"></select></div>
<canvas id="chart" width="1100" height="340"></canvas>
<p class="note">蓝线：历史90天日需求；橙线：未来30天预测（梯度提升HGB）；阴影：P10–P90预测区间。仅展示金额Top40序列。</p></section>

<section id="warning"><div class="filters">
<select id="wWh"><option value="">全部仓库</option></select>
<select id="wCat"><option value="">全部品类</option></select>
<select id="wAbc"><option value="">全部ABC</option><option>A</option><option>B</option><option>C</option></select>
<input id="wQ" placeholder="搜索SKU/名称"></div><div class="card"><div id="warnTable"></div></div></section>

<section id="replenish"><div class="filters">
<select id="rWh"><option value="">全部仓库</option></select>
<select id="rRisk"><option value="">全部风险</option><option>高</option><option>中</option><option>低</option></select>
<input id="rQ" placeholder="搜索SKU/名称"></div><div class="card"><div id="repTable"></div></div>
<p class="note">补货建议含可解释理由：服务水平分档（A95%/B90%/C85%）、安全库存、交期波动、促销计划。</p></section>

<section id="ai"><p class="note">归因示例由流水线自动注入：含微调模型生成（标注来源）与规则模板回退示例；模型输出经规则校验器拦截不一致数字。</p><div id="attrs"></div></section>
</main>
<script>
const D=__DATA_JSON__, M=D.metrics;
const esc=v=>String(v??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const num=(v,d=0)=>v==null||isNaN(v)?'—':Number(v).toFixed(d);
document.getElementById('asof').textContent=M.as_of;
document.querySelectorAll('nav button').forEach(b=>b.onclick=()=>{
 document.querySelectorAll('nav button').forEach(x=>x.classList.remove('on'));b.classList.add('on');
 document.querySelectorAll('section').forEach(s=>s.classList.remove('on'));
 document.getElementById(b.dataset.t).classList.add('on');});
const dep=(M.loss_comparison||[]).find(r=>r.selected);
const depModel=dep?dep.model:M.best_model;
const depWape=dep?dep.WAPE:M.best_wape;
const depLabel=dep&&dep.model!==M.best_model
 ?`部署变体 ${dep.model} WAPE（选优集；最低WAPE ${(M.best_wape*100).toFixed(1)}%）`
 :`选优集最优 ${M.best_model} WAPE（前4原点）`;
const kpis=[[M.n_sku+' SKU × '+M.n_warehouse+'仓','仿真序列 '+M.n_series+' 条 · '+M.n_days+' 天'],
 [(depWape*100).toFixed(1)+'%',depLabel],
 [(M.interval_coverage*100).toFixed(0)+'%','P10–P90 校准覆盖率（选优集）'],
 [M.high_risk_count+' 条','高缺货风险 SKU-仓库'],
 [M.obsolete_count+' 条','呆滞预警（覆盖>90天）'],
 ['¥'+Math.round(M.suggested_order_value).toLocaleString(),'本周期建议订货金额（仿真）']];
document.getElementById('kpis').innerHTML=kpis.map(k=>`<div class="card"><div class="kpi">${esc(k[0])}</div><div class="lab">${esc(k[1])}</div></div>`).join('');
const hasBiasPct=M.model_summary.some(r=>r.BiasPct!=null);
document.getElementById('modelTable').innerHTML='<table><tr><th>模型</th><th>MAE</th><th>RMSE</th><th>WAPE</th><th>Bias</th>'+(hasBiasPct?'<th>BiasPct</th>':'')+'</tr>'+
 M.model_summary.map(r=>`<tr><td>${esc(r.model)}${r.model===depModel?' <span class="tag lo">部署</span>':''}</td><td>${r.MAE.toFixed(2)}</td><td>${r.RMSE.toFixed(2)}</td><td>${(r.WAPE*100).toFixed(1)}%</td><td>${r.Bias.toFixed(2)}</td>${hasBiasPct?`<td>${r.BiasPct!=null?(r.BiasPct*100).toFixed(2)+'%':'—'}</td>`:''}</tr>`).join('')+'</table>';
const bt=M.backtest_base;
document.getElementById('btNote').textContent=`仿真回测（基准情景，蒙特卡洛${M.mc_reps}次均值）：HGB策略满足率${(bt.opt_fill*100).toFixed(1)}%（A类${(bt.opt_fill_a*100).toFixed(1)}%、金额加权${(bt.opt_fill_value*100).toFixed(1)}%）、平均库存¥${Math.round(bt.opt_inv).toLocaleString()}；历史均值策略满足率${(bt.hist_fill*100).toFixed(1)}%（A类${(bt.hist_fill_a*100).toFixed(1)}%、金额加权${(bt.hist_fill_value*100).toFixed(1)}%）、平均库存¥${Math.round(bt.hist_inv).toLocaleString()}；固定策略满足率${(bt.fix_fill*100).toFixed(1)}%、平均库存¥${Math.round(bt.fix_inv).toLocaleString()}。`;
const sel=document.getElementById('seriesSel');
Object.keys(D.series).forEach(k=>{const o=document.createElement('option');o.value=k;o.textContent=k.replace('|',' · ');sel.appendChild(o);});
function draw(key){const s=D.series[key],cv=document.getElementById('chart'),ctx=cv.getContext('2d');
 const W=cv.width,H=cv.height,pad=36;ctx.clearRect(0,0,W,H);
 const all=s.hist.concat(s.p90),mx=Math.max(...all)*1.1,n=s.hist.length+s.fc.length;
 const X=i=>pad+i*(W-2*pad)/(n-1),Y=v=>H-pad-v/mx*(H-2*pad);
 ctx.strokeStyle='#334155';ctx.beginPath();ctx.moveTo(pad,pad);ctx.lineTo(pad,H-pad);ctx.lineTo(W-pad,H-pad);ctx.stroke();
 ctx.fillStyle='rgba(251,191,36,.18)';ctx.beginPath();
 s.p90.forEach((v,i)=>i?ctx.lineTo(X(s.hist.length+i),Y(v)):ctx.moveTo(X(s.hist.length),Y(v)));
 [...s.p10].reverse().forEach((v,i)=>ctx.lineTo(X(n-1-i),Y(v)));ctx.closePath();ctx.fill();
 const line=(arr,off,color)=>{ctx.strokeStyle=color;ctx.lineWidth=2;ctx.beginPath();
  arr.forEach((v,i)=>i?ctx.lineTo(X(off+i),Y(v)):ctx.moveTo(X(off),Y(v)));ctx.stroke();};
 line(s.hist,0,'#38bdf8');line(s.fc,s.hist.length,'#fbbf24');
 ctx.fillStyle='#94a3b8';ctx.font='12px sans-serif';
 ctx.fillText(s.hist_dates[0],pad,H-10);ctx.fillText(s.fc_dates[s.fc_dates.length-1],W-pad-70,H-10);
 ctx.fillText('峰值 '+Math.round(mx),pad,20);}
sel.onchange=()=>draw(sel.value);draw(sel.value);
const whs=[...new Set(D.plan.map(r=>r.warehouse))],cats=[...new Set(D.plan.map(r=>r.category))];
[['wWh',whs],['rWh',whs],['wCat',cats]].forEach(([id,vals])=>{const e=document.getElementById(id);
 vals.forEach(v=>{const o=document.createElement('option');o.value=v;o.textContent=v;e.appendChild(o);});});
const riskTag=r=>`<span class="tag ${r==='高'?'hi':r==='中'?'mid':'lo'}">${r}风险</span>`;
function renderWarn(){const wh=wWh.value,cat=wCat.value,abc=wAbc.value,q=wQ.value.trim();
 const rows=D.plan.filter(r=>(!wh||r.warehouse===wh)&&(!cat||r.category===cat)&&(!abc||r.abc_xyz[0]===abc)
  &&(!q||r.sku_id.includes(q)||r.sku_name.includes(q))&&r.warning!=='正常').slice(0,60);
 warnTable.innerHTML='<table><tr><th>SKU</th><th>仓库</th><th>分类</th><th>在手</th><th>覆盖天数</th><th>预警</th><th>风险</th></tr>'+
  rows.map(r=>`<tr><td>${esc(r.sku_id)} ${esc(r.sku_name)}</td><td>${esc(r.warehouse)}</td><td>${esc(r.abc_xyz)}</td><td>${Math.round(r.on_hand)}</td><td>${num(r.cover_days)}</td><td>${esc(r.warning)}</td><td>${riskTag(r.stockout_risk)}</td></tr>`).join('')+'</table>'
  +`<p class="note">共 ${rows.length} 条（最多显示60条）</p>`;}
function renderRep(){const wh=rWh.value,risk=rRisk.value,q=rQ.value.trim();
 const rows=D.plan.filter(r=>(!wh||r.warehouse===wh)&&(!risk||r.stockout_risk===risk)
  &&(!q||r.sku_id.includes(q)||r.sku_name.includes(q))).slice(0,60);
 repTable.innerHTML='<table><tr><th>SKU</th><th>仓库</th><th>日均预测</th><th>安全库存</th><th>ROP</th><th>建议订货</th><th>风险</th><th>理由</th></tr>'+
  rows.map(r=>`<tr><td>${esc(r.sku_id)} ${esc(r.sku_name)}</td><td>${esc(r.warehouse)}</td><td>${r.mu_d.toFixed(1)}</td><td>${Math.round(r.safety_stock)}</td><td>${Math.round(r.rop)}</td><td><b>${r.suggested_qty}</b></td><td>${riskTag(r.stockout_risk)}</td><td style="max-width:340px">${esc(r.reason)}</td></tr>`).join('')+'</table>'
  +`<p class="note">共 ${rows.length} 条（最多显示60条）</p>`;}
['wWh','wCat','wAbc','wQ'].forEach(id=>document.getElementById(id).oninput=renderWarn);
['rWh','rRisk','rQ'].forEach(id=>document.getElementById(id).oninput=renderRep);
renderWarn();renderRep();
document.getElementById('attrs').innerHTML=D.attributions.map(a=>
 `<div class="attr"><b>${esc(a.title)}</b><br>${esc(a.text)}</div>`).join('');
</script></body></html>"""
