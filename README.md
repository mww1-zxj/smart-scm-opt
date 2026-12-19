# 智能供应链计划系统（SmartSCM-Opt）

**销量预测 → 安全库存优化 → 大模型补货归因** 的端到端供应链计划项目。
面向快消零售多仓场景：80 SKU × 3 仓库、425 天日粒度数据，输出未来 30 天预测、
逐 SKU-仓库补货建议（带可解释理由）、缺货/呆滞双向预警与可视化看板。

> ⚠️ **仿真数据声明**：本项目全部数据为固定随机种子生成的**仿真数据**，生成逻辑见下文与
> `src/data_gen.py`，不代表任何真实企业。所有指标均为仿真数据上的实测结果，
> 回测为仿真回测。引用时须如实说明仿真性质。

## 核心结果（实测，仿真数据）

| 模型 | MAE | RMSE | WAPE | Bias |
|---|---|---|---|---|
| **梯度提升HGB（平方+绝对损失集成）** | **23.42** | **43.12** | **46.2%** | **0.02** |
| 指数平滑SES | 25.23 | 45.10 | 49.7% | 2.48 |
| 移动平均MA28 | 25.36 | 45.07 | 50.0% | 3.28 |
| 季节朴素（上周同日） | 32.20 | 61.97 | 63.4% | 2.38 |

验证方式：3 个滚动原点 × 未来 30 天，训练样本目标日严格不晚于原点（无时间泄漏）。
P10–P90 分位数预测区间实际覆盖率 74.0%（名义 80%，存在低估，见白皮书局限）。
日粒度 SKU-仓库需求噪声大（Gamma-Poisson 过离散），WAPE 绝对水平偏高属该粒度常态，
模型间相对比较与偏差控制是本项目重点。

仿真回测（最后 120 天，蒙特卡洛 20 次均值，基准情景）：
优化策略满足率 96.4%（固定策略 96.5%），平均库存金额 408.7 万元（固定 464.9 万元，**-12.1%**），
周转天数 15.3 天（固定 17.4 天）；交期延迟 +50% 情景下优化策略满足率 94.9% vs 固定 91.0%。
即优化策略以基本持平的服务水平换取显著更低库存，并在交期波动时更抗压；
需求突增/促销 surge 情景下满足率略低 0.6pp（93.1% vs 93.7%、94.0% vs 94.6%，
库存更 lean 的真实代价），白皮书有完整多情景表与 tradeoff 业务读法。
参数选择取决于缺货惩罚与持有成本的相对大小：服务优先可调高 A 类服务水平换回满足率，
成本优先维持现参数（仅为建议，未改参数重跑）。
WAPE 46.2% 为日度 SKU-仓粒度下间歇性长尾需求的常态水平（四模型均 >45%），
安全库存的 σd 缓冲与 ABC 分档正是为吸收该波动而设，详见白皮书 4.1 节。

![模型对比](assets/model_comparison.png)
![预测示例](assets/forecast_example.png)
![回测对比](assets/backtest_base.png)
![特征重要性](assets/feature_importance.png)

## 架构

```mermaid
flowchart LR
    A[仿真数据生成<br/>src/data_gen.py] --> B[数据质量校验<br/>src/quality.py]
    B --> C[ABC/XYZ分类<br/>src/inventory.py]
    B --> D[销量预测<br/>src/models.py<br/>HGB集成+P10/P90]
    C --> E[安全库存/ROP/补货计划<br/>服务水平A95/B90/C85]
    D --> E
    E --> F[策略回测+蒙特卡洛<br/>src/backtest.py]
    E --> G[归因模板+指令数据<br/>src/attribution.py]
    G --> H[Qwen2.5-7B LoRA微调已完成<br/>见 finetune/微调报告.md]
    E --> I[看板 dashboard.html / app.py]
```

## 快速开始

```bash
pip install -r requirements.txt   # numpy/pandas/scipy/scikit-learn/matplotlib
python3 run_pipeline.py           # 一键全流水线，约5分钟（本机实测295秒）
python3 -m pytest tests/ -q       # 11个单元测试
```

看板：直接用浏览器打开 `dashboard.html`（免安装、无外部依赖，五区：总览/预测/预警/补货/AI归因，
筛选器可用）；或 `streamlit run app.py`（需另装 streamlit）。

> 本机环境说明：开发机未预装 LightGBM/XGBoost/scikit-learn/streamlit。预测层按方案替代为
> sklearn `HistGradientBoostingRegressor`（同为直方图梯度提升，可平滑换回 LightGBM）；
> sklearn 以隔离方式装入 /tmp 验证，未改动系统环境。看板以静态 HTML 为主交付，Streamlit 版为可选。

## 项目结构

```
smart-scm-opt/
├── run_pipeline.py        # 一键流水线（日志分阶段输出）
├── app.py                 # Streamlit 看板（可选）
├── dashboard.html         # 静态看板（免安装演示）
├── config/config.json     # 全部参数（种子/规模/服务水平/情景）
├── src/
│   ├── data_gen.py        # 仿真数据生成（可复现）
│   ├── quality.py         # 数据质量校验
│   ├── models.py          # 预测：直接多步+滚动验证+分位数区间
│   ├── inventory.py       # ABC/XYZ、安全库存、ROP、补货计划
│   ├── backtest.py        # 策略回测+蒙特卡洛多情景
│   ├── attribution.py     # 归因模板+LoRA指令数据构造
│   └── dashboard.py       # 静态看板生成
├── tests/                 # pytest（公式/可复现/指标/基线）
├── data/                  # 仿真数据产物（SKU主数据/供应商/日需求库存）
├── outputs/               # 预测/补货计划/回测/指标 metrics.json
├── finetune/              # 500条指令数据 + 训练/验收脚本 + eval_results.json + 微调报告.md
├── assets/                # 图表 PNG
├── 项目白皮书.md / gpu_runbook.md
└── Makefile / requirements.txt / LICENSE
```

## 方法要点

- **数据**：需求 = 基准量 × 趋势 × 年季节性 × 星期效应 × 促销提升，Gamma-Poisson 过离散噪声；
  含成长/衰退/间歇型 SKU、10 家供应商交期波动与准时率、历史批量采购遗留呆滞库存。
  保留真实需求字段做预测目标，避免缺货删失偏差（真实落地需销量+缺货标记修正）。
- **预测**：直接多步预测（原点快照特征 + 步长 + 未来促销计划），4 模型滚动验证对比，
  误差按 ABC 类拆分（A类 WAPE 44.5% / B类 53.4% / C类 43.9%），置换特征重要性，
  P10/P90 分位数区间。
- **优化**：ABC（年需求金额 70/90 分界）× XYZ（日需求变异系数）分类，
  服务水平分档 A95%/B90%/C85%；安全库存同时考虑需求与交期双波动：
  `SS = Z·sqrt(L·σd² + μd²·σL²)`，`ROP = μd·L + SS`，订至水平 + MOQ/包装取整，
  每条补货建议附可解释理由，缺货与呆滞双向预警。
- **回测**：优化 vs 固定订至 21 天策略，基准/需求+20%/交期延迟/促销 surge 四情景蒙特卡洛配对比较，
  指标含满足率、缺货天数、平均库存、周转天数、呆滞金额占比。
- **大模型归因（已微调）**：规则引擎构造 500 条指令数据（去重、长度统计、抽检 10 条、450/50 划分），
  2026-12-19 在 ModelScope 普通 GPU 免费实例（NVIDIA A10 24G，未用 AMD 192G）上完成
  Qwen2.5-7B-Instruct LoRA 微调（r16、3 epoch、87 步）：train loss 3.0356→0.1713，
  eval_loss 0.2467→0.2059。验收 10 条 val 生成格式完整、8/10 决策方向与规则标签一致
  （2 条临界状态翻转、订货量为近似值）；2 条分布外输入仍有胡编倾向，需规则拦截（见局限）。
  看板 AI 归因区前 3 条为真实微调生成示例（已标注），其余为规则模板示例。
  权重 adapter 在实例 `/mnt/workspace/outputs/lora-scm/final/`（约170M，本地未下载），
  详情见 `finetune/微调报告.md`，复现手册见 `gpu_runbook.md`。

## 局限

仿真数据与真实业务分布有差距；预测区间覆盖不足名义水平；损失集成方式在验证集上选定
存在选择偏差；回测未计订货/持有成本与仓容约束；未来促销计划用去年同期代理；
微调模型分布外输入（零库存极端、90天零销量）仍会编造订货量且不提示不确定，
上线须加规则拦截（呆滞冻结、订货量上限、临界状态人工复核）。
详见 `项目白皮书.md`。
