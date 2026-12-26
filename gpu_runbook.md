# GPU LoRA 微调运行手册

> 状态：新范式第二轮 QLoRA 已完成（2026-12-19，Google Colab 免费 T4，87/87 步，final eval_loss 0.00416，三组对照见 finetune/微调报告.md）。本手册为复现步骤。
> 上一轮（旧范式，2026-12-19）在 24GB NVIDIA A10 免费实例完成：87 步，
> train loss 3.0356→0.1713，eval loss 0.2467→0.2059；验收 8/10 决策方向一致，
> 2 条分布外样本存在幻觉——这正是新范式与校验器要解决的问题。详见 `finetune/微调报告.md`。

## 环境要求

提供两档复现配置（脚本为唯一配置源）：

- **24GB GPU bf16（默认，如 A10 24G）**：bf16 加载 Qwen2.5-7B 约 15GB + LoRA 训练开销。
- **16GB GPU QLoRA 4bit fp16（如免费 T4 16G）**：传 `--qlora`（默认同时启用 fp16，适配 Turing 架构不支持原生 bf16），需额外安装 `bitsandbytes>=0.43`。
- 持久化目录存放代码、数据与权重，关机前确认 adapter 已落盘。
- 数据为仿真数据，微调产物仅用于本项目演示。

## 步骤

1. 上传微调包并解压到持久目录，例如 `/mnt/workspace/smart-scm-opt/`，
   至少包含 `finetune/train.jsonl`、`finetune/val.jsonl`、
   `finetune/train_lora.py`、`finetune/eval_lora.py`、
   `finetune/requirements-finetune.txt`、`src/validator.py`。
2. 安装依赖（兼容组合已固定，避免新版 transformers 联网校验等问题）：

   ```bash
   pip install -r finetune/requirements-finetune.txt
   ```

3. 下载基座模型 `Qwen/Qwen2.5-7B-Instruct` 到持久目录，
   例如 `/mnt/workspace/models/Qwen2.5-7B-Instruct`（可用 ModelScope
   `snapshot_download` 或 Hugging Face `snapshot_download`）。
4. 训练（脚本为唯一配置源，默认即 24GB 显存配置：
   batch 2 × 梯度累积 8 + gradient checkpointing，prompt 部分 labels 置 -100）：

   ```bash
   python finetune/train_lora.py \
     --base /mnt/workspace/models/Qwen2.5-7B-Instruct \
     --train finetune/train.jsonl --val finetune/val.jsonl \
     --output-dir /mnt/workspace/outputs/lora-scm
   ```

   显存更大时可用 `--batch-size` / `--grad-accum` / `--no-grad-checkpointing` 调整，
   以 `python finetune/train_lora.py --help` 为准。

   16GB T4 等小显存环境复现第二轮 QLoRA（需先 `pip install "bitsandbytes>=0.43"`）：

   ```bash
   python finetune/train_lora.py \
     --base /path/to/Qwen2.5-7B-Instruct \
     --train finetune/train.jsonl --val finetune/val.jsonl \
     --output-dir /path/to/outputs/lora-scm-v2 \
     --qlora
   ```

5. 验收（输出决策一致率、数字一致率、OOD 拦截率，并保存 `eval_results.json`）：

   ```bash
   python finetune/eval_lora.py \
     --base /mnt/workspace/models/Qwen2.5-7B-Instruct \
     --adapter /mnt/workspace/outputs/lora-scm/final \
     --val finetune/val.jsonl \
     --output /mnt/workspace/outputs/lora-scm/eval_results.json
   ```

   16GB T4 QLoRA 验收同样追加 `--qlora`：

   ```bash
   python finetune/eval_lora.py \
     --base /path/to/Qwen2.5-7B-Instruct \
     --adapter /path/to/outputs/lora-scm-v2/final \
     --val finetune/val.jsonl \
     --output /path/to/outputs/lora-scm-v2/eval_results.json \
     --qlora
   ```

6. 将 `eval_results.json` 复制回仓库 `finetune/eval_results.json`，
   重新运行流水线即可自动注入看板；确认 adapter 落盘后关机释放实例，
   记录消耗时长与剩余额度。

## 新范式说明

- 指令 input 直接给出优化引擎算好的安全库存 SS、再订货点 ROP、订至水平、
  建议订货量与预警状态，模型只生成归因与行动建议，不再心算公式。
- 训练数据含极端边界样本：零销量提示数据不足并暂停订货、巨额库存暂停订货促清仓等。
- 生成文本须经 `src/validator.py` 规则校验：关键数字与引擎值不一致、
  或分布外输入未按预期拦截时，拦截并回退规则模板文本。
