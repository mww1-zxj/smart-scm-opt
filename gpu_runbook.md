# GPU 阶段操作手册：Qwen2.5-7B-Instruct LoRA 微调（已执行，2026-12-19）

> 状态：**已完成**。实际未用 AMD MI300X 192GB（该额度100小时未动），而在 ModelScope
> 普通 GPU 免费实例（NVIDIA A10 24G显存、8核/32GB、cuda13.0.3、torch2.13.0）上完成：
> 450训练/50验证、LoRA r16、3 epoch共87步，train loss 3.0356→0.1713，
> eval_loss 0.2467→0.2059；消耗约49分钟，实例已关机，该环境剩余额度35小时11分钟。
> adapter 在实例 `/mnt/workspace/outputs/lora-scm/final/`（约170M，本地未下载），
> 验收记录 `finetune/eval_results.json`，完整报告 `finetune/微调报告.md`。
> 下文为原计划（192GB）与实际执行的复现说明，实际参数差异见文末「实际执行记录」。

## 0. 前置与红线
- 实例：ModelScope AMD MI300X 级，192GB 显存 / 23 核 CPU / 200GB 内存，100 小时额度未用、无绑卡。
- 文件只在 `/mnt/workspace` 持久化：所有代码、数据、权重都放这里，关机前确认已落盘。
- 启动可能要抢/错峰；弹滑块验证时**必须老板本人操作**，不绕过验证。
- 用完立即关机释放实例，避免白耗额度。不绑卡、不点付费项。
- 数据为仿真数据，微调产物只用于本项目演示，不对外发布模型权重前先与老板确认。

## 1. 上传项目（CPU 阶段产物）
把本目录打包上传到实例 `/mnt/workspace/smart-scm-opt/`，至少包含：
`finetune/train.jsonl`、`finetune/val.jsonl`、`finetune/dataset_stats.json`。

## 2. 环境准备（实例终端执行）
```bash
cd /mnt/workspace
python3 -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
# MI300X 为 ROCm 环境，torch.cuda 接口兼容 ROCm；若无 torch，按 ModelScope 镜像说明装 ROCm 版
pip install -U transformers peft trl datasets accelerate bitsandbytes 2>/dev/null || pip install -U transformers peft trl datasets accelerate
```
说明：192GB 显存足够 7B 模型 bf16 全参 LoRA（不量化），`bitsandbytes` 在 ROCm 上可能不可用，可跳过——本方案不用 QLoRA。

## 3. 下载基座模型
```bash
pip install -U modelscope
python3 - << 'PY'
from modelscope import snapshot_download
snapshot_download("Qwen/Qwen2.5-7B-Instruct", local_dir="/mnt/workspace/models/Qwen2.5-7B-Instruct")
PY
```

## 4. 构造训练脚本 `train_lora.py`
要点：ChatML 模板拼 instruction+input -> output；LoRA r=16, alpha=32, dropout=0.05，
target_modules = q/k/v/o/gate/up/down_proj；bf16；3 epoch；lr 1e-4 cosine；batch 8 × 梯度累积 2；
max_len 1024；每 epoch 用 val.jsonl 算 loss 并保存 checkpoint 到 `/mnt/workspace/outputs/lora-scm/`。

```python
import json, torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments

BASE = "/mnt/workspace/models/Qwen2.5-7B-Instruct"
tok = AutoTokenizer.from_pretrained(BASE)
model = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=torch.bfloat16, device_map="auto")
model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05,
    target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"],
    task_type="CAUSAL_LM"))
model.print_trainable_parameters()

def load(path):
    rows = [json.loads(l) for l in open(path, encoding="utf-8")]
    def fmt(r):
        msgs = [{"role": "system", "content": r["instruction"]},
                {"role": "user", "content": r["input"]},
                {"role": "assistant", "content": r["output"]}]
        text = tok.apply_chat_template(msgs, tokenize=False)
        ids = tok(text, truncation=True, max_length=1024)["input_ids"]
        return {"input_ids": ids, "labels": ids}
    return Dataset.from_list([fmt(r) for r in rows])

train_ds, val_ds = load("/mnt/workspace/smart-scm-opt/finetune/train.jsonl"), \
                   load("/mnt/workspace/smart-scm-opt/finetune/val.jsonl")
args = TrainingArguments(output_dir="/mnt/workspace/outputs/lora-scm",
    per_device_train_batch_size=8, gradient_accumulation_steps=2,
    num_train_epochs=3, learning_rate=1e-4, lr_scheduler_type="cosine",
    warmup_ratio=0.05, bf16=True, logging_steps=10, eval_strategy="epoch",
    save_strategy="epoch", report_to=[])
Trainer(model=model, args=args, train_dataset=train_ds, eval_dataset=val_ds,
        data_collator=lambda feats: {"input_ids": torch.nn.utils.rnn.pad_sequence(
            [torch.tensor(f["input_ids"]) for f in feats], batch_first=True, padding_value=tok.pad_token_id),
            "labels": torch.nn.utils.rnn.pad_sequence(
            [torch.tensor(f["labels"]) for f in feats], batch_first=True, padding_value=-100)}).train()
model.save_pretrained("/mnt/workspace/outputs/lora-scm/final")
tok.save_pretrained("/mnt/workspace/outputs/lora-scm/final")
```
运行：`python3 train_lora.py`。450 条 × 3 epoch ≈ 84 步（batch16），7B bf16 在 MI300X 上预计 20–40 分钟。

## 5. 验收（微调后必须做）
1. 用 val.jsonl 抽 10 条生成，对比模板输出：决策是否与公式一致、数字是否引用正确、有无编造。
2. 构造 5 条分布外输入（如极端缺货、零库存、超长交期）看是否胡编。
3. 记录 val loss 曲线与验收结果，写回项目白皮书；不达标就调 epoch/lr 重跑（额度充足）。
4. 把看板 AI 归因区从模板示例切换为模型生成示例，并标注模型与微调数据来源（仿真）。

## 6. 收尾
- 权重与日志确认在 `/mnt/workspace/outputs/` 后，**关机释放实例**，记录本次消耗小时数。
- 需要老板做的只有：登录 ModelScope、过滑块验证、确认开机/关机。其余 Muse 操作。

## 7. 实际执行记录（2026-12-19，24G CUDA 环境复现要点）
- 环境：NVIDIA A10 24G，transformers4.57.3 / peft0.17.1 / datasets3.6.0 / accelerate1.10.1（兼容组合，勿随意升级大版本）。
- 24G 适配：`per_device_train_batch_size=2`、梯度累积8、`gradient_checkpointing=True`，其余同上（r16/alpha32/bf16/lr1e-4/3epoch/max_len1024，prompt 部分 labels 置 -100 只训回答）。
- 脚本：`finetune/train_lora.py` 训练、`finetune/eval_lora.py` 验收（val抽10条+分布外2条），数据路径 `/mnt/workspace/smart-scm-opt/finetune/`，基座 `/mnt/workspace/models/Qwen2.5-7B-Instruct`。
- 结果：87步，train loss 3.0356→0.1713，eval_loss 0.2467→0.2059；val验收8/10决策方向一致、2条临界翻转、数字近似；分布外2条胡编（见微调报告），需规则拦截。
- 收尾：adapter 确认在 `/mnt/workspace/outputs/lora-scm/final/` 后关机，剩余额度35小时11分钟。
