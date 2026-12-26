"""LoRA 微调 Qwen2.5-7B-Instruct：引擎给数字，模型学归因与行动建议。

默认即 24GB 显存 bf16 配置：per_device_batch_size=2 × 梯度累积 8
（等效 batch 16）+ gradient checkpointing（use_reentrant=False、
enable_input_require_grads），bf16 加载基座，prompt 部分 labels 置 -100
只对 output 计算损失。16GB T4 等环境可传 --qlora 启用 4bit NF4 QLoRA +
fp16（需另装 bitsandbytes>=0.43）。显存更大时用 --batch-size / --grad-accum /
--no-grad-checkpointing 调整。

用法（见 gpu_runbook.md）：
    python finetune/train_lora.py \
        --base /mnt/workspace/models/Qwen2.5-7B-Instruct \
        --train finetune/train.jsonl --val finetune/val.jsonl \
        --output-dir /mnt/workspace/outputs/lora-scm
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="LoRA 微调（默认 24GB 显存配置：batch2×累积8+gradient checkpointing）")
    parser.add_argument("--base", "--base-model", dest="base",
                        default="/mnt/workspace/models/Qwen2.5-7B-Instruct",
                        help="基座模型路径（默认 %(default)s）")
    parser.add_argument("--train", "--train-file", dest="train",
                        default=str(SCRIPT_DIR / "train.jsonl"),
                        help="训练集 jsonl（instruction/input/output）")
    parser.add_argument("--val", "--val-file", dest="val",
                        default=str(SCRIPT_DIR / "val.jsonl"),
                        help="验证集 jsonl")
    parser.add_argument("--output-dir", dest="output_dir",
                        default="/mnt/workspace/outputs/lora-scm",
                        help="输出目录，adapter 保存到 <output-dir>/final")
    parser.add_argument("--epochs", type=float, default=3.0, help="训练轮数（默认 %(default)s）")
    parser.add_argument("--lr", "--learning-rate", dest="lr", type=float, default=1e-4,
                        help="学习率（默认 %(default)s）")
    parser.add_argument("--batch-size", "--per-device-batch-size", dest="batch_size",
                        type=int, default=2,
                        help="每卡 batch size，24GB 默认 2")
    parser.add_argument("--grad-accum", "--gradient-accumulation-steps", dest="grad_accum",
                        type=int, default=8,
                        help="梯度累积步数，24GB 默认 8（等效 batch=batch×累积）")
    parser.add_argument("--grad-checkpointing", dest="grad_checkpointing",
                        action="store_true", default=True,
                        help="开启 gradient checkpointing（默认开启）")
    parser.add_argument("--no-grad-checkpointing", "--no-gradient-checkpointing",
                        dest="grad_checkpointing", action="store_false",
                        help="关闭 gradient checkpointing（显存充足时加速）")
    parser.add_argument("--max-length", type=int, default=1024,
                        help="最大序列长度（默认 %(default)s）")
    parser.add_argument("--lora-r", type=int, default=16, help="LoRA rank（默认 %(default)s）")
    parser.add_argument("--lora-alpha", type=int, default=32,
                        help="LoRA alpha（默认 %(default)s）")
    parser.add_argument("--lora-dropout", type=float, default=0.05,
                        help="LoRA dropout（默认 %(default)s）")
    parser.add_argument("--warmup-ratio", type=float, default=0.05,
                        help="warmup 比例（默认 %(default)s）")
    parser.add_argument("--logging-steps", type=int, default=5,
                        help="日志步数（默认 %(default)s）")
    parser.add_argument("--seed", type=int, default=42, help="随机种子（默认 %(default)s）")
    parser.add_argument("--attn-implementation", default="sdpa",
                        choices=["sdpa", "flash_attention_2", "eager"],
                        help="注意力实现（默认 %(default)s）")
    parser.add_argument("--qlora", action="store_true", default=False,
                        help="启用 4bit NF4 QLoRA（默认同时启用 fp16，适配 16GB T4；需另装 bitsandbytes>=0.43）")
    parser.add_argument("--fp16", action="store_true", default=False,
                        help="使用 fp16 而非 bf16（Turing/T4 等不支持原生 bf16 的 GPU 必选）")
    parser.add_argument("--save-strategy", default="epoch",
                        choices=["epoch", "steps", "no"], help="保存策略（默认 %(default)s）")
    parser.add_argument("--eval-strategy", default="epoch",
                        choices=["epoch", "steps", "no"], help="评估策略（默认 %(default)s）")
    return parser.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)

    # 重依赖延迟导入：--help 与参数校验在无 GPU/无 torch 环境也能跑。
    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import (AutoModelForCausalLM, AutoTokenizer,
                              BitsAndBytesConfig, Trainer, TrainingArguments)

    use_fp16 = bool(args.fp16 or args.qlora)
    compute_dtype = torch.float16 if use_fp16 else torch.bfloat16

    print("config: base={} train={} val={} output_dir={}".format(
        args.base, args.train, args.val, args.output_dir))
    print("训练配置: qlora={} dtype={} batch_size={} grad_accum={} effective_batch={} "
          "grad_checkpointing={} epochs={} lr={}".format(
              args.qlora, "fp16" if use_fp16 else "bf16",
              args.batch_size, args.grad_accum, args.batch_size * args.grad_accum,
              args.grad_checkpointing, args.epochs, args.lr))

    tok = AutoTokenizer.from_pretrained(args.base)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    load_kwargs = dict(
        device_map="auto",
        attn_implementation=args.attn_implementation,
    )
    if args.qlora:
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )
    else:
        load_kwargs["torch_dtype"] = compute_dtype
    model = AutoModelForCausalLM.from_pretrained(args.base, **load_kwargs)
    model.config.use_cache = False
    if args.qlora:
        model = prepare_model_for_kbit_training(
            model,
            use_gradient_checkpointing=args.grad_checkpointing,
            gradient_checkpointing_kwargs={"use_reentrant": False}
            if args.grad_checkpointing else None,
        )
    model = get_peft_model(model, LoraConfig(
        r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
        task_type="CAUSAL_LM"))
    if args.grad_checkpointing and not args.qlora:
        # use_reentrant=False 避免新版 torch 的 checkpoint 警告/报错；
        # enable_input_require_grads 保证冻结基座时梯度能传到 LoRA。
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    model.print_trainable_parameters()

    def load(path):
        with open(path, encoding="utf-8") as f:
            rows = [json.loads(line) for line in f if line.strip()]

        def fmt(r):
            prompt_msgs = [{"role": "system", "content": r["instruction"]},
                           {"role": "user", "content": r["input"]}]
            prompt = tok.apply_chat_template(
                prompt_msgs, tokenize=False, add_generation_prompt=True)
            full = prompt + r["output"] + "<|im_end|>\n"
            prompt_ids = tok(prompt, add_special_tokens=False)["input_ids"]
            ids = tok(full, add_special_tokens=False, truncation=True,
                      max_length=args.max_length)["input_ids"]
            # prompt 部分 labels 置 -100，只对 output（含 <|im_end|>）算损失。
            n_prompt = min(len(prompt_ids), len(ids))
            labels = [-100] * n_prompt + ids[n_prompt:]
            return {"input_ids": ids, "labels": labels}

        examples = [fmt(r) for r in rows]
        usable = [e for e in examples if any(label != -100 for label in e["labels"])]
        if len(usable) < len(examples):
            print("警告: {} 条样本 prompt 超过 max_length={} 被截断丢弃".format(
                len(examples) - len(usable), args.max_length))
        return Dataset.from_list(usable)

    train_ds = load(args.train)
    val_ds = load(args.val)
    print("train", len(train_ds), "val", len(val_ds))

    def collate(feats):
        pad = torch.nn.utils.rnn.pad_sequence
        return {
            "input_ids": pad([torch.tensor(f["input_ids"]) for f in feats],
                             batch_first=True, padding_value=tok.pad_token_id),
            "labels": pad([torch.tensor(f["labels"]) for f in feats],
                          batch_first=True, padding_value=-100),
            "attention_mask": pad(
                [torch.ones(len(f["input_ids"]), dtype=torch.long) for f in feats],
                batch_first=True, padding_value=0),
        }

    train_args = TrainingArguments(
        output_dir=args.output_dir,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        gradient_checkpointing=args.grad_checkpointing,
        gradient_checkpointing_kwargs={"use_reentrant": False}
        if args.grad_checkpointing else None,
        num_train_epochs=args.epochs, learning_rate=args.lr,
        lr_scheduler_type="cosine", warmup_ratio=args.warmup_ratio,
        fp16=use_fp16, bf16=not use_fp16, logging_steps=args.logging_steps,
        eval_strategy=args.eval_strategy, save_strategy=args.save_strategy,
        report_to=[], seed=args.seed, remove_unused_columns=False)
    trainer = Trainer(model=model, args=train_args, train_dataset=train_ds,
                      eval_dataset=val_ds, data_collator=collate)
    trainer.train()
    print("train done, final eval:", trainer.evaluate())
    final_dir = str(Path(args.output_dir) / "final")
    model.save_pretrained(final_dir)
    tok.save_pretrained(final_dir)
    print("saved adapter to", final_dir)


if __name__ == "__main__":
    main()
