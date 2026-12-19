import json, torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments

BASE = "/mnt/workspace/models/Qwen2.5-7B-Instruct"
tok = AutoTokenizer.from_pretrained(BASE)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
model = AutoModelForCausalLM.from_pretrained(
    BASE, torch_dtype=torch.bfloat16, device_map="auto", attn_implementation="sdpa")
model.config.use_cache = False
model = get_peft_model(model, LoraConfig(
    r=16, lora_alpha=32, lora_dropout=0.05,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    task_type="CAUSAL_LM"))
model.print_trainable_parameters()

def load(path):
    rows = [json.loads(l) for l in open(path, encoding="utf-8")]
    def fmt(r):
        prompt_msgs = [{"role": "system", "content": r["instruction"]},
                       {"role": "user", "content": r["input"]}]
        prompt = tok.apply_chat_template(prompt_msgs, tokenize=False, add_generation_prompt=True)
        full = prompt + r["output"] + "<|im_end|>\n"
        prompt_ids = tok(prompt, add_special_tokens=False)["input_ids"]
        ids = tok(full, add_special_tokens=False, truncation=True, max_length=1024)["input_ids"]
        labels = [-100] * min(len(prompt_ids), len(ids)) + ids[len(prompt_ids):]
        return {"input_ids": ids, "labels": labels}
    return Dataset.from_list([fmt(r) for r in rows])

train_ds = load("/mnt/workspace/smart-scm-opt/finetune/train.jsonl")
val_ds = load("/mnt/workspace/smart-scm-opt/finetune/val.jsonl")
print("train", len(train_ds), "val", len(val_ds))

def collate(feats):
    return {
        "input_ids": torch.nn.utils.rnn.pad_sequence(
            [torch.tensor(f["input_ids"]) for f in feats], batch_first=True,
            padding_value=tok.pad_token_id),
        "labels": torch.nn.utils.rnn.pad_sequence(
            [torch.tensor(f["labels"]) for f in feats], batch_first=True, padding_value=-100),
        "attention_mask": torch.nn.utils.rnn.pad_sequence(
            [torch.ones(len(f["input_ids"]), dtype=torch.long) for f in feats],
            batch_first=True, padding_value=0),
    }

args = TrainingArguments(
    output_dir="/mnt/workspace/outputs/lora-scm",
    per_device_train_batch_size=8, gradient_accumulation_steps=2,
    num_train_epochs=3, learning_rate=1e-4, lr_scheduler_type="cosine",
    warmup_ratio=0.05, bf16=True, logging_steps=5, eval_strategy="epoch",
    save_strategy="epoch", report_to=[], seed=42, remove_unused_columns=False)
trainer = Trainer(model=model, args=args, train_dataset=train_ds,
                  eval_dataset=val_ds, data_collator=collate)
trainer.train()
print("train done, final eval:", trainer.evaluate())
model.save_pretrained("/mnt/workspace/outputs/lora-scm/final")
tok.save_pretrained("/mnt/workspace/outputs/lora-scm/final")
print("saved adapter to /mnt/workspace/outputs/lora-scm/final")
