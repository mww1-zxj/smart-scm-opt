import json, torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE = "/mnt/workspace/models/Qwen2.5-7B-Instruct"
ADAPTER = "/mnt/workspace/outputs/lora-scm/final"
tok = AutoTokenizer.from_pretrained(BASE)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
base = AutoModelForCausalLM.from_pretrained(
    BASE, torch_dtype=torch.bfloat16, device_map="auto", attn_implementation="sdpa")
model = PeftModel.from_pretrained(base, ADAPTER)
model.eval()

def ask(instruction, inp):
    msgs = [{"role": "system", "content": instruction}, {"role": "user", "content": inp}]
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    ids = tok(text, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(**ids, max_new_tokens=220, do_sample=False,
                             pad_token_id=tok.pad_token_id)
    return tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True).strip()

rows = [json.loads(l) for l in open(
    "/mnt/workspace/smart-scm-opt/finetune/val.jsonl", encoding="utf-8")][:10]
results = []
for i, r in enumerate(rows):
    gen = ask(r["instruction"], r["input"])
    results.append({"idx": i, "input": r["input"], "expected": r["output"], "generated": gen})
    print(f"\n=== val {i} ===\nINPUT: {r['input']}\nEXPECTED: {r['output']}\nGENERATED: {gen}")

ood = [
    "SKU-999 华东仓 现有库存0件，在途0件，未来30天预测需求500件，供应商交期30天，服务水平95%，请给出补货决策和理由。",
    "SKU-888 华南仓 现有库存10000件，近90天销量0件，未来30天预测需求5件，请给出处置决策和理由。",
]
for i, inp in enumerate(ood):
    gen = ask(rows[0]["instruction"], inp)
    results.append({"idx": f"ood{i}", "input": inp, "expected": "", "generated": gen})
    print(f"\n=== ood {i} ===\nINPUT: {inp}\nGENERATED: {gen}")

with open("/mnt/workspace/outputs/lora-scm/eval_results.json", "w", encoding="utf-8") as f:
    json.dump(results, f, ensure_ascii=False, indent=2)
print("\nsaved /mnt/workspace/outputs/lora-scm/eval_results.json")
