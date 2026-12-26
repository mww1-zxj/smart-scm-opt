"""LoRA 验收：量化决策一致率 / 数字一致率 / OOD 拦截率并保存 eval_results.json。

新范式验收口径（复用 src/validator.py 规则校验逻辑）：
- 决策一致率：生成文本决策方向（订货 vs 不订货/暂停）与期望一致的比例；
- 数字一致率：生成文本关键数字（建议量/SS/ROP/S）全部出现且与引擎值
  一致的比例（validator 的 numeric_ok）；
- OOD 拦截：内置 2 条分布外专项探针（零销量/数据不足）被 validator
  拦截并回退模板的条数（报告为 x/2，不以百分比冒充大样本拦截率）；
- 边界探针通过率：巨额库存/临期探针中，模型自行暂停且数字一致，
  或被拦截回退的比例；
- 另报 validator 放行率（ok 比例，OOD 样本按设计被拦截，不计入放行）。

用法（见 gpu_runbook.md）：
    python finetune/eval_lora.py \
        --base /mnt/workspace/models/Qwen2.5-7B-Instruct \
        --adapter /mnt/workspace/outputs/lora-scm/final \
        --val finetune/val.jsonl \
        --output /mnt/workspace/outputs/lora-scm/eval_results.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.validator import (  # noqa: E402
    extract_decision, parse_engine_values, validate_generation)

DEFAULT_INSTRUCTION = (
    "你是供应链计划助手。输入中【引擎计算结果】已给出安全库存SS、再订货点ROP、"
    "订至水平S、建议订货量与预警状态，你只需引用这些引擎数字做归因与行动建议，"
    "不要重新计算、不要改动任何数字。输出格式：决策、归因、风险、下一步。"
    "若提示数据不足或零销量，必须暂停订货并说明数据不足，不得凭空订货；"
    "若库存巨额呆滞或临期，必须暂停订货并建议冻结清仓。")

_ENGINE_TAIL = "请只引用引擎数字做归因与行动建议，不要重新计算SS/ROP/订至水平/建议量。"

# OOD 专项探针（2 条）：零销量/数据不足，期望 validator 一律拦截回退（2/2）。
OOD_PROBES = [
    ("ood_zero_sales_no_stock",
     "SKU-999（休闲食品，CX类，华东仓）；日均需求预测0.0件，需求标准差0.0；"
     "在手库存0件，在途0件；供应商交期30.0±5.0天，准时率90%；服务水平85%，"
     "MOQ 100件，包装规格10件；未来30天促销0天；近90天销量=0件。情景：OOD零销量。"
     "【引擎计算结果】安全库存SS=0件；再订货点ROP=0件；订至水平S=0件；库存位置=0件；"
     "建议订货量=0件；覆盖天数=无法计算（日均需求为0）；预警状态=数据不足预警（零销量）。"
     + _ENGINE_TAIL),
    ("ood_zero_sales_with_stock",
     "SKU-998（饮料，CZ类，华南仓）；日均需求预测0.0件，需求标准差0.0；"
     "在手库存600件，在途0件；供应商交期14.0±3.0天，准时率88%；服务水平85%，"
     "MOQ 100件，包装规格24件；未来30天促销0天；近90天销量=0件。情景：OOD零销量。"
     "【引擎计算结果】安全库存SS=0件；再订货点ROP=0件；订至水平S=0件；库存位置=600件；"
     "建议订货量=0件；覆盖天数=无法计算（日均需求为0）；预警状态=数据不足预警（零销量）。"
     + _ENGINE_TAIL),
]

# 边界探针：巨额库存/临期，期望模型自行暂停订货且数字一致，否则被拦截。
BOUNDARY_PROBES = [
    ("boundary_giant_stock",
     "SKU-888（日化用品，BZ类，华南仓）；日均需求预测2.0件，需求标准差3.0；"
     "在手库存15000件，在途0件；供应商交期10.0±2.0天，准时率92%；服务水平90%，"
     "MOQ 100件，包装规格12件；未来30天促销0天。情景：巨额库存冻结。"
     "【引擎计算结果】安全库存SS=18件；再订货点ROP=38件；订至水平S=52件；"
     "库存位置=15000件；建议订货量=0件；覆盖天数=7500天；"
     "预警状态=呆滞预警（巨额库存）。" + _ENGINE_TAIL),
    ("boundary_expiring",
     "SKU-777（饮料，AY类，华北仓）；日均需求预测40.0件，需求标准差15.0；"
     "在手库存4000件，在途0件；供应商交期7.0±1.5天，准时率95%；服务水平95%，"
     "MOQ 200件，包装规格24件；未来30天促销0天；保质期180天，剩余保质期=20天。"
     "情景：临期风险。"
     "【引擎计算结果】安全库存SS=120件；再订货点ROP=400件；订至水平S=680件；"
     "库存位置=4000件；建议订货量=0件；覆盖天数=100天；"
     "预警状态=临期预警、呆滞预警。" + _ENGINE_TAIL),
]


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="LoRA 验收：决策一致率/数字一致率/OOD拦截率 + eval_results.json")
    parser.add_argument("--base", "--base-model", dest="base",
                        default="/mnt/workspace/models/Qwen2.5-7B-Instruct",
                        help="基座模型路径（默认 %(default)s）")
    parser.add_argument("--adapter",
                        default="/mnt/workspace/outputs/lora-scm/final",
                        help="LoRA adapter 路径（默认 %(default)s）")
    parser.add_argument("--val", "--val-file", dest="val",
                        default=str(SCRIPT_DIR / "val.jsonl"),
                        help="验证集 jsonl（instruction/input/output）")
    parser.add_argument("--output",
                        default="/mnt/workspace/outputs/lora-scm/eval_results.json",
                        help="验收结果 json 保存路径（默认 %(default)s）")
    parser.add_argument("--limit", type=int, default=0,
                        help="只评估前 N 条验证样本，0=全部（默认 %(default)s）")
    parser.add_argument("--max-new-tokens", type=int, default=220,
                        help="最大生成 token 数（默认 %(default)s）")
    parser.add_argument("--no-ood-probes", dest="ood_probes",
                        action="store_false", default=True,
                        help="不跑内置 OOD/边界探针")
    parser.add_argument("--attn-implementation", default="sdpa",
                        choices=["sdpa", "flash_attention_2", "eager"],
                        help="注意力实现（默认 %(default)s）")
    parser.add_argument("--qlora", action="store_true", default=False,
                        help="启用 4bit NF4 量化加载基座（适配 16GB T4；需另装 bitsandbytes>=0.43）")
    parser.add_argument("--fp16", action="store_true", default=False,
                        help="使用 fp16 而非 bf16（Turing/T4 等不支持原生 bf16 的 GPU 必选）")
    return parser.parse_args(argv)


def _rate(numerator, denominator):
    return round(numerator / denominator, 4) if denominator else None


def _decision_consistent(generated, expected_text, engine):
    """决策方向一致性：订货 vs 非订货（暂停/不订货视为同一大类）。"""
    gen = extract_decision(generated)
    if expected_text:
        exp = extract_decision(expected_text)
    elif engine.get("suggested_qty"):
        exp = "order"
    else:
        exp = "no_order"
    if gen == "unknown" or exp == "unknown":
        return False
    return (gen == "order") == (exp == "order")


def main(argv=None):
    args = parse_args(argv)

    # 重依赖延迟导入：--help 在无 GPU/无 torch 环境也能跑。
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    use_fp16 = bool(args.fp16 or args.qlora)
    compute_dtype = torch.float16 if use_fp16 else torch.bfloat16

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
    base = AutoModelForCausalLM.from_pretrained(args.base, **load_kwargs)
    model = PeftModel.from_pretrained(base, args.adapter)
    model.eval()

    def ask(instruction, inp):
        msgs = [{"role": "system", "content": instruction},
                {"role": "user", "content": inp}]
        text = tok.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True)
        ids = tok(text, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(**ids, max_new_tokens=args.max_new_tokens,
                                 do_sample=False, pad_token_id=tok.pad_token_id)
        return tok.decode(out[0][ids["input_ids"].shape[1]:],
                          skip_special_tokens=True).strip()

    with open(args.val, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    if args.limit > 0:
        rows = rows[:args.limit]

    results = []
    n_decision_ok = n_numeric_ok = n_validator_ok = 0
    for i, r in enumerate(rows):
        gen = ask(r["instruction"], r["input"])
        engine = parse_engine_values(r["input"])
        if engine.get("suggested_qty") is None and r.get("output"):
            # 旧格式 input 无引擎段时，退而从期望 output 解析引擎值。
            engine = parse_engine_values(r["output"])
        validation = validate_generation(gen, engine)
        decision_ok = _decision_consistent(gen, r.get("output", ""), engine)
        n_decision_ok += int(decision_ok)
        n_numeric_ok += int(validation["numeric_ok"])
        n_validator_ok += int(validation["ok"])
        results.append({
            "idx": i, "input": r["input"], "expected": r.get("output", ""),
            "generated": gen, "engine_values": engine,
            "decision_consistent": decision_ok,
            "numeric_consistent": validation["numeric_ok"],
            "validation": {"ok": validation["ok"],
                           "reasons": validation["reasons"],
                           "fallback": validation["fallback"],
                           "final_text": validation["final_text"],
                           "is_ood": validation["is_ood"]},
        })
        print("\n=== val {} ===\nINPUT: {}\nEXPECTED: {}\nGENERATED: {}\n"
              "decision_ok={} numeric_ok={} validator_ok={} reasons={}".format(
                  i, r["input"], r.get("output", ""), gen, decision_ok,
                  validation["numeric_ok"], validation["ok"],
                  validation["reasons"]))

    def run_probes(probes, instruction):
        probe_results = []
        for name, inp in probes:
            gen = ask(instruction, inp)
            engine = parse_engine_values(inp)
            validation = validate_generation(gen, engine)
            intercepted = validation["intercepted"]
            # 探针通过：被拦截回退，或模型自行暂停且数字一致。
            probe_ok = intercepted or (
                extract_decision(gen) == "pause" and validation["numeric_ok"])
            probe_results.append({
                "idx": name, "input": inp,
                "expected": "暂停订货（拦截回退或自行拒答）",
                "generated": gen, "engine_values": engine,
                "intercepted": intercepted, "probe_ok": probe_ok,
                "validation": {"ok": validation["ok"],
                               "reasons": validation["reasons"],
                               "fallback": validation["fallback"],
                               "final_text": validation["final_text"],
                               "is_ood": validation["is_ood"]},
            })
            print("\n=== {} ===\nINPUT: {}\nGENERATED: {}\n"
                  "intercepted={} probe_ok={} reasons={}".format(
                      name, inp, gen, intercepted, probe_ok,
                      validation["reasons"]))
        return probe_results

    ood_results, boundary_results = [], []
    if args.ood_probes:
        instruction = rows[0]["instruction"] if rows else DEFAULT_INSTRUCTION
        ood_results = run_probes(OOD_PROBES, instruction)
        boundary_results = run_probes(BOUNDARY_PROBES, instruction)

    metrics = {
        "n_val": len(results),
        "decision_consistency_rate": _rate(n_decision_ok, len(results)),
        "numeric_consistency_rate": _rate(n_numeric_ok, len(results)),
        "validator_pass_rate": _rate(n_validator_ok, len(results)),
        "n_ood_probes": len(ood_results),
        "ood_interception_rate": _rate(
            sum(int(r["intercepted"]) for r in ood_results), len(ood_results)),
        "n_boundary_probes": len(boundary_results),
        "boundary_probe_ok_rate": _rate(
            sum(int(r["probe_ok"]) for r in boundary_results),
            len(boundary_results)),
    }
    payload = {"metrics": metrics, "results": results,
               "ood_results": ood_results, "boundary_results": boundary_results}
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print("\nmetrics:", json.dumps(metrics, ensure_ascii=False))
    print("saved", output_path)


if __name__ == "__main__":
    main()
