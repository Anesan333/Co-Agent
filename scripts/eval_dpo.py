#!/usr/bin/env python3
"""
DPO 模型评估 — 复用 llava_agents + evaluation.runner.

用法:
  python scripts/eval_dpo.py --mode rma --lora none          # Base+RMA
  python scripts/eval_dpo.py --mode hsa --lora none          # Base+HSA
  python scripts/eval_dpo.py --mode rma --lora ctpl     # CTPL-DPO+RMA
  python scripts/eval_dpo.py --mode hsa --lora ctpl     # CTPL-DPO+HSA
  python scripts/eval_dpo.py --mode hsa --lora itpl      # ITPL+HSA
"""
import json, sys, time, gc, argparse
from pathlib import Path
import torch

ROOT = Path("/workspace/yuyu")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "lib/LLaVA"))

OUT = ROOT / "results/phase4_eval"
CKPT_DIR = ROOT / "results/phase3_preference_data/checkpoints"
LORA_PATHS = {
    "ctpl": str(CKPT_DIR / "ctpl/v0-20260722-132540/checkpoint-423"),
    "itpl": str(CKPT_DIR / "itpl/v0-20260722-132517/checkpoint-79"),
}

TEMP = 0.2


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", required=True, choices=["rma", "hsa", "samp"])
    p.add_argument("--lora", default="none", choices=["none", "ctpl", "itpl", "custom"])
    p.add_argument("--lora-path", type=str, default="", help="Custom LoRA checkpoint path")
    p.add_argument("--output-dir", type=str, default="", help="Custom output directory")
    p.add_argument("--max-samples", type=int, default=0)
    p.add_argument("--question-file", type=str, default="",
                   help="Override question file (default: Test_report.jsonl)")
    args = p.parse_args()

    # Output directory
    out_dir = Path(args.output_dir) if args.output_dir else (ROOT / "results/phase4_eval")
    out_dir.mkdir(parents=True, exist_ok=True)
    OUT = out_dir

    # Load questions
    qfile = Path(args.question_file) if args.question_file else (ROOT / "data/wsi-bench/questions/Test_report.jsonl")
    with open(qfile) as f:
        questions = [json.loads(l) for l in f if l.strip()]
    if args.max_samples > 0:
        questions = questions[:args.max_samples]

    # Build GT map + pt index
    gt_map = {q["question_id"]: q["answer"] for q in questions}
    pt_index = {}
    feat_dir = ROOT / "data/wsi-bench/features/gigapath"
    for pt in feat_dir.rglob("*.pt"):
        pt_index[str(pt.relative_to(feat_dir))] = pt

    # Load model
    from llava.model.builder import load_pretrained_model
    from llava.utils import disable_torch_init
    from llava.mm_utils import get_model_name_from_path
    from llava.allocator import Allocator

    allocator = Allocator(32, top_k=1, expert_capacity=64, patchs_num=2048,
                          input_dim=1024, expert_ratio=0.25).eval()
    disable_torch_init()
    model_path = str(ROOT / "checkpoints/wsi-llava-model")
    mn = get_model_name_from_path(model_path)
    tokenizer, model, _, _ = load_pretrained_model(model_path, None, mn)
    model.eval()

    if args.lora == "custom" and args.lora_path:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.lora_path)
        model.eval()
        print(f"LoRA loaded: {args.lora_path}")
    elif args.lora != "none" and args.lora != "custom":
        from peft import PeftModel
        lora_path = LORA_PATHS[args.lora]
        model = PeftModel.from_pretrained(model, lora_path)
        model.eval()
        print(f"LoRA loaded: {args.lora}")

    from src.services.llava_agents import (RMATopologyLLaVA, HSATopologyLLaVA,
                                            SingleAgentMultiPromptLLaVA,
                                            generate_response, generate_response_multiturn,
                                            load_pt_image)
    from src.prompts.llava_prompts import RMA_ROLES, HSA_PROMPT, SSA_SYSTEM_PROMPT, SSA_STAGE_PROMPTS

    def _gen(prompt, img, **kw):
        return generate_response(model, tokenizer, prompt, img, **kw)
    def _gen_mt(messages, img, **kw):
        return generate_response_multiturn(model, tokenizer, messages, img, **kw)

    if args.mode == "rma":
        agent = RMATopologyLLaVA(generate_fn=_gen, roles=RMA_ROLES)
    elif args.mode == "samp":
        agent = SingleAgentMultiPromptLLaVA(generate_multiturn_fn=_gen_mt,
                                            system_prompt=SSA_SYSTEM_PROMPT,
                                            stage_prompts=SSA_STAGE_PROMPTS)
    else:
        agent = HSATopologyLLaVA(generate_fn=_gen, system_prompt=HSA_PROMPT)

    # Run inference
    name = f"{'base' if args.lora == 'none' else args.lora}_{args.mode}"
    preds = []
    matched = 0
    t0 = time.time()

    for i, q in enumerate(questions):
        ik = q.get("image", "")
        if ik not in pt_index:
            continue
        matched += 1
        try:
            img = load_pt_image(str(pt_index[ik]), allocator)
            if args.mode == "rma":
                out = agent.run(img, q["prompt"], temperature=TEMP)
            elif args.mode == "samp":
                out = agent.generate_report(img, q["prompt"], temperature=TEMP)
            else:
                out = agent.generate(img, q["prompt"], temperature=TEMP)
        except Exception as e:
            print(f"  E[{i}]: {e}", flush=True)
            out = ""
        preds.append({
            "question_id": q["question_id"], "output": out,
            "task": "Report", "ground_truth": gt_map.get(q["question_id"], ""),
        })
        if (i + 1) % 50 == 0 or i == 0:
            elapsed = (time.time() - t0) / 60
            rate = (i + 1) / max(elapsed, 0.01)
            print(f"  [{i+1}/{len(questions)}] {elapsed:.0f}m rate={rate:.1f}/m", flush=True)

    elapsed = (time.time() - t0) / 60
    print(f"  Done: {matched}/{len(questions)} in {elapsed:.0f}min")

    # Save
    OUT.mkdir(parents=True, exist_ok=True)
    pred_file = OUT / f"{name}.jsonl"
    with open(pred_file, "w") as f:
        for p in preds:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    print(f"  Saved → {pred_file}")

    # Evaluate
    from src.evaluation.runner import evaluate_system_outputs, print_results
    results = evaluate_system_outputs(preds, gt_map)
    print_results(results)

    result_file = OUT / f"{name}_metrics.json"
    with open(result_file, "w") as f:
        json.dump(results, f, indent=2)
    print(f"  Metrics → {result_file}")

    del model, tokenizer; gc.collect(); torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
