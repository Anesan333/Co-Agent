#!/usr/bin/env python3
"""
Multi-Agent COOP + COMP comparison — COOP (4-agent) and COMP (senior attending) both
independently generate end-to-end pathology reports.
Architecture: base.py → coop_agents.py / comp_agent.py patterns.
Retry/challenger mechanism removed; COMP is standalone, not reviewing coop output.
"""
import json, os, sys, time
from pathlib import Path
from collections import defaultdict
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, "/workspace/yuyu/lib/LLaVA")  # WSI-LLaVA library

# Use unified agents from src.services
from src.services.llava_agents import (
    CooperativePipelineLLaVA,
    OmniPathologistAgentLLaVA,
    generate_response,
    load_pt_image,
)
from src.prompts.llava_prompts import COOP_ROLES, COMP_PROMPT
from src.evaluation.metrics import (
    compute_bleu1, compute_bleu4, compute_rouge_l, compute_meteor, compute_accuracy as eval_acc,
)

MODEL_PATH = "checkpoints/wsi-llava-model"
FEATURE_DIR = "data/wsi-bench/features/gigapath"
QUESTION_FILE = "data/wsi-bench/questions/Test_report.jsonl"
T = 0.2
OUTPUT_DIR = "results/report_comparison_reverted"

# ===================================================================
# Helpers
# ===================================================================
def load_questions(fp):
    with open(fp) as f:
        return [json.loads(l) for l in f if l.strip()]

def avg(vals): return sum(vals)/len(vals) if vals else 0.0

def evaluate(preds):
    m = defaultdict(list)
    for p in preds:
        ref, hyp = p.get("ground_truth",""), p.get("output","")
        if not ref or not hyp: continue
        m["BLEU-1"].append(compute_bleu1(ref,hyp))
        m["BLEU-4"].append(compute_bleu4(ref,hyp))
        m["ROUGE-L"].append(compute_rouge_l(ref,hyp))
        try: m["METEOR"].append(compute_meteor(ref,hyp))
        except: m["METEOR"].append(0.0)
        m["ACC"].append(eval_acc(ref,hyp,"open"))  # uses R-L >= 0.40
    return {k: avg(v) for k,v in m.items()}, len(m["BLEU-1"])

# ===================================================================
# Main
# ===================================================================
def main():
    t0 = time.time()
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print("="*60)
    print("COOP + COMP: Report Generation (208 questions)")
    print("Architecture: coop (4-agent) + comp (independent senior attending)")
    print("ACC threshold: ROUGE-L >= 0.40")
    print("="*60)

    print("\n[1/4] Loading data...")
    questions = load_questions(QUESTION_FILE)
    pt_index = {}
    for pt in Path(FEATURE_DIR).rglob("*.pt"):
        pt_index[str(pt.relative_to(FEATURE_DIR))] = pt
    print(f"  Questions: {len(questions)}, .pt files: {len(pt_index)}")

    # IMPORTANT: LLaVA imports and allocator MUST be created BEFORE model loading.
    # load_pretrained_model corrupts torch's RNG init state, causing new Linear
    # layers (including allocator) to have inf-valued weights.
    from llava.constants import IMAGE_TOKEN_INDEX
    from llava.conversation import conv_templates
    from llava.model.builder import load_pretrained_model
    from llava.utils import disable_torch_init
    from llava.mm_utils import tokenizer_image_token, get_model_name_from_path
    from llava.allocator import Allocator

    allocator = Allocator(
        num_experts=32, top_k=1, expert_capacity=64,
        patchs_num=2048, input_dim=1024, expert_ratio=0.25,
    ).eval()

    print("\n[2/4] Loading WSI-LLaVA model...")
    disable_torch_init()
    model_name = get_model_name_from_path(MODEL_PATH)
    tokenizer, model, ip, ctx = load_pretrained_model(MODEL_PATH, None, model_name)
    model.eval()
    print(f"  Model loaded in {time.time()-t0:.0f}s")

    # Build COOP / COMP agents from unified module
    def _gen(prompt, img, **kw):
        return generate_response(model, tokenizer, prompt, img, **kw)
    coop = CooperativePipelineLLaVA(generate_fn=_gen, roles=COOP_ROLES)
    comp = OmniPathologistAgentLLaVA(generate_fn=_gen, system_prompt=COMP_PROMPT)

    results = {}

    # ---- COOP (4-agent pipeline) ----
    print("\n[3/4] Running COOP (4-agent pipeline)...")
    t1 = time.time()
    coop_preds = []
    for i, q in enumerate(questions):
        ik = q.get("image","")
        if ik not in pt_index: continue
        try:
            img = load_pt_image(str(pt_index[ik]), allocator)
            out = coop.run(img, q.get("prompt", q.get("question", "")))
        except Exception as e:
            print(f"  E[{i}]: {e}"); out = ""
        coop_preds.append({"question_id": q.get("question_id",""), "output": out,
                          "task":"Report", "ground_truth": q.get("answer","")})
        if (i+1)%50==0: print(f"  COOP [{i+1}/{len(questions)}]")

    with open(f"{OUTPUT_DIR}/multigent2_coop.jsonl","w") as f:
        for p in coop_preds: f.write(json.dumps(p,ensure_ascii=False)+"\n")
    pm, pn = evaluate(coop_preds)
    results["WSI-LLaVA COOP"] = (pm, pn)
    print(f"  COOP done in {(time.time()-t1)/60:.1f}min, {pn} eval'd")

    # ---- COMP (independent senior attending, end-to-end) ----
    print("\n[4/4] Running COMP (senior attending pathologist — independent)...")
    t2 = time.time()
    comp_preds = []
    for i, q in enumerate(questions):
        ik = q.get("image","")
        if ik not in pt_index: continue
        try:
            img = load_pt_image(str(pt_index[ik]), allocator)
            out = comp.generate(img, q.get("prompt", q.get("question", "")))
        except Exception as e:
            print(f"  E[{i}]: {e}"); out = ""
        comp_preds.append({"question_id": q.get("question_id",""), "output": out,
                          "task":"Report", "ground_truth": q.get("answer","")})
        if (i+1)%50==0: print(f"  COMP [{i+1}/{len(questions)}]")

    with open(f"{OUTPUT_DIR}/multigent2_comp.jsonl","w") as f:
        for p in comp_preds: f.write(json.dumps(p,ensure_ascii=False)+"\n")
    cm, cn = evaluate(comp_preds)
    results["WSI-LLaVA COMP"] = (cm, cn)
    print(f"  COMP done in {(time.time()-t2)/60:.1f}min, {cn} eval'd")

    # ---- Old baseline ----
    if os.path.exists("wsi_llava_predictions.jsonl"):
        with open("wsi_llava_predictions.jsonl") as f:
            old = [json.loads(l) for l in f if l.strip()]
        om, on_ = evaluate(old)
        results["WSI-LLaVA COOP (old)"] = (om, on_)

    # ---- Print ----
    print(f"\n{'='*90}")
    print("COOP + COMP — Report Generation Task")
    print(f"ACC = ROUGE-L >= 0.40 | Temperature = {T}")
    print(f"{'='*90}")
    print(f"\n{'Model':<35} {'BLEU-1':>8} {'BLEU-4':>8} {'ROUGE-L':>8} {'METEOR':>8} {'ACC':>8} {'N':>6}")
    print("-"*90)
    for name, (m, n) in results.items():
        print(f"{name:<35} {m['BLEU-1']:>8.4f} {m['BLEU-4']:>8.4f} {m['ROUGE-L']:>8.4f} "
              f"{m['METEOR']:>8.4f} {m['ACC']:>8.4f} {n:>6}")
    print(f"{'='*90}")

    # ---- Delta: COMP vs COOP ----
    if "WSI-LLaVA COMP" in results and "WSI-LLaVA COOP" in results:
        print(f"\n{'─'*60}")
        print("DELTA: COMP vs COOP")
        print(f"{'─'*60}")
        print(f"{'Metric':<16} {'COOP':>10} {'COMP':>12} {'Δ':>10} {'%':>8}")
        print("-"*58)
        base_m = results["WSI-LLaVA COOP"][0]
        comp_m = results["WSI-LLaVA COMP"][0]
        for metric in ["BLEU-1", "BLEU-4", "ROUGE-L", "METEOR", "ACC"]:
            b = base_m[metric]
            c = comp_m[metric]
            delta = c - b
            pct = (delta / b * 100) if b else 0
            arrow = "▲" if delta > 0 else "▼" if delta < 0 else "="
            print(f"{metric:<16} {b:>10.4f} {c:>12.4f} {arrow}{delta:>+8.4f} {pct:>+7.2f}%")

    out = {name: dict(summary=m, count=n) for name,(m,n) in results.items()}
    with open(f"{OUTPUT_DIR}/multigent2_comparison.json","w") as f:
        json.dump(out, f, indent=2)
    print(f"\nResults → multigent2_comparison.json")
    total_evald = len(coop_preds) + len(comp_preds)
    print(f"Total: {len(coop_preds)} coop + {len(comp_preds)} comp = {total_evald} outputs")
    print(f"Total time: {(time.time()-t0)/60:.1f} min")

if __name__ == "__main__":
    main()
