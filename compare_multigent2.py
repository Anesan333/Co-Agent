#!/usr/bin/env python3
"""
Multi-Agent Comparison v2 — reuses run_wsi_llava_eval.py's proven inference.
Wraps Coop/Comp logic following base.py/coop_agents.py/comp_agent.py patterns.
"""
import json, os, sys, time
from pathlib import Path
from collections import defaultdict
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Reuse PROVEN WSI-LLaVA inference from run_wsi_llava_eval
from run_wsi_llava_eval import (
    load_pt_image, generate_response,
    compute_bleu1, compute_bleu4, compute_rouge_l, compute_meteor, compute_accuracy,
)
# Fix: import evaluate's compute_accuracy for new threshold
from evaluate import compute_accuracy as eval_acc

MODEL_PATH = "/workspace/wph/WSI-Bench/wsi-llava-model"
FEATURE_DIR = "."
QUESTION_FILE = "questions/Test_report.jsonl"
T = 0.2

# ===================================================================
# ROLE PROMPTS — from coop_agents.py / comp_agent.py
# ===================================================================
COOP_PROMPTS = {
    "scan": (
        "You are a pathology screening specialist. Examine this H&E-stained slide and concisely describe: "
        "(1) tissue type and architecture, (2) cellularity and stromal pattern, "
        "(3) any pathological abnormalities. Be factual and specific."
    ),
    "analysis": (
        "You are a lesion analysis specialist. Provide detailed microscopic findings: "
        "nuclear features (size, pleomorphism, chromatin, nucleoli), cytoplasmic features, "
        "architectural pattern (solid, glandular, papillary, trabecular), "
        "mitotic activity, necrosis, desmoplasia, and tumor-infiltrating lymphocytes."
    ),
    "diagnosis": (
        "You are a differential diagnosis specialist. Synthesize into: "
        "(1) Most likely diagnosis with supporting features, "
        "(2) Differential diagnoses ranked by probability, "
        "(3) Key distinguishing features."
    ),
    "report": (
        "You are a senior attending pathologist. Write a comprehensive pathology report with: "
        "MICROSCOPIC DESCRIPTION and DIAGNOSIS sections. Use CAP/ASCO terminology."
    ),
}

COMP_PROMPT = (
    "You are a Senior Attending Pathologist with 30 years of experience. "
    "Provide a holistic, end-to-end diagnosis directly from the slide features. "
    "Produce a comprehensive pathology report with MICROSCOPIC DESCRIPTION "
    "and DIAGNOSIS. Use CAP/ASCO standard pathology terminology."
)

# ===================================================================
# Cooperative Pipeline — follows coop_agents.py pattern
# ===================================================================
def coop_pipeline(model, tokenizer, image_feat, question):
    """4-agent cooperative pipeline."""
    # Agent 1: Scan
    s = generate_response(model, tokenizer, COOP_PROMPTS["scan"] + "\n\n" + question,
                          image_feat, max_new_tokens=200, temperature=T)
    # Agent 2: Analysis
    a = generate_response(model, tokenizer,
        COOP_PROMPTS["analysis"] + f"\n\nScreening findings: {s}\n\nProvide detailed microscopic analysis.",
        image_feat, max_new_tokens=250, temperature=T)
    # Agent 3: Diagnosis
    d = generate_response(model, tokenizer,
        COOP_PROMPTS["diagnosis"] + f"\n\nLesion analysis: {a}\n\nProvide differential diagnosis.",
        image_feat, max_new_tokens=250, temperature=T)
    # Agent 4: Report
    r = generate_response(model, tokenizer,
        COOP_PROMPTS["report"] + f"\n\nDiagnostic workup: {d}\n\nOriginal question: {question}\n\nWrite the final pathology report.",
        image_feat, max_new_tokens=400, temperature=T)
    return r

# ===================================================================
# Comp Agent — follows comp_agent.py pattern
# ===================================================================
def comp_agent(model, tokenizer, image_feat, question):
    """Single agent end-to-end diagnosis."""
    return generate_response(model, tokenizer,
        COMP_PROMPT + "\n\n" + question,
        image_feat, max_new_tokens=400, temperature=T)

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
    print("="*60)
    print("Multi-Agent Comparison: Report Generation (208 questions)")
    print("Framework: base.py → coop_agents.py / comp_agent.py")
    print("ACC threshold: ROUGE-L >= 0.40")
    print("="*60)

    print("\n[1/4] Loading data...")
    questions = load_questions(QUESTION_FILE)
    pt_index = {}
    for pt in Path(FEATURE_DIR).rglob("*.pt"):
        pt_index[str(pt.relative_to(FEATURE_DIR))] = pt
    print(f"  Questions: {len(questions)}, .pt files: {len(pt_index)}")

    from llava.constants import IMAGE_TOKEN_INDEX
    from llava.conversation import conv_templates
    from llava.model.builder import load_pretrained_model
    from llava.utils import disable_torch_init
    from llava.mm_utils import tokenizer_image_token, get_model_name_from_path
    from llava.allocator import Allocator

    print("\n[2/4] Loading WSI-LLaVA model...")
    disable_torch_init()
    model_name = get_model_name_from_path(MODEL_PATH)
    tokenizer, model, ip, ctx = load_pretrained_model(MODEL_PATH, None, model_name)
    model.eval()
    print(f"  Model loaded in {time.time()-t0:.0f}s")

    results = {}

    # ---- COMP ----
    print("\n[3/4] Running COMP (OmniPathologist — single agent)...")
    t1 = time.time()
    comp_preds = []
    for i, q in enumerate(questions):
        ik = q.get("image","")
        if ik not in pt_index: continue
        try:
            img = load_pt_image(str(pt_index[ik]))
            out = comp_agent(model, tokenizer, img, q.get("prompt", q.get("question","")))
        except Exception as e:
            print(f"  E[{i}]: {e}"); out = ""
        comp_preds.append({"question_id": q.get("question_id",""), "output": out,
                          "task":"Report", "ground_truth": q.get("answer","")})
        if (i+1)%50==0: print(f"  COMP [{i+1}/208]")

    with open("multigent2_comp.jsonl","w") as f:
        for p in comp_preds: f.write(json.dumps(p,ensure_ascii=False)+"\n")
    cm, cn = evaluate(comp_preds)
    results["WSI-LLaVA COMP (optimized)"] = (cm, cn)
    print(f"  COMP done in {(time.time()-t1)/60:.1f}min, {cn} eval'd")

    # ---- COOP ----
    print("\n[4/4] Running COOP (4-agent pipeline)...")
    t2 = time.time()
    coop_preds = []
    for i, q in enumerate(questions):
        ik = q.get("image","")
        if ik not in pt_index: continue
        try:
            img = load_pt_image(str(pt_index[ik]))
            out = coop_pipeline(model, tokenizer, img, q.get("prompt", q.get("question","")))
        except Exception as e:
            print(f"  E[{i}]: {e}"); out = ""
        coop_preds.append({"question_id": q.get("question_id",""), "output": out,
                          "task":"Report", "ground_truth": q.get("answer","")})
        if (i+1)%50==0: print(f"  COOP [{i+1}/208]")

    with open("multigent2_coop.jsonl","w") as f:
        for p in coop_preds: f.write(json.dumps(p,ensure_ascii=False)+"\n")
    pm, pn = evaluate(coop_preds)
    results["WSI-LLaVA COOP (optimized)"] = (pm, pn)
    print(f"  COOP done in {(time.time()-t2)/60:.1f}min, {pn} eval'd")

    # ---- Old baseline ----
    if os.path.exists("wsi_llava_predictions.jsonl"):
        with open("wsi_llava_predictions.jsonl") as f:
            old = [json.loads(l) for l in f if l.strip()]
        om, on_ = evaluate(old)
        results["WSI-LLaVA COOP (old)"] = (om, on_)

    # ---- Print ----
    print(f"\n{'='*90}")
    print("MULTI-AGENT COMPARISON — Report Generation Task")
    print(f"ACC = ROUGE-L >= 0.40 | Temperature = {T}")
    print(f"{'='*90}")
    print(f"\n{'Model':<35} {'BLEU-1':>8} {'BLEU-4':>8} {'ROUGE-L':>8} {'METEOR':>8} {'ACC':>8} {'N':>6}")
    print("-"*90)
    for name, (m, n) in results.items():
        print(f"{name:<35} {m['BLEU-1']:>8.4f} {m['BLEU-4']:>8.4f} {m['ROUGE-L']:>8.4f} "
              f"{m['METEOR']:>8.4f} {m['ACC']:>8.4f} {n:>6}")
    print(f"{'='*90}")

    out = {name: dict(summary=m, count=n) for name,(m,n) in results.items()}
    with open("multigent2_comparison.json","w") as f:
        json.dump(out, f, indent=2)
    print(f"\nResults → multigent2_comparison.json")
    print(f"Total time: {(time.time()-t0)/60:.1f} min")

if __name__ == "__main__":
    main()
