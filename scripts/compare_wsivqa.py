#!/usr/bin/env python3
"""WSI-VQA model comparison on Report generation task (208 questions). Single session."""
import json, os, sys, time, argparse
from pathlib import Path
from collections import defaultdict

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.models.base_agent import WSIVQAAgent
from src.evaluation.evaluator import compute_bleu1, compute_bleu4, compute_rouge_l, compute_meteor, compute_accuracy

CHECKPOINT = "checkpoints/model_best.pth"
QUESTION_FILE = "questions/Test_report.jsonl"
FEATURE_DIR = "."

def load_questions(fp):
    with open(fp) as f:
        return [json.loads(l) for l in f if l.strip()]

def build_pt_index(d):
    idx = {}
    for pt in Path(d).rglob("*.pt"):
        idx[str(pt.relative_to(d))] = pt
    return idx

def avg(vals):
    return sum(vals)/len(vals) if vals else 0.0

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
        m["ACC"].append(compute_accuracy(ref,hyp,"open"))
    return {k: avg(v) for k,v in m.items()}, len(m["BLEU-1"])

# Coop prompts
PROMPTS = {
    "scan": "You are a General Pathology Scanning Agent. Perform a comprehensive primary screening of the histopathological slide. Identify fundamental tissue architecture patterns, establish spatial organization, and generate a set of global abnormality leads.",
    "analysis": "You are a Lesion Analysis Agent specialized in histopathology. Perform a fine-grained evaluation of the specific leads provided. Extract microscopic features including: nuclear morphology, cytoplasmic features, mitotic activity, tumor-stroma interface, vascular invasion, and perineural invasion.",
    "diagnosis": "You are a Differential Diagnosis Agent in pathology. Synthesize findings from the lesion analysis. Perform exclusionary reasoning, rank differential diagnoses by likelihood.",
    "report": "You are a Senior Attending Pathologist. Based on the comprehensive diagnostic workup, directly answer the following question using standard pathology terminology.",
}

def run_coop(agent, questions, pt_index):
    preds, matched = [], 0
    for i, q in enumerate(questions):
        ik = q.get("image","")
        if ik not in pt_index: continue
        matched += 1
        pt = str(pt_index[ik])
        prompt = q.get("prompt", q.get("question",""))

        try:
            agent.role_prompt = PROMPTS["scan"]
            s = agent.generate(pt, prompt, max_new_tokens=60)
            agent.role_prompt = PROMPTS["analysis"]
            a = agent.generate(pt, f"Based on screening: {s}\n\nPerform detailed lesion analysis.", max_new_tokens=60)
            agent.role_prompt = PROMPTS["diagnosis"]
            d = agent.generate(pt, f"Based on analysis: {a}\n\nPerform differential diagnosis.", max_new_tokens=60)
            agent.role_prompt = PROMPTS["report"]
            out = agent.generate(pt, f"Differential diagnosis: {d}\n\nQuestion: {prompt}\n\nAnswer directly:", max_new_tokens=60)
        except Exception as e:
            print(f"  E [{i}]: {e}")
            out = ""

        preds.append({"question_id": q.get("question_id",""), "output": out, "task": "Report", "ground_truth": q.get("answer", q.get("T-answer",""))})
        if (i+1)%50==0: print(f"  coop [{i+1}/{len(questions)}]")
    return preds

def run_comp(agent, questions, pt_index):
    agent.role_prompt = "You are a Senior Attending Pathologist with 30 years of experience. Provide a holistic, end-to-end diagnosis directly from the slide features. Produce a comprehensive pathology report (Findings and Impression)."
    preds, matched = [], 0
    for i, q in enumerate(questions):
        ik = q.get("image","")
        if ik not in pt_index: continue
        matched += 1
        pt = str(pt_index[ik])
        prompt = q.get("prompt", q.get("question",""))
        try:
            out = agent.generate(pt, prompt, max_new_tokens=60)
        except Exception as e:
            print(f"  E [{i}]: {e}")
            out = ""
        preds.append({"question_id": q.get("question_id",""), "output": out, "task": "Report", "ground_truth": q.get("answer", q.get("T-answer",""))})
        if (i+1)%50==0: print(f"  comp [{i+1}/{len(questions)}]")
    return preds

def main():
    t0 = time.time()
    print("="*60)
    print("WSI-VQA Multi-Agent Comparison on Report Task (208 questions)")
    print("="*60)

    print("\n[1/4] Loading questions & features...")
    questions = load_questions(QUESTION_FILE)
    pt_index = build_pt_index(FEATURE_DIR)
    matchable = sum(1 for q in questions if q.get("image","") in pt_index)
    print(f"  Questions: {len(questions)}, Matchable: {matchable}")

    print("\n[2/4] Loading WSI-VQA checkpoint...")
    agent = WSIVQAAgent.from_pretrained(
        checkpoint_path=CHECKPOINT,
        ann_path="WSI-VQA/dataset/WSI_captions",
        text_extractor_name="scratch",
        device="cuda",
    )
    print(f"  Model loaded in {time.time()-t0:.0f}s")

    # COMP mode
    print("\n[3/4] Running COMP (OmniPathologist - single agent)...")
    t1 = time.time()
    comp_preds = run_comp(agent, questions, pt_index)
    with open("wsivqa_comp_predictions.jsonl","w") as f:
        for p in comp_preds: f.write(json.dumps(p,ensure_ascii=False)+"\n")
    print(f"  COMP predictions saved. Evaluating...")
    comp_metrics, comp_n = evaluate(comp_preds)
    print(f"  COMP done in {(time.time()-t1)/60:.1f}min, {comp_n} eval'd")

    # COOP mode
    print("\n[4/4] Running COOP (4-agent cooperative pipeline)...")
    t2 = time.time()
    coop_preds = run_coop(agent, questions, pt_index)
    with open("wsivqa_coop_predictions.jsonl","w") as f:
        for p in coop_preds: f.write(json.dumps(p,ensure_ascii=False)+"\n")
    print(f"  COOP predictions saved. Evaluating...")
    coop_metrics, coop_n = evaluate(coop_preds)
    print(f"  COOP done in {(time.time()-t2)/60:.1f}min, {coop_n} eval'd")

    # Print table
    print(f"\n{'='*90}")
    print("WSI-VQA COMPARISON RESULTS — Report Generation Task")
    print(f"{'='*90}")
    print(f"\n{'Model':<35} {'BLEU-1':>8} {'BLEU-4':>8} {'ROUGE-L':>8} {'METEOR':>8} {'ACC':>8} {'N':>6}")
    print("-"*90)
    print(f"{'WSI-VQA COMP (single agent)':<35} {comp_metrics['BLEU-1']:>8.4f} {comp_metrics['BLEU-4']:>8.4f} {comp_metrics['ROUGE-L']:>8.4f} {comp_metrics['METEOR']:>8.4f} {comp_metrics['ACC']:>8.4f} {comp_n:>6}")
    print(f"{'WSI-VQA COOP (4-agent pipeline)':<35} {coop_metrics['BLEU-1']:>8.4f} {coop_metrics['BLEU-4']:>8.4f} {coop_metrics['ROUGE-L']:>8.4f} {coop_metrics['METEOR']:>8.4f} {coop_metrics['ACC']:>8.4f} {coop_n:>6}")

    # Load WSI-LLaVA baseline if available
    wsillava_path = "wsi_llava_predictions.jsonl"
    if os.path.exists(wsillava_path):
        with open(wsillava_path) as f:
            w_preds = [json.loads(l) for l in f if l.strip()]
        w_metrics, w_n = evaluate(w_preds)
        print(f"{'WSI-LLaVA COOP (baseline)':<35} {w_metrics['BLEU-1']:>8.4f} {w_metrics['BLEU-4']:>8.4f} {w_metrics['ROUGE-L']:>8.4f} {w_metrics['METEOR']:>8.4f} {w_metrics['ACC']:>8.4f} {w_n:>6}")

    print(f"{'='*90}")

    # Save
    results = {
        "WSI-VQA-COMP": {"summary": comp_metrics, "count": comp_n},
        "WSI-VQA-COOP": {"summary": coop_metrics, "count": coop_n},
    }
    with open("wsivqa_comparison.json","w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved → wsivqa_comparison.json")
    print(f"Total time: {(time.time()-t0)/60:.1f} min")

if __name__ == "__main__":
    main()
