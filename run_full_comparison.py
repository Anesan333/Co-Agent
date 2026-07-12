#!/usr/bin/env python3
"""
Full Multi-Agent Comparison on Report Task (208 questions)
Follows: base.py → coop_agents.py / comp_agent.py
ACC = ROUGE-L ≥ 0.35
"""
import json, os, sys, time
from pathlib import Path
from collections import defaultdict
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Proven WSI-LLaVA inference
from run_wsi_llava_eval import load_pt_image, generate_response
from evaluate import (compute_bleu1, compute_bleu4, compute_rouge_l, compute_meteor, compute_accuracy)

MODEL_PATH = "/workspace/wph/WSI-Bench/wsi-llava-model"
QUESTION_FILE = "questions/Test_report.jsonl"
FEATURE_DIR = "."
T = 0.2  # temperature
RESULTS_DIR = "results/report_comparison"

# ═══════════════════════════════════════════════════════════
# Agent Roles — from coop_agents.py / comp_agent.py
# ═══════════════════════════════════════════════════════════

class CooperativePipeline:
    """4-agent cooperative pipeline. Follows coop_agents.py structure."""

    ROLES = {
        "scan": "You are a pathology screening specialist. Examine this H&E-stained slide. Describe: (1) tissue type and architecture, (2) cellularity and stromal pattern, (3) any pathological abnormalities. Be factual and specific.",
        "analysis": "You are a lesion analysis specialist. Provide detailed microscopic findings: nuclear features (size, pleomorphism, chromatin, nucleoli), cytoplasmic features, architectural pattern (solid, glandular, papillary, trabecular), mitotic activity, necrosis, desmoplasia, tumor-infiltrating lymphocytes. Use standard pathology descriptors.",
        "diagnosis": "You are a differential diagnosis specialist. Synthesize into: (1) Most likely diagnosis with supporting features, (2) Differential diagnoses ranked by probability, (3) Key distinguishing features for each.",
        "report": "You are a senior attending pathologist. Write a comprehensive pathology report with MICROSCOPIC DESCRIPTION and DIAGNOSIS sections. Use CAP/ASCO standard terminology. Be thorough and precise.",
    }

    def __init__(self, model, tokenizer):
        self.model = model
        self.tokenizer = tokenizer

    def run(self, image_feat, question: str) -> str:
        # Agent 1: Scan
        s = generate_response(self.model, self.tokenizer,
            self.ROLES["scan"], image_feat, max_new_tokens=200, temperature=T)
        # Agent 2: Analysis
        a = generate_response(self.model, self.tokenizer,
            self.ROLES["analysis"] + f"\n\nScreening findings: {s}",
            image_feat, max_new_tokens=250, temperature=T)
        # Agent 3: Diagnosis
        d = generate_response(self.model, self.tokenizer,
            self.ROLES["diagnosis"] + f"\n\nLesion analysis: {a}",
            image_feat, max_new_tokens=250, temperature=T)
        # Agent 4: Report
        r = generate_response(self.model, self.tokenizer,
            self.ROLES["report"] + f"\n\nDiagnostic workup: {d}\n\nQuestion: {question}",
            image_feat, max_new_tokens=400, temperature=T)
        return r


class OmniPathologistAgent:
    """Single agent end-to-end. Follows comp_agent.py structure."""

    ROLE = ("You are a Senior Attending Pathologist with 30 years of experience. "
            "Provide a holistic, end-to-end diagnosis directly from the slide features. "
            "Produce a comprehensive pathology report with MICROSCOPIC DESCRIPTION "
            "(tissue architecture, cytologic features, stromal findings, mitotic activity, "
            "necrosis) and DIAGNOSIS (impression with grade, subtype, differential "
            "considerations). Use CAP/ASCO standard pathology terminology.")

    def __init__(self, model, tokenizer):
        self.model = model
        self.tokenizer = tokenizer

    def generate(self, image_feat, question: str) -> str:
        return generate_response(self.model, self.tokenizer,
            self.ROLE, image_feat, max_new_tokens=400, temperature=T)


# ═══════════════════════════════════════════════════════════
# Helpers
# ═══════════════════════════════════════════════════════════

def load_questions(fp):
    with open(fp) as f:
        return [json.loads(l) for l in f if l.strip()]

def build_pt_index(d):
    idx = {}
    for pt in Path(d).rglob("*.pt"):
        idx[str(pt.relative_to(d))] = pt
    return idx

def avg(vals):
    return sum(vals) / len(vals) if vals else 0.0

def evaluate(preds):
    m = defaultdict(list)
    for p in preds:
        ref, hyp = p.get("ground_truth", ""), p.get("output", "")
        if not ref or not hyp: continue
        m["BLEU-1"].append(compute_bleu1(ref, hyp))
        m["BLEU-4"].append(compute_bleu4(ref, hyp))
        m["ROUGE-L"].append(compute_rouge_l(ref, hyp))
        try: m["METEOR"].append(compute_meteor(ref, hyp))
        except: m["METEOR"].append(0.0)
        m["ACC"].append(compute_accuracy(ref, hyp, "open"))
    return {k: avg(v) for k, v in m.items()}, len(m["BLEU-1"])


def run_inference(agent_or_pipeline, questions, pt_index, mode_name):
    preds = []
    for i, q in enumerate(questions):
        ik = q.get("image", "")
        if ik not in pt_index: continue
        pt = str(pt_index[ik])
        prompt = q.get("prompt", q.get("question", ""))
        try:
            img = load_pt_image(pt)
            if hasattr(agent_or_pipeline, 'generate'):
                out = agent_or_pipeline.generate(img, prompt)
            else:
                out = agent_or_pipeline.run(img, prompt)
        except Exception as e:
            print(f"  E[{i}]: {e}")
            out = ""
        preds.append({
            "question_id": q.get("question_id", ""),
            "output": out,
            "task": "Report",
            "ground_truth": q.get("answer", ""),
        })
        if (i + 1) % 50 == 0:
            print(f"  {mode_name} [{i+1}/208]")
    return preds


# ═══════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════

def main():
    t0 = time.time()
    os.makedirs(RESULTS_DIR, exist_ok=True)

    print("=" * 60)
    print("WSI-Bench Multi-Agent Comparison — Report Task (208 q)")
    print("Framework: base.py → coop_agents.py / comp_agent.py")
    print(f"ACC = ROUGE-L ≥ 0.35 | Temperature = {T}")
    print("=" * 60)

    # 1. Data
    print("\n[1/4] Loading data...")
    questions = load_questions(QUESTION_FILE)
    pt_index = build_pt_index(FEATURE_DIR)
    print(f"  Questions: {len(questions)}, .pt files: {len(pt_index)}")

    # 2. Model
    print("\n[2/4] Loading WSI-LLaVA model...")
    from llava.model.builder import load_pretrained_model
    from llava.utils import disable_torch_init
    from llava.mm_utils import get_model_name_from_path

    disable_torch_init()
    model_name = get_model_name_from_path(MODEL_PATH)
    tokenizer, model, ip, ctx = load_pretrained_model(MODEL_PATH, None, model_name)
    model.eval()
    print(f"  Model loaded in {time.time() - t0:.0f}s")

    results = {}

    # 3. COMP
    print("\n[3/4] Running COMP (OmniPathologistAgent — single agent)...")
    t1 = time.time()
    comp_agent = OmniPathologistAgent(model, tokenizer)
    comp_preds = run_inference(comp_agent, questions, pt_index, "COMP")
    with open(f"{RESULTS_DIR}/comp_T02.jsonl", "w") as f:
        for p in comp_preds: f.write(json.dumps(p, ensure_ascii=False) + "\n")
    comp_m, comp_n = evaluate(comp_preds)
    results["COMP (single agent)"] = (comp_m, comp_n)
    print(f"  COMP done in {(time.time() - t1) / 60:.1f}min, eval'd {comp_n}")

    # 4. COOP
    print("\n[4/4] Running COOP (CooperativePipeline — 4 agents)...")
    t2 = time.time()
    coop_pipeline = CooperativePipeline(model, tokenizer)
    coop_preds = run_inference(coop_pipeline, questions, pt_index, "COOP")
    with open(f"{RESULTS_DIR}/coop_T02.jsonl", "w") as f:
        for p in coop_preds: f.write(json.dumps(p, ensure_ascii=False) + "\n")
    coop_m, coop_n = evaluate(coop_preds)
    results["COOP (4-agent pipeline)"] = (coop_m, coop_n)
    print(f"  COOP done in {(time.time() - t2) / 60:.1f}min, eval'd {coop_n}")

    # Print
    print(f"\n{'=' * 85}")
    print(f"FINAL RESULTS — Report Generation (208 questions, ACC=R-L≥0.35)")
    print(f"{'=' * 85}")
    print(f"{'Model':<35} {'BLEU-1':>8} {'BLEU-4':>8} {'ROUGE-L':>8} {'METEOR':>8} {'ACC':>8} {'N':>6}")
    print("-" * 85)
    for name, (m, n) in results.items():
        print(f"{name:<35} {m['BLEU-1']:>8.4f} {m['BLEU-4']:>8.4f} {m['ROUGE-L']:>8.4f} "
              f"{m['METEOR']:>8.4f} {m['ACC']:>8.4f} {n:>6}")
    print(f"{'=' * 85}")

    # Save
    out = {name: {"summary": m, "count": n} for name, (m, n) in results.items()}
    with open(f"{RESULTS_DIR}/comparison.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nResults → {RESULTS_DIR}/")
    print(f"Total time: {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
