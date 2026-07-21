#!/usr/bin/env python3
"""
BRCA Subtype Classification — COOP + COMP on WSI-LLaVA.

Task: Given IHC results + WSI image, classify breast cancer molecular subtype.
  Luminal A / Luminal B / HER2-enriched / Basal

Data: data/wsi-bench/questions/Subtype.jsonl (BRCA subset)
Features: data/wsi-bench/features/gigapath/TCGA-BRCA/*.pt (GigaPath features, 162 slides)

Usage:
  python scripts/run_brca_subtype.py --mode both         # run both COOP and COMP
  python scripts/run_brca_subtype.py --mode comp          # COMP only
  python scripts/run_brca_subtype.py --mode both --max-samples 50
"""

import json
import os
import sys
import time
import argparse
from pathlib import Path
from collections import defaultdict

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, "/workspace/yuyu/lib/LLaVA")

from src.services.llava_agents import (
    CooperativePipelineLLaVA,
    OmniPathologistAgentLLaVA,
    generate_response,
    load_pt_image,
)
from src.evaluation.metrics import (
    compute_bleu1, compute_bleu4, compute_rouge_l, compute_meteor, compute_accuracy,
)

# ── CONFIG ──────────────────────────────────────────
MODEL_PATH = "checkpoints/wsi-llava-model"
FEATURE_DIR = "data/wsi-bench/features/gigapath"
QUESTION_FILE = "data/wsi-bench/questions/Subtype.jsonl"
OUTPUT_DIR = "results/brca_subtype"
T = 0.2
# ────────────────────────────────────────────────────


def load_questions(filepath, feature_dir, max_samples=None):
    """Load BRCA subtype questions matched to .pt features."""
    with open(filepath) as f:
        all_qs = [json.loads(l) for l in f if l.strip()]

    # Filter to BRCA only
    brca_qs = [q for q in all_qs if "BRCA" in q.get("image", "")]

    # Build .pt index (maps filename → path)
    pt_index = {}
    for pt in Path(feature_dir).rglob("*.pt"):
        pt_index[pt.name] = pt  # filename.pt

    # Match
    questions = []
    skipped = 0
    for q in brca_qs:
        fname = q["image"].split("/")[-1]  # TCGA-XX-XXXX...UUID.pt
        if fname not in pt_index:
            skipped += 1
            continue

        # Determine question type
        qid = q.get("question_id", "")
        is_choice = "choice" in qid
        prompt = q.get("prompt", q.get("question", ""))

        # For choice questions, ensure prompt ends with answer instruction
        if is_choice and "Answer with just the letter" not in prompt:
            prompt = f"{prompt}\n\nAnswer with just the letter."

        questions.append({
            "question_id": qid,
            "pt_path": str(pt_index[fname]),
            "prompt": prompt,
            "answer": q.get("answer", ""),
            "is_choice": is_choice,
            "task": "Subtype",
        })

    if max_samples and len(questions) > max_samples:
        import random
        random.seed(42)
        questions = random.sample(questions, max_samples)

    print(f"  BRCA subtype questions: {len(brca_qs)}")
    print(f"  Matched to .pt files:  {len(questions)}")
    print(f"  Skipped (no feature):  {skipped}")
    choice_n = sum(1 for q in questions if q["is_choice"])
    print(f"  Choice: {choice_n}, Open: {len(questions) - choice_n}")

    return questions


def evaluate(predictions):
    """Evaluate predictions. Choice Qs use letter ACC, open Qs use ROUGE-L."""
    metrics = defaultdict(list)
    per_task = defaultdict(lambda: defaultdict(list))
    per_sample = []

    for p in predictions:
        ref, hyp = p.get("ground_truth", ""), p.get("output", "")
        is_choice = p.get("is_choice", False)
        if not ref or not hyp:
            continue

        b1 = compute_bleu1(ref, hyp)
        b4 = compute_bleu4(ref, hyp)
        rl = compute_rouge_l(ref, hyp)
        mt = compute_meteor(ref, hyp)
        acc = compute_accuracy(ref, hyp, "choice" if is_choice else "open")

        for name, val in [("BLEU-1", b1), ("BLEU-4", b4),
                           ("ROUGE-L", rl), ("METEOR", mt), ("ACC", acc)]:
            metrics[name].append(val)
            per_task["Subtype"][name].append(val)

        per_sample.append({
            "question_id": p["question_id"],
            "is_choice": is_choice,
            "bleu1": b1, "bleu4": b4, "rouge_l": rl, "meteor": mt, "acc": acc,
        })

    def avg(vals): return sum(vals) / len(vals) if vals else 0.0

    return {
        "summary": {k: {"mean": avg(v), "count": len(v)} for k, v in metrics.items()},
        "per_sample": per_sample,
    }


def print_report(results, label):
    print(f"\n{'─'*50}")
    print(f"  {label}")
    print(f"{'─'*50}")
    s = results["summary"]
    print(f"{'Metric':<12} {'Mean':>8} {'N':>6}")
    print("-" * 28)
    for m in ["BLEU-1", "BLEU-4", "ROUGE-L", "METEOR", "ACC"]:
        print(f"{m:<12} {s[m]['mean']:>8.4f} {s[m]['count']:>6}")


def main():
    parser = argparse.ArgumentParser(description="BRCA Subtype Classification")
    parser.add_argument("--mode", default="both", choices=["coop", "comp", "both"])
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--model-path", default=MODEL_PATH)
    parser.add_argument("--feature-dir", default=FEATURE_DIR)
    parser.add_argument("--question-file", default=QUESTION_FILE)
    args = parser.parse_args()

    t0 = time.time()
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("=" * 60)
    print("BRCA Subtype Classification — COOP + COMP")
    print(f"Task: Molecular subtyping (Luminal A/B, HER2-enriched, Basal)")
    print(f"Features: {args.feature_dir}")
    print("=" * 60)

    # 1. Load data
    print("\n[1/4] Loading BRCA subtype questions...")
    questions = load_questions(args.question_file, args.feature_dir, args.max_samples)

    # 2. Load model
    print("\n[2/4] Loading WSI-LLaVA model...")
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

    disable_torch_init()
    model_name = get_model_name_from_path(args.model_path)
    tokenizer, model, ip, ctx = load_pretrained_model(args.model_path, None, model_name)
    model.eval()
    print(f"  Model loaded: {model_name}")

    def _gen(prompt, img, **kw):
        return generate_response(model, tokenizer, prompt, img, **kw)

    from src.prompts.llava_prompts import COOP_ROLES, COMP_PROMPT

    # Use targeted subtype prompts instead of full report prompts for better accuracy
    subtype_description = (
        "Classify the breast cancer molecular subtype based on the "
        "histopathology image and provided IHC results. "
        "Subtypes: Luminal A (ER+ PR+ HER2- Ki67 low), "
        "Luminal B (ER+ PR+/- HER2-/+ Ki67 high), "
        "HER2-enriched (ER- PR- HER2+), "
        "Basal/Triple-negative (ER- PR- HER2-)."
    )
    # Append subtype context to existing prompts
    import copy
    subtype_roles = copy.deepcopy(COOP_ROLES)
    for key in subtype_roles:
        subtype_roles[key] = subtype_description + "\n\n" + subtype_roles[key]
    subtype_comp = subtype_description + "\n\n" + COMP_PROMPT

    coop = CooperativePipelineLLaVA(generate_fn=_gen, roles=subtype_roles)
    comp = OmniPathologistAgentLLaVA(generate_fn=_gen, system_prompt=subtype_comp)

    all_results = {}

    # 3. Run COOP
    if args.mode in ("coop", "both"):
        print("\n[3/4] Running COOP (4-agent pipeline)...")
        t1 = time.time()
        preds = []
        for i, q in enumerate(questions):
            try:
                img = load_pt_image(q["pt_path"], allocator)
                out = coop.run(img, q["prompt"], temperature=T)
            except Exception as e:
                print(f"  ERR [{i}] {q['question_id']}: {e}")
                out = ""
            preds.append({
                "question_id": q["question_id"],
                "output": out,
                "task": "Subtype",
                "ground_truth": q["answer"],
                "is_choice": q["is_choice"],
            })
            if (i + 1) % 50 == 0:
                print(f"  COOP [{i+1}/{len(questions)}]")

        out_f = os.path.join(OUTPUT_DIR, "brca_subtype_coop.jsonl")
        with open(out_f, "w") as f:
            for p in preds:
                f.write(json.dumps(p, ensure_ascii=False) + "\n")

        results = evaluate(preds)
        all_results["COOP (4-agent)"] = results
        print_report(results, "COOP (4-agent pipeline)")
        print(f"  Done in {(time.time() - t1) / 60:.1f} min")

    # 4. Run COMP
    if args.mode in ("comp", "both"):
        print("\n[4/4] Running COMP (single agent)...")
        t2 = time.time()
        preds = []
        for i, q in enumerate(questions):
            try:
                img = load_pt_image(q["pt_path"], allocator)
                out = comp.generate(img, q["prompt"], temperature=T)
            except Exception as e:
                print(f"  ERR [{i}] {q['question_id']}: {e}")
                out = ""
            preds.append({
                "question_id": q["question_id"],
                "output": out,
                "task": "Subtype",
                "ground_truth": q["answer"],
                "is_choice": q["is_choice"],
            })
            if (i + 1) % 50 == 0:
                print(f"  COMP [{i+1}/{len(questions)}]")

        out_f = os.path.join(OUTPUT_DIR, "brca_subtype_comp.jsonl")
        with open(out_f, "w") as f:
            for p in preds:
                f.write(json.dumps(p, ensure_ascii=False) + "\n")

        results = evaluate(preds)
        all_results["COMP (single agent)"] = results
        print_report(results, "COMP (single agent)")
        print(f"  Done in {(time.time() - t2) / 60:.1f} min")

    # Save summary
    eval_out = {}
    for name, r in all_results.items():
        eval_out[name] = {"summary": r["summary"],
                           "count": r["summary"]["BLEU-1"]["count"]}
    eval_out["config"] = {"temperature": T, "mode": args.mode}
    summary_f = os.path.join(OUTPUT_DIR, "brca_subtype_summary.json")
    with open(summary_f, "w") as f:
        json.dump(eval_out, f, indent=2, ensure_ascii=False)

    # Final report
    print(f"\n{'='*60}")
    print("BRCA SUBTYPE CLASSIFICATION RESULTS")
    print(f"{'='*60}")
    for name, r in all_results.items():
        print(f"\n{name}:")
        s = r["summary"]
        for m in ["BLEU-1", "BLEU-4", "ROUGE-L", "METEOR", "ACC"]:
            print(f"  {m:<10} {s[m]['mean']:.4f}")

    # Compare if both
    if len(all_results) == 2:
        print(f"\n{'─'*40}")
        print("  DELTA: COMP vs COOP")
        print(f"{'─'*40}")
        coop_s = all_results["COOP (4-agent)"]["summary"]
        comp_s = all_results["COMP (single agent)"]["summary"]
        for m in ["BLEU-1", "BLEU-4", "ROUGE-L", "METEOR", "ACC"]:
            delta = comp_s[m]["mean"] - coop_s[m]["mean"]
            arrow = "▲" if delta > 0 else "▼" if delta < 0 else "="
            print(f"  {m:<10} {coop_s[m]['mean']:.4f} → {comp_s[m]['mean']:.4f} "
                  f"{arrow}{delta:+.4f}")

    print(f"\nResults → {OUTPUT_DIR}/")
    print(f"Total time: {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
