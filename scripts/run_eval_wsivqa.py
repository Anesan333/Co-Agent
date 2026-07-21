#!/usr/bin/env python3
"""
用 COOP / COMP agent 在 WSI-VQA 数据集上评测。

数据流向:
  WSI-VQA annotations (JSON) → 适配 → COOP/COMP pipeline
  CONCH features (.pt) → Allocator → WSI-LLaVA model

用法:
  python scripts/run_eval_wsivqa.py --mode both --split test --max-samples 10
  python scripts/run_eval_wsivqa.py --mode comp --split test
"""

import json, os, sys, time, argparse, re
from pathlib import Path
from collections import defaultdict

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, "/workspace/yuyu/lib/LLaVA")  # WSI-LLaVA library

# ── CONFIG ──────────────────────────────────────────
MODEL_PATH = "checkpoints/wsi-llava-model"
FEATURE_DIR = "data/wsi-vqa/features/gigapath"  # GigaPath features (correct for WSI-LLaVA)
ANNOTATION_DIR = "data/wsi-vqa/annotations"
OUTPUT_COOP = "data/results_data/wsivqa_coop_preds.jsonl"
OUTPUT_COMP = "data/results_data/wsivqa_comp_preds.jsonl"
OUTPUT_EVAL = "data/results_data/wsivqa_agent_eval.json"
T = 0.2
MAX_SAMPLES = None
# ────────────────────────────────────────────────────

from src.services.llava_agents import (
    CooperativePipelineLLaVA,
    OmniPathologistAgentLLaVA,
    generate_response,
    load_pt_image,
)
from src.prompts.llava_prompts import COOP_ROLES, COMP_PROMPT
from src.evaluation.metrics import (
    compute_bleu1, compute_bleu4, compute_rouge_l, compute_meteor, compute_accuracy,
)


# ── WSI-VQA 数据加载 ────────────────────────────────

def load_wsivqa(split="test", max_samples=None, feature_dir=FEATURE_DIR):
    """加载 WSI-VQA 数据，匹配到 .pt 特征文件。

    Returns:
        questions: [{"question_id", "image_key", "prompt", "answer", "task", "has_choices"}, ...]
        gt_map: {question_id: str}
    """
    fpath = os.path.join(ANNOTATION_DIR, f"WsiVQA_{split}.json")
    with open(fpath) as f:
        data = json.load(f)

    # Build .pt index — maps short slide IDs (e.g. TCGA-A1-A0SF) to .pt file paths
    pt_dir = Path(feature_dir)
    pt_index = {}
    if pt_dir.exists():
        for pt_file in pt_dir.rglob("*.pt"):
            stem = pt_file.stem
            # GigaPath features use full SVS name: TCGA-XX-XXXX-...UUID
            # WSI-VQA annotations use short ID: TCGA-XX-XXXX
            # Build both mappings
            pt_index[stem] = str(pt_file)  # full name
            # Also map short ID (first 3 segments)
            parts = stem.split('-')
            if len(parts) >= 3:
                short_id = '-'.join(parts[:3])
                pt_index[short_id] = str(pt_file)

    questions = []
    skipped = 0
    for i, item in enumerate(data):
        slide_id = item["Id"]
        if slide_id not in pt_index:
            skipped += 1
            continue

        question = item["Question"]
        choices = item.get("Choice")

        # Build prompt
        prompt = question
        if choices:
            letters = ["A", "B", "C", "D", "E", "F"]
            opts = "\n".join(f"  {letters[j]}) {c}" for j, c in enumerate(choices))
            prompt = f"{question}\nOptions:\n{opts}\n\nAnswer with just the letter."
            # Build letter → text mapping for ACC evaluation
            letter_map = {letters[j]: c for j, c in enumerate(choices)}
        else:
            # Short answer — suppress long report generation
            prompt = f"{question}\nAnswer concisely in a few words only. Do NOT write a full report."
            letter_map = None

        questions.append({
            "question_id": f"{slide_id}_q{i:03d}",
            "image_key": slide_id,
            "pt_path": pt_index[slide_id],
            "prompt": prompt,
            "answer": item["Answer"],
            "task": classify_task(question),
            "has_choices": bool(choices),
            "choices": choices,            # original choice texts for evaluation
            "letter_map": letter_map,       # {letter: text} for choice questions
            "raw_question": question,
        })

    if max_samples and len(questions) > max_samples:
        import random
        random.seed(42)
        questions = random.sample(questions, max_samples)

    print(f"Loaded {len(questions)} questions (skipped {skipped} without CONCH features)")
    return questions


def classify_task(question: str) -> str:
    """从问题文本推测任务类型。"""
    q = question.lower()
    if "histological_type" in q or "tumour type" in q or "tumor type" in q:
        return "Classification"
    if "grade" in q or "nuclear" in q:
        return "Grade"
    if "stage" in q:
        return "Stage"
    if "size" in q:
        return "Size"
    if "survival" in q or "vital" in q:
        return "Prognosis"
    if "diagnosis" in q:
        return "Diagnosis"
    if any(k in q for k in ["receptor", "her2", "er ", "pr ", "ki67", "p53"]):
        return "Biomarker"
    if "age" in q:
        return "Demographics"
    if "site" in q or "laterality" in q:
        return "Site"
    if "margin" in q:
        return "Margin"
    if "node" in q or "sentinel" in q or "ln " in q:
        return "LymphNode"
    return "Other"


# ── 评估 ─────────────────────────────────────────────

def avg(vals):
    return sum(vals) / len(vals) if vals else 0.0


def wsi_accuracy(ref, hyp, has_choices, letter_map):
    """WSI-VQA style accuracy.

    Choice questions: map predicted letter → choice text, compare with GT.
    Open questions: ROUGE-L >= 0.35 threshold.
    """
    if has_choices:
        # If model output can be mapped via letter_map, compare the mapped text
        hyp_stripped = hyp.strip().upper()
        if letter_map and len(hyp_stripped) <= 2 and hyp_stripped in letter_map:
            mapped = letter_map[hyp_stripped]
            hyp = mapped
        # Use ROUGE-L for fuzzy comparison (handles slight wording differences)
        return 1.0 if compute_rouge_l(ref, hyp) >= 0.40 else 0.0
    else:
        # Open-ended: ROUGE-L threshold
        return 1.0 if compute_rouge_l(ref, hyp) >= 0.35 else 0.0

        for metric_name, val in [("BLEU-1", b1), ("BLEU-4", b4), ("ROUGE-L", rl),
                                  ("METEOR", mt), ("ACC", acc)]:
            m[metric_name].append(val)
            per_task[task][metric_name].append(val)

        per_sample.append({
            "question_id": p["question_id"], "task": task,
            "bleu1": b1, "bleu4": b4, "rouge_l": rl, "meteor": mt, "acc": acc,
        })

    return {
        "summary": {k: {"mean": avg(v), "std": (sum((x - avg(v))**2 for x in v)/len(v))**0.5 if v else 0, "count": len(v)}
                    for k, v in m.items()},
        "per_task": {task: {k: {"mean": avg(vals), "count": len(vals)}
                           for k, vals in tm.items()}
                     for task, tm in sorted(per_task.items())},
        "per_sample": per_sample,
    }


def print_report(results, label):
    print(f"\n{'='*70}")
    print(f"  {label}")
    print(f"{'='*70}")
    s = results["summary"]
    print(f"{'Metric':<12} {'Mean':>8} {'Std':>8}  {'N':>6}")
    print("-" * 38)
    for m_name in ["BLEU-1", "BLEU-4", "ROUGE-L", "METEOR", "ACC"]:
        v = s[m_name]
        print(f"{m_name:<12} {v['mean']:>8.4f} {v['std']:>8.4f}  {v['count']:>6}")

    print(f"\n{'Task':<22} {'BLEU-1':>7} {'BLEU-4':>7} {'ROUGE-L':>7} {'METEOR':>7} {'ACC':>7} {'N':>5}")
    print("-" * 68)
    for task, tm in results["per_task"].items():
        n = tm["BLEU-1"]["count"]
        print(f"{task:<22} {tm['BLEU-1']['mean']:>7.4f} {tm['BLEU-4']['mean']:>7.4f} "
              f"{tm['ROUGE-L']['mean']:>7.4f} {tm['METEOR']['mean']:>7.4f} "
              f"{tm['ACC']['mean']:>7.4f} {n:>5}")


# ── Main ─────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="COOP/COMP on WSI-VQA dataset")
    parser.add_argument("--mode", default="both", choices=["coop", "comp", "both"])
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--max-samples", type=int, default=MAX_SAMPLES)
    parser.add_argument("--model-path", default=MODEL_PATH)
    parser.add_argument("--feature-dir", default=FEATURE_DIR)
    args = parser.parse_args()

    print("=" * 60)
    print(f"COOP + COMP → WSI-VQA ({args.split} split)")
    print(f"Model: {args.model_path}")
    print(f"Features: {args.feature_dir}")
    print("=" * 60)

    # 1. Load data
    print("\n[1/4] Loading WSI-VQA data...")
    questions = load_wsivqa(args.split, args.max_samples, args.feature_dir)
    gt_map = {q["question_id"]: q["answer"] for q in questions}
    print(f"  Questions: {len(questions)}, Tasks: {len(set(q['task'] for q in questions))}")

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

    # Build generate_fn
    def _gen(prompt, img, **kw):
        return generate_response(model, tokenizer, prompt, img, **kw)

    coop = CooperativePipelineLLaVA(generate_fn=_gen, roles=COOP_ROLES)
    comp = OmniPathologistAgentLLaVA(generate_fn=_gen, system_prompt=COMP_PROMPT)

    all_results = {}

    # 3. Run COOP
    if args.mode in ("coop", "both"):
        print(f"\n[3/4] Running COOP (4-agent pipeline)...")
        t0 = time.time()
        preds = []
        for i, q in enumerate(questions):
            try:
                img = load_pt_image(q["pt_path"], allocator)
                out = coop.run(img, q["prompt"], temperature=T)
            except Exception as e:
                print(f"  ERR [{i}] {q['question_id']}: {e}")
                out = ""
            preds.append({
                "question_id": q["question_id"], "output": out,
                "task": q["task"], "ground_truth": q["answer"],
                "has_choices": q["has_choices"],
            })
            if (i + 1) % 50 == 0:
                print(f"  COOP [{i+1}/{len(questions)}]")

        with open(OUTPUT_COOP, "w") as f:
            for p in preds: f.write(json.dumps(p, ensure_ascii=False) + "\n")

        results = evaluate(preds)
        all_results["COOP (4-agent)"] = results
        print_report(results, "COOP (4-agent pipeline)")
        print(f"  Done in {(time.time()-t0)/60:.1f} min")

    # 4. Run COMP
    if args.mode in ("comp", "both"):
        print(f"\n[4/4] Running COMP (single agent)...")
        t0 = time.time()
        preds = []
        for i, q in enumerate(questions):
            try:
                img = load_pt_image(q["pt_path"], allocator)
                out = comp.generate(img, q["prompt"], temperature=T)
            except Exception as e:
                print(f"  ERR [{i}] {q['question_id']}: {e}")
                out = ""
            preds.append({
                "question_id": q["question_id"], "output": out,
                "task": q["task"], "ground_truth": q["answer"],
                "has_choices": q["has_choices"],
            })
            if (i + 1) % 50 == 0:
                print(f"  COMP [{i+1}/{len(questions)}]")

        with open(OUTPUT_COMP, "w") as f:
            for p in preds: f.write(json.dumps(p, ensure_ascii=False) + "\n")

        results = evaluate(preds)
        all_results["COMP (single agent)"] = results
        print_report(results, "COMP (single agent)")
        print(f"  Done in {(time.time()-t0)/60:.1f} min")

    # Save eval summary
    eval_out = {}
    for name, r in all_results.items():
        eval_out[name] = {"summary": r["summary"], "per_task": r["per_task"],
                          "count": r["summary"]["BLEU-1"]["count"]}
    eval_out["config"] = {"mode": args.mode, "split": args.split,
                          "temperature": T, "feature_dir": args.feature_dir}
    with open(OUTPUT_EVAL, "w") as f:
        json.dump(eval_out, f, indent=2, ensure_ascii=False)
    print(f"\nResults → {OUTPUT_EVAL}")

    # Compare
    if len(all_results) == 2:
        print(f"\n{'─'*50}")
        print("  DELTA: COMP vs COOP")
        print(f"{'─'*50}")
        coop_s = all_results["COOP (4-agent)"]["summary"]
        comp_s = all_results["COMP (single agent)"]["summary"]
        for m_name in ["BLEU-1", "BLEU-4", "ROUGE-L", "METEOR", "ACC"]:
            c_val = comp_s[m_name]["mean"]
            o_val = coop_s[m_name]["mean"]
            delta = c_val - o_val
            arrow = "▲" if delta > 0 else "▼"
            pct = (delta / o_val * 100) if o_val else 0
            print(f"  {m_name:<12} {o_val:.4f} → {c_val:.4f} {arrow}{delta:+.4f} ({pct:+.1f}%)")


if __name__ == "__main__":
    main()
