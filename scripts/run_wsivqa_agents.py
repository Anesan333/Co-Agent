#!/usr/bin/env python3
"""
run_wsivqa_agents.py — 使用 WSI-VQA 模型运行 multi-agent 推理。

支持模式:
  --mode coop : CooperativePipelineWSIVQA (4-agent 协作管道)
  --mode comp : OmniPathologistAgentWSIVQA (单 agent 端到端)

用法示例:
  # 协作模式
  python run_wsivqa_agents.py --mode coop --checkpoint checkpoints/model_best.pth --max-samples 10

  # 竞争模式
  python run_wsivqa_agents.py --mode comp --checkpoint checkpoints/model_best.pth --max-samples 10
"""

import json
import os
import sys
import time
import argparse
from pathlib import Path
from collections import defaultdict

import torch

# 确保可以导入 WSI-Bench 模块
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.evaluation.evaluator import (
    compute_bleu1, compute_bleu4, compute_rouge_l, compute_meteor, compute_accuracy,
)


def load_questions(filepath: str):
    """加载 JSONL 问题文件."""
    questions = []
    with open(filepath, "r") as f:
        for line in f:
            line = line.strip()
            if line:
                questions.append(json.loads(line))
    return questions


def evaluate(predictions, gt_map):
    """计算 BLEU-1/4, ROUGE-L, METEOR, ACC."""
    def avg(vals):
        return sum(vals) / len(vals) if vals else 0.0

    metrics = defaultdict(list)
    task_metrics = defaultdict(lambda: defaultdict(list))

    for pred in predictions:
        qid = pred["question_id"]
        output = pred.get("output", "")
        task = pred.get("task", "Unknown")
        gt = gt_map.get(qid, "")
        if not gt or not output:
            continue

        is_choice = "_choice_" in qid
        metrics["BLEU-1"].append(compute_bleu1(gt, output))
        metrics["BLEU-4"].append(compute_bleu4(gt, output))
        metrics["ROUGE-L"].append(compute_rouge_l(gt, output))
        metrics["METEOR"].append(compute_meteor(gt, output))
        metrics["ACC"].append(compute_accuracy(gt, output, "choice" if is_choice else "open"))

        for m in ["BLEU-1", "BLEU-4", "ROUGE-L", "METEOR", "ACC"]:
            task_metrics[task][m].append(metrics[m][-1])

    print(f"\n{'='*70}")
    print(f"WSI-VQA Multi-Agent Evaluation Results")
    print(f"{'='*70}")
    print(f"\nEvaluated: {len(metrics['BLEU-1'])} samples")
    print(f"\n{'Metric':<16} {'Mean':>8}")
    print("-" * 26)
    for m in ["BLEU-1", "BLEU-4", "ROUGE-L", "METEOR", "ACC"]:
        print(f"{m:<16} {avg(metrics[m]):>8.4f}")

    if task_metrics:
        print(f"\n{'Task':<24} {'BLEU-1':>7} {'BLEU-4':>7} {'ROUGE-L':>7} {'METEOR':>7} {'ACC':>7} {'N':>5}")
        print("-" * 70)
        for task in sorted(task_metrics):
            tm = task_metrics[task]
            n_t = len(tm["BLEU-1"])
            if n_t == 0:
                continue
            print(f"{task:<24} {avg(tm['BLEU-1']):>7.4f} {avg(tm['BLEU-4']):>7.4f} "
                  f"{avg(tm['ROUGE-L']):>7.4f} {avg(tm['METEOR']):>7.4f} "
                  f"{avg(tm['ACC']):>7.4f} {n_t:>5}")

    return {m: avg(metrics[m]) for m in metrics}


def main():
    parser = argparse.ArgumentParser(
        description="Run WSI-VQA multi-agent inference on WSI-Bench"
    )
    parser.add_argument("--mode", type=str, default="coop",
                        choices=["coop", "comp"],
                        help="Agent mode: coop (4-agent pipeline) or comp (single agent)")
    parser.add_argument("--checkpoint", type=str,
                        default="./checkpoints/model_best.pth",
                        help="Path to WSI-VQA model checkpoint")
    parser.add_argument("--ann-path", type=str, default=None,
                        help="Path to WSI-VQA annotations directory")
    parser.add_argument("--text-extractor", type=str, default="scratch",
                        choices=["scratch", "bioclinicalbert", "pubmedbert"],
                        help="Text extractor type")
    parser.add_argument("--question-file", type=str,
                        default="./questions/Test.jsonl",
                        help="Path to test questions JSONL")
    parser.add_argument("--feature-dir", type=str, default=".",
                        help="Base directory for .pt feature files")
    parser.add_argument("--max-samples", type=int, default=None,
                        help="Limit inference to N samples")
    parser.add_argument("--filter-task", type=str, default=None,
                        help="Only run questions of this task type")
    parser.add_argument("--device", type=str, default="cuda",
                        help="Device: cuda or cpu")
    parser.add_argument("--output", type=str, default="wsivqa_predictions.jsonl",
                        help="Output file for predictions")
    parser.add_argument("--eval-output", type=str, default="wsivqa_eval.json",
                        help="Output file for evaluation metrics")
    args = parser.parse_args()

    # --- 1. Load questions ---
    print(f"Loading questions from {args.question_file}...")
    questions = load_questions(args.question_file)
    print(f"  Loaded {len(questions)} questions")

    if args.filter_task:
        questions = [q for q in questions
                     if q.get("task", q.get("metadata", "")) == args.filter_task]
        print(f"  Filtered to task '{args.filter_task}': {len(questions)} questions")

    if args.max_samples and len(questions) > args.max_samples:
        import random
        random.seed(42)
        questions = random.sample(questions, args.max_samples)
        print(f"  Sampled {args.max_samples} questions")

    # Build GT map
    gt_map = {}
    for q in questions:
        qid = q.get("question_id", q.get("id", ""))
        gt = q.get("answer", q.get("T-answer", ""))
        gt_map[qid] = gt

    # --- 2. Build agent / pipeline ---
    print(f"\nBuilding WSI-VQA {'CooperativePipeline' if args.mode == 'coop' else 'OmniPathologist'}...")

    if args.mode == "coop":
        from src.services.wsivqa_agents import CooperativePipelineWSIVQA
        pipeline = CooperativePipelineWSIVQA(
            checkpoint_path=args.checkpoint,
            ann_path=args.ann_path,
            text_extractor_name=args.text_extractor,
            device=args.device,
        )
    else:
        from src.services.wsivqa_agents import OmniPathologistAgentWSIVQA
        pipeline = OmniPathologistAgentWSIVQA.from_pretrained(
            checkpoint_path=args.checkpoint,
            ann_path=args.ann_path,
            text_extractor_name=args.text_extractor,
            device=args.device,
        )

    # --- 3. Run inference ---
    predictions = []
    matched, skipped = 0, 0
    start = time.time()

    for q in questions:
        qid = q.get("question_id", q.get("id", ""))
        image_key = q.get("image", "")
        prompt = q.get("prompt", q.get("question", ""))
        task = q.get("task", q.get("metadata", "Unknown"))

        pt_path = Path(args.feature_dir) / image_key
        if not pt_path.exists():
            # Try TCGA-* subdirectories
            found = False
            for subdir in Path(args.feature_dir).glob("TCGA-*"):
                candidate = subdir / image_key
                if candidate.exists():
                    pt_path = candidate
                    found = True
                    break
            if not found:
                skipped += 1
                continue
        matched += 1

        try:
            if args.mode == "coop":
                output = pipeline.run(str(pt_path), prompt)
            else:
                output = pipeline.generate(str(pt_path), prompt)
        except Exception as e:
            print(f"\nError on {qid}: {e}")
            output = ""

        predictions.append({
            "question_id": qid,
            "output": output,
            "task": task,
            "ground_truth": gt_map.get(qid, ""),
        })

        if matched <= 3:
            print(f"\n[{task}] Q: {prompt[:80]}...")
            print(f"  → {output[:200]}")

    elapsed = time.time() - start
    print(f"\nMatched: {matched}, Skipped: {skipped}")
    if matched:
        print(f"Time: {elapsed/60:.1f} min ({elapsed/matched:.1f}s/q)")

    # --- 4. Evaluate ---
    results = evaluate(predictions, gt_map)

    # --- 5. Save ---
    with open(args.output, "w") as f:
        for p in predictions:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    print(f"\nPredictions → {args.output}")

    with open(args.eval_output, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Metrics → {args.eval_output}")


if __name__ == "__main__":
    main()
