#!/usr/bin/env python3
"""
compare_base_dpo.py — 对比 WSI-LLaVA Base 模型 vs DPO LoRA 适配器推理结果。

流程:
  Phase 1: 加载 Base 模型 → 推理 → 保存预测 → 释放模型
  Phase 2: 重新加载 Base + LoRA → 推理 → 保存预测 → 释放模型
  Phase 3: 评估两套预测 → 输出对比表格

用法:
  # Report 子集 (208 条, ~15 min)
  /workspace/home/miniconda3/envs/swift_env/bin/python compare_base_dpo.py

  # 指定任务和数量
  /workspace/home/miniconda3/envs/swift_env/bin/python compare_base_dpo.py \
      --task Report --max-samples 50

  # 跑全量
  /workspace/home/miniconda3/envs/swift_env/bin/python compare_base_dpo.py \
      --max-samples 500
"""

import json, os, sys, time, gc, argparse, random
from pathlib import Path
from collections import defaultdict

import torch

# ── LLaVA 导入 ──
_LLAVA_ROOT = "/workspace/jingzhi/llava_eavl/LLaVA"
if _LLAVA_ROOT not in sys.path:
    sys.path.insert(0, _LLAVA_ROOT)

from llava.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN
from llava.conversation import conv_templates
from llava.model.builder import load_pretrained_model
from llava.utils import disable_torch_init
from llava.mm_utils import tokenizer_image_token, get_model_name_from_path
from llava.allocator import Allocator

# ── 指标 ──
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.evaluation.evaluator import (
    compute_bleu1, compute_bleu4, compute_rouge_l, compute_meteor, compute_accuracy,
)
from src.services.llava_agents import generate_response, load_pt_image

# ── 默认路径 ──
MODEL_PATH = "/workspace/wph/WSI-Bench/wsi-llava-model"
FEATURE_DIR = "/workspace/wph/WSI-Bench/WSIBench-pt"
QUESTION_FILE = "/workspace/yuyu/results_data/questions/Test_report.jsonl"
LORA_PATH = "/workspace/yuyu/output-dpo-wsi-bench-wsillava/v2-20260716-101823/checkpoint-188"
OUTPUT_DIR = "/workspace/yuyu/results"

# ── Allocator ──
allocator = Allocator(
    num_experts=32, top_k=1, expert_capacity=64,
    patchs_num=2048, input_dim=1024, expert_ratio=0.25
).eval()




def avg(vals):
    return sum(vals) / len(vals) if vals else 0.0


# ═══════════════════════════════════════════════════════════════════
# 评估
# ═══════════════════════════════════════════════════════════════════

def compute_metrics(predictions):
    """计算 BLEU-1/4, ROUGE-L, METEOR, ACC."""
    metrics = defaultdict(list)
    task_metrics = defaultdict(lambda: defaultdict(list))

    for p in predictions:
        qid = p["question_id"]
        ref = p.get("ground_truth", "")
        hyp = p.get("output", "")
        task = p.get("task", "Unknown")
        if not ref or not hyp:
            continue

        is_choice = "_choice_" in qid
        metrics["BLEU-1"].append(compute_bleu1(ref, hyp))
        metrics["BLEU-4"].append(compute_bleu4(ref, hyp))
        metrics["ROUGE-L"].append(compute_rouge_l(ref, hyp))
        try:
            metrics["METEOR"].append(compute_meteor(ref, hyp))
        except Exception:
            metrics["METEOR"].append(0.0)
        metrics["ACC"].append(compute_accuracy(ref, hyp, "choice" if is_choice else "open"))
        task_metrics[task]["BLEU-1"].append(metrics["BLEU-1"][-1])
        task_metrics[task]["BLEU-4"].append(metrics["BLEU-4"][-1])
        task_metrics[task]["ROUGE-L"].append(metrics["ROUGE-L"][-1])
        task_metrics[task]["METEOR"].append(metrics["METEOR"][-1])
        task_metrics[task]["ACC"].append(metrics["ACC"][-1])

    agg = {m: avg(metrics[m]) for m in ["BLEU-1", "BLEU-4", "ROUGE-L", "METEOR", "ACC"]}
    task_agg = {}
    for task, tm in task_metrics.items():
        task_agg[task] = {m: avg(tm[m]) for m in ["BLEU-1", "BLEU-4", "ROUGE-L", "METEOR", "ACC"]}
        task_agg[task]["count"] = len(tm["BLEU-1"])

    return agg, task_agg, metrics, task_metrics


def print_metrics_table(name, agg, task_agg=None):
    """打印指标汇总表."""
    print(f"\n{'=' * 60}")
    print(f"  {name}")
    print(f"{'=' * 60}")
    print(f"{'Metric':<16} {'Mean':>10}")
    print("-" * 28)
    for m in ["BLEU-1", "BLEU-4", "ROUGE-L", "METEOR", "ACC"]:
        print(f"{m:<16} {agg[m]:>10.4f}")

    if task_agg and len(task_agg) > 1:
        print(f"\n{'Task':<24} {'BLEU-1':>7} {'BLEU-4':>7} {'ROUGE-L':>7} {'METEOR':>7} {'ACC':>7} {'N':>5}")
        print("-" * 70)
        for task in sorted(task_agg.keys()):
            t = task_agg[task]
            print(f"{task:<24} {t['BLEU-1']:>7.4f} {t['BLEU-4']:>7.4f} "
                  f"{t['ROUGE-L']:>7.4f} {t['METEOR']:>7.4f} {t['ACC']:>7.4f} {t['count']:>5}")


def print_comparison(name_base, name_dpo, agg_base, agg_dpo, per_sample_base, per_sample_dpo):
    """打印 Base vs DPO 对比表."""
    METRICS = ["BLEU-1", "BLEU-4", "ROUGE-L", "METEOR", "ACC"]
    print(f"\n{'=' * 70}")
    print(f"  Base vs DPO Comparison")
    print(f"{'=' * 70}")
    print(f"{'Metric':<16} {'Base':>10} {'DPO':>10} {'Delta':>10} {'%Change':>10}")
    print("-" * 56)
    for m in METRICS:
        vb = agg_base[m]
        vd = agg_dpo[m]
        delta = vd - vb
        pct = (delta / vb * 100) if abs(vb) > 1e-8 else 0
        arrow = "▲" if delta > 0 else ("▼" if delta < 0 else "—")
        print(f"{m:<16} {vb:>10.4f} {vd:>10.4f} {delta:>+9.4f} {pct:>+8.1f}% {arrow}")

    # 逐样本改进/退化统计
    if per_sample_base and per_sample_dpo:
        b_map = {p["question_id"]: p for p in per_sample_base}
        d_map = {p["question_id"]: p for p in per_sample_dpo}
        improved, degraded, unchanged = 0, 0, 0
        improvements = []
        degradations = []
        for qid in b_map:
            if qid not in d_map:
                continue
            rl_b = compute_rouge_l(b_map[qid].get("ground_truth", ""), b_map[qid].get("output", ""))
            rl_d = compute_rouge_l(d_map[qid].get("ground_truth", ""), d_map[qid].get("output", ""))
            if rl_d - rl_b > 0.01:
                improved += 1
                improvements.append((qid, rl_b, rl_d, rl_d - rl_b))
            elif rl_b - rl_d > 0.01:
                degraded += 1
                degradations.append((qid, rl_b, rl_d, rl_d - rl_b))
            else:
                unchanged += 1

        print(f"\n{'=' * 70}")
        print(f"  Per-Sample ROUGE-L Analysis (delta > 0.01)")
        print(f"{'=' * 70}")
        print(f"  Improved:  {improved}")
        print(f"  Degraded:  {degraded}")
        print(f"  Unchanged: {unchanged}")

        if improvements:
            print(f"\n  Top 10 Improvements:")
            improvements.sort(key=lambda x: -x[3])
            for qid, rl_b, rl_d, delta in improvements[:10]:
                task = b_map[qid].get("task", "?")
                print(f"    ▲ {task:12s} {rl_b:.3f}→{rl_d:.3f} ({delta:+.3f})  {qid[:50]}")

        if degradations:
            print(f"\n  Top 10 Degradations:")
            degradations.sort(key=lambda x: x[3])
            for qid, rl_b, rl_d, delta in degradations[:10]:
                task = b_map[qid].get("task", "?")
                print(f"    ▼ {task:12s} {rl_b:.3f}→{rl_d:.3f} ({delta:+.3f})  {qid[:50]}")


# ═══════════════════════════════════════════════════════════════════
# 推理
# ═══════════════════════════════════════════════════════════════════

def run_inference(model, tokenizer, questions, gt_map, feat_dir,
                  temperature=0.3, max_new_tokens=300):
    """对 questions 列表执行推理，返回 predictions 列表."""
    predictions = []
    matched, skipped = 0, 0
    start = time.time()

    for i, q in enumerate(questions):
        qid = q.get("question_id", q.get("id", ""))
        image_key = q.get("image", "")
        prompt = q.get("prompt", q.get("question", ""))
        task = q.get("task", q.get("metadata", "Unknown"))

        pt_path = Path(feat_dir) / image_key
        if not pt_path.exists():
            skipped += 1
            continue
        matched += 1

        try:
            image_feat = load_pt_image(str(pt_path), allocator)
            output = generate_response(model, tokenizer, prompt, image_feat,
                                        temperature=temperature, max_new_tokens=max_new_tokens)
        except Exception as e:
            print(f"  ✗ [{i}/{len(questions)}] {qid}: {e}", flush=True)
            output = ""

        predictions.append({
            "question_id": qid,
            "output": output,
            "task": task,
            "ground_truth": gt_map.get(qid, ""),
        })

        if (i + 1) % 20 == 0 or i == 0 or (i + 1) == len(questions):
            elapsed = (time.time() - start) / 60
            rate = matched / max(elapsed, 0.01)
            print(f"  [{i+1}/{len(questions)}] matched={matched} skipped={skipped} "
                  f"{elapsed:.1f}min {rate:.1f}/min", flush=True)

    elapsed = time.time() - start
    print(f"  Done: {matched} matched, {skipped} skipped, {elapsed/60:.1f} min")
    return predictions


def load_questions(question_file, task=None, max_samples=None, seed=42):
    """加载问题文件，可选按任务过滤和限制数量."""
    with open(question_file) as f:
        questions = [json.loads(l) for l in f if l.strip()]

    if task:
        questions = [q for q in questions if q.get("task", "").lower() == task.lower()]
        print(f"  Filtered to task '{task}': {len(questions)} questions")

    if max_samples and len(questions) > max_samples:
        random.seed(seed)
        questions = random.sample(questions, max_samples)
        questions.sort(key=lambda q: q.get("question_id", ""))  # stable order
        print(f"  Sampled {max_samples} questions")

    return questions


# ═══════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="Base vs DPO comparison inference")
    parser.add_argument("--model-path", type=str, default=MODEL_PATH)
    parser.add_argument("--feat-dir", type=str, default=FEATURE_DIR)
    parser.add_argument("--question-file", type=str, default=QUESTION_FILE)
    parser.add_argument("--lora-path", type=str, default=LORA_PATH)
    parser.add_argument("--output-dir", type=str, default=OUTPUT_DIR)
    parser.add_argument("--task", type=str, default=None,
                        help="Filter by task type (e.g. 'Report', 'Subtype')")
    parser.add_argument("--max-samples", type=int, default=None,
                        help="Max samples to evaluate")
    parser.add_argument("--temperature", type=float, default=0.3)
    parser.add_argument("--max-new-tokens", type=int, default=300)
    parser.add_argument("--skip-base", action="store_true",
                        help="Skip base model inference (use existing predictions)")
    parser.add_argument("--skip-dpo", action="store_true",
                        help="Skip DPO model inference (use existing predictions)")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    t0 = time.time()

    tag = ""
    if args.task:
        tag = f"_{args.task.lower()}"
    if args.max_samples:
        tag += f"_{args.max_samples}"

    base_pred_file = f"{args.output_dir}/base_predictions{tag}.jsonl"
    dpo_pred_file = f"{args.output_dir}/dpo_predictions{tag}.jsonl"
    result_file = f"{args.output_dir}/base_vs_dpo_comparison{tag}.json"

    print("=" * 70)
    print("  Base vs DPO Comparison Inference")
    print("=" * 70)
    print(f"  Model:        {args.model_path}")
    print(f"  LoRA:         {args.lora_path}")
    print(f"  Questions:    {args.question_file}")
    print(f"  Task filter:  {args.task or 'none'}")
    print(f"  Max samples:  {args.max_samples or 'all'}")

    # ── 1. Load questions ──
    print(f"\n[1] Loading questions...")
    questions = load_questions(args.question_file, task=args.task, max_samples=args.max_samples)
    print(f"  Total: {len(questions)} questions")

    # Build GT map
    gt_map = {}
    for q in questions:
        qid = q.get("question_id", q.get("id", ""))
        gt = q.get("answer", q.get("T-answer", ""))
        gt_map[qid] = gt

    # ── Phase 1: Base model ──
    print(f"\n{'=' * 70}")
    print(f"  Phase 1: Base Model Inference")
    print(f"{'=' * 70}")

    if os.path.exists(base_pred_file) and args.skip_base:
        print(f"  Using existing predictions: {base_pred_file}")
        with open(base_pred_file) as f:
            base_predictions = [json.loads(l) for l in f if l.strip()]
    else:
        print(f"\n  Loading base model from {args.model_path}...")
        disable_torch_init()
        model_name = get_model_name_from_path(args.model_path)
        tokenizer, model, image_processor, context_len = load_pretrained_model(
            args.model_path, None, model_name
        )
        model.eval()

        print(f"  Running inference on {len(questions)} questions...")
        base_predictions = run_inference(
            model, tokenizer, questions, gt_map, args.feat_dir,
            temperature=args.temperature, max_new_tokens=args.max_new_tokens,
        )

        # Save
        with open(base_pred_file, "w") as f:
            for p in base_predictions:
                f.write(json.dumps(p, ensure_ascii=False) + "\n")
        print(f"  Saved → {base_pred_file}")

        # Free up GPU memory
        del model, tokenizer, image_processor
        gc.collect()
        torch.cuda.empty_cache()
        print(f"  GPU memory released.")

    # ── Phase 2: Base + LoRA ──
    print(f"\n{'=' * 70}")
    print(f"  Phase 2: DPO (Base + LoRA) Inference")
    print(f"{'=' * 70}")

    if os.path.exists(dpo_pred_file) and args.skip_dpo:
        print(f"  Using existing predictions: {dpo_pred_file}")
        with open(dpo_pred_file) as f:
            dpo_predictions = [json.loads(l) for l in f if l.strip()]
    else:
        print(f"\n  Loading base model from {args.model_path}...")
        disable_torch_init()
        model_name = get_model_name_from_path(args.model_path)
        tokenizer, model, image_processor, context_len = load_pretrained_model(
            args.model_path, None, model_name
        )
        model.eval()

        print(f"  Loading LoRA adapter from {args.lora_path}...")
        try:
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, args.lora_path)
            model.eval()
            print(f"  LoRA adapter loaded successfully.")
        except Exception as e:
            print(f"  ERROR loading LoRA: {e}")
            print(f"  Skipping DPO inference.")
            dpo_predictions = base_predictions
            # Still try to save empty results
            with open(dpo_pred_file, "w") as f:
                pass
            return

        print(f"  Running inference on {len(questions)} questions...")
        dpo_predictions = run_inference(
            model, tokenizer, questions, gt_map, args.feat_dir,
            temperature=args.temperature, max_new_tokens=args.max_new_tokens,
        )

        # Save
        with open(dpo_pred_file, "w") as f:
            for p in dpo_predictions:
                f.write(json.dumps(p, ensure_ascii=False) + "\n")
        print(f"  Saved → {dpo_pred_file}")

        del model, tokenizer, image_processor
        gc.collect()
        torch.cuda.empty_cache()
        print(f"  GPU memory released.")

    # ── Phase 3: Evaluate & Compare ──
    print(f"\n{'=' * 70}")
    print(f"  Phase 3: Evaluation & Comparison")
    print(f"{'=' * 70}")

    # Align predictions by question_id for fair comparison
    base_map = {p["question_id"]: p for p in base_predictions}
    dpo_map = {p["question_id"]: p for p in dpo_predictions}
    common_ids = set(base_map.keys()) & set(dpo_map.keys())
    print(f"  Base predictions: {len(base_predictions)}")
    print(f"  DPO predictions:  {len(dpo_predictions)}")
    print(f"  Common samples:   {len(common_ids)}")

    base_aligned = [base_map[qid] for qid in sorted(common_ids)]
    dpo_aligned = [dpo_map[qid] for qid in sorted(common_ids)]

    # Compute metrics
    agg_base, task_agg_base, _, _ = compute_metrics(base_aligned)
    agg_dpo, task_agg_dpo, _, _ = compute_metrics(dpo_aligned)

    print_metrics_table("Base Model", agg_base, task_agg_base)
    print_metrics_table("DPO (Base + LoRA)", agg_dpo, task_agg_dpo)
    print_comparison("Base", "DPO", agg_base, agg_dpo, base_aligned, dpo_aligned)

    # ── 4. Save results ──
    result = {
        "config": {
            "model_path": args.model_path,
            "lora_path": args.lora_path,
            "question_file": args.question_file,
            "task_filter": args.task,
            "max_samples": args.max_samples,
            "temperature": args.temperature,
            "max_new_tokens": args.max_new_tokens,
            "total_questions": len(questions),
            "common_samples": len(common_ids),
        },
        "base": {
            "summary": agg_base,
            "by_task": task_agg_base if len(task_agg_base) > 1 else {},
            "count": len(base_aligned),
        },
        "dpo": {
            "summary": agg_dpo,
            "by_task": task_agg_dpo if len(task_agg_dpo) > 1 else {},
            "count": len(dpo_aligned),
        },
        "delta": {
            m: round(agg_dpo[m] - agg_base[m], 4) for m in agg_base
        },
        "per_sample": [],
    }

    # Per-sample deltas
    for qid in sorted(common_ids):
        bp = base_map[qid]
        dp = dpo_map[qid]
        ref = bp.get("ground_truth", "")
        rl_b = compute_rouge_l(ref, bp.get("output", ""))
        rl_d = compute_rouge_l(ref, dp.get("output", ""))
        result["per_sample"].append({
            "question_id": qid,
            "task": bp.get("task", ""),
            "base_rouge_l": round(rl_b, 4),
            "dpo_rouge_l": round(rl_d, 4),
            "delta_rouge_l": round(rl_d - rl_b, 4),
            "base_output": bp.get("output", ""),
            "dpo_output": dp.get("output", ""),
            "ground_truth": ref,
        })

    with open(result_file, "w") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f"\n  Results saved → {result_file}")

    print(f"\n{'=' * 70}")
    print(f"  Total time: {(time.time()-t0)/60:.1f} min")
    print(f"{'=' * 70}")


if __name__ == "__main__":
    main()
