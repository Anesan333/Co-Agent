"""
runner.py — 评估流程编排。

提供: evaluate_system_outputs(), print_results(), save_results().
"""

import json
from collections import defaultdict
from typing import List, Dict

from src.evaluation.metrics import (
    compute_bleu1, compute_bleu4, compute_rouge_l, compute_meteor, compute_accuracy,
)


def evaluate_system_outputs(predictions: List[Dict], ground_truth: Dict[str, Dict]) -> Dict:
    """
    评估系统输出。

    Args:
        predictions: [{"question_id": ..., "output": ..., "task": ...}, ...]
        ground_truth: {question_id: {"answer": ..., "question": ...}}
    Returns:
        包含所有指标的 dict
    """
    metrics = {
        "BLEU-1": [],
        "BLEU-4": [],
        "ROUGE-L": [],
        "METEOR": [],
        "ACC": [],
        "task_metrics": defaultdict(lambda: {"BLEU-1": [], "BLEU-4": [], "ROUGE-L": [], "METEOR": [], "ACC": []}),
        "per_sample": [],
    }

    for pred in predictions:
        qid = pred["question_id"]
        pred_text = pred.get("output", pred.get("text", ""))
        task = pred.get("task", "Unknown")

        if qid not in ground_truth:
            continue

        # 兼容两种 gt 格式: {qid: "answer string"} 或 {qid: {answer: "answer string"}}
        gt_entry = ground_truth[qid]
        if isinstance(gt_entry, str):
            gt_answer = gt_entry
        elif isinstance(gt_entry, dict):
            gt_answer = gt_entry.get("answer", gt_entry.get("T-answer", ""))
        else:
            gt_answer = str(gt_entry)
        if not gt_answer or not pred_text:
            continue

        # 判断题型
        is_choice = "_choice_" in qid or qid.startswith("Diagnosis_choice") or \
                    qid.startswith("Morphology_choice") or qid.startswith("Stage_choice")

        b1 = compute_bleu1(gt_answer, pred_text)
        b4 = compute_bleu4(gt_answer, pred_text)
        rl = compute_rouge_l(gt_answer, pred_text)
        mt = compute_meteor(gt_answer, pred_text)
        acc = compute_accuracy(gt_answer, pred_text, "choice" if is_choice else "open")

        metrics["BLEU-1"].append(b1)
        metrics["BLEU-4"].append(b4)
        metrics["ROUGE-L"].append(rl)
        metrics["METEOR"].append(mt)
        metrics["ACC"].append(acc)

        metrics["task_metrics"][task]["BLEU-1"].append(b1)
        metrics["task_metrics"][task]["BLEU-4"].append(b4)
        metrics["task_metrics"][task]["ROUGE-L"].append(rl)
        metrics["task_metrics"][task]["METEOR"].append(mt)
        metrics["task_metrics"][task]["ACC"].append(acc)

        metrics["per_sample"].append({
            "question_id": qid,
            "task": task,
            "ground_truth": gt_answer[:200],
            "prediction": pred_text[:200],
            "BLEU-1": b1,
            "BLEU-4": b4,
            "ROUGE-L": rl,
            "METEOR": mt,
            "ACC": acc,
        })

    return metrics


def print_results(metrics: Dict):
    """打印评估结果."""
    def mean_std(vals):
        if not vals:
            return 0, 0
        m = sum(vals) / len(vals)
        s = (sum((v - m) ** 2 for v in vals) / len(vals)) ** 0.5
        return m, s

    print("\n" + "=" * 70)
    print("EVALUATION RESULTS")
    print("=" * 70)

    n = len(metrics["BLEU-1"])
    print(f"\nTotal samples evaluated: {n}")

    print(f"\n{'Metric':<16} {'Mean':>8} {'Std':>8}")
    print("-" * 34)
    for metric_name in ["BLEU-1", "BLEU-4", "ROUGE-L", "METEOR", "ACC"]:
        m, s = mean_std(metrics[metric_name])
        print(f"{metric_name:<16} {m:>8.4f} {s:>8.4f}")

    # 按任务类型
    if metrics["task_metrics"]:
        print(f"\n{'─' * 70}")
        print("PER-TASK BREAKDOWN")
        print(f"{'─' * 70}")
        print(f"{'Task':<24} {'BLEU-1':>8} {'BLEU-4':>8} {'ROUGE-L':>8} {'METEOR':>8} {'ACC':>8} {'N':>6}")
        print("-" * 70)
        for task in sorted(metrics["task_metrics"].keys()):
            tm = metrics["task_metrics"][task]
            n_t = len(tm["BLEU-1"])
            if n_t == 0:
                continue
            b1 = mean_std(tm["BLEU-1"])[0]
            b4 = mean_std(tm["BLEU-4"])[0]
            rl = mean_std(tm["ROUGE-L"])[0]
            mt = mean_std(tm["METEOR"])[0]
            acc = mean_std(tm["ACC"])[0]
            print(f"{task:<24} {b1:>8.4f} {b4:>8.4f} {rl:>8.4f} {mt:>8.4f} {acc:>8.4f} {n_t:>6}")


def save_results(metrics: Dict, output_path: str = "evaluation_results.json"):
    """保存详细评估结果."""
    summary = {
        k: {
            "mean": sum(v) / len(v) if v else 0,
            "std": (sum((x - sum(v)/len(v))**2 for x in v) / len(v))**0.5 if v else 0,
            "count": len(v),
        }
        for k, v in metrics.items()
        if k not in ("task_metrics", "per_sample")
    }

    # 按任务指标
    task_summary = {}
    for task, tm in metrics.get("task_metrics", {}).items():
        task_summary[task] = {}
        for mname in ["BLEU-1", "BLEU-4", "ROUGE-L", "METEOR", "ACC"]:
            vals = tm[mname]
            task_summary[task][mname] = {
                "mean": sum(vals) / len(vals) if vals else 0,
                "count": len(vals),
            }

    output = {
        "summary": summary,
        "task_summary": task_summary,
    }

    with open(output_path, "w") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
    print(f"\nResults saved to {output_path}")

    # 保存详细 per-sample 结果（CSV）
    csv_path = output_path.replace(".json", "_per_sample.csv")
    with open(csv_path, "w") as f:
        f.write("question_id,task,BLEU-1,BLEU-4,ROUGE-L,METEOR,ACC,ground_truth,prediction\n")
        for s in metrics.get("per_sample", []):
            f.write(f'{s["question_id"]},{s["task"]},{s["BLEU-1"]:.4f},{s["BLEU-4"]:.4f},'
                    f'{s["ROUGE-L"]:.4f},{s["METEOR"]:.4f},{s["ACC"]:.4f},'
                    f'"{s["ground_truth"].replace(chr(34), chr(39))}",'
                    f'"{s["prediction"].replace(chr(34), chr(39))}"\n')
    print(f"Per-sample results saved to {csv_path}")
