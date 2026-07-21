"""
evaluator.py — 向后兼容入口，实际实现已拆分到子模块。

子模块:
  - src.evaluation.metrics: 指标计算函数（compute_bleu1/4, compute_rouge_l, compute_meteor, compute_accuracy, normalize_text, tokenize）
  - src.evaluation.runner:  评估流程编排（evaluate_system_outputs, print_results, save_results）

IO 函数已移至:
  - src.utils.io: load_jsonl, load_json, load_ground_truth, load_mllm_outputs, load_classifier_outputs

向后兼容: 仍可从 src.evaluation.evaluator 导入旧接口，但推荐从新位置导入。
"""

import argparse

import nltk

# ── 重导出指标函数（向后兼容） ──
from src.evaluation.metrics import (
    compute_bleu,
    compute_bleu1,
    compute_bleu4,
    compute_rouge_l,
    compute_meteor,
    compute_accuracy,
    normalize_text,
    tokenize,
)

# ── 重导出评估流程函数（向后兼容） ──
from src.evaluation.runner import (
    evaluate_system_outputs,
    print_results,
    save_results,
)

# ── 重导出 IO 函数（向后兼容） ──
from src.utils.io import (
    load_jsonl,
    load_json,
    load_ground_truth,
    load_mllm_outputs,
    load_classifier_outputs,
)


# ══════════════════════════════════════════════════════════════════
# CLI 入口（保持不变）
# ══════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="Evaluate WSI-Bench agent outputs")
    parser.add_argument("--predictions", "-p", default=None,
                        help="Path to predictions JSONL file (if pre-computed)")
    parser.add_argument("--questions-dir", default="questions",
                        help="Directory with ground truth questions")
    parser.add_argument("--output", "-o", default="evaluation_results.json",
                        help="Output path for results")
    parser.add_argument("--demo", action="store_true",
                        help="Run demo evaluation with MLLM outputs")
    args = parser.parse_args()

    # 下载 nltk 数据（如果需要）
    try:
        nltk.data.find('tokenizers/punkt')
    except LookupError:
        nltk.download('punkt', quiet=True)
    try:
        nltk.data.find('wordnet')
    except LookupError:
        nltk.download('wordnet', quiet=True)
        nltk.download('omw-1.4', quiet=True)

    # 加载 ground truth
    print(f"Loading ground truth from {args.questions_dir}/...")
    gt_map = load_ground_truth(args.questions_dir)
    print(f"  Loaded {len(gt_map)} ground truth entries")

    if args.predictions:
        preds = load_jsonl(args.predictions)
        print(f"  Loaded {len(preds)} predictions from {args.predictions}")
    elif args.demo:
        print("Demo mode: using MLLM outputs as predictions...")
        mllm_outputs = load_mllm_outputs()
        preds = []
        for qid, model_outputs in mllm_outputs.items():
            for model_name, text in model_outputs.items():
                task = "Unknown"
                if "_choice_" in qid:
                    task = qid.split("_")[0]
                elif qid.startswith("Conversation_"):
                    task = "Report"
                else:
                    parts = qid.split("_", 1)
                    task = parts[0] if parts else "Unknown"

                preds.append({
                    "question_id": qid,
                    "output": text,
                    "task": task,
                    "model": model_name,
                })
        print(f"  Built {len(preds)} prediction entries from MLLM outputs")
    else:
        print("No predictions provided. Use --predictions FILE or --demo")
        return

    # 评估
    metrics = evaluate_system_outputs(preds, gt_map)

    # 打印和保存
    print_results(metrics)
    save_results(metrics, args.output)


if __name__ == "__main__":
    main()
