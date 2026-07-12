"""
evaluate.py — 评估脚本，计算 BLEU-1, BLEU-4, ROUGE-L, METEOR, Accuracy。

对比多智能体系统输出与 WSI-Bench ground truth 答案。
支持评估：竞争智能体 (comp_agent) 和协作管道 (coop_agents)。
"""

import json
import os
import re
import argparse
from collections import defaultdict
from typing import List, Dict, Tuple, Optional

import nltk
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from rouge_score import rouge_scorer

# 尝试导入 METEOR (需要 nltk wordnet)
try:
    from nltk.translate.meteor_score import meteor_score
    _HAS_METEOR = True
except ImportError:
    _HAS_METEOR = False


# =====================================================================
# 指标计算
# =====================================================================

def normalize_text(text: str) -> str:
    """归一化文本：小写、去多余空白、去标点."""
    text = text.lower().strip()
    text = re.sub(r'[^\w\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text)
    return text


def tokenize(text: str) -> List[str]:
    """分词."""
    return normalize_text(text).split()


def compute_bleu(reference: str, candidate: str, weights: Tuple[float, ...]) -> float:
    """计算 BLEU-n 分数."""
    ref_tokens = [tokenize(reference)]
    cand_tokens = tokenize(candidate)
    if not cand_tokens:
        return 0.0
    smooth = SmoothingFunction().method1
    return sentence_bleu(ref_tokens, cand_tokens, weights=weights, smoothing_function=smooth)


def compute_bleu1(reference: str, candidate: str) -> float:
    return compute_bleu(reference, candidate, (1.0, 0, 0, 0))


def compute_bleu4(reference: str, candidate: str) -> float:
    return compute_bleu(reference, candidate, (0.25, 0.25, 0.25, 0.25))


def compute_rouge_l(reference: str, candidate: str) -> float:
    """计算 ROUGE-L F1 分数."""
    scorer = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=True)
    scores = scorer.score(reference, candidate)
    return scores['rougeL'].fmeasure


def compute_meteor(reference: str, candidate: str) -> float:
    """计算 METEOR 分数."""
    if not _HAS_METEOR:
        return 0.0
    ref_tokens = tokenize(reference)
    cand_tokens = tokenize(candidate)
    if not ref_tokens or not cand_tokens:
        return 0.0
    return meteor_score([ref_tokens], cand_tokens)


def compute_accuracy(reference: str, candidate: str, task_type: str = "open") -> float:
    """
    计算准确率。
    - choice 类型：比较选项字母 (A/B/C/D)
    - open 类型：基于关键词重叠的软匹配
    """
    is_choice = task_type == "choice" or (
        "\nA)" in reference or "\nA." in reference or reference.strip() in "ABCD"
    )

    # 提取选择题答案字母
    if is_choice:
        # 尝试从 reference 和 candidate 中提取单个字母答案
        ref_letter = _extract_choice_letter(reference)
        cand_letter = _extract_choice_letter(candidate)
        if ref_letter and cand_letter:
            return 1.0 if ref_letter == cand_letter else 0.0
        # fallback: 精确匹配
        return 1.0 if normalize_text(reference) == normalize_text(candidate) else 0.0

    # 开放题：使用 ROUGE-L ≥ 0.35 作为正确阈值
    rouge = compute_rouge_l(reference, candidate)
    return 1.0 if rouge >= 0.35 else 0.0


def _extract_choice_letter(text: str) -> Optional[str]:
    """从文本中提取选择题答案字母."""
    # 模式：单独的 A, B, C, D, E
    text = text.strip()
    if len(text) == 1 and text.upper() in "ABCDE":
        return text.upper()
    # 模式：A) 或 A. 开头
    m = re.match(r'^([A-E])[\)\.\s]', text)
    if m:
        return m.group(1).upper()
    # 模式：Answer: A
    m = re.search(r'(?:answer|option|choice)\s*(?:is|:)?\s*([A-E])\b', text, re.IGNORECASE)
    if m:
        return m.group(1).upper()
    return None


# =====================================================================
# 数据加载
# =====================================================================

def load_jsonl(filepath: str) -> List[Dict]:
    """加载 JSONL 文件."""
    items = []
    with open(filepath, "r") as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


def load_json(filepath: str) -> List[Dict]:
    """加载 JSON 文件."""
    with open(filepath, "r") as f:
        return json.load(f)


def load_ground_truth(questions_dir: str = "questions") -> Dict[str, Dict]:
    """加载所有问题的 ground truth，以 question_id 为键."""
    gt_map = {}
    for fname in sorted(os.listdir(questions_dir)):
        if not fname.endswith(".jsonl"):
            continue
        fpath = os.path.join(questions_dir, fname)
        items = load_jsonl(fpath)
        for item in items:
            qid = item.get("question_id", item.get("id", ""))
            gt_map[qid] = {
                "answer": item.get("answer", item.get("T-answer", "")),
                "question": item.get("prompt", item.get("question", "")),
            }
    return gt_map


def load_mllm_outputs(output_dir: str = "MLLMs_output") -> Dict[str, Dict[str, str]]:
    """加载 MLLM 输出，结构: {question_id: {model_name: response_text}}."""
    outputs = defaultdict(dict)
    for fname in sorted(os.listdir(output_dir)):
        if not fname.endswith(".jsonl"):
            continue
        model_name = fname.replace(".jsonl", "")
        fpath = os.path.join(output_dir, fname)
        items = load_jsonl(fpath)
        for item in items:
            qid = item["question_id"]
            outputs[qid][model_name] = item.get("text", "")
    return dict(outputs)


def load_classifier_outputs(output_dir: str = "classifier_outputs") -> Dict[str, Dict[str, Dict]]:
    """加载分类器输出，结构: {question_id: {clf_name: {label, confidence}}}."""
    outputs = defaultdict(dict)
    for fname in sorted(os.listdir(output_dir)):
        if not fname.endswith(".jsonl"):
            continue
        clf_name = fname.replace(".jsonl", "")
        fpath = os.path.join(output_dir, fname)
        items = load_jsonl(fpath)
        for item in items:
            qid = item["question_id"]
            outputs[qid][clf_name] = {
                "label": item.get("label", ""),
                "confidence": item.get("confidence", 0.0),
            }
    return dict(outputs)


# =====================================================================
# 智能体系统评估
# =====================================================================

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

        gt_answer = ground_truth[qid]["answer"]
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
    # 摘要（不含 per_sample 详细数据）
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

    # 保存详细 per-sample 结果（CSV 方便查看）
    csv_path = output_path.replace(".json", "_per_sample.csv")
    with open(csv_path, "w") as f:
        f.write("question_id,task,BLEU-1,BLEU-4,ROUGE-L,METEOR,ACC,ground_truth,prediction\n")
        for s in metrics.get("per_sample", []):
            f.write(f'{s["question_id"]},{s["task"]},{s["BLEU-1"]:.4f},{s["BLEU-4"]:.4f},'
                    f'{s["ROUGE-L"]:.4f},{s["METEOR"]:.4f},{s["ACC"]:.4f},'
                    f'"{s["ground_truth"].replace(chr(34), chr(39))}",'
                    f'"{s["prediction"].replace(chr(34), chr(39))}"\n')
    print(f"Per-sample results saved to {csv_path}")


# =====================================================================
# 主入口
# =====================================================================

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
        # 从文件加载预测
        preds = load_jsonl(args.predictions)
        print(f"  Loaded {len(preds)} predictions from {args.predictions}")
    elif args.demo:
        # Demo 模式：使用 MLLM 输出作为 agent 预测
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
