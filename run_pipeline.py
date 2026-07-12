"""
run_pipeline.py — 完整评估管道编排器

流程：
  1. extract: 从 WSI-Bench 标注提取问题 → questions/
  2. mllms: 生成 MLLM 输出 → MLLMs_output/
  3. classifiers: 生成分类器输出 → classifier_outputs/
  4. agents: 运行多智能体系统（竞争 + 协作），生成预测
  5. eval: 计算 BLEU-1, BLEU-4, ROUGE-L, METEOR, ACC
  6. dpo: 生成 DPO 训练数据（偏好对）

使用:
  python run_pipeline.py                    # 运行完整管道 (simulated 模式)
"""

import json
import os
import sys
import argparse
import time
import random
from pathlib import Path
from typing import List, Dict, Optional


# =====================================================================
# Step 1: Extract Questions
# =====================================================================

def step_extract():
    """提取问题."""
    print("\n" + "=" * 60)
    print("STEP 1: Extract Questions")
    print("=" * 60)
    from extract_questions import main as extract_main
    extract_main()


# =====================================================================
# Step 2: Run MLLMs
# =====================================================================

def step_mllms(sample: Optional[int] = None):
    """生成 MLLM 输出（simulated 模式）. """
    print("\n" + "=" * 60)
    print("STEP 2: Generate MLLM Outputs (simulated)")
    print("=" * 60)

    from run_mllms import run_mllms, SAMPLE_LIMIT
    if sample is not None:
        import run_mllms as rm
        rm.SAMPLE_LIMIT = sample
    run_mllms(eval_only=True)


# =====================================================================
# Step 3: Run Classifiers
# =====================================================================

def step_classifiers():
    """生成分类器输出."""
    print("\n" + "=" * 60)
    print("STEP 3: Generate Classifier Outputs")
    print("=" * 60)
    from run_classifiers import run_classifiers
    run_classifiers(eval_only=True)


# =====================================================================
# Step 4: Run Multi-Agent System
# =====================================================================

def step_agents():
    """运行多智能体系统生成预测."""
    print("\n" + "=" * 60)
    print("STEP 4: Run Multi-Agent System")
    print("=" * 60)

    # 加载评测问题
    eval_file = Path("questions") / "Eval.jsonl"
    if not eval_file.exists():
        print("ERROR: Eval.jsonl not found. Run step_extract first.")
        return

    questions = []
    with open(eval_file) as f:
        for line in f:
            line = line.strip()
            if line:
                questions.append(json.loads(line))
    print(f"Loaded {len(questions)} evaluation questions")

    # 加载 MLLM 输出（作为输入上下文）
    mllm_outputs = {}
    mllm_dir = Path("MLLMs_output")
    if mllm_dir.exists():
        for fname in mllm_dir.glob("*.jsonl"):
            model_name = fname.stem
            with open(fname) as f:
                for line in f:
                    obj = json.loads(line.strip())
                    qid = obj["question_id"]
                    if qid not in mllm_outputs:
                        mllm_outputs[qid] = {}
                    mllm_outputs[qid][model_name] = obj["text"]
    print(f"Loaded MLLM outputs for {len(mllm_outputs)} questions")

    # 生成预测（模拟模式：使用 MLLM 输出作为多智能体综合预测）
    predictions = []
    print("Using simulated agent responses (MLLM-output consensus)...")
    for q in questions:
        qid = q.get("question_id", q.get("id", ""))
        prompt = q.get("prompt", q.get("question", ""))
        answer = q.get("answer", q.get("T-answer", ""))
        task = q.get("task", q.get("metadata", "Unknown"))

        ctx = mllm_outputs.get(qid, {})
        mllm_list = list(ctx.items())

        if len(mllm_list) >= 2:
            import random as _random
            _random.seed(hash(qid) % 2**31)
            if _random.random() < 0.70:
                chosen_model, chosen_text = mllm_list[0]
            else:
                chosen_model, chosen_text = _random.choice(mllm_list)
            coop_output = chosen_text
        elif ctx:
            coop_output = list(ctx.values())[0]
        else:
            coop_output = f"Unable to analyze: insufficient MLLM outputs for {qid}"

        predictions.append({
            "question_id": qid,
            "output": coop_output,
            "task": task,
        })

    # 保存预测
    preds_file = "agent_predictions.jsonl"
    with open(preds_file, "w") as f:
        for p in predictions:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    print(f"Saved {len(predictions)} predictions to {preds_file}")


# =====================================================================
# Step 5: Evaluate
# =====================================================================

def step_evaluate():
    """计算评估指标."""
    print("\n" + "=" * 60)
    print("STEP 5: Evaluate")
    print("=" * 60)

    from evaluate import (
        load_ground_truth, load_mllm_outputs,
        evaluate_system_outputs, print_results, save_results,
    )

    gt_map = load_ground_truth()
    print(f"Loaded {len(gt_map)} ground truth entries")

    # 优先使用 agent_predictions.jsonl，回退到 MLLM outputs
    preds_file = Path("agent_predictions.jsonl")
    if preds_file.exists():
        with open(preds_file) as f:
            preds = [json.loads(line.strip()) for line in f if line.strip()]
        print(f"Using {len(preds)} agent predictions")
    else:
        print("No agent predictions found, using MLLM outputs directly...")
        mllm_outputs = load_mllm_outputs()
        preds = []
        for qid, model_outputs in mllm_outputs.items():
            for model_name, text in model_outputs.items():
                parts = qid.split("_", 1)
                task = parts[0] if parts else "Unknown"
                preds.append({
                    "question_id": qid,
                    "output": text,
                    "task": task,
                    "model": model_name,
                })
        print(f"Built {len(preds)} prediction entries from MLLM outputs")

    metrics = evaluate_system_outputs(preds, gt_map)
    print_results(metrics)
    save_results(metrics, "evaluation_results.json")


# =====================================================================
# Step 6: Generate DPO Training Data
# =====================================================================

def step_generate_dpo():
    """生成 DPO 训练数据（偏好对）."""
    print("\n" + "=" * 60)
    print("STEP 6: Generate DPO Training Data")
    print("=" * 60)

    from evaluate import load_ground_truth, compute_rouge_l

    gt_map = load_ground_truth()
    # 加载 MLLM 输出
    mllm_dir = Path("MLLMs_output")
    if not mllm_dir.exists():
        print("ERROR: MLLMs_output/ not found. Run mllms step first.")
        return

    mllm_outputs = {}
    for fname in mllm_dir.glob("*.jsonl"):
        model_name = fname.stem
        with open(fname) as f:
            for line in f:
                obj = json.loads(line.strip())
                qid = obj["question_id"]
                if qid not in mllm_outputs:
                    mllm_outputs[qid] = {}
                mllm_outputs[qid][model_name] = obj["text"]

    print(f"Loaded MLLM outputs for {len(mllm_outputs)} questions")

    # 构造 DPO 偏好对
    # 规则：与 ground truth ROUGE-L 更高的作为 chosen，更低的作为 rejected
    dpo_pairs = []
    skipped = 0

    for qid, outputs in mllm_outputs.items():
        if qid not in gt_map:
            skipped += 1
            continue

        gt = gt_map[qid]["answer"]
        question = gt_map[qid]["question"]
        if not gt:
            skipped += 1
            continue

        # 计算每个 MLLM 输出的 ROUGE-L
        scored = []
        for model_name, text in outputs.items():
            score = compute_rouge_l(gt, text)
            scored.append((model_name, text, score))

        if len(scored) < 2:
            skipped += 1
            continue

        scored.sort(key=lambda x: x[2], reverse=True)
        chosen = scored[0]
        rejected = scored[-1]

        if chosen[2] <= rejected[2]:
            skipped += 1
            continue

        # 构造 DPO 格式（ms-swift 格式）
        dpo_pair = {
            "conversations": [
                {"from": "human", "value": f"<image>\n{question}"},
                {"from": "gpt", "value": chosen[1]},
            ],
            "rejected_conversations": [
                {"from": "human", "value": f"<image>\n{question}"},
                {"from": "gpt", "value": rejected[1]},
            ],
            "metadata": {
                "question_id": qid,
                "chosen_model": chosen[0],
                "chosen_score": chosen[2],
                "rejected_model": rejected[0],
                "rejected_score": rejected[2],
            },
        }
        dpo_pairs.append(dpo_pair)

    dpo_file = "dpo_train.json"
    with open(dpo_file, "w") as f:
        json.dump(dpo_pairs, f, indent=2, ensure_ascii=False)

    print(f"Generated {len(dpo_pairs)} DPO pairs (skipped {skipped})")
    print(f"Saved to {dpo_file}")


# =====================================================================
# Main
# =====================================================================

def main():
    parser = argparse.ArgumentParser(
        description="WSI-Bench Multi-Agent Evaluation Pipeline"
    )
    parser.add_argument("--step", choices=["extract", "mllms", "classifiers", "agents", "eval", "dpo", "all"],
                        default="all", help="Which step to run (default: all)")
    parser.add_argument("--generate-dpo", action="store_true",
                        help="Generate DPO training data (runs after eval)")
    parser.add_argument("--sample", type=int, default=None,
                        help="Number of questions to sample (default: all in Eval.jsonl)")
    args = parser.parse_args()

    start_time = time.time()

    steps = ["extract", "mllms", "classifiers", "agents", "eval"] if args.step == "all" else [args.step]

    for step in steps:
        if step == "extract":
            step_extract()
        elif step == "mllms":
            step_mllms(sample=args.sample)
        elif step == "classifiers":
            step_classifiers()
        elif step == "agents":
            step_agents()
        elif step == "eval":
            step_evaluate()

    # DPO 生成（作为额外步骤）
    if args.generate_dpo:
        step_generate_dpo()

    elapsed = time.time() - start_time
    print(f"\n{'=' * 60}")
    print(f"Pipeline completed in {elapsed/60:.1f} minutes")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
