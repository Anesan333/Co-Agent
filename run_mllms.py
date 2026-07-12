"""
run_mllms.py — 对 WSI-Bench 问题生成模拟 MLLM 输出

模拟模式（默认）: 基于 ground truth 生成带扰动的模拟回复，快速测试用。

输出格式: {"question_id": ..., "text": ...}
"""

import json
import os
import argparse
import random
import time
from pathlib import Path

# --- 配置 ---
QUESTIONS_DIR = "questions"
OUTPUT_DIR = "MLLMs_output"

# WSI-Agents 期望的三个 MLLM 模型名
MLLM_NAMES = ["WSI-LLaVA", "Quilt-LLaVA", "PathChat"]

# 每模型只处理的问题数上限（None = 全量）
SAMPLE_LIMIT = None


# --- MLLM 系统提示 ---
SYSTEM_PROMPTS = {
    "WSI-LLaVA": (
        "You are an expert pathologist assistant specialized in whole slide image analysis. "
        "Provide detailed, medically accurate answers to pathology questions. "
        "Base your analysis on histopathological features visible in the slide."
    ),
    "Quilt-LLaVA": (
        "You are an AI pathologist trained on large-scale pathology image-text pairs. "
        "Answer the following pathology question concisely and accurately, "
        "referencing specific morphological features when relevant."
    ),
    "PathChat": (
        "You are a knowledgeable pathology consultant. Provide thorough diagnostic analysis "
        "for the given pathology question. Include differential considerations when appropriate."
    ),
}


def simulated_response(prompt: str, ground_truth: str, accuracy: float = 0.7) -> str:
    """基于 ground truth 生成带扰动的模拟回复."""
    if random.random() < accuracy and ground_truth:
        return ground_truth
    else:
        wrong_responses = [
            "Based on the morphological features, this appears to show mixed cellular patterns with some nuclear atypia.",
            "The histological examination reveals predominantly normal tissue architecture with mild inflammatory changes.",
            "This slide shows features consistent with a low-grade neoplastic process, though further IHC would be needed.",
            "The findings suggest a benign process with reactive changes. No definitive evidence of malignancy.",
            "There is moderate nuclear pleomorphism with occasional mitotic figures, suggestive of an intermediate-grade lesion.",
        ]
        return random.choice(wrong_responses)


def load_questions(eval_only: bool = False):
    """加载问题列表."""
    questions = []
    qdir = Path(QUESTIONS_DIR)

    if eval_only:
        files = ["Eval.jsonl"]
    else:
        files = sorted(qdir.glob("*.jsonl"))
        files = [f.name for f in files]

    for fname in files:
        fpath = qdir / fname
        if not fpath.exists():
            continue
        with open(fpath) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                questions.append(obj)

    print(f"Loaded {len(questions)} questions from {QUESTIONS_DIR}/")
    return questions


def run_mllms(eval_only: bool = False):
    """主函数：对所有问题运行模拟 MLLM 生成."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    questions = load_questions(eval_only=eval_only)

    if SAMPLE_LIMIT and len(questions) > SAMPLE_LIMIT:
        random.seed(42)
        questions = random.sample(questions, SAMPLE_LIMIT)
        print(f"Sampled {SAMPLE_LIMIT} questions")

    for mllm_name in MLLM_NAMES:
        output_file = os.path.join(OUTPUT_DIR, f"{mllm_name}.jsonl")
        results = []

        print(f"\n{'='*60}")
        print(f"Running {mllm_name} on {len(questions)} questions (mode=simulated)")
        print(f"{'='*60}")

        start_time = time.time()
        for i, q in enumerate(questions):
            qid = q.get("question_id", q.get("id", f"q_{i}"))
            prompt = q.get("prompt", q.get("question", ""))
            answer = q.get("answer", q.get("T-answer", ""))

            response = simulated_response(prompt, answer, accuracy=0.7)

            results.append({
                "question_id": qid,
                "text": response,
            })

            if (i + 1) % 100 == 0:
                elapsed = time.time() - start_time
                qps = (i + 1) / elapsed if elapsed > 0 else 0
                print(f"  [{i+1}/{len(questions)}] {qps:.1f} q/s, ETA: {(len(questions)-i-1)/qps/60:.1f} min")

        with open(output_file, "w") as f:
            for r in results:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

        elapsed = time.time() - start_time
        print(f"  Done: {len(results)} responses → {output_file} ({elapsed/60:.1f} min)")

    print(f"\nAll MLLM outputs written to {OUTPUT_DIR}/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run MLLMs on WSI-Bench questions (simulated)")
    parser.add_argument("--eval-only", action="store_true",
                        help="Only process Eval.jsonl subset")
    parser.add_argument("--sample", type=int, default=None,
                        help="Limit to N questions (overrides SAMPLE_LIMIT)")

    args = parser.parse_args()
    if args.sample is not None:
        SAMPLE_LIMIT = args.sample

    run_mllms(eval_only=args.eval_only)
