"""
Evaluate WSI-LLaVA model on WSI-Bench open-question test set (Test.jsonl).
Uses 4-agent cooperative pipeline: GenScan → LesionAnalysis → DiffDiag → Report.
"""

import json
import os
import sys
import time
import argparse
from pathlib import Path
from collections import defaultdict

import torch
from tqdm import tqdm

# Use WSI-LLaVA's LLaVA code
_llava_root = "/workspace/jhsheng/WSI-LLaVA-main/WSI_LLAVA"
sys.path.insert(0, _llava_root)

from llava.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN
from llava.conversation import conv_templates
from llava.model.builder import load_pretrained_model
from llava.utils import disable_torch_init
from llava.mm_utils import tokenizer_image_token, get_model_name_from_path
from llava.allocator import Allocator

# Our eval metrics
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.evaluation.evaluator import (
    compute_bleu1, compute_bleu4, compute_rouge_l, compute_meteor, compute_accuracy,
)
from src.services.llava_agents import (
    CooperativePipelineLLaVA,
    generate_response,
    load_pt_image,
)

# --- Allocator (feature selector) ---
allocator = Allocator(
    num_experts=32, top_k=1, expert_capacity=64,
    patchs_num=2048, input_dim=1024, expert_ratio=0.25
).eval()


def evaluate(predictions, gt_map):
    """Compute BLEU-1/4, ROUGE-L, METEOR, ACC."""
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
        task_metrics[task]["BLEU-1"].append(metrics["BLEU-1"][-1])
        task_metrics[task]["BLEU-4"].append(metrics["BLEU-4"][-1])
        task_metrics[task]["ROUGE-L"].append(metrics["ROUGE-L"][-1])
        task_metrics[task]["METEOR"].append(metrics["METEOR"][-1])
        task_metrics[task]["ACC"].append(metrics["ACC"][-1])

    def avg(vals):
        return sum(vals) / len(vals) if vals else 0

    print(f"\n{'='*70}")
    print("WSI-LLaVA + PathClaw 4-Agent Cooperative Pipeline")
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
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=str,
                        default="/workspace/wph/WSI-Bench/wsi-llava-model")
    parser.add_argument("--image-folder", type=str,
                        default="/workspace/wph/WSI-Bench")
    parser.add_argument("--question-file", type=str,
                        default="/workspace/wph/WSI-Bench/questions/Test.jsonl")
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--mode", type=str, default="coop",
                        choices=["coop", "single"])
    parser.add_argument("--temperature", type=float, default=0.3)
    parser.add_argument("--filter-task", type=str, default=None,
                        help="Only run questions of this task type (e.g. 'Report')")
    args = parser.parse_args()

    disable_torch_init()

    # 1. Load model
    print(f"Loading WSI-LLaVA from {args.model_path}...")
    model_name = get_model_name_from_path(args.model_path)
    tokenizer, model, image_processor, context_len = load_pretrained_model(
        args.model_path, None, model_name
    )
    model.eval()
    print("Model loaded.")

    # Build COOP agent (for --mode coop)
    def _gen(prompt, img, **kw):
        return generate_response(model, tokenizer, prompt, img, **kw)
    coop = CooperativePipelineLLaVA(generate_fn=_gen)

    # 2. Load questions
    with open(args.question_file) as f:
        questions = [json.loads(l) for l in f if l.strip()]
    print(f"Loaded {len(questions)} questions")

    if args.filter_task:
        questions = [q for q in questions
                     if q.get('task', q.get('metadata', '')) == args.filter_task]
        print(f"Filtered to {args.filter_task}: {len(questions)} questions")

    if args.max_samples and len(questions) > args.max_samples:
        import random
        random.seed(42)
        questions = random.sample(questions, args.max_samples)
        print(f"Sampled {args.max_samples}")

    # 3. Build GT map
    gt_map = {}
    for q in questions:
        qid = q.get("question_id", q.get("id", ""))
        gt = q.get("answer", q.get("T-answer", ""))
        gt_map[qid] = gt

    # 4. Run inference
    predictions = []
    matched, skipped = 0, 0
    start = time.time()

    for q in tqdm(questions, desc="Inference"):
        qid = q.get("question_id", q.get("id", ""))
        image_key = q.get("image", "")
        prompt = q.get("prompt", q.get("question", ""))
        task = q.get("task", q.get("metadata", "Unknown"))

        pt_path = Path(args.image_folder) / image_key
        if not pt_path.exists():
            skipped += 1
            continue
        matched += 1

        try:
            image_feat = load_pt_image(str(pt_path))
            if args.mode == "coop":
                output = coop.run(image_feat, prompt)
            else:
                output = generate_response(model, tokenizer, prompt, image_feat)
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
            print(f"  → {output[:150]}")

    elapsed = time.time() - start
    print(f"\nMatched: {matched}, Skipped: {skipped}")
    print(f"Time: {elapsed/60:.1f} min ({elapsed/matched:.1f}s/q)" if matched else "")

    # 5. Evaluate
    results = evaluate(predictions, gt_map)

    # 6. Save
    out_file = "wsi_llava_predictions.jsonl"
    with open(out_file, "w") as f:
        for p in predictions:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    print(f"\nPredictions → {out_file}")

    with open("wsi_llava_eval.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"Metrics → wsi_llava_eval.json")


if __name__ == "__main__":
    main()
