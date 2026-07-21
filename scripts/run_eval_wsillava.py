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

import torch
from tqdm import tqdm

# Use WSI-LLaVA's LLaVA code
_llava_root = "/workspace/yuyu/lib/LLaVA"
sys.path.insert(0, _llava_root)

from llava.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN
from llava.conversation import conv_templates
from llava.model.builder import load_pretrained_model
from llava.utils import disable_torch_init
from llava.mm_utils import tokenizer_image_token, get_model_name_from_path
from llava.allocator import Allocator

# Our eval metrics
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.evaluation.runner import evaluate_system_outputs, print_results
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
    """Compute BLEU-1/4, ROUGE-L, METEOR, ACC. Wrapper around shared runner."""
    return evaluate_system_outputs(predictions, gt_map)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=str,
                        default="checkpoints/wsi-llava-model")
    parser.add_argument("--image-folder", type=str,
                        default="data/wsi-bench/features/gigapath")
    parser.add_argument("--question-file", type=str,
                        default="data/wsi-bench/questions/Test.jsonl")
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
    print_results(results)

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
