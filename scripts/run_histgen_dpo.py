#!/usr/bin/env python3
"""
run_histgen_dpo.py — HistGen 上跑 COOP + COMP 推理, 评分后构造 DPO 偏好对.

流程:
  1. 加载 HistGen annotation.json, 匹配可用 .pt 特征
  2. 加载 WSI-LLaVA 模型 + Allocator
  3. COOP (4-agent 管道) → 生成报告
  4. COMP (主任医师独立生成) → 生成报告
  5. BLEU-1/4, ROUGE-L, METEOR 评分
  6. 评分高者 chosen, 低者 rejected, 过滤 margin 过小的对
  7. 输出 ms-swift 格式 DPO 训练数据
"""
import json, os, sys, time, argparse
from pathlib import Path
from collections import defaultdict

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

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

from src.evaluation.evaluator import (
    compute_bleu1, compute_bleu4, compute_rouge_l, compute_meteor,
)
from src.data_process.dpo_builder import CoopCompAgent
from src.services.llava_agents import (
    CooperativePipelineLLaVA,
    OmniPathologistAgentLLaVA,
    generate_response,
    load_pt_image,
)

# ── 默认路径 ──
MODEL_PATH = "/workspace/wph/WSI-Bench/wsi-llava-model"
HISTGEN_ANNO = "/workspace/yuyu/histgen_annotations/annotation.json"
HISTGEN_FEAT = "/workspace/yuyu/dinov2_features/histgen_all/DINOv2_Features"
OUTPUT_DIR = "/workspace/yuyu/results/histgen_dpo"
T = 0.2

# ── Allocator ──
allocator = Allocator(
    num_experts=32, top_k=1, expert_capacity=64,
    patchs_num=2048, input_dim=1024, expert_ratio=0.25
).eval()


# ═══════════════════════════════════════════════════════════════════
# 数据加载
# ═══════════════════════════════════════════════════════════════════

def load_histgen_data(anno_path: str, feat_dir: str, max_samples: int = None):
    """加载 HistGen 标注, 匹配可用特征, 返回 question 列表."""
    with open(anno_path) as f:
        data = json.load(f)

    feat_index = {}
    for pt in Path(feat_dir).rglob("*.pt"):
        feat_index[pt.stem] = pt

    questions = []
    for item in data["train"]:
        qid = item["id"]
        if qid not in feat_index:
            continue
        questions.append({
            "question_id": qid,
            "image": qid,
            "prompt": "Provide a pathology report based on this whole-slide image.",
            "answer": item["report"],
        })

    if max_samples and len(questions) > max_samples:
        questions = questions[:max_samples]

    return questions, feat_index


# ═══════════════════════════════════════════════════════════════════
# 评估
# ═══════════════════════════════════════════════════════════════════

def avg(vals):
    return sum(vals) / len(vals) if vals else 0.0


def evaluate(preds):
    m = defaultdict(list)
    for p in preds:
        ref, hyp = p.get("ground_truth", ""), p.get("output", "")
        if not ref or not hyp:
            continue
        m["BLEU-1"].append(compute_bleu1(ref, hyp))
        m["BLEU-4"].append(compute_bleu4(ref, hyp))
        m["ROUGE-L"].append(compute_rouge_l(ref, hyp))
        try:
            m["METEOR"].append(compute_meteor(ref, hyp))
        except Exception:
            m["METEOR"].append(0.0)
    return {k: avg(v) for k, v in m.items()}, len(m["BLEU-1"])


# ═══════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="HistGen DPO: COOP + COMP inference → DPO preference pairs"
    )
    parser.add_argument("--max-samples", type=int, default=200,
                        help="Max samples (default: 200, use -1 for all 1619)")
    parser.add_argument("--output-dir", type=str, default=OUTPUT_DIR)
    parser.add_argument("--model-path", type=str, default=MODEL_PATH)
    parser.add_argument("--anno-path", type=str, default=HISTGEN_ANNO)
    parser.add_argument("--feat-dir", type=str, default=HISTGEN_FEAT)
    parser.add_argument("--margin", type=float, default=0.05,
                        help="DPO margin threshold (default: 0.05)")
    parser.add_argument("--skip-inference", action="store_true",
                        help="Skip inference, build DPO from existing outputs")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    t0 = time.time()

    print("=" * 70)
    print("HistGen DPO: COOP + COMP → Preference Pairs")
    print(f"Margin threshold: {args.margin}")
    print(f"Max samples: {args.max_samples}")
    print("=" * 70)

    # ── 1. Load data ──
    print("\n[1] Loading HistGen data...")
    max_s = args.max_samples if args.max_samples > 0 else None
    questions, feat_index = load_histgen_data(args.anno_path, args.feat_dir, max_s)
    print(f"  Questions: {len(questions)}, Feature files: {len(feat_index)}")

    if not questions:
        print("  No questions with matching features!")
        return

    coop_path = f"{args.output_dir}/coop.jsonl"
    comp_path = f"{args.output_dir}/comp.jsonl"

    if not args.skip_inference:
        # ── 2. Load model ──
        print("\n[2] Loading WSI-LLaVA model...")
        disable_torch_init()
        model_name = get_model_name_from_path(args.model_path)
        tokenizer, model, ip, ctx = load_pretrained_model(args.model_path, None, model_name)
        model.eval()
        print(f"  Model loaded in {time.time() - t0:.0f}s")

        # Build COOP / COMP agents from unified module
        def _gen(prompt, img, **kw):
            return generate_response(model, tokenizer, prompt, img, **kw)
        coop = CooperativePipelineLLaVA(generate_fn=_gen)
        comp = OmniPathologistAgentLLaVA(generate_fn=_gen)

        # ── 3. COOP ──
        print(f"\n[3] Running COOP (4-agent) on {len(questions)} samples...")
        t1 = time.time()
        coop_preds = []
        for i, q in enumerate(questions):
            qid = q["question_id"]
            if qid not in feat_index:
                continue
            try:
                img = load_pt_image(str(feat_index[qid]), allocator)
                out = coop.run(img, q["prompt"])
            except Exception as e:
                print(f"  ✗ [{i}/{len(questions)}] {qid}: {e}")
                out = ""
            coop_preds.append({
                "question_id": qid, "output": out, "task": "Report",
                "ground_truth": q["answer"], "prompt": q["prompt"],
            })
            if (i + 1) % 20 == 0 or (i + 1) == len(questions):
                elapsed = (time.time() - t1) / 60
                rate = (i + 1) / max(elapsed, 0.01)
                print(f"  COOP [{i+1}/{len(questions)}]  {elapsed:.1f}min  {rate:.1f} samples/min")

        with open(coop_path, "w") as f:
            for p in coop_preds:
                f.write(json.dumps(p, ensure_ascii=False) + "\n")
        coop_m, coop_n = evaluate(coop_preds)
        print(f"  COOP done in {(time.time()-t1)/60:.1f}min, eval'd {coop_n}")
        if coop_n:
            print(f"  BLEU-1={coop_m['BLEU-1']:.4f}  BLEU-4={coop_m['BLEU-4']:.4f}  "
                  f"ROUGE-L={coop_m['ROUGE-L']:.4f}  METEOR={coop_m['METEOR']:.4f}")

        # ── 4. COMP ──
        print(f"\n[4] Running COMP (senior attending) on {len(questions)} samples...")
        t2 = time.time()
        comp_preds = []
        for i, q in enumerate(questions):
            qid = q["question_id"]
            if qid not in feat_index:
                continue
            try:
                img = load_pt_image(str(feat_index[qid]), allocator)
                out = comp.generate(img, q["prompt"])
            except Exception as e:
                print(f"  ✗ [{i}/{len(questions)}] {qid}: {e}")
                out = ""
            comp_preds.append({
                "question_id": qid, "output": out, "task": "Report",
                "ground_truth": q["answer"], "prompt": q["prompt"],
            })
            if (i + 1) % 20 == 0 or (i + 1) == len(questions):
                elapsed = (time.time() - t2) / 60
                rate = (i + 1) / max(elapsed, 0.01)
                print(f"  COMP [{i+1}/{len(questions)}]  {elapsed:.1f}min  {rate:.1f} samples/min")

        with open(comp_path, "w") as f:
            for p in comp_preds:
                f.write(json.dumps(p, ensure_ascii=False) + "\n")
        comp_m, comp_n = evaluate(comp_preds)
        print(f"  COMP done in {(time.time()-t2)/60:.1f}min, eval'd {comp_n}")
        if comp_n:
            print(f"  BLEU-1={comp_m['BLEU-1']:.4f}  BLEU-4={comp_m['BLEU-4']:.4f}  "
                  f"ROUGE-L={comp_m['ROUGE-L']:.4f}  METEOR={comp_m['METEOR']:.4f}")
    else:
        print("\n[2-4] Skipping inference (--skip-inference)")

    # ── 5. DPO ──
    print(f"\n[5] Building DPO preference pairs (margin ≥ {args.margin})...")

    if not os.path.exists(coop_path) or not os.path.exists(comp_path):
        print(f"  ERROR: {coop_path} and {comp_path} required!")
        return

    with open(coop_path) as f:
        coop_preds = [json.loads(l) for l in f if l.strip()]
    with open(comp_path) as f:
        comp_preds = [json.loads(l) for l in f if l.strip()]

    print(f"  Loaded {len(coop_preds)} coop, {len(comp_preds)} comp predictions")

    dpo_agent = CoopCompAgent(
        weights=None,
        margin_threshold=args.margin,
    )
    dpo_data = dpo_agent.run(
        coop_preds, comp_preds,
        output_path=f"{args.output_dir}/dpo_train.json",
        save_intermediate=True,
    )

    # ── 6. Summary ──
    print(f"\n{'=' * 70}")
    print("SUMMARY")
    print(f"{'=' * 70}")
    print(f"  Questions processed:    {len(questions)}")
    print(f"  COOP outputs:           {len(coop_preds)}")
    print(f"  COMP outputs:           {len(comp_preds)}")
    print(f"  DPO pairs (margin≥{args.margin}): {len(dpo_data)}")
    print(f"{'=' * 70}")
    print(f"Outputs: {args.output_dir}/")
    print(f"  └─ coop.jsonl        (COOP predictions)")
    print(f"  └─ comp.jsonl        (COMP predictions)")
    print(f"  └─ dpo_train.json    (DPO training data)")
    print(f"  └─ dpo_train_scored.json (scores)")
    print(f"Total time: {(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    main()
