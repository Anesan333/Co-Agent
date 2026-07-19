#!/usr/bin/env python3
"""
run_histgen_dpo_v2.py — 使用新 HistGen 数据集 (annotation712_update.json) 构建 DPO 偏好对.

与 v1 的区别:
  1. 数据源: annotation712_update.json (新的 HistGen 数据集)
  2. 自动排除 results/histgen_dpo/dpo_train.json 中已用过的 ID (避免重复)
  3. 输出到独立目录 results/histgen_dpo_v2/
  4. 模型路径更新为 checkpoints/wsi-llava-model/

流程:
  1. 加载 annotation712_update.json, 匹配可用 .pt 特征
  2. 排除已有 DPO 数据中已用的 ID
  3. 加载 WSI-LLaVA 模型 + Allocator
  4. COOP (4-agent 管道) → 生成报告
  5. COMP (主任医师独立生成) → 生成报告
  6. BLEU-1/4, ROUGE-L, METEOR 评分
  7. 评分高者 chosen, 低者 rejected, 过滤 margin 过小的对
  8. 输出 ms-swift 格式 DPO 训练数据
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

# ── 默认路径 (v2) ──
MODEL_PATH = "/workspace/yuyu/checkpoints/wsi-llava-model"
HISTGEN_ANNO = "/workspace/yuyu/histgen_annotations/annotation712_update.json"
HISTGEN_FEAT = "/workspace/yuyu/dinov2_features/histgen_all/DINOv2_Features"
OUTPUT_DIR = "/workspace/yuyu/results/histgen_dpo_v2"
PREV_DPO = "/workspace/yuyu/results/histgen_dpo/dpo_train.json"  # 旧的 DPO 数据, 用于排重
T = 0.2

# ── Allocator ──
allocator = Allocator(
    num_experts=32, top_k=1, expert_capacity=64,
    patchs_num=2048, input_dim=1024, expert_ratio=0.25
).eval()


# ═══════════════════════════════════════════════════════════════════
# 排重: 加载已用过的 ID
# ═══════════════════════════════════════════════════════════════════

def load_excluded_ids(dpo_path: str) -> set:
    """加载已有的 DPO 训练数据中的 question_id, 用于排重."""
    if not os.path.exists(dpo_path):
        print(f"  No previous DPO data at {dpo_path}, nothing to exclude.")
        return set()
    with open(dpo_path) as f:
        old_dpo = json.load(f)
    excluded = set()
    for item in old_dpo:
        excluded.add(item.get("metadata", {}).get("question_id", ""))
    print(f"  Loaded {len(excluded)} excluded IDs from {dpo_path}")
    return excluded


# ═══════════════════════════════════════════════════════════════════
# 数据加载
# ═══════════════════════════════════════════════════════════════════

def load_histgen_data(anno_path: str, feat_dir: str, excluded_ids: set,
                      max_samples: int = None):
    """加载 HistGen 标注, 匹配可用特征, 排除已用 ID, 返回 question 列表."""
    with open(anno_path) as f:
        data = json.load(f)

    feat_index = {}
    for pt in Path(feat_dir).rglob("*.pt"):
        feat_index[pt.stem] = pt

    questions = []
    excluded_count = 0

    # 合并 train + val + test
    all_items = []
    for split_name in ("train", "val", "test"):
        if split_name in data:
            all_items.extend(data[split_name])

    print(f"  Total items in annotation: {len(all_items)} "
          f"(train={len(data.get('train', []))}, "
          f"val={len(data.get('val', []))}, "
          f"test={len(data.get('test', []))})")

    for item in all_items:
        qid = item["id"]

        # 跳过没有特征的
        if qid not in feat_index:
            continue

        # 跳过已用过的
        if qid in excluded_ids:
            excluded_count += 1
            continue

        questions.append({
            "question_id": qid,
            "image": qid,
            "prompt": "Provide a pathology report based on this whole-slide image.",
            "answer": item["report"],
        })

    print(f"  Missing features: {len(all_items) - len(questions) - excluded_count + len([1 for item in all_items if item['id'] in feat_index and item['id'] not in excluded_ids]) - len(questions)}")  # recalculate below
    no_feat = sum(1 for item in all_items if item["id"] not in feat_index)
    print(f"  No feature file: {no_feat}")
    print(f"  Excluded (already used): {excluded_count}")
    print(f"  Available after filtering: {len(questions)}")

    if max_samples and len(questions) > max_samples:
        questions = questions[:max_samples]
        print(f"  Limited to {max_samples} samples")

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
# ═══════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="HistGen DPO v2: 新数据集 COOP+COMP 推理 → DPO 偏好对 (排重)"
    )
    parser.add_argument("--max-samples", type=int, default=-1,
                        help="Max samples (default: -1 for all available)")
    parser.add_argument("--output-dir", type=str, default=OUTPUT_DIR)
    parser.add_argument("--model-path", type=str, default=MODEL_PATH)
    parser.add_argument("--anno-path", type=str, default=HISTGEN_ANNO)
    parser.add_argument("--feat-dir", type=str, default=HISTGEN_FEAT)
    parser.add_argument("--prev-dpo", type=str, default=PREV_DPO,
                        help="旧 DPO 数据路径, 用于排重 (set '' to disable)")
    parser.add_argument("--margin", type=float, default=0.05,
                        help="DPO margin threshold (default: 0.05)")
    parser.add_argument("--skip-inference", action="store_true",
                        help="Skip inference, build DPO from existing outputs")
    parser.add_argument("--no-dedup", action="store_true",
                        help="Skip deduplication (use all samples)")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    t0 = time.time()

    print("=" * 70)
    print("HistGen DPO v2: 新数据集 (annotation712_update.json)")
    print(f"Model:        {args.model_path}")
    print(f"Annotation:   {args.anno_path}")
    print(f"Features:     {args.feat_dir}")
    print(f"Output:       {args.output_dir}")
    print(f"Margin:       {args.margin}")
    print(f"Max samples:  {args.max_samples} (-1 = all)")
    print(f"Dedup:        {not args.no_dedup}")
    print("=" * 70)

    # ── 0. Load excluded IDs (排重) ──
    excluded_ids = set()
    if not args.no_dedup and args.prev_dpo and os.path.exists(args.prev_dpo):
        print(f"\n[0] Loading excluded IDs from {args.prev_dpo}...")
        excluded_ids = load_excluded_ids(args.prev_dpo)
    else:
        print(f"\n[0] Dedup disabled or no previous DPO data found.")

    # ── 1. Load data ──
    print("\n[1] Loading HistGen data (annotation712_update.json)...")
    max_s = args.max_samples if args.max_samples > 0 else None
    questions, feat_index = load_histgen_data(
        args.anno_path, args.feat_dir, excluded_ids, max_s)
    print(f"  Final questions to process: {len(questions)}")
    print(f"  Feature files available: {len(feat_index)}")

    if not questions:
        print("  No questions to process! (all filtered out)")
        return

    # 保存本次使用的 sample ID 列表
    with open(f"{args.output_dir}/sample_ids.json", "w") as f:
        json.dump([q["question_id"] for q in questions], f, indent=2)
    print(f"  Saved sample IDs → {args.output_dir}/sample_ids.json")

    coop_path = f"{args.output_dir}/coop.jsonl"
    comp_path = f"{args.output_dir}/comp.jsonl"

    if not args.skip_inference:
        # ── 2. Load model ──
        print("\n[2] Loading WSI-LLaVA model...")
        disable_torch_init()
        model_name = get_model_name_from_path(args.model_path)
        tokenizer, model, image_processor, context_len = load_pretrained_model(
            args.model_path, None, model_name)
        model.eval()
        print(f"  Model loaded in {time.time() - t0:.0f}s")

        # Build COOP / COMP agents from unified module
        def _gen(prompt, img, **kw):
            return generate_response(model, tokenizer, prompt, img, **kw)
        coop = CooperativePipelineLLaVA(generate_fn=_gen)
        comp = OmniPathologistAgentLLaVA(generate_fn=_gen)

        # ── 3. COOP ──
        print(f"\n[3] Running COOP (4-agent pipeline) on {len(questions)} samples...")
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
                print(f"  ✗ COOP [{i}/{len(questions)}] {qid}: {e}")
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
                print(f"  ✗ COMP [{i}/{len(questions)}] {qid}: {e}")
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
        print(f"  ERROR: Both {coop_path} and {comp_path} are required!")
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

    # ── 6. 标准化为 training 格式 (与 dpo_train_std.json 对齐) ──
    print(f"\n[6] Converting to standardized training format...")
    if dpo_data:
        std_path = f"{args.output_dir}/dpo_train_std.json"
        with open(std_path, "w") as f:
            json.dump(dpo_data, f, ensure_ascii=False)
        print(f"  Saved {len(dpo_data)} pairs → {std_path}")

    # ── 7. Summary ──
    print(f"\n{'=' * 70}")
    print("SUMMARY")
    print(f"{'=' * 70}")
    print(f"  Data source:             annotation712_update.json")
    print(f"  Total in annotation:     7690 (5383 train + 769 val + 1538 test)")
    print(f"  Excluded (already used): {len(excluded_ids)}")
    print(f"  Questions processed:     {len(questions)}")
    print(f"  COOP outputs:            {len(coop_preds)}")
    print(f"  COMP outputs:            {len(comp_preds)}")
    print(f"  DPO pairs (margin≥{args.margin}): {len(dpo_data)}")
    print(f"{'=' * 70}")
    print(f"Outputs: {args.output_dir}/")
    print(f"  ├─ sample_ids.json   (processed question IDs)")
    print(f"  ├─ coop.jsonl        (COOP predictions)")
    print(f"  ├─ comp.jsonl        (COMP predictions)")
    print(f"  ├─ dpo_train.json    (DPO training data)")
    print(f"  ├─ dpo_train_std.json (standardized DPO training data)")
    print(f"  └─ dpo_train_scored.json (intermediate scores)")
    print(f"Total time: {(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    main()
