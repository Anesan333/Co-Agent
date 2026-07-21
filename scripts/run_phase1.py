#!/usr/bin/env python3
"""
Phase 1: 流程验证 (experiment_plan.md Section 12 第一阶段)

用 20 张训练 slide + 5 张测试 slide 跑通 DPO 全链路。

步骤:
  1.1 数据准备: 排除 3 张重叠 slide, 选 25 张 (seed=42)
  1.2 COOP 推理 20 train
  1.3 COMP(seed=42) 推理 20 train
  1.4 COMP(seed=123) 推理 20 train + 验证两次输出有差异
  1.5 ComPO 评分 + DPO pair 构建 + 统计
  1.6 Self-DPO 评分 + DPO pair 构建 + 统计
  1.7 DPO 训练 × 2 (同一 Base 独立初始化)
  1.8 5 test slides 验证全部路径

用法:
  /workspace/home/miniconda3/envs/swift_env/bin/python scripts/run_phase1.py
  /workspace/home/miniconda3/envs/swift_env/bin/python scripts/run_phase1.py --skip-inference --skip-training
"""
import json, os, sys, time, gc, random, argparse
from pathlib import Path
from collections import defaultdict

import torch
import numpy as np

ROOT = Path("/workspace/yuyu")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "lib/LLaVA"))

OUTPUT_DIR = ROOT / "results" / "phase1_validation"
CHECK, CROSS = "✓", "✗"

# ── 固定实验参数 ──
RANDOM_SEED = 42
COOP_TEMP = 0.2
COMP_TEMP = 0.2
MARGIN = 0.05
N_TRAIN = 20
N_TEST = 5

# ── 需要排除的 3 张与 Test(all) 重叠的 slide ──
EXCLUDED_SLIDES = {
    "TCGA-A2-A3XW-01Z-00-DX1.45F5F36F-5503-4A38-AF37-E526915A8DBE.pt",
    "TCGA-OK-A5Q2-01Z-00-DX2.C828A160-87DF-4625-A8C5-2057F61D54F4.pt",
    "TCGA-E2-A9RU-01Z-00-DX1.A06BE284-B9DC-4B45-A202-A9D027AEEDD9.pt",
}


def header(msg):
    print(f"\n{'='*60}")
    print(f"  {msg}")
    print(f"{'='*60}")


def check(name, ok, detail=""):
    mark = CHECK if ok else CROSS
    print(f"  [{mark}] {name}")
    if detail:
        print(f"      {detail}")
    return ok


# ═══════════════════════════════════════════════════════════════════
# Step 1.1: Data Preparation
# ═══════════════════════════════════════════════════════════════════
def step1_prepare_data():
    header("Step 1.1: 数据准备")

    # Load Report_matched.jsonl
    with open(ROOT / "data/wsi-bench/questions/Report_matched.jsonl") as f:
        all_data = [json.loads(l) for l in f if l.strip()]

    print(f"  Report_matched 总 entries: {len(all_data)}")

    # Group by slide
    slide_groups = defaultdict(list)
    for q in all_data:
        fname = Path(q["image"]).name
        slide_groups[fname].append(q)

    print(f"  Unique slides: {len(slide_groups)}")

    # Exclude the 3 overlapping slides
    for s in EXCLUDED_SLIDES:
        slide_groups.pop(s, None)
    check(f"排除 3 张重叠 slide", len(slide_groups) == 316,
          f"剩余 {len(slide_groups)} slides")

    # Randomly select 25 slides, take 1 QA pair each
    random.seed(RANDOM_SEED)
    slide_names = sorted(slide_groups.keys())
    random.shuffle(slide_names)
    selected = slide_names[:N_TRAIN + N_TEST]

    train_slides = selected[:N_TRAIN]
    test_slides = selected[N_TRAIN:]

    # Verify no overlap
    train_set = set(train_slides)
    test_set = set(test_slides)
    overlap = train_set & test_set
    check("Train/Test slide 无重叠", len(overlap) == 0,
          f"重叠{warn}" if overlap else "0 重叠")

    # Build dataset: 1 QA pair per slide
    def build_dataset(slide_list, label):
        dataset = []
        for s in slide_list:
            items = slide_groups[s]
            # Pick the first item (question_id is deterministic within group)
            item = items[0]
            dataset.append({
                "question_id": item["question_id"],
                "image": item["image"],
                "slide_name": s,
                "prompt": item["prompt"],
                "answer": item["answer"],
                "split": label,
            })
        return dataset

    train_data = build_dataset(train_slides, "train")
    test_data = build_dataset(test_slides, "test")

    # Extract patient IDs from both sets
    def get_patients(slide_list):
        pats = set()
        for s in slide_list:
            parts = Path(s).stem.split("-")
            if len(parts) >= 3:
                pats.add("-".join(parts[:3]))
        return pats

    train_pats = get_patients(train_slides)
    test_pats = get_patients(test_slides)
    pat_overlap = train_pats & test_pats
    check("Train/Test patient 无重叠", len(pat_overlap) == 0,
          f"重叠: {pat_overlap}" if pat_overlap else "0 重叠")

    print(f"\n  训练集: {len(train_data)} slides, {len(train_pats)} patients")
    print(f"  测试集: {len(test_data)} slides, {len(test_pats)} patients")

    # Save
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    with open(OUTPUT_DIR / "train_data.json", "w") as f:
        json.dump(train_data, f, indent=2, ensure_ascii=False)
    with open(OUTPUT_DIR / "test_data.json", "w") as f:
        json.dump(test_data, f, indent=2, ensure_ascii=False)

    # Save train/test slide lists
    with open(OUTPUT_DIR / "train_slides.txt", "w") as f:
        for s in train_slides:
            f.write(s + "\n")
    with open(OUTPUT_DIR / "test_slides.txt", "w") as f:
        for s in test_slides:
            f.write(s + "\n")

    print(f"  数据已保存至 {OUTPUT_DIR}/")
    return train_data, test_data


# ═══════════════════════════════════════════════════════════════════
# Model Loading (shared across steps 1.2-1.4)
# ═══════════════════════════════════════════════════════════════════
def load_model():
    from llava.constants import IMAGE_TOKEN_INDEX
    from llava.conversation import conv_templates
    from llava.model.builder import load_pretrained_model
    from llava.utils import disable_torch_init
    from llava.mm_utils import tokenizer_image_token, get_model_name_from_path
    from llava.allocator import Allocator

    # IMPORTANT: Allocator before model loading
    allocator = Allocator(
        num_experts=32, top_k=1, expert_capacity=64,
        patchs_num=2048, input_dim=1024, expert_ratio=0.25,
    ).eval()

    disable_torch_init()
    model_path = str(ROOT / "checkpoints/wsi-llava-model")
    model_name = get_model_name_from_path(model_path)
    tokenizer, model, image_processor, context_len = load_pretrained_model(
        model_path, None, model_name
    )
    model.eval()
    return model, tokenizer, image_processor, allocator


# ═══════════════════════════════════════════════════════════════════
# Inference Helper
# ═══════════════════════════════════════════════════════════════════
def run_inference(model, tokenizer, allocator, dataset, mode, seed=None, label=""):
    """Run COOP or COMP inference over dataset."""
    from src.services.llava_agents import (
        CooperativePipelineLLaVA, OmniPathologistAgentLLaVA,
        generate_response, load_pt_image,
    )
    from src.prompts.llava_prompts import COOP_ROLES, COMP_PROMPT

    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    def _gen(prompt, img, **kw):
        return generate_response(model, tokenizer, prompt, img, **kw)

    agent = (
        CooperativePipelineLLaVA(generate_fn=_gen, roles=COOP_ROLES)
        if mode == "coop"
        else OmniPathologistAgentLLaVA(generate_fn=_gen, system_prompt=COMP_PROMPT)
    )

    feat_dir = ROOT / "data/wsi-bench/features/gigapath"
    predictions = []
    start = time.time()
    n = len(dataset)

    for i, item in enumerate(dataset):
        fname = item["slide_name"]
        pt_path = str(feat_dir / item["image"])
        qid = item["question_id"]

        try:
            img = load_pt_image(pt_path, allocator)
            if mode == "coop":
                out = agent.run(img, item["prompt"])
            else:
                out = agent.generate(img, item["prompt"], temperature=COMP_TEMP)
        except Exception as e:
            print(f"  ✗ [{i+1}/{n}] {qid}: {e}")
            out = ""

        predictions.append({
            "question_id": qid,
            "slide_name": fname,
            "output": out,
            "ground_truth": item["answer"],
            "prompt": item["prompt"],
            "mode": mode,
            "seed": seed if seed is not None else "default",
        })

        elapsed = (time.time() - start) / 60
        rate = (i + 1) / max(elapsed, 0.01)
        print(f"  {mode}[{i+1}/{n}] {elapsed:.1f}min rate={rate:.1f}/min  "
              f"out_len={len(out)}", flush=True)

    elapsed = time.time() - start
    print(f"  Done: {n} in {elapsed/60:.1f}min")

    return predictions


# ═══════════════════════════════════════════════════════════════════
# Scoring & DPO Pair Building
# ═══════════════════════════════════════════════════════════════════
def build_dpo_pairs(coop_preds, comp_preds, margin, output_path, stats_path):
    """Build DPO preference pairs and output statistics."""
    from src.evaluation.metrics import compute_bleu1, compute_bleu4, compute_rouge_l, compute_meteor
    from src.data_process.dpo_builder import CoopCompAgent

    dpo_agent = CoopCompAgent(weights=None, margin_threshold=margin)

    dpo_data = dpo_agent.run(
        coop_preds, comp_preds,
        output_path=str(output_path),
        save_intermediate=True,
    )

    # ── Detailed statistics (Section 8 format) ──
    n_pairs = len(dpo_data)
    valid = [p for p in dpo_data if p.get("chosen") and p.get("rejected")]
    n_filtered = len(valid)

    # Per-sample stats
    stats = {
        "num_raw_pairs": len(coop_preds),
        "num_filtered_pairs": n_filtered,
        "pass_rate": n_filtered / max(len(coop_preds), 1),
        "margin_threshold": margin,
    }

    # Compute per-metric win ratios from intermediate scores
    scored_path = str(output_path).replace(".json", "_scored.json")
    if os.path.exists(scored_path):
        with open(scored_path) as f:
            scored_data = json.load(f)
        scored = scored_data.get("scored", scored_data) if isinstance(scored_data, dict) else scored_data
    else:
        scored = dpo_data  # fallback, won't have raw scores but ok

    coops_chosen = 0
    comps_chosen = 0
    margins = []
    lens_chosen = []
    lens_rejected = []

    for item in dpo_data:
        meta = item.get("metadata", {})
        winner = meta.get("winner", "").lower()
        if "coop" in winner:
            coops_chosen += 1
        elif "comp" in winner:
            comps_chosen += 1
        margins.append(meta.get("margin", 0))
        # Get output lengths from messages
        msgs = item.get("messages", [])
        rej_msgs = item.get("rejected_messages", [])
        chosen_text = msgs[-1].get("content", "") if msgs else ""
        rejected_text = rej_msgs[-1].get("content", "") if rej_msgs else ""
        lens_chosen.append(len(chosen_text))
        lens_rejected.append(len(rejected_text))

    total = coops_chosen + comps_chosen
    stats["coop_chosen_count"] = coops_chosen
    stats["comp_chosen_count"] = comps_chosen
    stats["coop_chosen_ratio"] = coops_chosen / max(total, 1)
    stats["comp_chosen_ratio"] = comps_chosen / max(total, 1)

    if margins:
        margins.sort()
        stats["mean_margin"] = sum(margins) / len(margins)
        stats["median_margin"] = margins[len(margins) // 2]
        stats["margin_q25"] = margins[len(margins) // 4]
        stats["margin_q75"] = margins[3 * len(margins) // 4]
    if lens_chosen:
        stats["mean_chosen_length"] = sum(lens_chosen) / len(lens_chosen)
    if lens_rejected:
        stats["mean_rejected_length"] = sum(lens_rejected) / len(lens_rejected)

    with open(stats_path, "w") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)

    return dpo_data, stats


# ═══════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════
def main():
    parser = argparse.ArgumentParser(description="Phase 1: Pipeline Validation")
    parser.add_argument("--skip-inference", action="store_true")
    parser.add_argument("--skip-training", action="store_true")
    args = parser.parse_args()

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    t_total = time.time()

    all_ok = True

    # ── 1.1 Data Preparation ──
    if not args.skip_inference:
        train_data, test_data = step1_prepare_data()
    else:
        with open(OUTPUT_DIR / "train_data.json") as f:
            train_data = json.load(f)
        with open(OUTPUT_DIR / "test_data.json") as f:
            test_data = json.load(f)
        header("Step 1.1: 数据 (复用已有)")
        print(f"  训练: {len(train_data)}, 测试: {len(test_data)}")

    # ── 1.2-1.4: Inference ──
    coop_path = OUTPUT_DIR / "coop_seed42.jsonl"
    comp_seed42_path = OUTPUT_DIR / "comp_seed42.jsonl"
    comp_seed123_path = OUTPUT_DIR / "comp_seed123.jsonl"

    if not args.skip_inference:
        model, tokenizer, image_processor, allocator = load_model()
        print(f"  Model loaded.")

        # ── 1.2: COOP ──
        header("Step 1.2: COOP 推理 (Train)")
        coop_preds = run_inference(model, tokenizer, allocator, train_data, "coop", seed=RANDOM_SEED,
                                   label="COOP")
        with open(coop_path, "w") as f:
            for p in coop_preds:
                f.write(json.dumps(p, ensure_ascii=False) + "\n")
        all_ok &= check("COOP 全部非空", all(p["output"].strip() for p in coop_preds),
                        f"{sum(1 for p in coop_preds if not p['output'].strip())} 条空输出")

        # ── 1.3: COMP seed=42 ──
        header("Step 1.3: COMP(seed=42) 推理 (Train)")
        comp_seed42 = run_inference(model, tokenizer, allocator, train_data, "comp", seed=42,
                                    label="COMP(s42)")
        with open(comp_seed42_path, "w") as f:
            for p in comp_seed42:
                f.write(json.dumps(p, ensure_ascii=False) + "\n")
        all_ok &= check("COMP(42) 全部非空", all(p["output"].strip() for p in comp_seed42))

        # ── 1.4: COMP seed=123 ──
        header("Step 1.4: COMP(seed=123) 推理 (Train)")
        comp_seed123 = run_inference(model, tokenizer, allocator, train_data, "comp", seed=123,
                                     label="COMP(s123)")
        with open(comp_seed123_path, "w") as f:
            for p in comp_seed123:
                f.write(json.dumps(p, ensure_ascii=False) + "\n")
        all_ok &= check("COMP(123) 全部非空", all(p["output"].strip() for p in comp_seed123))

        # ── Verify COMP outputs differ ──
        same_count = sum(
            1 for a, b in zip(comp_seed42, comp_seed123)
            if a["output"].strip() == b["output"].strip()
        )
        differ_count = len(comp_seed42) - same_count
        ok_seed_diff = differ_count > 0
        all_ok &= check(
            f"COMP 两次输出有差异: {differ_count}/{len(comp_seed42)} different",
            ok_seed_diff,
            f"{same_count} 条完全相同 — Self-DPO 无法成立!" if not ok_seed_diff else ""
        )
        if not ok_seed_diff:
            print("  ⚠️  SELF-DPO 不可行: 换 seed 后输出完全相同!")
            print("  检查: temperature 是否被覆盖为 0? generate_response 是否忽略了 temperature?")

        # Release GPU memory
        del model, tokenizer, image_processor
        gc.collect()
        torch.cuda.empty_cache()
    else:
        header("Steps 1.2-1.4: 推理 (复用已有)")
        with open(coop_path) as f:
            coop_preds = [json.loads(l) for l in f if l.strip()]
        with open(comp_seed42_path) as f:
            comp_seed42 = [json.loads(l) for l in f if l.strip()]
        with open(comp_seed123_path) as f:
            comp_seed123 = [json.loads(l) for l in f if l.strip()]
        print(f"  COOP: {len(coop_preds)}, COMP(42): {len(comp_seed42)}, COMP(123): {len(comp_seed123)}")

        same_count = sum(
            1 for a, b in zip(comp_seed42, comp_seed123)
            if a["output"].strip() == b["output"].strip()
        )
        print(f"  COMP 输出差异: {len(comp_seed42) - same_count}/{len(comp_seed42)} different")

    # ── 1.5: ComPO ──
    header("Step 1.5: ComPO 评分 + DPO Pair 构建")
    compo_pairs, compo_stats = build_dpo_pairs(
        coop_preds, comp_seed42, margin=MARGIN,
        output_path=OUTPUT_DIR / "compo_dpo_train.json",
        stats_path=OUTPUT_DIR / "compo_statistics.json",
    )
    print(f"  ComPO pairs: {len(compo_pairs)} (filtered: {compo_stats['num_filtered_pairs']})")
    print(f"  COOP chosen: {compo_stats['coop_chosen_ratio']:.1%}")
    print(f"  COMP chosen: {compo_stats['comp_chosen_ratio']:.1%}")
    print(f"  Mean margin: {compo_stats.get('mean_margin', 'N/A')}")
    all_ok &= check("ComPO pairs > 0", len(compo_pairs) > 0)

    # ── 1.6: Self-DPO ──
    header("Step 1.6: Self-DPO 评分 + DPO Pair 构建")
    selfdpo_pairs, selfdpo_stats = build_dpo_pairs(
        comp_seed42, comp_seed123, margin=MARGIN,
        output_path=OUTPUT_DIR / "selfdpo_dpo_train.json",
        stats_path=OUTPUT_DIR / "selfdpo_statistics.json",
    )
    print(f"  Self-DPO pairs: {len(selfdpo_pairs)} (filtered: {selfdpo_stats['num_filtered_pairs']})")
    print(f"  Seed42 chosen: {selfdpo_stats['coop_chosen_ratio']:.1%}")
    print(f"  Seed123 chosen: {selfdpo_stats['comp_chosen_ratio']:.1%}")
    print(f"  Mean margin: {selfdpo_stats.get('mean_margin', 'N/A')}")
    all_ok &= check("Self-DPO pairs > 0", len(selfdpo_pairs) > 0)

    # ── Check pair count reasonable ──
    all_ok &= check("Pair 数量 <= 原始数据量", len(compo_pairs) <= len(train_data))

    # ── 1.7: DPO Training ──
    if not args.skip_training:
        header("Step 1.7: DPO 训练 × 2")

        # CoopCompAgent.run() already outputs ms-swift format:
        # [{"messages": [...], "rejected_messages": [...], "metadata": {...}}, ...]
        compo_swift = str(OUTPUT_DIR / "compo_dpo_train.json")
        selfdpo_swift = str(OUTPUT_DIR / "selfdpo_dpo_train.json")

        MODEL_PATH = str(ROOT / "checkpoints/wsi-llava-model")
        SWIFT_BIN = "/workspace/home/miniconda3/envs/swift_env/bin"
        SWIFT_PYTHON = f"{SWIFT_BIN}/python"

        # Train ComPO-DPO
        compo_output = str(OUTPUT_DIR / "checkpoints" / "compo_dpo")
        cmd_compo = (
            f"CUDA_VISIBLE_DEVICES=0 {SWIFT_BIN}/swift rlhf "
            f"--rlhf_type dpo "
            f"--model {MODEL_PATH} "
            f"--model_type llava1_6_yi "
            f"--dataset {compo_swift} "
            f"--load_from_cache_file false "
            f"--torch_dtype bfloat16 "
            f"--num_train_epochs 3 "
            f"--per_device_train_batch_size 1 "
            f"--per_device_eval_batch_size 1 "
            f"--learning_rate 1e-5 "
            f"--lora_rank 8 "
            f"--lora_alpha 32 "
            f"--target_modules q_proj v_proj k_proj o_proj gate_proj up_proj down_proj "
            f"--gradient_accumulation_steps 4 "
            f"--save_total_limit 2 "
            f"--logging_steps 1 "
            f"--max_length 16384 "
            f"--truncation_strategy delete "
            f"--output_dir {compo_output} "
            f"--warmup_ratio 0.05 "
            f"--dataloader_num_workers 0 "
            f"--dataset_num_proc 1 "
            f"--rpo_alpha 0.1 "
            f"2>&1"
        )
        print(f"\n  ComPO-DPO 训练命令:")
        print(f"  {cmd_compo[:200]}...")
        t1 = time.time()
        ret_compo = os.system(cmd_compo)
        all_ok &= check(f"ComPO-DPO 训练 (exit={ret_compo})", ret_compo == 0,
                        f"耗时 {(time.time()-t1)/60:.1f}min")

        # Train Self-DPO (from SAME Base, independent init)
        selfdpo_output = str(OUTPUT_DIR / "checkpoints" / "self_dpo")
        cmd_self = (
            f"CUDA_VISIBLE_DEVICES=0 {SWIFT_BIN}/swift rlhf "
            f"--rlhf_type dpo "
            f"--model {MODEL_PATH} "
            f"--model_type llava1_6_yi "
            f"--dataset {selfdpo_swift} "
            f"--load_from_cache_file false "
            f"--torch_dtype bfloat16 "
            f"--num_train_epochs 3 "
            f"--per_device_train_batch_size 1 "
            f"--per_device_eval_batch_size 1 "
            f"--learning_rate 1e-5 "
            f"--lora_rank 8 "
            f"--lora_alpha 32 "
            f"--target_modules q_proj v_proj k_proj o_proj gate_proj up_proj down_proj "
            f"--gradient_accumulation_steps 4 "
            f"--save_total_limit 2 "
            f"--logging_steps 1 "
            f"--max_length 16384 "
            f"--truncation_strategy delete "
            f"--output_dir {selfdpo_output} "
            f"--warmup_ratio 0.05 "
            f"--dataloader_num_workers 0 "
            f"--dataset_num_proc 1 "
            f"--rpo_alpha 0.1 "
            f"2>&1"
        )
        print(f"\n  Self-DPO 训练命令:")
        print(f"  {cmd_self[:200]}...")
        t2 = time.time()
        ret_self = os.system(cmd_self)
        all_ok &= check(f"Self-DPO 训练 (exit={ret_self})", ret_self == 0,
                        f"耗时 {(time.time()-t2)/60:.1f}min")
    else:
        header("Step 1.7: DPO 训练 (跳过)")

    # ── 1.8: Test Inference ──
    header("Step 1.8: 5 test slides 验证推理")

    # Load model again (fresh)
    model, tokenizer, image_processor, allocator = load_model()

    # Find latest checkpoints
    compo_cps = sorted((OUTPUT_DIR / "checkpoints" / "compo_dpo").glob("checkpoint-*"))
    selfdpo_cps = sorted((OUTPUT_DIR / "checkpoints" / "self_dpo").glob("checkpoint-*"))

    results_summary = {}

    # 1. Base + COOP
    header("  8a: Base + COOP")
    base_coop = run_inference(model, tokenizer, allocator, test_data, "coop", seed=RANDOM_SEED,
                              label="Base+COOP")
    with open(OUTPUT_DIR / "test_base_coop.jsonl", "w") as f:
        for p in base_coop:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    results_summary["Base+COOP"] = sum(1 for p in base_coop if p["output"].strip())

    # 2. Base + COMP
    header("  8b: Base + COMP")
    base_comp = run_inference(model, tokenizer, allocator, test_data, "comp", seed=RANDOM_SEED,
                              label="Base+COMP")
    with open(OUTPUT_DIR / "test_base_comp.jsonl", "w") as f:
        for p in base_comp:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    results_summary["Base+COMP"] = sum(1 for p in base_comp if p["output"].strip())

    # Release base model
    del model, tokenizer, image_processor
    gc.collect()
    torch.cuda.empty_cache()
    print("  Base model released. Loading LoRA models...")

    # 3. ComPO-DPO + COOP
    if compo_cps:
        from peft import PeftModel
        cp = str(compo_cps[-1])
        header(f"  8c: ComPO-DPO ({Path(cp).name}) + COOP")
        model, tokenizer, image_processor, allocator = load_model()

        model = PeftModel.from_pretrained(model, cp)
        model.eval()
        compo_dpo_coop = run_inference(model, tokenizer, allocator, test_data, "coop", seed=RANDOM_SEED,
                                       label="ComPO-DPO+COOP")
        with open(OUTPUT_DIR / "test_compo_dpo_coop.jsonl", "w") as f:
            for p in compo_dpo_coop:
                f.write(json.dumps(p, ensure_ascii=False) + "\n")
        results_summary["ComPO-DPO+COOP"] = sum(1 for p in compo_dpo_coop if p["output"].strip())

        # 4. ComPO-DPO + COMP
        header(f"  8d: ComPO-DPO ({Path(cp).name}) + COMP")
        compo_dpo_comp = run_inference(model, tokenizer, allocator, test_data, "comp", seed=RANDOM_SEED,
                                       label="ComPO-DPO+COMP")
        with open(OUTPUT_DIR / "test_compo_dpo_comp.jsonl", "w") as f:
            for p in compo_dpo_comp:
                f.write(json.dumps(p, ensure_ascii=False) + "\n")
        results_summary["ComPO-DPO+COMP"] = sum(1 for p in compo_dpo_comp if p["output"].strip())

        del model, tokenizer, image_processor
        gc.collect()
        torch.cuda.empty_cache()

    # 5. Self-DPO + COMP
    if selfdpo_cps:
        from peft import PeftModel
        cp = str(selfdpo_cps[-1])
        header(f"  8e: Self-DPO ({Path(cp).name}) + COMP")
        model, tokenizer, image_processor, allocator = load_model()

        model = PeftModel.from_pretrained(model, cp)
        model.eval()
        self_dpo_comp = run_inference(model, tokenizer, allocator, test_data, "comp", seed=RANDOM_SEED,
                                      label="Self-DPO+COMP")
        with open(OUTPUT_DIR / "test_self_dpo_comp.jsonl", "w") as f:
            for p in self_dpo_comp:
                f.write(json.dumps(p, ensure_ascii=False) + "\n")
        results_summary["Self-DPO+COMP"] = sum(1 for p in self_dpo_comp if p["output"].strip())

    # ── Final Summary ──
    header("Phase 1 验证结果汇总")
    print(f"  测试推理结果:")
    for name, ok_count in results_summary.items():
        all_ok &= check(f"    {name}: {ok_count}/{len(test_data)} 非空", ok_count == len(test_data))

    with open(OUTPUT_DIR / "validation_summary.json", "w") as f:
        json.dump({
            "all_passed": all_ok,
            "results": results_summary,
            "compo_stats": compo_stats,
            "selfdpo_stats": selfdpo_stats,
            "total_time_min": (time.time() - t_total) / 60,
        }, f, indent=2, ensure_ascii=False)

    if all_ok:
        print(f"\n  ✅ Phase 1 全部通过! ({((time.time()-t_total)/60):.1f} min)")
        print(f"  可进入第二阶段（基线已就绪）→ 第三阶段（全量 DPO 偏好对）")
    else:
        print(f"\n  ❌ Phase 1 存在问题，需修复后重试.")

    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
