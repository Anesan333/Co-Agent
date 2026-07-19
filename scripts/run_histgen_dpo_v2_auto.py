#!/usr/bin/env python3
"""
run_histgen_dpo_v2_auto.py — 自动循环推理 + DPO 构建, 直到达到目标 pair 数量.

用法:
  # 从头开始 (无已有数据)
  python scripts/run_histgen_dpo_v2_auto.py --target 2000

  # 续跑模式 (已有部分数据, 自动检测并补量)
  python scripts/run_histgen_dpo_v2_auto.py --target 2000 --resume

特性:
  - 每批次推理完成后自动构建 DPO 对
  - 检查 pair 数量是否达标, 不足则自动补量
  - 每批次自动排重 (排除所有已处理过的 ID)
  - 结果合并到统一的 dpo_train.json / dpo_train_std.json
"""

import json, os, sys, time, argparse, subprocess
from pathlib import Path

# ── 默认路径 ──
MODEL_PATH = "/workspace/yuyu/checkpoints/wsi-llava-model"
HISTGEN_ANNO = "/workspace/yuyu/histgen_annotations/annotation712_update.json"
HISTGEN_FEAT = "/workspace/yuyu/dinov2_features/histgen_all/DINOv2_Features"
OUTPUT_DIR = "/workspace/yuyu/results/histgen_dpo_v2"
PREV_DPO_V1 = "/workspace/yuyu/results/histgen_dpo/dpo_train.json"  # 旧的 v1 DPO
PYTHON_BIN = "/workspace/home/miniconda3/envs/wsi-llava/bin/python"
INFERENCE_SCRIPT = "/workspace/yuyu/scripts/run_histgen_dpo_v2.py"

# 每批次推理样本数 (避免单批次太大)
BATCH_SIZE = 500
# margin 过滤后大约的比例 (从 smoke test 估算: 5/5 通过, 估计 0.85-0.95)
ESTIMATED_PASS_RATE = 0.51  # 从第一批 1000→509 实测


def count_pairs(output_dir: str) -> int:
    """统计已有 DPO pair 数量."""
    dpo_path = os.path.join(output_dir, "dpo_train.json")
    if not os.path.exists(dpo_path):
        return 0
    with open(dpo_path) as f:
        data = json.load(f)
    return len(data)


def get_excluded_ids(output_dir: str) -> set:
    """收集所有已用过的 ID (v1 旧数据 + v2 已处理数据)."""
    excluded = set()

    # v1 旧数据
    if os.path.exists(PREV_DPO_V1):
        with open(PREV_DPO_V1) as f:
            old = json.load(f)
        for item in old:
            excluded.add(item.get("metadata", {}).get("question_id", ""))
        print(f"  v1 excluded: {len(excluded)}")

    # v2 已处理数据
    dpo_path = os.path.join(output_dir, "dpo_train.json")
    if os.path.exists(dpo_path):
        with open(dpo_path) as f:
            current = json.load(f)
        v2_before = len(excluded)
        for item in current:
            excluded.add(item.get("metadata", {}).get("question_id", ""))
        print(f"  v2 excluded: {len(excluded) - v2_before}")

    # 已推理但未生成 pair 的 sample_ids
    sample_ids_path = os.path.join(output_dir, "sample_ids.json")
    if os.path.exists(sample_ids_path):
        with open(sample_ids_path) as f:
            sample_ids = json.load(f)
        before = len(excluded)
        for sid in sample_ids:
            excluded.add(sid)
        print(f"  sample_ids excluded: {len(excluded) - before}")

    print(f"  Total excluded: {len(excluded)}")
    return excluded


def get_available_count(excluded_ids: set) -> int:
    """统计还有多少可用样本."""
    with open(HISTGEN_ANNO) as f:
        data = json.load(f)

    feat_index = {pt.stem for pt in Path(HISTGEN_FEAT).rglob("*.pt")}

    count = 0
    for split in ("train", "val", "test"):
        for item in data.get(split, []):
            if item["id"] in feat_index and item["id"] not in excluded_ids:
                count += 1
    return count


def run_inference_batch(batch_size: int, output_dir: str) -> bool:
    """运行单批次推理 + DPO 构建. 返回是否成功."""
    cmd = [
        PYTHON_BIN, "-u", INFERENCE_SCRIPT,
        "--max-samples", str(batch_size),
        "--output-dir", output_dir,
        "--model-path", MODEL_PATH,
        "--anno-path", HISTGEN_ANNO,
        "--feat-dir", HISTGEN_FEAT,
        "--prev-dpo", PREV_DPO_V1,  # 始终排除 v1 旧数据
    ]
    print(f"\n  Running: {' '.join(cmd)}")
    result = subprocess.run(cmd, cwd="/workspace/yuyu")
    return result.returncode == 0


def merge_dpo_data(output_dir: str, new_data_path: str, all_data_path: str):
    """将新的 DPO 数据合并到汇总文件."""
    # Load all existing
    existing = []
    if os.path.exists(all_data_path):
        with open(all_data_path) as f:
            existing = json.load(f)

    # Load new
    with open(new_data_path) as f:
        new_data = json.load(f)

    # Dedup by question_id
    seen_ids = set()
    for item in existing:
        qid = item.get("metadata", {}).get("question_id", "")
        seen_ids.add(qid)

    merged = list(existing)
    added = 0
    for item in new_data:
        qid = item.get("metadata", {}).get("question_id", "")
        if qid not in seen_ids:
            merged.append(item)
            seen_ids.add(qid)
            added += 1

    # Save merged
    with open(all_data_path, "w") as f:
        json.dump(merged, f, ensure_ascii=False)
    print(f"  Merged: {len(existing)} existing + {added} new = {len(merged)} total → {all_data_path}")

    # Also save as _std (same format for ms-swift)
    std_path = all_data_path.replace(".json", "_std.json")
    if std_path == all_data_path:
        std_path = all_data_path.replace(".json", "_all_std.json")
    with open(std_path, "w") as f:
        json.dump(merged, f, ensure_ascii=False)

    return len(merged)


def main():
    parser = argparse.ArgumentParser(
        description="Auto-loop DPO construction until target pair count"
    )
    parser.add_argument("--target", type=int, default=2000,
                        help="Target DPO pair count (default: 2000)")
    parser.add_argument("--output-dir", type=str, default=OUTPUT_DIR)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE,
                        help="Samples per inference batch (default: 500)")
    parser.add_argument("--resume", action="store_true",
                        help="Resume mode: check existing pairs and continue")
    parser.add_argument("--dry-run", action="store_true",
                        help="Show plan without running")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    print("=" * 70)
    print("HistGen DPO v2 Auto-Loop")
    print(f"Target: {args.target} pairs")
    print(f"Batch size: {args.batch_size} samples")
    print(f"Output: {args.output_dir}")
    print(f"Python: {PYTHON_BIN}")
    print("=" * 70)

    # 统计当前状态
    current_pairs = count_pairs(args.output_dir)
    excluded_ids = get_excluded_ids(args.output_dir)
    available = get_available_count(excluded_ids)

    print(f"\nCurrent state:")
    print(f"  DPO pairs so far: {current_pairs}")
    print(f"  Excluded IDs:     {len(excluded_ids)}")
    print(f"  Available samples: {available}")
    print(f"  Gap to target:    {max(0, args.target - current_pairs)}")

    if args.dry_run:
        needed_pairs = max(0, args.target - current_pairs)
        needed_samples = int(needed_pairs / ESTIMATED_PASS_RATE) + 50  # buffer
        batches = max(1, (needed_samples + args.batch_size - 1) // args.batch_size)
        print(f"\nPlan (estimate):")
        print(f"  Need ~{needed_pairs} more pairs → ~{needed_samples} samples")
        print(f"  Batches: {batches} × {args.batch_size}")
        return

    if current_pairs >= args.target:
        print(f"\n✓ Target already reached! {current_pairs} >= {args.target}")
        return

    # ── 循环补量 ──
    batch_num = 0
    max_batches = 20  # safety limit

    while current_pairs < args.target and available > 0 and batch_num < max_batches:
        batch_num += 1

        # 计算本批次需要多少
        needed_pairs = args.target - current_pairs
        needed_samples = int(needed_pairs / ESTIMATED_PASS_RATE * 1.2) + 50  # 1.2x buffer
        batch_samples = min(needed_samples, args.batch_size, available)

        print(f"\n{'=' * 70}")
        print(f"Batch {batch_num}: need {needed_pairs} pairs, "
              f"running {batch_samples} samples")
        print(f"Available: {available}, Current pairs: {current_pairs}")
        print(f"{'=' * 70}")

        # 保存本批次要用的 ID 列表 (避免跟之前的重复)
        excluded_ids = get_excluded_ids(args.output_dir)
        available = get_available_count(excluded_ids)

        if available <= 0:
            print("  No more available samples!")
            break

        batch_samples = min(batch_samples, available)
        print(f"  Adjusted batch: {batch_samples} samples")

        # 运行推理 (推理脚本内部会自动排除 --prev-dpo 的 ID + 已经保存到 sample_ids 的 ID)
        # 但我们需要确保每个 batch 互不重复, 所以更新 prev-dpo 指向汇总文件
        all_dpo_path = os.path.join(args.output_dir, "dpo_train_all.json")
        prev_dpo_arg = all_dpo_path if os.path.exists(all_dpo_path) else PREV_DPO_V1

        cmd = [
            PYTHON_BIN, "-u", INFERENCE_SCRIPT,
            "--max-samples", str(batch_samples),
            "--output-dir", args.output_dir,
            "--model-path", MODEL_PATH,
            "--anno-path", HISTGEN_ANNO,
            "--feat-dir", HISTGEN_FEAT,
            "--prev-dpo", prev_dpo_arg,
        ]
        print(f"  CMD: {' '.join(cmd)}")

        t_start = time.time()
        result = subprocess.run(cmd, cwd="/workspace/yuyu")
        elapsed = (time.time() - t_start) / 60

        if result.returncode != 0:
            print(f"  ✗ Batch {batch_num} FAILED (exit code {result.returncode})")
            # 尝试继续
            continue

        print(f"  Batch {batch_num} done in {elapsed:.1f} min")

        # 合并结果到汇总文件
        batch_dpo_path = os.path.join(args.output_dir, "dpo_train.json")
        if os.path.exists(batch_dpo_path):
            new_count = merge_dpo_data(args.output_dir, batch_dpo_path, all_dpo_path)
            current_pairs = new_count
        else:
            # Fallback: count from batch output
            current_pairs = count_pairs(args.output_dir)

        # 刷新可用数量
        excluded_ids = get_excluded_ids(args.output_dir)
        available = get_available_count(excluded_ids)

        print(f"\n  After batch {batch_num}: {current_pairs} pairs, {available} remaining")

    # ── 最终汇总 ──
    print(f"\n{'=' * 70}")
    print("FINAL SUMMARY")
    print(f"{'=' * 70}")
    final_count = count_pairs(args.output_dir)
    all_dpo_path = os.path.join(args.output_dir, "dpo_train_all.json")

    # 如果汇总文件不存在, 直接用 batch 结果
    if not os.path.exists(all_dpo_path):
        batch_path = os.path.join(args.output_dir, "dpo_train.json")
        if os.path.exists(batch_path):
            import shutil
            shutil.copy(batch_path, all_dpo_path)
            std_path = os.path.join(args.output_dir, "dpo_train_all_std.json")
            shutil.copy(batch_path, std_path)
        final_count = count_pairs(args.output_dir)

    if os.path.exists(all_dpo_path):
        final_count = count_pairs(args.output_dir)  # use batch output
        # Actually count from all file
        with open(all_dpo_path) as f:
            final_count = len(json.load(f))

    print(f"  Target:           {args.target}")
    print(f"  Final DPO pairs:  {final_count}")
    print(f"  Status:           {'✓ REACHED' if final_count >= args.target else '✗ NOT REACHED (no more data)'}")
    print(f"  Output:           {args.output_dir}/")
    print(f"    dpo_train.json        (last batch)")
    print(f"    dpo_train_all.json    (merged all batches)")
    print(f"    dpo_train_all_std.json (training-ready)")

    return final_count


if __name__ == "__main__":
    main()
