#!/bin/bash
# dpo_v2.sh — 新 HistGen 数据集 (annotation712_update) 的 DPO 微调脚本
# 与 dpo.sh (v1) 的区别:
#   1. 使用新数据 results/histgen_dpo_v2/dpo_train_std.json
#   2. 输出到独立目录 output-dpo-wsi-bench-wsillava-v2/
#   3. 模型路径更新为 checkpoints/wsi-llava-model
#
# 使用方法:
#   bash scripts/dpo_v2.sh
#
# 前置条件:
#   scripts/generate_dpo_pairs.py 已生成 DPO 训练数据

set -e

# --- 模型路径配置 ---
MODEL_PATH="${MODEL_PATH:-/workspace/yuyu/checkpoints/wsi-llava-model}"
echo "Model: ${MODEL_PATH}"

# --- DPO 训练数据路径 (由 generate_dpo_pairs.py 生成) ---
DPO_DATA="${DPO_DATA:-./results/histgen_dpo_v2/dpo_train_all_std.json}"

# --- 输出目录 ---
OUTPUT_DIR="${OUTPUT_DIR:-./output-dpo-wsi-bench-wsillava-v2}"

# --- swift_env 环境路径 ---
SWIFT_PYTHON="${SWIFT_PYTHON:-/workspace/home/miniconda3/envs/swift_env/bin/python}"
SWIFT_BIN="${SWIFT_BIN:-/workspace/home/miniconda3/envs/swift_env/bin}"

echo "============================================"
echo "DPO Fine-tuning v2 — HistGen New Dataset"
echo "============================================"
echo "Model:     $MODEL_PATH"
echo "Data:      $DPO_DATA"
echo "Output:    $OUTPUT_DIR"
echo "Swift env: $SWIFT_PYTHON"
echo "============================================"

# 检查数据文件
if [ ! -f "$DPO_DATA" ]; then
    echo "ERROR: DPO data file not found: $DPO_DATA"
    echo "Run 'python scripts/generate_dpo_pairs.py' first."
    exit 1
fi

# 检查模型
if [ ! -d "$MODEL_PATH" ]; then
    echo "ERROR: Model path not found: $MODEL_PATH"
    exit 1
fi

CUDA_VISIBLE_DEVICES=0 \
$SWIFT_BIN/swift rlhf \
    --rlhf_type dpo \
    --model "$MODEL_PATH" \
    --model_type llava1_6_yi \
    --dataset "$DPO_DATA" \
    --load_from_cache_file true \
    --split_dataset_ratio 0.01 \
    --torch_dtype bfloat16 \
    --num_train_epochs 1 \
    --per_device_train_batch_size 1 \
    --per_device_eval_batch_size 1 \
    --learning_rate 1e-5 \
    --lora_rank 8 \
    --lora_alpha 32 \
    --target_modules q_proj v_proj k_proj o_proj gate_proj up_proj down_proj \
    --gradient_accumulation_steps 16 \
    --eval_steps 200 \
    --save_steps 200 \
    --save_total_limit 5 \
    --logging_steps 5 \
    --max_length 16384 \
    --truncation_strategy delete \
    --output_dir "$OUTPUT_DIR" \
    --warmup_ratio 0.05 \
    --dataloader_num_workers 8 \
    --rpo_alpha 0.1 \
    --dataset_num_proc 8

echo "DPO fine-tuning v2 completed. Output saved to $OUTPUT_DIR"
