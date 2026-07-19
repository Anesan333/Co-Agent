#!/bin/bash
# dpo.sh — DPO 微调脚本（适配自 xray_agent/dpo.sh）
# 使用 ms-swift 在 WSI-Bench 生成的偏好数据上进行 DPO 训练。
# 保留原有结构和参数，仅调整数据路径和输出目录。
#
# 支持的后端 (通过 BACKEND 环境变量切换):
#   BACKEND=wsillava    — WSI-LLaVA (默认)
#   BACKEND=wsivqa      — WSI-VQA (ECCV 2024)
#
# 使用方法:
#   BACKEND=wsillava bash dpo.sh
#   BACKEND=wsivqa bash dpo.sh

set -e

# --- 后端选择 ---
BACKEND="${BACKEND:-wsillava}"

# --- 模型路径配置 ---
case "$BACKEND" in
    wsillava)
        MODEL_PATH="${MODEL_PATH:-/workspace/jhsheng/WSI-LLaVA-main/WSI_LLAVA}"
        echo "Backend: WSI-LLaVA"
        ;;
    wsivqa)
        MODEL_PATH="${MODEL_PATH:-./checkpoints/model_best.pth}"
        echo "Backend: WSI-VQA (ECCV 2024)"
        ;;
    *)
        echo "ERROR: Unknown BACKEND=$BACKEND. Use: qwen, wsillava, wsivqa"
        exit 1
        ;;
esac

# --- DPO 训练数据路径（由 run_pipeline.py --generate-dpo 生成）---
DPO_DATA="${DPO_DATA:-./dpo_train_std.json}"

# --- 输出目录 ---
OUTPUT_DIR="${OUTPUT_DIR:-./output-dpo-wsi-bench-${BACKEND}}"

# swift_env 环境路径
SWIFT_PYTHON="${SWIFT_PYTHON:-/workspace/home/miniconda3/envs/swift_env/bin/python}"
SWIFT_BIN="${SWIFT_BIN:-/workspace/home/miniconda3/envs/swift_env/bin}"

echo "============================================"
echo "DPO Fine-tuning for WSI-Bench Multi-Agent"
echo "============================================"
echo "Backend:   $BACKEND"
echo "Model:     $MODEL_PATH"
echo "Data:      $DPO_DATA"
echo "Output:    $OUTPUT_DIR"
echo "Swift env: $SWIFT_PYTHON"
echo "============================================"

# 检查数据文件
if [ ! -f "$DPO_DATA" ]; then
    echo "ERROR: DPO data file not found: $DPO_DATA"
    echo "Run 'python run_pipeline.py --generate-dpo' first."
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

echo "DPO fine-tuning completed. Output saved to $OUTPUT_DIR"
