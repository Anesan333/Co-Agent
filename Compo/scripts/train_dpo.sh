#!/usr/bin/env bash
# WSI-LLaVA DPO 训练（.pt 特征输入，LoRA）
# 步骤1: 预计算参考模型 log-prob；步骤2: DPO 训练。
set -e

export PYTHONPATH=/workspace/yuyu/Compo/WSI-LLaVA/WSI_LLAVA
export CUDA_VISIBLE_DEVICES=0

PY=/workspace/home/miniconda3/envs/wsillava/bin/python
TRAIN_DPO=/workspace/yuyu/Compo/WSI-LLaVA/WSI_LLAVA/llava/train/train_dpo.py

MODEL=/workspace/yuyu/Compo/models/wsi-llava-v1.5-7b-e1
VISION_TOWER=/home/liangyuci/LLaVA-main/clip-vit-large-patch14-336
IMAGE_FOLDER=/workspace/yuyu/Compo/data/wsi-bench
DATA_TRAIN=/workspace/yuyu/Compo/output/dpo_train.json
DATA_VAL=/workspace/yuyu/Compo/output/dpo_val.json
REF_LOGPS=/workspace/yuyu/Compo/output/dpo_ref_logps.json
OUTPUT=/workspace/yuyu/Compo/output-dpo-wsillava

echo "===== 步骤 1/2：预计算参考模型 log-prob ====="
$PY $TRAIN_DPO \
    --model_name_or_path $MODEL \
    --version llava_v1 \
    --vision_tower $VISION_TOWER \
    --data_path $DATA_TRAIN \
    --eval_data_path $DATA_VAL \
    --image_folder $IMAGE_FOLDER \
    --precompute_ref_only True \
    --ref_logps_path $REF_LOGPS \
    --model_max_length 2048 \
    --bf16 True \
    --output_dir $OUTPUT

echo "===== 步骤 2/2：DPO 训练（LoRA） ====="
$PY $TRAIN_DPO \
    --model_name_or_path $MODEL \
    --version llava_v1 \
    --vision_tower $VISION_TOWER \
    --data_path $DATA_TRAIN \
    --eval_data_path $DATA_VAL \
    --image_folder $IMAGE_FOLDER \
    --ref_logps_path $REF_LOGPS \
    --lora_enable True \
    --lora_r 8 --lora_alpha 32 --lora_dropout 0.05 \
    --beta 1.0 \
    --num_train_epochs 1 \
    --per_device_train_batch_size 1 \
    --per_device_eval_batch_size 1 \
    --gradient_accumulation_steps 16 \
    --learning_rate 1e-5 \
    --weight_decay 0. \
    --warmup_ratio 0.05 \
    --lr_scheduler_type cosine \
    --logging_steps 5 \
    --save_steps 200 \
    --save_total_limit 5 \
    --model_max_length 2048 \
    --gradient_checkpointing True \
    --group_by_modality_length False \
    --bf16 True \
    --tf32 True \
    --dataloader_num_workers 4 \
    --output_dir $OUTPUT \
    --report_to none
