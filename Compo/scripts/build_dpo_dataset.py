#!/usr/bin/env python3
# =====================================================================
# dpo_pairs.jsonl -> LLaVA DPO 训练格式（train / val 切分）
# 输出格式（每行一条）：
#   {
#     "id": "<question_id>_<idx>",
#     "image": "<.pt 相对路径>",
#     "chosen":   [{"from":"human","value":"<image>\n<question>"},{"from":"gpt","value":"<chosen>"}],
#     "rejected": [{"from":"human","value":"<image>\n<question>"},{"from":"gpt","value":"<rejected>"}]
#   }
# =====================================================================
import argparse
import json
import os
import random


def main():
    parser = argparse.ArgumentParser(description="DPO 偏好对转 LLaVA 训练格式")
    parser.add_argument("--input", default="/workspace/yuyu/Compo/output/dpo_pairs.jsonl")
    parser.add_argument("--output-dir", default="/workspace/yuyu/Compo/output")
    parser.add_argument("--val-ratio", type=float, default=0.1, help="验证集比例")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    pairs = [json.loads(l) for l in open(args.input, encoding="utf-8") if l.strip()]

    records = []
    seen = set()
    for idx, p in enumerate(pairs):
        key = (p["question_id"], p["chosen_answer"], p["rejected_answer"])
        if key in seen:
            continue
        seen.add(key)
        human = "<image>\n" + p["question"]
        records.append({
            "id": f'{p["question_id"]}_{idx}',
            "image": p["image"],
            "chosen": [
                {"from": "human", "value": human},
                {"from": "gpt", "value": p["chosen_answer"]},
            ],
            "rejected": [
                {"from": "human", "value": human},
                {"from": "gpt", "value": p["rejected_answer"]},
            ],
        })

    random.Random(args.seed).shuffle(records)
    n_val = int(len(records) * args.val_ratio)
    val, train = records[:n_val], records[n_val:]

    os.makedirs(args.output_dir, exist_ok=True)
    train_path = os.path.join(args.output_dir, "dpo_train.json")
    val_path = os.path.join(args.output_dir, "dpo_val.json")
    with open(train_path, "w", encoding="utf-8") as f:
        json.dump(train, f, ensure_ascii=False, indent=1)
    with open(val_path, "w", encoding="utf-8") as f:
        json.dump(val, f, ensure_ascii=False, indent=1)

    print(f"总偏好对: {len(records)}（去重后）")
    print(f"train: {len(train)} -> {train_path}")
    print(f"val  : {len(val)} -> {val_path}")


if __name__ == "__main__":
    main()
