#!/usr/bin/env python3
# =====================================================================
# 验证 DPO adapter 在 Report 任务上的效果
# 加载 base + DPO LoRA，对前 N 条 Report 训练问题生成，并与
# 之前 base 模型(comp, seed1)的答案对比 BLEU/ROUGE-L/METEOR 评分
# =====================================================================
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

import torch
from base_llava import WSILLavaAgent
from build_dpo_pairs import compute_metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", default="/workspace/yuyu/Compo/models/wsi-llava-v1.5-7b-e1")
    parser.add_argument("--adapter-path", default="/workspace/yuyu/Compo/output-dpo-wsillava")
    parser.add_argument(
        "--question-file",
        default="/workspace/yuyu/Compo/output/train_questions_exist/Report_all_type_all_train_single.json",
    )
    parser.add_argument("--feature-root", default="/workspace/yuyu/Compo/data/wsi-bench")
    parser.add_argument("--num", type=int, default=5)
    parser.add_argument(
        "--base-comp-answers",
        default="/workspace/yuyu/Compo/output/answers/Report_all_type_all_train_single_comp.jsonl",
    )
    parser.add_argument("--max-new-tokens", type=int, default=512)
    args = parser.parse_args()

    # 加载 base + DPO adapter（合并后用于推理）
    agent = WSILLavaAgent(model_path=args.model_path)
    from peft import PeftModel

    agent.model = PeftModel.from_pretrained(agent.model, args.adapter_path).merge_and_unload()
    agent.model = agent.model.half().eval()

    # 读取 Report 训练问题（train json 对话格式）
    data = json.load(open(args.question_file, encoding="utf-8"))[: args.num]
    questions = []
    for d in data:
        conv = d["conversations"]
        human = [c["value"] for c in conv if c.get("from") == "human"]
        gpt = [c["value"] for c in conv if c.get("from") == "gpt"]
        q = human[0].replace("<image>\n", "", 1) if human else ""
        questions.append({"id": d["id"], "image": d["image"], "question": q, "gt": gpt[0] if gpt else ""})

    # 读取之前 base 模型 comp(seed1) 的答案，用于对比
    base_ans = {}
    if os.path.isfile(args.base_comp_answers):
        for line in open(args.base_comp_answers, encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if r.get("seed") == 1:
                base_ans.setdefault(r["question_id"], r["answer"])

    print(f"模型: {args.model_path} + DPO adapter")

    # 汇总统计
    stats = {"n": 0, "dpo_sum": 0.0, "base_sum": 0.0, "win": 0, "loss": 0, "tie": 0}
    dpo_metrics = [0.0, 0.0, 0.0, 0.0]
    base_metrics = [0.0, 0.0, 0.0, 0.0]

    for i, q in enumerate(questions, 1):
        feature = os.path.join(args.feature_root, q["image"])
        if not os.path.isfile(feature):
            print(f"跳过，特征不存在: {feature}")
            continue

        print(f"\n===== {i}. {q['id'][:45]} =====")
        print("Q:", q["question"][:120].replace("\n", " "))
        print("GT:", q["gt"][:150].replace("\n", " "))

        answer = agent.generate(feature, q["question"], max_new_tokens=args.max_new_tokens)
        m = compute_metrics(q["gt"], answer)
        score = sum(m) / 4
        print("DPO答案:", answer[:250].replace("\n", " "))
        print(f"DPO评分 : B1 {m[0]:.3f} B4 {m[1]:.3f} RL {m[2]:.3f} MT {m[3]:.3f} | 加权 {score:.3f}")

        ba = base_ans.get(q["id"])
        if ba:
            mb = compute_metrics(q["gt"], ba)
            sb = sum(mb) / 4
            print("base答案:", ba[:150].replace("\n", " "))
            print(f"base评分: B1 {mb[0]:.3f} B4 {mb[1]:.3f} RL {mb[2]:.3f} MT {mb[3]:.3f} | 加权 {sb:.3f}")
            print(f"Δ (DPO-base): {score - sb:+.3f}")

            stats["n"] += 1
            stats["dpo_sum"] += score
            stats["base_sum"] += sb
            for k in range(4):
                dpo_metrics[k] += m[k]
                base_metrics[k] += mb[k]
            if score - sb > 0.001:
                stats["win"] += 1
            elif score - sb < -0.001:
                stats["loss"] += 1
            else:
                stats["tie"] += 1
        else:
            print("(无 base comp 答案可对比)")

    # 汇总
    n = stats["n"]
    if n > 0:
        print("\n" + "=" * 60)
        print(f"对比样本数: {n}")
        print(f"DPO  平均加权: {stats['dpo_sum']/n:.4f}")
        print(f"base 平均加权: {stats['base_sum']/n:.4f}")
        print(f"平均 Δ        : {(stats['dpo_sum']-stats['base_sum'])/n:+.4f}")
        print(f"胜负平        : 胜 {stats['win']} / 负 {stats['loss']} / 平 {stats['tie']}")
        print(f"DPO  平均B1/B4/RL/MT: {[round(v/n,4) for v in dpo_metrics]}")
        print(f"base 平均B1/B4/RL/MT: {[round(v/n,4) for v in base_metrics]}")


if __name__ == "__main__":
    main()
