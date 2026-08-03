#!/usr/bin/env python3
# =====================================================================
# 评分 + DPO 偏好对构建脚本
#
# 输入：answers 目录下的 *_comp.jsonl / *_coop.jsonl 结果文件
# 流程：
#   1. 按任务(文件名前缀)合并 comp + coop 记录，按 question_id 分组
#   2. 对每个候选答案，相对 GT(T-answer) 计算 BLEU-1 / BLEU-4 / ROUGE-L / METEOR
#   3. 加权评分 = Σ weight_i * metric_i（默认等权 0.25×4）
#   4. 同一问题跨 agent 配对（comp × coop），|score差| >= margin 时
#      取高分者为 chosen、低分为 rejected
#   5. 去重（相同 chosen/rejected 文本只留一条）后输出偏好对 JSONL
#
# 注意：ACC（GPT-4o 逐声明）暂未启用；以后要加，扩展 compute_metrics 与权重即可。
# =====================================================================
import argparse
import json
import os
import re

from nltk import word_tokenize
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from nltk.translate import meteor
from rouge_score import rouge_scorer

_METRIC_NAMES = ["bleu1", "bleu4", "rougeL", "meteor"]

_scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
_smoothing = SmoothingFunction().method1


def parse_floats(value):
    return [float(x.strip()) for x in value.split(",") if x.strip()]


def norm(text):
    return re.sub(r"\s+", " ", text or "").strip().lower()


def strip_format(text):
    """评分前归一化：去掉 'Findings:'/'Impression:' 标签与行首编号，消除格式对词法指标的干扰。"""
    text = text or ""
    text = re.sub(r"\b(Findings|Impression):\s*", " ", text, flags=re.I)
    text = re.sub(r"^\d+[\.\)]\s*", "", text, flags=re.M)
    return re.sub(r"\s+", " ", text).strip()


def compute_metrics(gt, answer):
    """返回 [BLEU-1, BLEU-4, ROUGE-L, METEOR]，均落在 [0,1]。"""
    answer = strip_format(answer)
    gt = strip_format(gt)
    ref_tokens = word_tokenize(gt)
    hyp_tokens = word_tokenize(answer)
    if not ref_tokens or not hyp_tokens:
        return [0.0, 0.0, 0.0, 0.0]

    b1 = sentence_bleu([ref_tokens], hyp_tokens, weights=(1, 0, 0, 0),
                       smoothing_function=_smoothing)
    b4 = sentence_bleu([ref_tokens], hyp_tokens, weights=(0.25, 0.25, 0.25, 0.25),
                       smoothing_function=_smoothing)
    rl = _scorer.score(gt, answer)["rougeL"].fmeasure
    mt = meteor([ref_tokens], hyp_tokens)
    return [b1, b4, rl, mt]


def load_records(path):
    recs = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                recs.append(json.loads(line))
    return recs


def main():
    parser = argparse.ArgumentParser(description="评分 + DPO 偏好对构建")
    parser.add_argument(
        "--answers-dir",
        default="/workspace/yuyu/Compo/output/answers",
        help="存放 *_comp.jsonl / *_coop.jsonl 的目录",
    )
    parser.add_argument(
        "--output",
        default="/workspace/yuyu/Compo/output/dpo_pairs.jsonl",
        help="偏好对输出文件",
    )
    parser.add_argument(
        "--weights",
        default="0.25,0.25,0.25,0.25",
        help="BLEU-1, BLEU-4, ROUGE-L, METEOR 四个权重",
    )
    parser.add_argument("--margin", type=float, default=0.05)
    args = parser.parse_args()

    weights = parse_floats(args.weights)
    if len(weights) != 4:
        raise ValueError("--weights 需要 4 个数值：BLEU-1,BLEU-4,ROUGE-L,METEOR")

    # 扫描任务文件
    files = sorted(os.listdir(args.answers_dir))
    tasks = {}
    for f in files:
        if f.endswith("_comp.jsonl"):
            tasks.setdefault(f[: -len("_comp.jsonl")], {})["comp"] = f
        elif f.endswith("_coop.jsonl"):
            tasks.setdefault(f[: -len("_coop.jsonl")], {})["coop"] = f

    all_pairs = []
    seen = set()
    stats = {
        "questions": 0,
        "answers_scored": 0,
        "raw_cross_pairs": 0,
        "margin_pairs": 0,
        "dedup_pairs": 0,
    }

    for task in sorted(tasks):
        comp_file = tasks[task].get("comp")
        coop_file = tasks[task].get("coop")
        if not comp_file or not coop_file:
            print(f"跳过 {task}：缺 comp/coop 文件")
            continue
        comp_recs = load_records(os.path.join(args.answers_dir, comp_file))
        coop_recs = load_records(os.path.join(args.answers_dir, coop_file))

        # 按 question_id 分组（comp + coop 合并）
        groups = {}
        for r in comp_recs:
            groups.setdefault(r["question_id"], []).append(("comp", r))
        for r in coop_recs:
            groups.setdefault(r["question_id"], []).append(("coop", r))

        for qid, recs in groups.items():
            questions = {norm(r["question"]) for _, r in recs}
            if len(questions) != 1:
                print(f"  跳过 {qid}：question 文本不一致")
                continue
            gt = recs[0][1].get("T-answer") or ""
            if not norm(gt):
                print(f"  跳过 {qid}：无 T-answer")
                continue

            # 对每个候选答案打分（一次计算，配对时复用）
            scored = []
            for source, r in recs:
                metrics = compute_metrics(gt, r["answer"])
                score = sum(w * m for w, m in zip(weights, metrics))
                scored.append((source, r, metrics, score))
            stats["answers_scored"] += len(scored)

            comp_scored = [s for s in scored if s[0] == "comp"]
            coop_scored = [s for s in scored if s[0] == "coop"]

            # 跨 agent 配对
            for cs in comp_scored:
                for ks in coop_scored:
                    stats["raw_cross_pairs"] += 1
                    diff = cs[3] - ks[3]
                    if abs(diff) < args.margin:
                        continue
                    chosen, rejected = (cs, ks) if diff > 0 else (ks, cs)

                    chosen_ans = chosen[1]["answer"]
                    rejected_ans = rejected[1]["answer"]
                    key = (qid, chosen_ans, rejected_ans)
                    if key in seen:
                        continue
                    seen.add(key)

                    pair = {
                        "task": task,
                        "question_id": qid,
                        "image": chosen[1]["image"],
                        "question": chosen[1]["question"],
                        "chosen_answer": chosen_ans,
                        "rejected_answer": rejected_ans,
                        "chosen_source": f'{chosen[0]}_seed{chosen[1].get("seed", "?")}',
                        "rejected_source": f'{rejected[0]}_seed{rejected[1].get("seed", "?")}',
                        "chosen_score": round(chosen[3], 4),
                        "rejected_score": round(rejected[3], 4),
                        "score_diff": round(abs(diff), 4),
                        "metrics_chosen": dict(zip(_METRIC_NAMES, [round(m, 4) for m in chosen[2]])),
                        "metrics_rejected": dict(zip(_METRIC_NAMES, [round(m, 4) for m in rejected[2]])),
                    }
                    all_pairs.append(pair)
                    stats["margin_pairs"] += 1
            stats["questions"] += 1

    stats["dedup_pairs"] = len(all_pairs)

    # 写入
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        for p in all_pairs:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")

    print("问题数          :", stats["questions"])
    print("打分答案数      :", stats["answers_scored"])
    print("原始跨agent对   :", stats["raw_cross_pairs"])
    print("margin 过滤后   :", stats["margin_pairs"])
    print("去重后偏好对    :", stats["dedup_pairs"])
    print("输出            :", args.output)


if __name__ == "__main__":
    main()
