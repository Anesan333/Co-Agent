import argparse
import json
import os
import sys

# 让脚本能找到 Compo/src 下的模块（src 无 __init__.py，采用脚本式导入）
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

import torch

from coop_agents import CooperativePipeline

# 前两个阶段（扫描、病灶分析）固定使用的种子，保证它们在同一问的多个输出间保持一致
FIXED_SEED = 0


def parse_seeds(value: str):
    return [int(x.strip()) for x in value.split(",") if x.strip()]


def main():
    parser = argparse.ArgumentParser(description="协作流水线 (CooperativePipeline) 推理脚本")
    parser.add_argument(
        "--model-path",
        default="/workspace/yuyu/Compo/models/wsi-llava-v1.5-7b-e1",
        help="WSI-LLaVA 模型权重路径",
    )
    parser.add_argument(
        "--question-file",
        required=True,
        help="output/eval_questions/ 下的一个 JSONL 问题文件",
    )
    parser.add_argument(
        "--feature-root",
        default="/workspace/yuyu/Compo/data/wsi-bench",
        help=".pt 特征文件根目录，问题记录中的 image 字段相对此目录",
    )
    parser.add_argument(
        "--answers-file",
        default=None,
        help="结果输出文件；默认 output/answers/<任务名>_coop.jsonl",
    )
    parser.add_argument(
        "--adapter-path",
        default=None,
        help="DPO LoRA adapter 目录（可选）；提供则加载并合并到 base 模型",
    )
    parser.add_argument(
        "--reporter-adapter-path",
        default=None,
        help="仅 reporter(最后阶段)加载的 DPO LoRA adapter；前三个 agent 用 base 模型",
    )
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument(
        "--seeds",
        default="1,2,3",
        help="逗号分隔的采样种子列表；第3阶段(鉴别诊断)与第4阶段(报告)每个种子各生成一条不同输出，如 1,2,3",
    )
    args = parser.parse_args()

    seeds = parse_seeds(args.seeds)

    # 默认结果文件路径
    if args.answers_file is None:
        task = os.path.splitext(os.path.basename(args.question_file))[0]
        args.answers_file = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "output",
            "answers",
            f"{task}_coop.jsonl",
        )

    # 加载模型（一次加载，流水线内 4 个 agent 共享同一份权重）
    pipeline = CooperativePipeline(
        model_path=args.model_path,
        lora_adapter_path=args.adapter_path,
        reporter_adapter_path=args.reporter_adapter_path,
    )

    with open(args.question_file, encoding="utf-8") as f:
        questions = [json.loads(line) for line in f]

    os.makedirs(os.path.dirname(args.answers_file), exist_ok=True)

    # 断点续跑：已处理的 (question_id, seed) 跳过
    processed_keys = set()
    if os.path.exists(args.answers_file) and os.path.getsize(args.answers_file) > 0:
        with open(args.answers_file, encoding="utf-8") as f:
            for line in f:
                try:
                    d = json.loads(line)
                    processed_keys.add(f"{d['question_id']}|{d['seed']}")
                except Exception:
                    continue
        ans_file = open(args.answers_file, "a", encoding="utf-8")
        print(f"检测到已有结果文件，跳过 {len(processed_keys)} 条已处理样本")
    else:
        ans_file = open(args.answers_file, "w", encoding="utf-8")

    for entry in questions:
        qid = entry["question_id"]

        feature_path = os.path.join(args.feature_root, entry["image"])
        if not os.path.isfile(feature_path):
            print(f"跳过，特征文件不存在: {feature_path}")
            continue

        # ===== 阶段1-2：固定种子跑一次并缓存复用 =====
        torch.manual_seed(FIXED_SEED)
        torch.cuda.manual_seed_all(FIXED_SEED)
        scan_results = pipeline.scanner.generate(
            feature_path, entry["question"], max_new_tokens=args.max_new_tokens
        )
        analysis_context = f"Based on these leads: {scan_results}, perform detailed analysis."
        torch.manual_seed(FIXED_SEED)
        torch.cuda.manual_seed_all(FIXED_SEED)
        analysis_results = pipeline.analyzer.generate(
            feature_path, analysis_context, max_new_tokens=args.max_new_tokens
        )

        # ===== 阶段3-4：每个种子生成一条不同输出 =====
        for seed in seeds:
            key = f"{qid}|{seed}"
            if key in processed_keys:
                continue

            # 阶段3：鉴别诊断（多样性来源）
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            diag_context = f"Based on the analysis: {analysis_results}, perform differential diagnosis."
            diag_results = pipeline.diagnoser.generate(
                feature_path, diag_context, max_new_tokens=args.max_new_tokens
            )

            # 阶段4：结构化报告（同一种子）
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            report_context = f"Based on the diagnosis: {diag_results}, generate the final structured report."
            final_report = pipeline.reporter.generate(
                feature_path, report_context, max_new_tokens=args.max_new_tokens
            )

            ans_file.write(json.dumps({
                "question_id": qid,
                "seed": seed,
                "image": entry["image"],
                "question": entry["question"],
                "answer": final_report,
                "T-answer": entry["T-answer"],
                "metadata": entry.get("metadata", {}),
            }, ensure_ascii=False) + "\n")
            ans_file.flush()

    ans_file.close()
    print(f"推理完成，结果写入: {args.answers_file}")


if __name__ == "__main__":
    main()
