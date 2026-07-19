"""
dpo_builder.py — CoopCompAgent: 使用多指标评分构造 DPO 偏好对

流程:
  1. 加载 COOP 和 COMP 输出
  2. 对每条输出计算 BLEU-1, BLEU-4, ROUGE-L, METEOR
  3. Min-Max 归一化每个指标
  4. 加权复合分 = Σ(w_i * norm_i)
  5. 每对 (coop, comp) 中复合分高者 → chosen, 低者 → rejected
  6. 过滤 margin 过小的低质量对
  7. 输出 ms-swift 格式的 DPO 训练数据
"""

import json
import os
import re
import argparse
from collections import defaultdict
from typing import List, Dict, Tuple, Optional

import numpy as np

from src.evaluation.evaluator import (
    compute_bleu1, compute_bleu4, compute_rouge_l, compute_meteor,
    normalize_text,
)


# ══════════════════════════════════════════════════════════════════
# CoopCompAgent
# ══════════════════════════════════════════════════════════════════

class CoopCompAgent:
    """
    多指标 DPO 偏好对构造器。

    使用 BLEU-1, BLEU-4, ROUGE-L, METEOR 四个指标对 COOP 和 COMP
    输出分别评分，归一化后加权复合，自动判优生成 DPO 训练数据。
    """

    METRIC_NAMES = ["BLEU-1", "BLEU-4", "ROUGE-L", "METEOR"]

    def __init__(self,
                 weights: Optional[Dict[str, float]] = None,
                 margin_threshold: float = 0.05,
                 metric_ref: str = "ground_truth",
                 output_format: str = "ms-swift"):
        """
        Args:
            weights: 各指标权重，默认等权 {m: 0.25}
            margin_threshold: 过滤阈值，margin < 此值则丢弃该对
            metric_ref: 评分参考字段 ("ground_truth")
            output_format: 输出格式 ("ms-swift")
        """
        self.weights = weights or {m: 0.25 for m in self.METRIC_NAMES}
        self.margin_threshold = margin_threshold
        self.metric_ref = metric_ref
        self.output_format = output_format

        # 归一化参数（拟合后设置）
        self._norm_params = {}  # metric → (min, max)

    # ── 评分 ──

    def score(self, reference: str, candidate: str) -> Dict[str, float]:
        """对单个 candidate 计算所有指标。"""
        return {
            "BLEU-1":   compute_bleu1(reference, candidate),
            "BLEU-4":   compute_bleu4(reference, candidate),
            "ROUGE-L":  compute_rouge_l(reference, candidate),
            "METEOR":   compute_meteor(reference, candidate),
        }

    def score_all(self,
                  coop_preds: List[Dict],
                  comp_preds: List[Dict]) -> List[Dict]:
        """
        对所有样本计算 COOP 和 COMP 的各指标分数。

        Returns:
            [{question_id, ground_truth, coop_output, comp_output,
              coop_scores, comp_scores, prompt}, ...]
        """
        # Build lookup for comp by question_id
        comp_map = {p["question_id"]: p for p in comp_preds}

        results = []
        for cp in coop_preds:
            qid = cp["question_id"]
            if qid not in comp_map:
                continue

            gt = cp.get(self.metric_ref, "")
            coop_out = cp.get("output", "")
            comp_out = comp_map[qid].get("output", "")
            prompt = cp.get("prompt", "")

            if not gt or not coop_out or not comp_out:
                continue

            results.append({
                "question_id": qid,
                "ground_truth": gt,
                "prompt": prompt,
                "coop_output": coop_out,
                "comp_output": comp_out,
                "coop_scores": self.score(gt, coop_out),
                "comp_scores": self.score(gt, comp_out),
            })

        print(f"  Scored {len(results)} paired samples")
        return results

    # ── 归一化 ──

    def fit_normalize(self, scored: List[Dict]):
        """Min-Max 归一化：拟合参数（跨所有样本的所有输出）。"""
        all_vals = {m: [] for m in self.METRIC_NAMES}
        for s in scored:
            for m in self.METRIC_NAMES:
                all_vals[m].append(s["coop_scores"][m])
                all_vals[m].append(s["comp_scores"][m])

        self._norm_params = {}
        for m in self.METRIC_NAMES:
            vals = all_vals[m]
            mn, mx = min(vals), max(vals)
            if mx - mn < 1e-8:
                mn, mx = 0.0, 1.0  # 防除零
            self._norm_params[m] = (mn, mx)

        print(f"  Norm params: { {m: f'{v[0]:.3f}-{v[1]:.3f}' for m, v in self._norm_params.items()} }")

    def _normalize(self, metric: str, raw: float) -> float:
        mn, mx = self._norm_params[metric]
        if mx - mn < 1e-8:
            return 0.5
        return (raw - mn) / (mx - mn)

    def normalize_scores(self, scored: List[Dict]) -> List[Dict]:
        """对分数做 Min-Max 归一化。"""
        for s in scored:
            s["coop_norm"] = {
                m: self._normalize(m, s["coop_scores"][m])
                for m in self.METRIC_NAMES
            }
            s["comp_norm"] = {
                m: self._normalize(m, s["comp_scores"][m])
                for m in self.METRIC_NAMES
            }
        return scored

    # ── 复合分 ──

    def _composite(self, norm_scores: Dict[str, float]) -> float:
        """加权复合分。"""
        return sum(self.weights[m] * norm_scores[m] for m in self.METRIC_NAMES)

    def compute_composite(self, scored: List[Dict]) -> List[Dict]:
        """计算加权复合分。"""
        for s in scored:
            s["coop_composite"] = self._composite(s["coop_norm"])
            s["comp_composite"] = self._composite(s["comp_norm"])
        return scored

    # ── 判优 & 过滤 ──

    def build_pairs(self, scored: List[Dict]) -> List[Dict]:
        """
        构造 DPO 偏好对。

        Returns:
            [{chosen_output, rejected_output, margin, question_id,
              chosen_scores, rejected_scores, ...}, ...]
        """
        raw_pairs = []
        for s in scored:
            cc = s["coop_composite"]
            pc = s["comp_composite"]
            margin = abs(cc - pc)

            if cc >= pc:
                chosen_output = s["coop_output"]
                rejected_output = s["comp_output"]
                chosen_scores = s["coop_scores"]
                rejected_scores = s["comp_scores"]
                chosen_norm = s["coop_norm"]
                rejected_norm = s["comp_norm"]
                winner = "coop"
            else:
                chosen_output = s["comp_output"]
                rejected_output = s["coop_output"]
                chosen_scores = s["comp_scores"]
                rejected_scores = s["coop_scores"]
                chosen_norm = s["comp_norm"]
                rejected_norm = s["coop_norm"]
                winner = "comp"

            raw_pairs.append({
                "question_id": s["question_id"],
                "prompt": s["prompt"],
                "ground_truth": s["ground_truth"],
                "chosen_output": chosen_output,
                "rejected_output": rejected_output,
                "chosen_scores": chosen_scores,
                "rejected_scores": rejected_scores,
                "chosen_norm": chosen_norm,
                "rejected_norm": rejected_norm,
                "chosen_composite": max(cc, pc),
                "rejected_composite": min(cc, pc),
                "margin": margin,
                "winner": winner,
            })

        # 过滤低质量对
        total = len(raw_pairs)
        filtered = [p for p in raw_pairs if p["margin"] >= self.margin_threshold]
        dropped = total - len(filtered)

        print(f"  Total pairs: {total}, kept: {len(filtered)}, "
              f"dropped (margin < {self.margin_threshold}): {dropped}")

        return filtered

    # ── 输出 ──

    def format_ms_swift(self, pairs: List[Dict]) -> List[Dict]:
        """输出 ms-swift 格式的 DPO 训练数据。"""
        dpo_data = []
        for p in pairs:
            dpo_pair = {
                "messages": [
                    {"role": "user", "content": f"<image>\n{p['prompt']}"},
                    {"role": "assistant", "content": p["chosen_output"]},
                ],
                "rejected_messages": [
                    {"role": "user", "content": f"<image>\n{p['prompt']}"},
                    {"role": "assistant", "content": p["rejected_output"]},
                ],
                "metadata": {
                    "question_id": p["question_id"],
                    "winner": p["winner"],
                    "margin": round(p["margin"], 4),
                    "chosen_composite": round(p["chosen_composite"], 4),
                    "rejected_composite": round(p["rejected_composite"], 4),
                    "chosen_scores": {k: round(v, 4) for k, v in p["chosen_scores"].items()},
                    "rejected_scores": {k: round(v, 4) for k, v in p["rejected_scores"].items()},
                    "chosen_norm": {k: round(v, 4) for k, v in p["chosen_norm"].items()},
                    "rejected_norm": {k: round(v, 4) for k, v in p["rejected_norm"].items()},
                },
            }
            dpo_data.append(dpo_pair)
        return dpo_data

    # ── 完整流程 ──

    def run(self,
            coop_preds: List[Dict],
            comp_preds: List[Dict],
            output_path: str = "dpo_train.json",
            save_intermediate: bool = True) -> List[Dict]:
        """
        完整流程：评分 → 归一化 → 复合分 → 判优 → 过滤 → 输出。

        Args:
            coop_preds: COOP 预测列表 [{"question_id", "output", "ground_truth", ...}]
            comp_preds: COMP 预测列表
            output_path: DPO 数据输出路径
            save_intermediate: 是否保存中间打分结果
        Returns:
            DPO 格式数据列表
        """
        print("=" * 60)
        print("CoopCompAgent: Constructing DPO Preference Pairs")
        print("=" * 60)

        # 1. Score all
        print("\n[1/5] Scoring all outputs (BLEU-1/4, ROUGE-L, METEOR)...")
        scored = self.score_all(coop_preds, comp_preds)
        if not scored:
            print("  No paired samples found!")
            return []

        # 2. Normalize
        print("\n[2/5] Fitting & applying Min-Max normalization...")
        self.fit_normalize(scored)
        scored = self.normalize_scores(scored)

        # 3. Composite
        print(f"\n[3/5] Computing weighted composite (weights={self.weights})...")
        scored = self.compute_composite(scored)

        # 4. Build & filter pairs
        print(f"\n[4/5] Building pairs & filtering (margin >= {self.margin_threshold})...")
        pairs = self.build_pairs(scored)

        # 5. Format & save
        print(f"\n[5/5] Formatting & saving ({self.output_format})...")
        dpo_data = self.format_ms_swift(pairs)

        with open(output_path, "w") as f:
            json.dump(dpo_data, f, indent=2, ensure_ascii=False)
        print(f"  Saved {len(dpo_data)} DPO pairs → {output_path}")

        # Save intermediate results for inspection
        if save_intermediate:
            inter_path = output_path.replace(".json", "_scored.json")
            # Only keep scored data (not full outputs, for size)
            inter_data = []
            for s in scored:
                inter_data.append({
                    "question_id": s["question_id"],
                    "coop_scores": s["coop_scores"],
                    "comp_scores": s["comp_scores"],
                    "coop_norm": s["coop_norm"],
                    "comp_norm": s["comp_norm"],
                    "coop_composite": s["coop_composite"],
                    "comp_composite": s["comp_composite"],
                })
            with open(inter_path, "w") as f:
                json.dump(inter_data, f, indent=2, ensure_ascii=False)
            print(f"  Saved {len(inter_data)} scored samples → {inter_path}")

        # Summary
        winners = defaultdict(int)
        for p in pairs:
            winners[p["winner"]] += 1
        print(f"\n  Summary: coop won {winners.get('coop', 0)}, "
              f"comp won {winners.get('comp', 0)}")

        margins = [p["margin"] for p in pairs]
        print(f"  Margin: mean={np.mean(margins):.4f}, "
              f"min={min(margins):.4f}, max={max(margins):.4f}")

        return dpo_data


# ══════════════════════════════════════════════════════════════════
# 主入口
# ══════════════════════════════════════════════════════════════════

def load_jsonl(path: str) -> List[Dict]:
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def main():
    parser = argparse.ArgumentParser(
        description="CoopCompAgent: Build DPO preference pairs from COOP/COMP outputs"
    )
    parser.add_argument("--coop", type=str, default="results/report_comparison_retry/coop.jsonl",
                        help="COOP predictions JSONL")
    parser.add_argument("--comp", type=str, default="results/report_comparison_retry/comp.jsonl",
                        help="COMP predictions JSONL")
    parser.add_argument("--output", "-o", type=str, default="dpo_train.json",
                        help="Output DPO training data path")
    parser.add_argument("--margin", type=float, default=0.05,
                        help="Minimum margin threshold (default: 0.05)")
    parser.add_argument("--weights", type=str, default=None,
                        help="Comma-separated weights: BLEU-1,BLEU-4,ROUGE-L,METEOR (default: 0.25 each)")
    args = parser.parse_args()

    # Parse weights
    weights = None
    if args.weights:
        w = [float(x) for x in args.weights.split(",")]
        if len(w) != 4:
            print("ERROR: --weights must have exactly 4 comma-separated values")
            return
        weights = {
            "BLEU-1": w[0],
            "BLEU-4": w[1],
            "ROUGE-L": w[2],
            "METEOR": w[3],
        }

    # Load data
    print(f"Loading COOP from {args.coop}...")
    coop_preds = load_jsonl(args.coop)
    print(f"  {len(coop_preds)} samples")

    print(f"Loading COMP from {args.comp}...")
    comp_preds = load_jsonl(args.comp)
    print(f"  {len(comp_preds)} samples")

    # Build agent
    agent = CoopCompAgent(
        weights=weights,
        margin_threshold=args.margin,
    )

    # Run
    agent.run(coop_preds, comp_preds, output_path=args.output)


if __name__ == "__main__":
    main()
