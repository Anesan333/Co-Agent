#!/usr/bin/env python3
# =====================================================================
# DPO v2 训练后评估：
#   Eval 1: baseline(comp/coop) vs DPO(comp/coop)
#   Eval 2: base-comp vs coop-reporter-DPO（仅 reporter 加载 adapter）
# =====================================================================
import json
import sys

sys.path.insert(0, "/workspace/yuyu/Compo/scripts")
from build_dpo_pairs import compute_metrics

A = "/workspace/yuyu/Compo/output/answers"


def load(tag):
    p = f"{A}/Report_all_type_all_test_single_{tag}.jsonl"
    return {json.loads(l)["question_id"]: json.loads(l) for l in open(p)}


def compare(a, b, la, lb):
    common = [q for q in a if q in b]
    wa = wb = tie = 0
    sa = sb = 0.0
    for q in common:
        gt = a[q]["T-answer"]
        ma = sum(compute_metrics(gt, a[q]["answer"])) / 4
        mb = sum(compute_metrics(gt, b[q]["answer"])) / 4
        sa += ma
        sb += mb
        if ma - mb > 0.001:
            wa += 1
        elif mb - ma > 0.001:
            wb += 1
        else:
            tie += 1
    n = len(common)
    print(f"{la} vs {lb}: n={n}")
    print(f"  {la}={sa/n:.4f} | {lb}={sb/n:.4f} | Δ={ (sa-sb)/n:+.4f}")
    print(f"  胜{wa} 负{wb} 平{tie}")


base_comp = load("comp_base")
base_coop = load("coop_base")
dpo_comp = load("comp_dpo_v2")
dpo_coop = load("coop_dpo_v2")
rep_coop = load("coop_repdpo_v2")

print("=== Eval 1: baseline vs DPO ===")
compare(base_comp, dpo_comp, "base-comp", "dpo-comp")
compare(base_coop, dpo_coop, "base-coop", "dpo-coop")
print()
print("=== Eval 2: base-comp vs coop-reporter-DPO ===")
compare(base_comp, rep_coop, "base-comp", "coop-repDPO")
