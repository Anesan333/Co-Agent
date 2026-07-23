"""
Phase 1: 流程验证 (experiment_plan.md Section 12)

轻量编排层：复用 llava_agents, dpo_builder, evaluation 等已有模块。

功能:
  prepare()     — 从 Report_matched 选 25 张 slide，排除重叠，保存 JSON
  infer()       — COOP/COMP 推理 (复用 CooperativePipelineLLaVA, OmniPathologistAgentLLaVA)
  build_pairs() — 构建 DPO 偏好对 (复用 CoopCompAgent)
  train()       — 生成训练命令 (复用 dpo_v2.sh 的 swift 配置)

用法:
  python -m src.data_process.phase1 prepare
  python -m src.data_process.phase1 infer
  python -m src.data_process.phase1 build-pairs
  python -m src.data_process.phase1 train
"""

from __future__ import annotations

import json, os, sys, time, gc, random, argparse
from pathlib import Path
from collections import defaultdict
from typing import List, Dict, Tuple

import torch
import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent  # /workspace/yuyu
DEFAULT_OUTPUT = ROOT / "results" / "phase1_validation"

# ── 固定参数 ──
SEED = 42
N_TRAIN, N_TEST = 20, 5
MARGIN = 0.05
TEMP = 0.2

# Test(all) 重叠 — 必须排除
EXCLUDED = {
    "TCGA-A2-A3XW-01Z-00-DX1.45F5F36F-5503-4A38-AF37-E526915A8DBE.pt",
    "TCGA-OK-A5Q2-01Z-00-DX2.C828A160-87DF-4625-A8C5-2057F61D54F4.pt",
    "TCGA-E2-A9RU-01Z-00-DX1.A06BE284-B9DC-4B45-A202-A9D027AEEDD9.pt",
}


def _load_model():
    """复用已有的 load_pretrained_model + Allocator 流程."""
    sys.path.insert(0, str(ROOT / "lib/LLaVA"))
    from llava.model.builder import load_pretrained_model
    from llava.utils import disable_torch_init
    from llava.mm_utils import get_model_name_from_path
    from llava.allocator import Allocator

    allocator = Allocator(
        num_experts=32, top_k=1, expert_capacity=64,
        patchs_num=2048, input_dim=1024, expert_ratio=0.25,
    ).eval()
    disable_torch_init()
    model_name = get_model_name_from_path(str(ROOT / "checkpoints/wsi-llava-model"))
    tokenizer, model, image_processor, context_len = load_pretrained_model(
        str(ROOT / "checkpoints/wsi-llava-model"), None, model_name)
    model.eval()
    return model, tokenizer, allocator


def _make_agents(model, tokenizer):
    """复用 CooperativePipelineLLaVA + OmniPathologistAgentLLaVA."""
    from src.services.llava_agents import (
        CooperativePipelineLLaVA, OmniPathologistAgentLLaVA, generate_response, load_pt_image,
    )
    from src.prompts.llava_prompts import COOP_ROLES, COMP_PROMPT

    def _gen(prompt, img, **kw):
        return generate_response(model, tokenizer, prompt, img, **kw)

    coop = CooperativePipelineLLaVA(generate_fn=_gen, roles=COOP_ROLES)
    comp = OmniPathologistAgentLLaVA(generate_fn=_gen, system_prompt=COMP_PROMPT)
    return coop, comp, load_pt_image


def _run_inference(agent, allocator, dataset, mode, seed=None, temp=TEMP):
    """按 dataset 逐条推理，返回 predictions 列表."""
    from src.services.llava_agents import load_pt_image as _load_pt

    if seed is not None:
        random.seed(seed); np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    feat_dir = ROOT / "data/wsi-bench/features/gigapath"
    preds = []
    start = time.time()
    for i, item in enumerate(dataset):
        pt_path = str(feat_dir / item["image"])
        try:
            img = _load_pt(pt_path, allocator)
            out = (agent.run(img, item["prompt"]) if mode == "coop"
                   else agent.generate(img, item["prompt"], temperature=temp))
        except Exception as e:
            print(f"  ✗ [{i+1}/{len(dataset)}] {item['question_id']}: {e}", flush=True)
            out = ""
        preds.append({
            "question_id": item["question_id"], "slide_name": item.get("slide_name", ""),
            "output": out, "ground_truth": item["answer"], "prompt": item["prompt"],
            "mode": mode, "seed": seed,
        })
        elapsed = (time.time() - start) / 60
        print(f"  {mode}[{i+1}/{len(dataset)}] {elapsed:.1f}min rate={max(i+1,1)/max(elapsed,0.01):.1f}/min  "
              f"len={len(out)}", flush=True)
    print(f"  Done: {len(preds)} in {(time.time()-start)/60:.1f}min")
    return preds


# ═══════════════════════════════════════════════════════════════════
# Commands
# ═══════════════════════════════════════════════════════════════════

def cmd_prepare(output_dir: Path = DEFAULT_OUTPUT):
    """Step 1.1: 排除重叠 slide，选 25 张 (20 train + 5 test)，每 slide 1 QA."""
    with open(ROOT / "data/wsi-bench/questions/Report_matched.jsonl") as f:
        all_data = [json.loads(l) for l in f if l.strip()]

    slide_items = defaultdict(list)
    for q in all_data:
        fname = Path(q["image"]).name
        if fname not in EXCLUDED:
            slide_items[fname].append(q)

    slides = sorted(slide_items.keys())
    random.seed(SEED); random.shuffle(slides)
    train_slides, test_slides = slides[:N_TRAIN], slides[N_TRAIN:N_TRAIN + N_TEST]

    def build(s_list, split):
        return [{
            "question_id": slide_items[s][0]["question_id"],
            "image": slide_items[s][0]["image"],
            "slide_name": s,
            "prompt": slide_items[s][0]["prompt"],
            "answer": slide_items[s][0]["answer"],
            "split": split,
        } for s in s_list]

    train_data = build(train_slides, "train")
    test_data = build(test_slides, "test")

    os.makedirs(output_dir, exist_ok=True)
    for name, data in [("train_data.json", train_data), ("test_data.json", test_data)]:
        with open(output_dir / name, "w") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

    # Verify
    tset = set(s["slide_name"] for s in test_data)
    assert not set(s["slide_name"] for s in train_data) & tset, "Overlap detected!"
    print(f"  训练: {len(train_data)} slides, 测试: {len(test_data)} slides, 无重叠 ✓")
    return train_data, test_data


def cmd_infer(output_dir: Path = DEFAULT_OUTPUT):
    """Steps 1.2-1.4: COOP + COMP(seed42) + COMP(seed123) 推理."""
    with open(output_dir / "train_data.json") as f:
        train_data = json.load(f)

    model, tokenizer, allocator = _load_model()
    coop, comp, _ = _make_agents(model, tokenizer)

    # COOP
    print("\n── COOP(seed=42) ──")
    coop_preds = _run_inference(coop, allocator, train_data, "coop", seed=SEED)
    _save_jsonl(output_dir / "coop_seed42.jsonl", coop_preds)

    # COMP seed=42
    print("\n── COMP(seed=42) ──")
    comp42 = _run_inference(comp, allocator, train_data, "comp", seed=42)
    _save_jsonl(output_dir / "comp_seed42.jsonl", comp42)

    # COMP seed=123
    print("\n── COMP(seed=123) ──")
    comp123 = _run_inference(comp, allocator, train_data, "comp", seed=123)
    _save_jsonl(output_dir / "comp_seed123.jsonl", comp123)

    # Verify COMP outputs differ
    same = sum(1 for a, b in zip(comp42, comp123)
               if a["output"].strip() == b["output"].strip())
    print(f"\n  COMP 输出差异: {len(comp42) - same}/{len(comp42)} different")
    if same == len(comp42):
        print("  ⚠️  SELF-DPO 不可行: 换 seed 后输出完全相同! 检查 temperature.")

    del model, tokenizer; gc.collect(); torch.cuda.empty_cache()
    return coop_preds, comp42, comp123


def cmd_build_pairs(output_dir: Path = DEFAULT_OUTPUT):
    """Steps 1.5-1.6: ComPO 和 Self-DPO 偏好对构建 (复用 CoopCompAgent)."""
    coop_path = output_dir / "coop_seed42.jsonl"
    comp42_path = output_dir / "comp_seed42.jsonl"
    comp123_path = output_dir / "comp_seed123.jsonl"

    for p in [coop_path, comp42_path, comp123_path]:
        if not p.exists():
            raise FileNotFoundError(f"Missing: {p}. Run 'infer' first.")

    from src.data_process.dpo_builder import CoopCompAgent

    coop_preds = _load_jsonl(coop_path)
    comp42 = _load_jsonl(comp42_path)
    comp123 = _load_jsonl(comp123_path)

    agent = CoopCompAgent(weights=None, margin_threshold=MARGIN)

    # ComPO: COOP vs COMP(seed42)
    print("\n── ComPO: COOP vs COMP ──")
    compo_data = agent.run(coop_preds, comp42,
                           output_path=str(output_dir / "compo_dpo_train.json"),
                           save_intermediate=True)
    _print_stats("ComPO", compo_data)

    # Self-DPO: COMP(seed42) vs COMP(seed123)
    print("\n── Self-DPO: COMP(42) vs COMP(123) ──")
    selfdpo_data = agent.run(comp42, comp123,
                             output_path=str(output_dir / "selfdpo_dpo_train.json"),
                             save_intermediate=True)
    _print_stats("Self-DPO", selfdpo_data)

    return compo_data, selfdpo_data


def cmd_train(output_dir: Path = DEFAULT_OUTPUT):
    """Step 1.7: 打印 DPO 训练命令 (复用 dpo_v2.sh 配置)."""
    model_path = str(ROOT / "checkpoints/wsi-llava-model")
    swift = "/workspace/home/miniconda3/envs/swift_env/bin/swift"

    common = (
        f"--rlhf_type dpo --model {model_path} --model_type llava1_6_yi "
        f"--load_from_cache_file false --torch_dtype bfloat16 "
        f"--num_train_epochs 3 --per_device_train_batch_size 1 --per_device_eval_batch_size 1 "
        f"--learning_rate 1e-5 --lora_rank 8 --lora_alpha 32 "
        f"--target_modules q_proj v_proj k_proj o_proj gate_proj up_proj down_proj "
        f"--gradient_accumulation_steps 4 --save_total_limit 2 --logging_steps 1 "
        f"--max_length 16384 --truncation_strategy delete --warmup_ratio 0.05 "
        f"--dataloader_num_workers 0 --dataset_num_proc 1 --rpo_alpha 0.1"
    )

    for name, data_file in [
        ("ComPO-DPO", output_dir / "compo_dpo_train.json"),
        ("Self-DPO", output_dir / "selfdpo_dpo_train.json"),
    ]:
        out = output_dir / "checkpoints" / name.lower().replace("-", "_")
        cmd = (f"CUDA_VISIBLE_DEVICES=0 {swift} {common} "
               f"--dataset {data_file} --output_dir {out}")
        print(f"\n## {name}")
        print(f"## Output: {out}")
        print(f"# {cmd}")
        # Uncomment to execute:
        # os.system(cmd)


def cmd_test(output_dir: Path = DEFAULT_OUTPUT):
    """Step 1.8: 5 test slides 上验证 Base + DPO 推理.

    已有: test_base_coop.jsonl, test_base_comp.jsonl (Base 推理已完成)
    待做: ComPO-DPO + COOP, ComPO-DPO + COMP, Self-DPO + COMP
    """
    from peft import PeftModel

    with open(output_dir / "test_data.json") as f:
        test_data = json.load(f)

    # Find latest checkpoints
    ckpt_dir = output_dir / "checkpoints"
    compo_cps = sorted((ckpt_dir / "compo_dpo").rglob("checkpoint-*")) if (ckpt_dir / "compo_dpo").exists() else []
    self_cps = sorted((ckpt_dir / "self_dpo").rglob("checkpoint-*")) if (ckpt_dir / "self_dpo").exists() else []

    if not compo_cps and not self_cps:
        print("  No checkpoints found. Run 'train' first.")
        return

    # Load fresh model for each LoRA (ensure independent)
    for lora_name, cps, modes in [
        ("compo_dpo", compo_cps, ["coop", "comp"]),
        ("self_dpo", self_cps, ["comp"]),
    ]:
        if not cps:
            continue
        cp = str(cps[-1])
        print(f"\n── {lora_name} ({Path(cp).name}) ──")

        model, tokenizer, allocator = _load_model()
        model = PeftModel.from_pretrained(model, cp).eval()
        coop, comp, _ = _make_agents(model, tokenizer)

        for mode in modes:
            agent = coop if mode == "coop" else comp
            label = f"{lora_name}+{mode.upper()}"
            preds = _run_inference(agent, allocator, test_data, mode, seed=SEED, temp=TEMP)
            _save_jsonl(output_dir / f"test_{lora_name}_{mode}.jsonl", preds)
            print(f"  {label}: {sum(1 for p in preds if p['output'].strip())}/{len(preds)} 非空")

        del model, tokenizer; gc.collect(); torch.cuda.empty_cache()


# ═══════════════════════════════════════════════════════════════════
# Helpers
# ═══════════════════════════════════════════════════════════════════

def _save_jsonl(path, items):
    with open(path, "w") as f:
        for item in items:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

def _load_jsonl(path):
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]

def _print_stats(label, dpo_data):
    n = len(dpo_data)
    coops = sum(1 for p in dpo_data if "coop" in str(p.get("metadata", {}).get("winner", "")).lower())
    margins = [p.get("metadata", {}).get("margin", 0) for p in dpo_data]
    print(f"  {label}: {n} pairs")
    print(f"    COOP wins: {coops}/{n}, COMP wins: {n - coops}/{n}")
    if margins:
        margins.sort()
        print(f"    margin: mean={sum(margins)/len(margins):.4f} "
              f"median={margins[len(margins)//2]:.4f} "
              f"Q1={margins[len(margins)//4]:.4f} Q3={margins[3*len(margins)//4]:.4f}")


# ═══════════════════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="Phase 1: Pipeline Validation")
    sub = parser.add_subparsers(dest="cmd")

    for name in ["prepare", "infer", "build-pairs", "train", "test"]:
        p = sub.add_parser(name)
        p.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)

    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    runners = {
        "prepare": cmd_prepare,
        "infer": cmd_infer,
        "build-pairs": cmd_build_pairs,
        "train": cmd_train,
        "test": cmd_test,
    }

    if args.cmd not in runners:
        parser.print_help()
        return 1

    t0 = time.time()
    runners[args.cmd](args.output_dir)
    print(f"\n  [{args.cmd}] done in {(time.time()-t0)/60:.1f}min")


if __name__ == "__main__":
    main()
