"""
io.py — 通用数据加载函数。

提供: load_jsonl, load_json, load_ground_truth, load_mllm_outputs, load_classifier_outputs.
"""

import json
import os
from collections import defaultdict
from typing import List, Dict


def load_jsonl(filepath: str) -> List[Dict]:
    """加载 JSONL 文件."""
    items = []
    with open(filepath, "r") as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


def load_json(filepath: str) -> List[Dict]:
    """加载 JSON 文件."""
    with open(filepath, "r") as f:
        return json.load(f)


def load_ground_truth(questions_dir: str = "questions") -> Dict[str, Dict]:
    """加载所有问题的 ground truth，以 question_id 为键."""
    gt_map = {}
    for fname in sorted(os.listdir(questions_dir)):
        if not fname.endswith(".jsonl"):
            continue
        fpath = os.path.join(questions_dir, fname)
        items = load_jsonl(fpath)
        for item in items:
            qid = item.get("question_id", item.get("id", ""))
            gt_map[qid] = {
                "answer": item.get("answer", item.get("T-answer", "")),
                "question": item.get("prompt", item.get("question", "")),
            }
    return gt_map


def load_mllm_outputs(output_dir: str = "MLLMs_output") -> Dict[str, Dict[str, str]]:
    """加载 MLLM 输出，结构: {question_id: {model_name: response_text}}."""
    outputs = defaultdict(dict)
    for fname in sorted(os.listdir(output_dir)):
        if not fname.endswith(".jsonl"):
            continue
        model_name = fname.replace(".jsonl", "")
        fpath = os.path.join(output_dir, fname)
        items = load_jsonl(fpath)
        for item in items:
            qid = item["question_id"]
            outputs[qid][model_name] = item.get("text", "")
    return dict(outputs)


def load_classifier_outputs(output_dir: str = "classifier_outputs") -> Dict[str, Dict[str, Dict]]:
    """加载分类器输出，结构: {question_id: {clf_name: {label, confidence}}}."""
    outputs = defaultdict(dict)
    for fname in sorted(os.listdir(output_dir)):
        if not fname.endswith(".jsonl"):
            continue
        clf_name = fname.replace(".jsonl", "")
        fpath = os.path.join(output_dir, fname)
        items = load_jsonl(fpath)
        for item in items:
            qid = item["question_id"]
            outputs[qid][clf_name] = {
                "label": item.get("label", ""),
                "confidence": item.get("confidence", 0.0),
            }
    return dict(outputs)
