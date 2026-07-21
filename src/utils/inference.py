"""
inference.py — 共享推理工具函数。

提供模型加载、特征索引、Agent pipeline 构建等跨脚本复用的 boilerplate。
"""

import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Callable, Optional, Tuple
from collections import defaultdict


# ══════════════════════════════════════════════════════════════════
# 特征索引
# ══════════════════════════════════════════════════════════════════

def build_pt_index(feature_dir: str, map_short_ids: bool = False) -> Dict[str, str]:
    """
    扫描 feature_dir 下所有 .pt 文件，构建 {id: path} 索引。

    Args:
        feature_dir: 包含 .pt 文件的目录
        map_short_ids: 如果是 TCGA IDs（如 TCGA-A1-A0SF），
                       同时将短 ID（前3段）映射到同一文件
    Returns:
        {slide_id: pt_file_path}
    """
    pt_dir = Path(feature_dir)
    index = {}
    if not pt_dir.exists():
        return index
    for pt_file in pt_dir.rglob("*.pt"):
        stem = pt_file.stem
        index[stem] = str(pt_file)
        if map_short_ids:
            parts = stem.split('-')
            if len(parts) >= 3:
                short_id = '-'.join(parts[:3])
                index[short_id] = str(pt_file)
    return index


# ══════════════════════════════════════════════════════════════════
# WSI-LLaVA 模型加载
# ══════════════════════════════════════════════════════════════════

_LLAVA_ROOT = "/workspace/yuyu/lib/LLaVA"


def ensure_llava_path():
    """将 LLaVA 库加入 sys.path（幂等）."""
    if _LLAVA_ROOT not in sys.path:
        sys.path.insert(0, _LLAVA_ROOT)


def load_llava_model(model_path: str = "checkpoints/wsi-llava-model"):
    """
    加载 WSI-LLaVA 模型。

    Returns:
        (tokenizer, model, image_processor, context_len, model_name)
    """
    ensure_llava_path()
    from llava.model.builder import load_pretrained_model
    from llava.utils import disable_torch_init
    from llava.mm_utils import get_model_name_from_path

    disable_torch_init()
    model_name = get_model_name_from_path(model_path)
    tokenizer, model, image_processor, context_len = load_pretrained_model(
        model_path, None, model_name
    )
    model.eval()
    return tokenizer, model, image_processor, context_len, model_name


def create_allocator(num_experts: int = 32, top_k: int = 1,
                     expert_capacity: int = 64, patchs_num: int = 2048,
                     input_dim: int = 1024, expert_ratio: float = 0.25):
    """
    创建 GigaPath Allocator（MoE 路由器）。

    IMPORTANT: 必须在 load_llava_model() 之前调用！
    load_pretrained_model 会损坏 torch RNG 状态，导致新 Linear 层权重为 inf。
    """
    ensure_llava_path()
    from llava.allocator import Allocator
    return Allocator(
        num_experts=num_experts, top_k=top_k,
        expert_capacity=expert_capacity, patchs_num=patchs_num,
        input_dim=input_dim, expert_ratio=expert_ratio,
    ).eval()


# ══════════════════════════════════════════════════════════════════
# Agent Pipeline 构建
# ══════════════════════════════════════════════════════════════════

def build_llava_pipeline(model, tokenizer, agent_type: str = "coop",
                         temperature: float = 0.2, top_p: float = None):
    """
    构建 WSI-LLaVA 推理 pipeline。

    Args:
        model, tokenizer: 来自 load_llava_model
        agent_type: "coop" (4-agent pipeline) 或 "comp" (single agent)
        temperature: 生成温度
        top_p: nucleus sampling
    Returns:
        (generate_fn, pipeline_or_agent)
    """
    from src.services.llava_agents import (
        CooperativePipelineLLaVA,
        OmniPathologistAgentLLaVA,
        generate_response,
        load_pt_image,
    )

    def _gen(prompt, img, **kw):
        return generate_response(model, tokenizer, prompt, img,
                                 temperature=temperature, top_p=top_p, **kw)

    if agent_type == "coop":
        agent = CooperativePipelineLLaVA(generate_fn=_gen)
    elif agent_type == "comp":
        agent = OmniPathologistAgentLLaVA(generate_fn=_gen)
    else:
        raise ValueError(f"Unknown agent_type: {agent_type}")

    return _gen, agent, load_pt_image


# ══════════════════════════════════════════════════════════════════
# GT Map 构建
# ══════════════════════════════════════════════════════════════════

def build_gt_map(questions: List[Dict]) -> Dict[str, str]:
    """从 question 列表构建 {question_id: answer} 映射."""
    gt_map = {}
    for q in questions:
        qid = q.get("question_id", q.get("id", ""))
        if qid:
            gt_map[qid] = q.get("answer", q.get("T-answer", ""))
    return gt_map
