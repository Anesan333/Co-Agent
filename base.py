"""
base.py — 基础智能体类（WSI-VQA 后端）

保留:
  - WSIVQAAgent: WSI-VQA 模型 (ECCV 2024) 的 Agent 封装
  - AgentRegistry: 简化版，仅支持 wsivqa 后端
"""

import os
import torch
from typing import List, Dict, Optional


# ═══════════════════════════════════════════════════════════════════
# WSIVQAAgent: 使用 WSI-VQA 模型 (ECCV 2024) 作为后端的 Agent
# ═══════════════════════════════════════════════════════════════════

class WSIVQAAgent:
    """
    使用 WSI-VQA 的 VQA_model (EncoderDecoder Transformer) 作为生成后端。

    接口:
        agent = WSIVQAAgent.from_pretrained(checkpoint_path, ann_path, ...)
        output = agent.generate(features, context, max_new_tokens=256)

    WSI-VQA 模型架构:
      - Encoder: TransformerEncoder 编码 WSI patch features
      - Decoder: TransformerDecoder 自回归生成答案文本
      - Text Extractor: 编码输入问题 (可选 BioClinicalBERT / PubMedBERT / scratch)
    """

    MAX_VISUAL_PATCHES = 10000  # WSI-VQA default max_fea_length

    def __init__(self, model, tokenizer, text_extractor, args,
                 role_prompt: str = None, device: str = "cuda"):
        self.model = model
        self.tokenizer = tokenizer
        self.text_extractor = text_extractor
        self.args = args
        self.device = device

        if role_prompt is None:
            role_prompt = (
                "You are an expert pathologist. Answer the pathology question "
                "concisely and accurately based on the histological features."
            )
        self.role_prompt = role_prompt

    @staticmethod
    def from_pretrained(checkpoint_path: str,
                        ann_path: str = None,
                        text_extractor_name: str = "scratch",
                        device: str = "cuda",
                        role_prompt: str = None,
                        **kwargs) -> "WSIVQAAgent":
        """
        工厂方法：加载 WSI-VQA checkpoint 并构建 Agent。

        Args:
            checkpoint_path: WSI-VQA model_best.pth 路径
            ann_path: WSI_captions 注释目录（用于构建 tokenizer 词汇表）
            text_extractor_name: "scratch" | "bioclinicalbert" | "pubmedbert"
            device: "cuda" | "cpu"
            role_prompt: 可选的系统提示（用于多 agent 角色区分）
        Returns:
            WSIVQAAgent 实例
        """
        import sys
        import os
        import argparse

        # 确保 WSI-VQA 模块可导入
        _wsivqa_root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "WSI-VQA")
        if _wsivqa_root not in sys.path:
            sys.path.insert(0, _wsivqa_root)

        from modules.tokenizers import Build_Tokenizer
        from modules.text_extractor import create_text_extractor
        from models.r2gen import VQA_model

        # 构建与 WSI-VQA 兼容的 args namespace
        args = argparse.Namespace()
        args.dataset_name = kwargs.get("dataset_name", "BRCA")
        args.text_extractor = text_extractor_name
        args.ann_path = ann_path or os.path.join(_wsivqa_root, "dataset", "WSI_captions")
        args.image_dir = kwargs.get("image_dir", os.path.join(_wsivqa_root, "dataset", "WSI_features"))
        args.split_path = kwargs.get("split_path", os.path.join(_wsivqa_root, "dataset", "splits_0.csv"))
        args.threshold = kwargs.get("threshold", 1)
        args.max_seq_length = kwargs.get("max_seq_length", 60)
        args.max_fea_length = kwargs.get("max_fea_length", 10000)

        # Transformer 参数
        args.d_model = kwargs.get("d_model", 512)
        args.d_ff = kwargs.get("d_ff", 512)
        args.d_vf = kwargs.get("d_vf", 1024)
        args.num_heads = kwargs.get("num_heads", 4)
        args.num_layers = kwargs.get("num_layers", 3)
        args.dropout = kwargs.get("dropout", 0.1)
        args.logit_layers = kwargs.get("logit_layers", 1)
        args.drop_prob_lm = kwargs.get("drop_prob_lm", 0.5)
        args.n_classes = kwargs.get("n_classes", 2)

        # Tokenizer 参数
        args.bos_idx = kwargs.get("bos_idx", 1243)
        args.eos_idx = kwargs.get("eos_idx", 0)
        args.pad_idx = kwargs.get("pad_idx", 0)

        # Decoding 参数
        args.sample_method = kwargs.get("sample_method", "beam_search")
        args.beam_size = kwargs.get("beam_size", 3)
        args.temperature = kwargs.get("temperature", 1.0)
        args.sample_n = kwargs.get("sample_n", 1)
        args.group_size = kwargs.get("group_size", 1)
        args.output_logsoftmax = kwargs.get("output_logsoftmax", 1)
        args.decoding_constraint = kwargs.get("decoding_constraint", 1)
        args.suppress_UNK = kwargs.get("suppress_UNK", 0)
        args.block_trigrams = kwargs.get("block_trigrams", 1)

        # 其他
        args.use_bn = kwargs.get("use_bn", 0)
        args.caption_model = kwargs.get("caption_model", "False")
        args.seed = kwargs.get("seed", 2024)
        args.visual_extractor = kwargs.get("visual_extractor", "resnet101")
        args.visual_extractor_pretrained = kwargs.get("visual_extractor_pretrained", False)
        args.mode = "Test"
        args.debug = False

        print(f"Building WSI-VQA tokenizer from {args.ann_path}...")
        tokenizer = Build_Tokenizer(args)

        print(f"Creating text extractor: {text_extractor_name}")
        text_extractor = create_text_extractor(
            model_name=text_extractor_name, device=torch.device(device)
        )

        # 加载 text_extractor checkpoint (仅非 scratch 需要)
        if text_extractor_name != "scratch":
            ckpt_path = os.path.join(_wsivqa_root, "src", f"{text_extractor_name}.pt")
            if os.path.exists(ckpt_path):
                state_dict = torch.load(ckpt_path, map_location="cpu", weights_only=False)
                if "state_dict" in state_dict:
                    state_dict = state_dict["state_dict"]
                # 清理 DDP 前缀
                new_state = {}
                for k, v in state_dict.items():
                    if "attn_mask" in k:
                        continue
                    new_state[k.replace("module.", "")] = v
                missing, _ = text_extractor.load_state_dict(new_state, strict=False)
                print(f"Loaded text_extractor checkpoint, missing keys: {len(missing)}")
            else:
                print(f"WARNING: text_extractor checkpoint not found at {ckpt_path}")

        print(f"Building VQA_model...")
        model = VQA_model(args, tokenizer, text_extractor).to(device)

        # 加载模型权重
        if os.path.exists(checkpoint_path):
            print(f"Loading model checkpoint from {checkpoint_path}...")
            ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
            if "state_dict" in ckpt:
                state_dict = ckpt["state_dict"]
                print(f"  Checkpoint from epoch {ckpt.get('epoch', 'unknown')}")
            else:
                state_dict = ckpt

            # 清理 DDP 'module.' 前缀
            model_dict = model.state_dict()
            clean_state = {}
            for k, v in state_dict.items():
                clean_k = k.replace("module.", "")
                if clean_k in model_dict:
                    clean_state[clean_k] = v
            model_dict.update(clean_state)
            model.load_state_dict(model_dict, strict=False)
            print(f"  Loaded {len(clean_state)}/{len(model_dict)} parameter tensors")
        else:
            print(f"WARNING: checkpoint not found at {checkpoint_path}, using random weights")

        model.eval()
        for p in model.parameters():
            p.requires_grad = False

        return WSIVQAAgent(model, tokenizer, text_extractor, args,
                          role_prompt=role_prompt, device=device)

    def generate(self, features, context: str, **kwargs) -> str:
        """
        用 WSI-VQA 模型生成答案。

        Args:
            features: .pt 文件路径 (str) 或 [N_patches, feat_dim] Tensor
            context: 用户问题文本
        Returns:
            生成的答案文本
        """
        max_new_tokens = kwargs.get("max_new_tokens", 60)
        temperature = kwargs.get("temperature", 1.0)

        # ---- 加载特征 ----
        if isinstance(features, str):
            features = torch.load(features, map_location="cpu", weights_only=True)
        features = features.float().unsqueeze(0).to(self.device)

        # 截断
        if features.size(1) > self.MAX_VISUAL_PATCHES:
            features = features[:, :self.MAX_VISUAL_PATCHES, :]

        # ---- Tokenize 问题 ----
        full_question = f"{self.role_prompt}\n\n{context}"
        question_ids = self.tokenizer.encode_input(full_question)
        question_ids, question_masks = self._pad_questions(question_ids)
        question_ids = torch.tensor([question_ids], device=self.device)
        question_masks = torch.tensor([question_masks], device=self.device)

        # ---- 如果 text_extractor 不是 scratch，确保在正确设备 ----
        if self.args.text_extractor != "scratch":
            self.text_extractor.to(self.device)

        # ---- 临时修改 args 用于本次生成 ----
        orig_sample_method = self.args.sample_method
        orig_beam_size = self.args.beam_size
        orig_temperature = self.args.temperature
        self.args.sample_method = kwargs.get("sample_method", "beam_search")
        self.args.beam_size = kwargs.get("beam_size", 3)
        self.args.temperature = temperature

        try:
            with torch.no_grad():
                output = self.model(
                    images=features,
                    question_ids=question_ids,
                    question_masks=question_masks,
                    mode="sample",
                )
            if isinstance(output, tuple):
                output = output[0]
            decoded = self.tokenizer.decode_batch(output.cpu().numpy())
            if isinstance(decoded, list):
                decoded = decoded[0] if decoded else ""
        finally:
            self.args.sample_method = orig_sample_method
            self.args.beam_size = orig_beam_size
            self.args.temperature = orig_temperature

        return decoded.strip() if decoded else ""

    def _pad_questions(self, question_ids):
        """Pad 问题 token IDs 到统一长度."""
        if isinstance(question_ids[0], int):
            seq_len = len(question_ids)
            mask = [1] * seq_len
            return question_ids, mask
        else:
            max_len = max(len(item) for item in question_ids)
            padded = []
            masks = []
            for item in question_ids:
                mask = [1] * len(item) + [0] * (max_len - len(item))
                item_padded = item + [0] * (max_len - len(item))
                padded.append(item_padded)
                masks.append(mask)
            return padded[0] if len(padded) == 1 else padded, masks[0] if len(masks) == 1 else masks


# ═══════════════════════════════════════════════════════════════════
# AgentRegistry: 统一工厂，按 backend 名称创建 Agent
# ═══════════════════════════════════════════════════════════════════

class AgentRegistry:
    """Agent 工厂注册表，按后端名称创建对应的 Agent 实例."""

    _registry = {}

    @classmethod
    def register(cls, name: str, factory_fn):
        cls._registry[name] = factory_fn

    @classmethod
    def create(cls, backend: str, **kwargs):
        if backend not in cls._registry:
            raise ValueError(f"Unknown backend: {backend}. Available: {list(cls._registry.keys())}")
        return cls._registry[backend](**kwargs)


def _create_wsivqa_agent(**kwargs):
    return WSIVQAAgent.from_pretrained(**kwargs)


# 注册后端
AgentRegistry.register("wsivqa", _create_wsivqa_agent)
