"""
wsivqa_agents.py — WSI-VQA 后端的多智能体管道

从 coop_agents.py / comp_agent.py 提取的 WSI-VQA 特定类。

包含:
  - CooperativePipelineWSIVQA: 4-agent 协作管道
  - OmniPathologistAgentWSIVQA: 单 agent 端到端诊断
"""

import os
import sys
import torch

from src.models.base_agent import WSIVQAAgent


# ═══════════════════════════════════════════════════════════════════
# WSI-VQA 后端的协作式多智能体管道
# ═══════════════════════════════════════════════════════════════════


class CooperativePipelineWSIVQA:
    """
    使用 WSI-VQA 模型的 4-agent 协作管道。

    结构:
      1. GeneralScanning → 2. LesionAnalysis → 3. DifferentialDiagnosis → 4. Report

    4 个 agent 共享同一个 WSIVQAAgent，通过不同 role_prompt 切换角色。
    """

    ROLE_PROMPTS = {
        "scan": (
            "You are a General Pathology Scanning Agent. Perform a comprehensive "
            "primary screening of the histopathological slide. Identify fundamental "
            "tissue architecture patterns, establish spatial organization, and generate "
            "a set of global abnormality leads. Note: inflammatory infiltrates, "
            "architectural distortion, cellularity changes, stromal reaction."
        ),
        "analysis": (
            "You are a Lesion Analysis Agent specialized in histopathology. Perform "
            "a fine-grained evaluation of the specific leads provided. Extract microscopic "
            "features including: nuclear morphology (size, shape, chromatin pattern), "
            "cytoplasmic features, mitotic activity, tumor-stroma interface, "
            "vascular invasion, and perineural invasion."
        ),
        "diagnosis": (
            "You are a Differential Diagnosis Agent in pathology. Synthesize findings "
            "from the lesion analysis. Integrate clinical context (age, site, imaging), "
            "perform exclusionary reasoning, rank differential diagnoses by likelihood, "
            "and specify which immunohistochemical stains would resolve ambiguities."
        ),
        "report": (
            "You are a Structure Reporting Agent in pathology. Transform non-structured "
            "diagnostic reasoning into a formal pathology report adhering to CAP/ASCO "
            "protocols. Structure output into: 'MICROSCOPIC DESCRIPTION' (Findings) and "
            "'DIAGNOSIS' (Impression) sections. Include ICD-O codes when applicable."
        ),
    }

    def __init__(self, checkpoint_path: str,
                 ann_path: str = None,
                 text_extractor_name: str = "scratch",
                 device: str = "cuda",
                 **kwargs):
        """
        Args:
            checkpoint_path: WSI-VQA model_best.pth 路径
            ann_path: WSI_captions 注释目录
            text_extractor_name: "scratch" | "bioclinicalbert" | "pubmedbert"
            device: "cuda" | "cpu"
        """
        self.checkpoint_path = checkpoint_path
        self.ann_path = ann_path or os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "WSI-VQA", "dataset", "WSI_captions"
        )
        self.text_extractor_name = text_extractor_name
        self.device = device
        self.kwargs = kwargs

        print(f"Loading WSI-VQA model for CooperativePipeline...")
        self.agent = WSIVQAAgent.from_pretrained(
            checkpoint_path=checkpoint_path,
            ann_path=self.ann_path,
            text_extractor_name=text_extractor_name,
            device=device,
            **kwargs,
        )
        print("CooperativePipelineWSIVQA ready.")

    def run(self, features, initial_context: str = None,
            max_new_tokens: int = 256) -> str:
        """
        运行完整的 4-agent 协作管道。

        Args:
            features: .pt 文件路径或 [N, D] Tensor
            initial_context: 初始上下文/问题文本
            max_new_tokens: 每步最大生成 token 数
        Returns:
            最终结构化病理报告
        """
        if initial_context is None:
            initial_context = "Analyze this histopathology whole slide image."

        gen_opts = dict(max_new_tokens=max_new_tokens)

        # Agent 1: General Scanning
        self.agent.role_prompt = self.ROLE_PROMPTS["scan"]
        scan_results = self.agent.generate(features, initial_context, **gen_opts)

        # Agent 2: Lesion Analysis
        self.agent.role_prompt = self.ROLE_PROMPTS["analysis"]
        analysis_ctx = (
            f"Based on these screening leads: {scan_results}\n\n"
            f"Perform detailed histopathological analysis."
        )
        analysis_results = self.agent.generate(
            features, analysis_ctx, max_new_tokens=max_new_tokens + 50
        )

        # Agent 3: Differential Diagnosis
        self.agent.role_prompt = self.ROLE_PROMPTS["diagnosis"]
        diag_ctx = (
            f"Based on the lesion analysis: {analysis_results}\n\n"
            f"Perform differential diagnosis with exclusionary reasoning."
        )
        diag_results = self.agent.generate(
            features, diag_ctx, max_new_tokens=max_new_tokens + 50
        )

        # Agent 4: Final Structured Report
        self.agent.role_prompt = self.ROLE_PROMPTS["report"]
        report_ctx = (
            f"Based on the diagnosis: {diag_results}\n\n"
            f"Original question: {initial_context}\n\n"
            f"Generate the final structured pathology report with "
            f"'MICROSCOPIC DESCRIPTION' and 'DIAGNOSIS' sections."
        )
        final_report = self.agent.generate(
            features, report_ctx, max_new_tokens=max_new_tokens
        )

        return final_report

    def run_with_intermediates(self, features, initial_context: str = None,
                               max_new_tokens: int = 256) -> dict:
        """运行管道并返回所有中间结果."""
        if initial_context is None:
            initial_context = "Analyze this histopathology whole slide image."

        results = {}

        self.agent.role_prompt = self.ROLE_PROMPTS["scan"]
        results["scan"] = self.agent.generate(
            features, initial_context, max_new_tokens=max_new_tokens
        )

        self.agent.role_prompt = self.ROLE_PROMPTS["analysis"]
        results["analysis"] = self.agent.generate(
            features,
            f"Based on these screening leads: {results['scan']}\n\n"
            f"Perform detailed histopathological analysis.",
            max_new_tokens=max_new_tokens + 50,
        )

        self.agent.role_prompt = self.ROLE_PROMPTS["diagnosis"]
        results["diagnosis"] = self.agent.generate(
            features,
            f"Based on the lesion analysis: {results['analysis']}\n\n"
            f"Perform differential diagnosis with exclusionary reasoning.",
            max_new_tokens=max_new_tokens + 50,
        )

        self.agent.role_prompt = self.ROLE_PROMPTS["report"]
        results["report"] = self.agent.generate(
            features,
            f"Based on the diagnosis: {results['diagnosis']}\n\n"
            f"Generate the final structured pathology report.",
            max_new_tokens=max_new_tokens,
        )

        return results


# ═══════════════════════════════════════════════════════════════════
# WSI-VQA 后端的竞争式智能体
# ═══════════════════════════════════════════════════════════════════


class OmniPathologistAgentWSIVQA(WSIVQAAgent):
    """
    使用 WSI-VQA 模型的全能病理医生智能体（竞争者）。
    端到端生成完整诊断报告。实际实验中 COMP 整体效果优于 COOP
    （COOP 存在角色间误差累积问题），当前作为主力推理 agent 使用。
    """

    def __init__(self, model, tokenizer, text_extractor, args,
                 device: str = "cuda"):
        role_prompt = (
            "You are a Senior Attending Pathologist with 30 years of experience. "
            "Provide a holistic, end-to-end diagnosis directly from the slide features. "
            "Produce a comprehensive pathology report (Findings and Impression) by synthesizing "
            "histopathological and clinical information. Include morphological descriptions, "
            "differential diagnoses, and clinically actionable recommendations."
        )
        super().__init__(model, tokenizer, text_extractor, args,
                        role_prompt=role_prompt, device=device)

    @staticmethod
    def from_pretrained(checkpoint_path: str,
                        ann_path: str = None,
                        text_extractor_name: str = "scratch",
                        device: str = "cuda",
                        **kwargs) -> "OmniPathologistAgentWSIVQA":
        """工厂方法：加载 WSI-VQA checkpoint 并构建 OmniPathologist agent。"""
        _wsivqa_root = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "WSI-VQA"
        )
        if _wsivqa_root not in sys.path:
            sys.path.insert(0, _wsivqa_root)

        from modules.tokenizers import Build_Tokenizer
        from modules.text_extractor import create_text_extractor
        from models.r2gen import VQA_model
        import argparse
        import torch

        if ann_path is None:
            ann_path = os.path.join(_wsivqa_root, "dataset", "WSI_captions")

        # 构建 args（与 WSIVQAAgent.from_pretrained 一致）
        args = argparse.Namespace()
        args.dataset_name = kwargs.get("dataset_name", "BRCA")
        args.text_extractor = text_extractor_name
        args.ann_path = ann_path
        args.image_dir = kwargs.get("image_dir", os.path.join(_wsivqa_root, "dataset", "WSI_features"))
        args.split_path = kwargs.get("split_path", os.path.join(_wsivqa_root, "dataset", "splits_0.csv"))
        args.threshold = kwargs.get("threshold", 1)
        args.max_seq_length = kwargs.get("max_seq_length", 60)
        args.max_fea_length = kwargs.get("max_fea_length", 10000)
        args.d_model = kwargs.get("d_model", 512)
        args.d_ff = kwargs.get("d_ff", 512)
        args.d_vf = kwargs.get("d_vf", 1024)
        args.num_heads = kwargs.get("num_heads", 4)
        args.num_layers = kwargs.get("num_layers", 3)
        args.dropout = kwargs.get("dropout", 0.1)
        args.logit_layers = kwargs.get("logit_layers", 1)
        args.drop_prob_lm = kwargs.get("drop_prob_lm", 0.5)
        args.n_classes = kwargs.get("n_classes", 2)
        args.bos_idx = kwargs.get("bos_idx", 1243)
        args.eos_idx = kwargs.get("eos_idx", 0)
        args.pad_idx = kwargs.get("pad_idx", 0)
        args.sample_method = kwargs.get("sample_method", "beam_search")
        args.beam_size = kwargs.get("beam_size", 3)
        args.temperature = kwargs.get("temperature", 1.0)
        args.sample_n = kwargs.get("sample_n", 1)
        args.group_size = kwargs.get("group_size", 1)
        args.output_logsoftmax = kwargs.get("output_logsoftmax", 1)
        args.decoding_constraint = kwargs.get("decoding_constraint", 1)
        args.suppress_UNK = kwargs.get("suppress_UNK", 0)
        args.block_trigrams = kwargs.get("block_trigrams", 1)
        args.use_bn = kwargs.get("use_bn", 0)
        args.caption_model = kwargs.get("caption_model", "False")
        args.seed = kwargs.get("seed", 2024)
        args.visual_extractor = kwargs.get("visual_extractor", "resnet101")
        args.visual_extractor_pretrained = kwargs.get("visual_extractor_pretrained", False)
        args.mode = "Test"
        args.debug = False

        print(f"Building WSI-VQA tokenizer for OmniPathologist...")
        tokenizer = Build_Tokenizer(args)
        print(f"Creating text extractor: {text_extractor_name}")
        text_extractor = create_text_extractor(
            model_name=text_extractor_name, device=torch.device(device)
        )

        if text_extractor_name != "scratch":
            ckpt_path = os.path.join(_wsivqa_root, "src", f"{text_extractor_name}.pt")
            if os.path.exists(ckpt_path):
                state_dict = torch.load(ckpt_path, map_location="cpu", weights_only=False)
                if "state_dict" in state_dict:
                    state_dict = state_dict["state_dict"]
                new_state = {}
                for k, v in state_dict.items():
                    if "attn_mask" in k:
                        continue
                    new_state[k.replace("module.", "")] = v
                text_extractor.load_state_dict(new_state, strict=False)
                print(f"Loaded text_extractor checkpoint")

        print(f"Building VQA_model...")
        model = VQA_model(args, tokenizer, text_extractor).to(device)

        if os.path.exists(checkpoint_path):
            print(f"Loading model checkpoint from {checkpoint_path}...")
            ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
            state_dict = ckpt.get("state_dict", ckpt)
            model_dict = model.state_dict()
            clean_state = {}
            for k, v in state_dict.items():
                clean_k = k.replace("module.", "")
                if clean_k in model_dict:
                    clean_state[clean_k] = v
            model_dict.update(clean_state)
            model.load_state_dict(model_dict, strict=False)
            print(f"  Loaded {len(clean_state)}/{len(model_dict)} param tensors")
        else:
            print(f"WARNING: checkpoint not found at {checkpoint_path}")

        model.eval()
        for p in model.parameters():
            p.requires_grad = False

        return OmniPathologistAgentWSIVQA(
            model, tokenizer, text_extractor, args, device=device
        )
