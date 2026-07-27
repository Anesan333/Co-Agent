"""
llava_agents.py — WSI-LLaVA 后端的 RMA / HSA 智能体

统一了各脚本中分散的 RMA (4-agent 协作管道) 和 HSA (单 agent 端到端) 实现。

设计定位:
  - RMA: 最初设计的主报告 agent，4 角色串行协作（scan→analysis→diagnosis→report）
  - HSA: 单 agent 端到端生成，实际实验中效果优于 RMA
  - RMA 存在误差累积问题——前一阶段的错误会向后传播，作为后续研究课题
  - 当前思路: 阶段式多 Agent 协作与端到端整体推理具有不同的归纳偏置和输出分布。PathClaw 同时实例化这两种 Agent 拓扑，并将它们在同一 WSI 上产生的分歧转化为偏好监督，通过 CTPL 对共享的 WSI-LLaVA 后端进行后训练。

使用方式:
    from src.services.llava_agents import (
        RMATopologyLLaVA,
        HSATopologyLLaVA,
        generate_response,
        load_pt_image,
    )

    # 创建 agent
    rma = RMATopologyLLaVA(generate_fn=my_generate)
    result = rma.run(image_feat, question)

    hsa = HSATopologyLLaVA(generate_fn=my_generate)
    result = hsa.generate(image_feat, question)

依赖:
    - LLaVA 库 (需在调用前将 LLaVA 路径加入 sys.path)
    - Allocator (用于 load_pt_image)
    - configs/llava_agent_config.py (推理参数)
    - src/prompts/llava_agents.py (Prompt 模板)
"""

import json
import torch
from pathlib import Path
from typing import Callable, Optional, Dict, List

from configs.llava_agent_config import (
    DEFAULT_TEMPERATURE,
    DEFAULT_MAX_NEW_TOKENS,
    DEFAULT_TOP_P,
    DEFAULT_NO_REPEAT_NGRAM_SIZE,
    RMA_SCAN_MAX_TOKENS,
    RMA_ANALYSIS_MAX_TOKENS,
    RMA_DIAGNOSIS_MAX_TOKENS,
    RMA_REPORT_MAX_TOKENS,
    HSA_DEFAULT_MAX_TOKENS,
    AGENT_TEMPERATURE,
)
from src.prompts.llava_prompts import RMA_ROLES, HSA_PROMPT


# ══════════════════════════════════════════════════════════════════════
# LLaVA 推理辅助函数
# ══════════════════════════════════════════════════════════════════════

def load_pt_image(image_path: str, allocator) -> torch.Tensor:
    """Load .pt feature file, run through allocator to select salient patches.

    Args:
        image_path: Path to .pt feature file
        allocator: Allocator (MoE router) instance

    Returns:
        Selected feature tensor, shape [N_patches, feat_dim]
    """
    image = torch.load(image_path, map_location="cpu", weights_only=True)
    image, _ = allocator(image.unsqueeze(0))
    return image.squeeze(0)


def generate_response(model, tokenizer, prompt: str, image: torch.Tensor,
                      temperature: float = DEFAULT_TEMPERATURE,
                      max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
                      top_p: float = DEFAULT_TOP_P,
                      no_repeat_ngram_size: int = DEFAULT_NO_REPEAT_NGRAM_SIZE) -> str:
    """Run WSI-LLaVA on one prompt + image feature tensor.

    Args:
        model: LLaVA model
        tokenizer: LLaVA tokenizer
        prompt: Text prompt (without <image> prefix)
        image: Preprocessed image feature tensor
        temperature: Sampling temperature (0 = greedy)
        max_new_tokens: Max tokens to generate
        top_p: Nucleus sampling top-p
        no_repeat_ngram_size: N-gram repeat penalty

    Returns:
        Generated text string

    Note:
        Requires LLaVA library on sys.path before calling.
        Uses llava_v1 conversation template.
    """
    from llava.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN
    from llava.conversation import conv_templates
    from llava.mm_utils import tokenizer_image_token

    qs = DEFAULT_IMAGE_TOKEN + '\n' + prompt
    conv = conv_templates["llava_v1"].copy()
    conv.append_message(conv.roles[0], qs)
    conv.append_message(conv.roles[1], None)
    prompt_text = conv.get_prompt()

    input_ids = tokenizer_image_token(
        prompt_text, tokenizer, IMAGE_TOKEN_INDEX, return_tensors='pt'
    ).unsqueeze(0).cuda()

    image_tensor = image.unsqueeze(0).half().cuda()

    with torch.inference_mode():
        output_ids = model.generate(
            input_ids,
            images=image_tensor,
            image_sizes=[image_tensor.size()],
            do_sample=(temperature > 0),
            temperature=temperature,
            top_p=top_p,
            num_beams=1,
            no_repeat_ngram_size=no_repeat_ngram_size,
            max_new_tokens=max_new_tokens,
            use_cache=True,
        )

    return tokenizer.batch_decode(output_ids, skip_special_tokens=True)[0].strip()


def generate_response_multiturn(model, tokenizer,
                                 messages: List[Dict[str, str]],
                                 image: torch.Tensor,
                                 temperature: float = DEFAULT_TEMPERATURE,
                                 max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
                                 top_p: float = DEFAULT_TOP_P,
                                 no_repeat_ngram_size: int = DEFAULT_NO_REPEAT_NGRAM_SIZE) -> str:
    """Run WSI-LLaVA with multi-turn conversation history.

    Unlike generate_response() which starts fresh each call, this accepts
    a conversation history and appends to it, enabling shared context across
    multiple generation stages (used by SSA).

    Args:
        model: LLaVA model
        tokenizer: LLaVA tokenizer
        messages: Conversation history as [{"role": "user"/"system"/"assistant", "content": "..."}]
        image: Preprocessed image feature tensor (same image for all turns)
        temperature: Sampling temperature
        max_new_tokens: Max tokens to generate
        top_p: Nucleus sampling top-p
        no_repeat_ngram_size: N-gram repeat penalty

    Returns:
        Generated text string for the current turn
    """
    from llava.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN
    from llava.conversation import conv_templates
    from llava.mm_utils import tokenizer_image_token

    conv = conv_templates["llava_v1"].copy()

    first_user = True
    for msg in messages:
        role = msg.get("role", "user")
        content = msg.get("content", "")
        if role == "system":
            conv.system = content
        elif role == "user":
            # Only first user turn gets <image> token
            text = DEFAULT_IMAGE_TOKEN + '\n' + content if first_user else content
            conv.append_message(conv.roles[0], text)
            first_user = False
        elif role == "assistant":
            conv.append_message(conv.roles[1], content)

    conv.append_message(conv.roles[1], None)
    prompt_text = conv.get_prompt()

    input_ids = tokenizer_image_token(
        prompt_text, tokenizer, IMAGE_TOKEN_INDEX, return_tensors='pt'
    ).unsqueeze(0).cuda()

    image_tensor = image.unsqueeze(0).half().cuda()

    with torch.inference_mode():
        output_ids = model.generate(
            input_ids,
            images=image_tensor,
            image_sizes=[image_tensor.size()],
            do_sample=(temperature > 0),
            temperature=temperature,
            top_p=top_p,
            num_beams=1,
            no_repeat_ngram_size=no_repeat_ngram_size,
            max_new_tokens=max_new_tokens,
            use_cache=True,
        )

    return tokenizer.batch_decode(output_ids, skip_special_tokens=True)[0].strip()



# ══════════════════════════════════════════════════════════════════════
# RMATopologyLLaVA — 4-agent 协作管道
# ══════════════════════════════════════════════════════════════════════

class RMATopologyLLaVA:
    """4-agent cooperative pipeline using WSI-LLaVA backend.

    结构: scan → analysis → diagnosis → report
    每个 agent 将其中间输出传递给下一个 agent，逐步细化直到生成最终报告。

    Usage:
        rma = RMATopologyLLaVA(generate_fn=my_generate)
        report = rma.run(image_feat, question)

        # 获取中间结果
        results = rma.run_with_intermediates(image_feat, question)
    """

    def __init__(self,
                 generate_fn: Callable[..., str],
                 roles: Optional[Dict[str, str]] = None):
        """
        Args:
            generate_fn: 生成函数，签名为 (model, tokenizer, prompt, image, **kwargs) -> str
            roles: 自定义 4 角色 prompt dict，key 为 scan/analysis/diagnosis/report
                   默认使用 RMA_ROLES
        """
        self._generate = generate_fn
        self.roles = roles or RMA_ROLES

    def run(self,
            image_feat: torch.Tensor,
            question: str,
            temperature: float = AGENT_TEMPERATURE) -> str:
        """运行完整的 4-agent 协作管道，返回最终报告。

        Args:
            image_feat: WSI 特征 tensor
            question: 用户问题/上下文
            temperature: 采样温度
        Returns:
            最终结构化病理报告文本
        """
        # Agent 1: Scan
        s = self._generate(
            self.roles["scan"] + "\n\n" + question,
            image_feat, max_new_tokens=RMA_SCAN_MAX_TOKENS, temperature=temperature)

        # Agent 2: Analysis
        a = self._generate(
            self.roles["analysis"] + f"\n\nScreening findings: {s}",
            image_feat, max_new_tokens=RMA_ANALYSIS_MAX_TOKENS, temperature=temperature)

        # Agent 3: Diagnosis
        d = self._generate(
            self.roles["diagnosis"] + f"\n\nLesion analysis: {a}",
            image_feat, max_new_tokens=RMA_DIAGNOSIS_MAX_TOKENS, temperature=temperature)

        # Agent 4: Report
        r = self._generate(
            self.roles["report"]
            + f"\n\nDiagnostic workup: {d}\n\nQuestion: {question}",
            image_feat, max_new_tokens=RMA_REPORT_MAX_TOKENS, temperature=temperature)

        return r

    def run_with_intermediates(self,
                               image_feat: torch.Tensor,
                               question: str,
                               temperature: float = AGENT_TEMPERATURE) -> Dict[str, str]:
        """运行管道并返回所有中间结果。

        Returns:
            {"scan": ..., "analysis": ..., "diagnosis": ..., "report": ...}
        """
        results = {}

        results["scan"] = self._generate(
            self.roles["scan"] + "\n\n" + question,
            image_feat, max_new_tokens=RMA_SCAN_MAX_TOKENS, temperature=temperature)

        results["analysis"] = self._generate(
            self.roles["analysis"] + f"\n\nScreening findings: {results['scan']}",
            image_feat, max_new_tokens=RMA_ANALYSIS_MAX_TOKENS, temperature=temperature)

        results["diagnosis"] = self._generate(
            self.roles["diagnosis"] + f"\n\nLesion analysis: {results['analysis']}",
            image_feat, max_new_tokens=RMA_DIAGNOSIS_MAX_TOKENS, temperature=temperature)

        results["report"] = self._generate(
            self.roles["report"]
            + f"\n\nDiagnostic workup: {results['diagnosis']}\n\nQuestion: {question}",
            image_feat, max_new_tokens=RMA_REPORT_MAX_TOKENS, temperature=temperature)

        return results

    def generate_report(self,
                        image_feat: torch.Tensor,
                        diagnosis: str,
                        question: str,
                        seed: int = None,
                        temperature: float = AGENT_TEMPERATURE) -> str:
        """仅运行 Report Agent，复用缓存的 diagnosis 中间结果。

        用于低成本扩大偏好对：同一个 diagnosis 用不同 seed 生成多个报告变体。

        Args:
            image_feat: WSI 特征 tensor
            diagnosis: 缓存的 diagnosis 中间结果 (来自 run_with_intermediates)
            question: 原始用户问题
            seed: 随机种子（None 则不设置）
            temperature: 采样温度
        Returns:
            病理报告文本
        """
        if seed is not None:
            import random as _random
            import numpy as _np
            _random.seed(seed)
            _np.random.seed(seed)
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)

        report_prompt = (
            self.roles["report"]
            + f"\n\nDiagnostic workup: {diagnosis}\n\nQuestion: {question}"
        )
        return self._generate(
            report_prompt, image_feat,
            max_new_tokens=RMA_REPORT_MAX_TOKENS, temperature=temperature)


# ══════════════════════════════════════════════════════════════════════
# HSATopologyLLaVA — 单 agent 主任医师 (HSA)
# ══════════════════════════════════════════════════════════════════════

class HSATopologyLLaVA:
    """Single end-to-end pathologist agent (HSA) using WSI-LLaVA backend.

    端到端独立生成病理报告。实际实验中 HSA 整体效果优于 RMA（RMA 存在
    角色间误差累积问题），当前作为主力推理 agent 使用。

    Usage:
        hsa = HSATopologyLLaVA(generate_fn=my_generate)
        report = hsa.generate(image_feat, question)

        # 使用长 prompt
        comp_full = HSATopologyLLaVA(
            generate_fn=my_generate,
            system_prompt=HSA_PROMPT,
        )
    """

    def __init__(self,
                 generate_fn: Callable[..., str],
                 system_prompt: Optional[str] = None):
        """
        Args:
            generate_fn: 生成函数
            system_prompt: 系统 prompt，默认使用 HSA_PROMPT
        """
        self._generate = generate_fn
        self.system_prompt = system_prompt or HSA_PROMPT

    def generate(self,
                 image_feat: torch.Tensor,
                 question: str,
                 temperature: float = AGENT_TEMPERATURE,
                 max_new_tokens: int = HSA_DEFAULT_MAX_TOKENS) -> str:
        """端到端独立生成病理报告。

        Args:
            image_feat: WSI 特征 tensor
            question: 用户问题/上下文
            temperature: 采样温度
            max_new_tokens: 最大生成 token 数
        Returns:
            病理报告文本
        """
        return self._generate(
            self.system_prompt + "\n\n" + question,
            image_feat, max_new_tokens=max_new_tokens, temperature=temperature)


# ══════════════════════════════════════════════════════════════════════
# SingleAgentMultiPromptLLaVA — SSA 消融 (单 Agent 多阶段, 共享上下文)
# ══════════════════════════════════════════════════════════════════════

class SingleAgentMultiPromptLLaVA:
    """Single-agent multi-stage pipeline with shared conversation context.

    CONTROL VARIABLE: Tests whether RMA's value comes from multi-stage
    task decomposition (shared with SSA) vs. multi-agent role isolation
    (unique to RMA).

    SSA vs RMA:
      - Same: 4 stages (scan→analysis→diagnosis→report), 4 model calls
      - Different: 1 agent identity + shared history vs 4 agent identities + isolated context

    Construction:
        fn = lambda msgs, img, **kw: generate_response_multiturn(model, tok, msgs, img, **kw)
        samp = SingleAgentMultiPromptLLaVA(generate_multiturn_fn=fn)
        report = samp.run(image_feat, question)
    """

    def __init__(self,
                 generate_multiturn_fn: Callable[..., str],
                 system_prompt: Optional[str] = None,
                 stage_prompts: Optional[Dict[str, str]] = None):
        from src.prompts.llava_prompts import SSA_SYSTEM_PROMPT, SSA_STAGE_PROMPTS
        self._generate = generate_multiturn_fn
        self.system_prompt = system_prompt or SSA_SYSTEM_PROMPT
        self.stage_prompts = stage_prompts or SSA_STAGE_PROMPTS

    def run(self,
            image_feat: torch.Tensor,
            question: str = "",
            temperature: float = AGENT_TEMPERATURE) -> Dict[str, str]:
        """Run 4-stage pipeline with shared conversation history.

        Returns dict with scan_output, analysis_output, diagnosis_output, final_report.
        """
        from configs.llava_agent_config import (
            RMA_SCAN_MAX_TOKENS, RMA_ANALYSIS_MAX_TOKENS,
            RMA_DIAGNOSIS_MAX_TOKENS, RMA_REPORT_MAX_TOKENS,
        )

        messages: List[Dict[str, str]] = [
            {"role": "system", "content": self.system_prompt},
        ]

        token_budgets = {
            "scan": RMA_SCAN_MAX_TOKENS,
            "analysis": RMA_ANALYSIS_MAX_TOKENS,
            "diagnosis": RMA_DIAGNOSIS_MAX_TOKENS,
            "report": RMA_REPORT_MAX_TOKENS,
        }

        outputs: Dict[str, str] = {}
        for stage in ["scan", "analysis", "diagnosis", "report"]:
            stage_prompt = self.stage_prompts[stage]
            if question and stage == "scan":
                stage_prompt = question + "\n\n" + stage_prompt

            messages.append({"role": "user", "content": stage_prompt})
            out = self._generate(
                messages, image_feat,
                max_new_tokens=token_budgets[stage],
                temperature=temperature)
            outputs[stage] = out
            messages.append({"role": "assistant", "content": out})

        return {
            "scan_output": outputs["scan"],
            "analysis_output": outputs["analysis"],
            "diagnosis_output": outputs["diagnosis"],
            "final_report": outputs["report"],
        }

    def generate_report(self,
                        image_feat: torch.Tensor,
                        question: str = "",
                        temperature: float = AGENT_TEMPERATURE) -> str:
        """Return only the final report (matching HSA/RMA interface for eval)."""
        return self.run(image_feat, question, temperature)["final_report"]
