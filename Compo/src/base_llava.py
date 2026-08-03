import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

# 必须使用 WSI-LLaVA 自带的 llava 包：它的 CLIPVisionTower 会把 WSI 特征
# 直接透传（image_feature = image），而 pip 安装的官方 llava-1.2.2 会跑真实
# CLIP，把 [576, 1024] 特征当图片处理，在生成时直接崩溃。这里在 import llava
# 之前把 WSI_LLAVA 插入 sys.path 首位，避免依赖外部 PYTHONPATH。
_WSILLAVA_ROOT = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "WSI-LLaVA",
    "WSI_LLAVA",
)
if os.path.isdir(_WSILLAVA_ROOT) and _WSILLAVA_ROOT not in sys.path:
    sys.path.insert(0, _WSILLAVA_ROOT)

import torch
from typing import Optional

from llava.constants import (
    IMAGE_TOKEN_INDEX,
    DEFAULT_IMAGE_TOKEN,
    DEFAULT_IM_START_TOKEN,
    DEFAULT_IM_END_TOKEN,
)
from llava.conversation import conv_templates
from llava.mm_utils import tokenizer_image_token, get_model_name_from_path
from llava.model.builder import load_pretrained_model
from llava.utils import disable_torch_init


class WSILLavaAgent:
    """
    WSI-LLaVA 智能体。

    输入不是普通图片，而是预提取并保存为 .pt 的 WSI 特征。
    特征形状应为 [576, 1024]。
    """

    def __init__(
        self,
        model_path: str,
        model_base: Optional[str] = None,
        role_prompt: str = "",
        device: str = "cuda",
        conv_mode: str = "llava_v1",
        load_4bit: bool = False,
        load_8bit: bool = False,
        lora_adapter_path: Optional[str] = None,
    ):
        disable_torch_init()

        self.device = device
        self.role_prompt = role_prompt
        self.conv_mode = conv_mode

        model_name = get_model_name_from_path(model_path)

        (
            self.tokenizer,
            self.model,
            self.image_processor,
            self.context_len,
        ) = load_pretrained_model(
            model_path=model_path,
            model_base=model_base,
            model_name=model_name,
            load_4bit=load_4bit,
            load_8bit=load_8bit,
            device=device,
        )

        # 可选：加载并合并 DPO LoRA adapter
        if lora_adapter_path is not None:
            from peft import PeftModel

            self.model = PeftModel.from_pretrained(self.model, lora_adapter_path).merge_and_unload()

        self.model = self.model.half().eval()

    def load_wsi_feature(self, feature_path: str) -> torch.Tensor:
        """
        加载 Prov-Gigapath/Trident 提取的 WSI 特征。
        """

        if not os.path.isfile(feature_path):
            raise FileNotFoundError(f"WSI 特征文件不存在：{feature_path}")

        feature = torch.load(feature_path, map_location="cpu")

        # 兼容某些特征文件保存成 {"features": tensor} 的情况
        if isinstance(feature, dict):
            if "features" not in feature:
                raise ValueError(
                    "特征文件是字典格式，但不存在 'features' 字段"
                )
            feature = feature["features"]

        if not isinstance(feature, torch.Tensor):
            raise TypeError(
                f"特征必须是 torch.Tensor，实际类型为 {type(feature)}"
            )

        # 兼容 [1, 576, 1024]
        if feature.ndim == 3 and feature.shape[0] == 1:
            feature = feature.squeeze(0)

        if feature.ndim != 2:
            raise ValueError(
                f"WSI 特征应为二维张量，实际形状为 {tuple(feature.shape)}"
            )

        if tuple(feature.shape) != (576, 1024):
            raise ValueError(
                "WSI 特征形状应为 [576, 1024]，"
                f"实际形状为 {tuple(feature.shape)}"
            )

        if not torch.isfinite(feature).all():
            raise ValueError("WSI 特征包含 NaN 或 Inf")

        return feature.to(
            device=self.model.device,
            dtype=torch.float16,
        )

    def build_prompt(
        self,
        context: str,
        role_prompt: Optional[str] = None,
    ) -> str:
        """
        按照 WSI-LLaVA 训练时使用的 llava_v1 模板构造 Prompt。

        role_prompt 允许在单次生成时临时指定角色提示词；
        为 None 时使用构造时的 self.role_prompt，行为与原来一致。
        """

        if self.model.config.mm_use_im_start_end:
            question = (
                DEFAULT_IM_START_TOKEN
                + DEFAULT_IMAGE_TOKEN
                + DEFAULT_IM_END_TOKEN
                + "\n"
                + context
            )
        else:
            question = DEFAULT_IMAGE_TOKEN + "\n" + context

        conversation = conv_templates[self.conv_mode].copy()

        effective_role_prompt = (
            role_prompt if role_prompt is not None else self.role_prompt
        )
        if effective_role_prompt:
            conversation.system = effective_role_prompt

        conversation.append_message(
            conversation.roles[0],
            question,
        )
        conversation.append_message(
            conversation.roles[1],
            None,
        )

        return conversation.get_prompt()

    @torch.inference_mode()
    def generate(
        self,
        wsi_feature: str,
        context: str,
        role_prompt: Optional[str] = None,
        max_new_tokens: int = 512,
        temperature: float = 0.2,
        top_p: Optional[float] = None,
        num_beams: int = 1,
    ) -> str:
        feature = self.load_wsi_feature(wsi_feature)
        prompt = self.build_prompt(context, role_prompt)

        input_ids = tokenizer_image_token(
            prompt,
            self.tokenizer,
            IMAGE_TOKEN_INDEX,
            return_tensors="pt",
        ).unsqueeze(0).to(self.model.device)

        generate_kwargs = {
            "inputs": input_ids,
            "images": feature.unsqueeze(0),
            "image_sizes": None,
            "do_sample": temperature > 0,
            "temperature": temperature,
            "num_beams": num_beams,
            "max_new_tokens": max_new_tokens,
            "use_cache": True,
        }

        if top_p is not None:
            generate_kwargs["top_p"] = top_p

        output_ids = self.model.generate(**generate_kwargs)

        response = self.tokenizer.batch_decode(
            output_ids,
            skip_special_tokens=True,
        )[0].strip()

        return response