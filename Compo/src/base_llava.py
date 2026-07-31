import os

os.environ["CUDA_VISIBLE_DEVICES"] = "1"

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

        self.model.eval()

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

    def build_prompt(self, context: str) -> str:
        """
        按照 WSI-LLaVA 训练时使用的 llava_v1 模板构造 Prompt。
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

        if self.role_prompt:
            conversation.system = self.role_prompt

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
        max_new_tokens: int = 512,
        temperature: float = 0.2,
        top_p: Optional[float] = None,
        num_beams: int = 1,
    ) -> str:
        feature = self.load_wsi_feature(wsi_feature)
        prompt = self.build_prompt(context)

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