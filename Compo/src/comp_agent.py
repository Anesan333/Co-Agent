# =====================================================================
# 竞争智能体 (Competitive Agent)
# =====================================================================
from typing import Optional

from base_llava import WSILLavaAgent


class OmniRadiologistAgent:
    """全能放射科医生智能体（竞争者）：绕过中间步骤，端到端生成整体诊断输出。"""
    def __init__(self, model_path: str, device: str = "cuda", lora_adapter_path: Optional[str] = None):
        role_prompt = (
            "You are a pathology diagnosis agent. Analyze the whole-slide features and produce "
            "a concise integrated pathology report. Output exactly two sections: 'Findings:' "
            "describing the relevant morphology and abnormalities, and 'Impression:' stating "
            "the most likely diagnosis. Do not add text before 'Findings:'."
        )
        self.llava = WSILLavaAgent(
            model_path=model_path,
            role_prompt=role_prompt,
            device=device,
            lora_adapter_path=lora_adapter_path,
        )

    def generate(self, wsi_feature: str, context: str, **kwargs) -> str:
        return self.llava.generate(wsi_feature, context, **kwargs)
