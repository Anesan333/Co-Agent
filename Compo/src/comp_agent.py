# =====================================================================
# 竞争智能体 (Competitive Agent)
# =====================================================================
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoProcessor, AutoModelForCausalLM
from typing import List, Dict, Optional, Tuple, Any
from PIL import Image


class OmniRadiologistAgent(BaseAgent):
    """全能放射科医生智能体（竞争者）：绕过中间步骤，端到端生成整体诊断输出。"""
    def __init__(self, model, processor, device="cuda"):
        role_prompt = (
            "You are a Senior Attending Radiologist with 30 years of experience. Provide a holistic, "
            "end-to-end diagnosis directly from the image pixels. Produce a comprehensive report (Findings "
            "and Impression) by synthesizing visual and clinical information."
        )
        super().__init__(model, processor, role_prompt, device)
