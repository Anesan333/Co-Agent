from agents.src.base import BaseAgent
import os
from tqdm import tqdm
os.environ['CUDA_VISIBLE_DEVICES'] = '1'

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForImageTextToText, AutoProcessor
from typing import List, Dict, Optional, Tuple, Any
from PIL import Image

# =====================================================================
# 协作式多智能体管道 (Cooperative Multi-Agent Pipeline)
# =====================================================================

class GeneralScanningAgent(BaseAgent):
    """全身扫描智能体：初步筛选，建立空间坐标并识别异常线索。"""
    def __init__(self, model, processor, device="cuda"):
        role_prompt = (
            "You are a General Scanning Agent. Perform a comprehensive primary screening of the "
            "radiographic image. Establish spatial coordinates and identify fundamental anatomical "
            "hallmarks resulting in a set of global abnormality leads."
        )
        super().__init__(model, processor, role_prompt, device)


class LesionAnalysisAgent(BaseAgent):
    """病灶分析智能体：针对特定线索进行细粒度分析（形态、边缘、密度等）。"""
    def __init__(self, model, processor, device="cuda"):
        role_prompt = (
            "You are a Lesion Analysis Agent. Perform a fine-grained evaluation of the specific leads provided. "
            "Extract microscopic features including morphology, margins, and density."
        )
        super().__init__(model, processor, role_prompt, device)


class DifferentialDiagnosisAgent(BaseAgent):
    """鉴别诊断智能体：综合病灶信息，整合临床上下文进行排他性推理。"""
    def __init__(self, model, processor, device="cuda"):
        role_prompt = (
            "You are a Differential Diagnosis Agent. Synthesize findings from the lesion analysis. "
            "Perform verification, integrate external clinical context, and execute exclusionary reasoning "
            "to form a clinical judgment."
        )
        super().__init__(model, processor, role_prompt, device)


class StructureReportingAgent(BaseAgent):
    """结构化报告智能体：将非结构化推理转换为符合临床协议的正式报告。"""
    def __init__(self, model, processor, device="cuda"):
        role_prompt = (
            "You are a Structure Reporting Agent. Transform non-structured reasoning into a formal report "
            "adhering to clinical protocols, specifically dividing into 'Findings' and 'Impression' sections."
        )
        super().__init__(model, processor, role_prompt, device)


class CooperativePipeline:
    """协作多智能体流水线"""
    def __init__(self, model, processor, device="cuda"):
        self.scanner = GeneralScanningAgent(model, processor, device)
        self.analyzer = LesionAnalysisAgent(model, processor, device)
        self.diagnoser = DifferentialDiagnosisAgent(model, processor, device)
        self.reporter = StructureReportingAgent(model, processor, device)

    def run(self, image: str, initial_context: str = "Analyze this CXR.") -> str:
        # 1. 扫描
        scan_results = self.scanner.generate(image, initial_context)
        # 2. 病灶分析
        analysis_context = f"Based on these leads: {scan_results}, perform detailed analysis."
        analysis_results = self.analyzer.generate(image, analysis_context)
        # 3. 鉴别诊断
        diag_context = f"Based on the analysis: {analysis_results}, perform differential diagnosis."
        diag_results = self.diagnoser.generate(image, diag_context)
        # 4. 生成报告
        report_context = f"Based on the diagnosis: {diag_results}, generate the final structured report."
        final_report = self.reporter.generate(image, report_context)
        return final_report


if __name__ == "__main__":

    name = "/home/xiaoyyan/Data/xiaoyu/models/Qwen3-VL-8B-Instruct"

    # default: Load the model on the available device(s)
    model = AutoModelForImageTextToText.from_pretrained(
        name, dtype="auto", device_map="auto"
    )

    processor = AutoProcessor.from_pretrained(name)

    role_prompt = ""


    image = "/home/xiaoyyan/Data/xiaoyu/data/MIMIC-CXR/data/DR/public/MIMIC/mimic-cxr-001/images/0a0a1d17-5fb4ffcc-a8ca1541-8c44d583-fd9c6388.jpg"
    
    pipeline = CooperativePipeline(model, processor)

    final_report = pipeline.run(image)

    print(final_report)