import os
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

from typing import Optional

from base_llava import WSILLavaAgent


# =====================================================================
# 协作式多智能体管道 (Cooperative Multi-Agent Pipeline)
# =====================================================================

class GeneralScanningAgent:
    """全身扫描智能体：初步筛选，建立空间坐标并识别异常线索。"""
    def __init__(self, llava: WSILLavaAgent):
        self.llava = llava
        self.role_prompt = (
            "You are a pathology scanning agent. Review the whole-slide features and summarize "
            "the tissue type, overall architecture, cellularity, stroma, and major abnormalities."
        )

    def generate(self, wsi_feature: str, context: str, **kwargs) -> str:
        return self.llava.generate(wsi_feature, context, role_prompt=self.role_prompt, **kwargs)


class LesionAnalysisAgent:
    """病灶分析智能体：针对特定线索进行细粒度分析（形态、边缘、密度等）。"""
    def __init__(self, llava: WSILLavaAgent):
        self.llava = llava
        self.role_prompt = (
            "You are a pathology lesion analysis agent. Analyze the reported abnormalities and "
            "describe their cellular morphology, nuclear features, growth pattern, stroma, "
            "necrosis, and invasion."
        )

    def generate(self, wsi_feature: str, context: str, **kwargs) -> str:
        return self.llava.generate(wsi_feature, context, role_prompt=self.role_prompt, **kwargs)


class DifferentialDiagnosisAgent:
    """鉴别诊断智能体：综合病灶信息，整合临床上下文进行排他性推理。"""
    def __init__(self, llava: WSILLavaAgent):
        self.llava = llava
        self.role_prompt = (
            "You are a pathology diagnosis agent. Synthesize the slide findings and prior analysis. "
            "Provide the most likely diagnosis, relevant differential diagnoses, and supporting "
            "pathological evidence."
        )

    def generate(self, wsi_feature: str, context: str, **kwargs) -> str:
        return self.llava.generate(wsi_feature, context, role_prompt=self.role_prompt, **kwargs)


class StructureReportingAgent:
    """病理报告智能体：将推理转换为正式报告。"""
    def __init__(self, llava: WSILLavaAgent):
        self.llava = llava
        self.role_prompt = (
            "You are a pathology reporting agent. Convert the provided reasoning into a concise "
            "pathology report without adding unsupported information. Output exactly two sections: "
            "'Findings:' followed by the pathological findings, and 'Impression:' followed by the "
            "most likely diagnosis. Do not add text before 'Findings:'."
        )

    def generate(self, wsi_feature: str, context: str, **kwargs) -> str:
        return self.llava.generate(wsi_feature, context, role_prompt=self.role_prompt, **kwargs)


class CooperativePipeline:
    """协作多智能体流水线"""
    def __init__(
        self,
        model_path: str,
        device: str = "cuda",
        lora_adapter_path: Optional[str] = None,
        reporter_adapter_path: Optional[str] = None,
    ):
        # 前三个 agent 共享同一个 WSILLavaAgent；reporter 可单独加载 adapter（DPO 实验用）
        llava = WSILLavaAgent(model_path=model_path, device=device, lora_adapter_path=lora_adapter_path)
        self.scanner = GeneralScanningAgent(llava)
        self.analyzer = LesionAnalysisAgent(llava)
        self.diagnoser = DifferentialDiagnosisAgent(llava)
        if reporter_adapter_path is not None:
            report_llava = WSILLavaAgent(
                model_path=model_path, device=device, lora_adapter_path=reporter_adapter_path
            )
            self.reporter = StructureReportingAgent(report_llava)
        else:
            self.reporter = StructureReportingAgent(llava)

    def run(
        self,
        wsi_feature: str,
        initial_context: str = "Analyze this CXR.",
        **kwargs,
    ) -> str:
        # 1. 扫描
        scan_results = self.scanner.generate(wsi_feature, initial_context, **kwargs)
        # 2. 病灶分析
        analysis_context = f"Based on these leads: {scan_results}, perform detailed analysis."
        analysis_results = self.analyzer.generate(wsi_feature, analysis_context, **kwargs)
        # 3. 鉴别诊断
        diag_context = f"Based on the analysis: {analysis_results}, perform differential diagnosis."
        diag_results = self.diagnoser.generate(wsi_feature, diag_context, **kwargs)
        # 4. 生成报告
        report_context = f"Based on the diagnosis: {diag_results}, generate the final structured report."
        final_report = self.reporter.generate(wsi_feature, report_context, **kwargs)
        return final_report


if __name__ == "__main__":

    name = "/workspace/yuyu/Compo/models/wsi-llava-v1.5-7b-e1"

    pipeline = CooperativePipeline(model_path=name)

    # 实际使用的 .pt 特征路径按任务在执行脚本中指定，此处只写模型权重
    # wsi_feature = "<output 目录下的某个 .pt 特征文件>"
    # final_report = pipeline.run(wsi_feature)
    # print(final_report)
