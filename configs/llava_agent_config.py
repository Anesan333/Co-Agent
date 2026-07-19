"""
llava_agent_config.py — WSI-LLaVA COOP / COMP 智能体的推理参数配置。

所有 generate_response 和 agent pipeline 中用到的硬编码参数统一在此管理。
"""

# ═══════════════════════════════════════════════════════════════
# generate_response — 通用推理参数
# ═══════════════════════════════════════════════════════════════

DEFAULT_TEMPERATURE: float = 0.3
"""默认采样温度。0 = 贪婪解码。"""

DEFAULT_MAX_NEW_TOKENS: int = 300
"""默认最大生成 token 数。"""

DEFAULT_TOP_P: float = 0.9
"""Nucleus sampling top-p 阈值。"""

DEFAULT_NO_REPEAT_NGRAM_SIZE: int = 3
"""N-gram 重复惩罚窗口大小。"""

# ═══════════════════════════════════════════════════════════════
# CooperativePipelineLLaVA — 各阶段 token 预算
# ═══════════════════════════════════════════════════════════════

COOP_SCAN_MAX_TOKENS: int = 200
"""Agent 1 (初筛): 最大 token 数。"""

COOP_ANALYSIS_MAX_TOKENS: int = 250
"""Agent 2 (病灶分析): 最大 token 数。"""

COOP_DIAGNOSIS_MAX_TOKENS: int = 250
"""Agent 3 (鉴别诊断): 最大 token 数。"""

COOP_REPORT_MAX_TOKENS: int = 400
"""Agent 4 (报告生成): 最大 token 数。"""

# ═══════════════════════════════════════════════════════════════
# OmniPathologistAgentLLaVA — COMP 推理参数
# ═══════════════════════════════════════════════════════════════

COMP_DEFAULT_MAX_TOKENS: int = 400
"""COMP agent 默认最大生成 token 数。"""

# ═══════════════════════════════════════════════════════════════
# 通用 agent 参数
# ═══════════════════════════════════════════════════════════════

AGENT_TEMPERATURE: float = 0.2
"""COOP / COMP agent 默认采样温度。"""
