# YUYU — COOP / COMP Multi-Agent Pathology Report Generation & DPO

## 项目概述

本项目设计并实现了 **COOP（Cooperative，协作式）** 与 **COMP（Complete，端到端式）** 两种智能体架构，用于从全切片病理图像（WSI, Whole Slide Image）自动生成病理报告。核心流程为：

1. 使用 COOP + COMP 两套架构在 **HistGen 数据集**上分别推理
2. 基于 **Ground Truth** 对两套输出进行多指标评分，构建 **DPO 偏好对**
3. 用偏好对对 **LLaVA 模型**进行 DPO 微调
4. 在其他数据集（WSI-Bench 等）的测试集上评估架构效果，并与基线模型对比

主要任务类型为 **Report 生成**，也支持分子分型（BRCA Subtype）等分类任务。

---

## 技术架构

### COOP — 4-Agent 协作管道

```
┌──────────┐     ┌──────────┐     ┌──────────┐     ┌──────────┐
│  Agent 1 │ ──→ │  Agent 2 │ ──→ │  Agent 3 │ ──→ │  Agent 4 │
│  Scan    │     │ Analysis │     │ Diagnosis│     │  Report  │
│ (初筛)    │     │ (病灶分析) │     │ (鉴别诊断) │     │ (最终报告) │
└──────────┘     └──────────┘     └──────────┘     └──────────┘
```

每个 Agent 的角色：
- **Scan**：病理初筛专家，描述组织结构、细胞性、基质模式、可见异常
- **Analysis**：病灶分析专家，提供核特征、胞质特征、核分裂活性、坏死等微观发现
- **Diagnosis**：鉴别诊断专家，综合给出最可能诊断、排序的鉴别诊断列表、关键区分特征
- **Report**：主任病理医师，输出 CAP/ASCO 标准格式的完整病理报告

每个 Agent 将其中间输出传递给下一个，实现逐步细化的推理链。

### COMP — 单 Agent 端到端（当前主力）

```
┌──────────────────────────────────────┐
│  OmniPathologist (主任病理医师)        │
│  端到端独立生成完整病理报告              │
│  (实际效果优于 COOP，为当前主力 Agent)   │
└──────────────────────────────────────┘
```

> **设计定位：** COOP 是最初设计的主报告 agent（4 角色串行协作），但实际实验中 **COMP 效果更好**。
> COOP 存在角色间**误差累积**问题——前一阶段的错误会向后传播放大，这作为后续研究课题。
> 当前思路：① 基于任务类型进行 COOP/COMP 路由选择；② 或将单 agent 作为主力输出，COOP 作为辅助校验。

### 模型后端

**WSI-LLaVA**：基于 LLaVA 1.6 + MoE Allocator（GigaPath 特征选择），是项目唯一使用的后端。

> 注：`src/services/wsivqa_agents.py` 和 `src/models/base_agent.py` 包含 WSI-VQA（ECCV 2024）的 Agent 封装代码，属于早期实验遗留，与当前主流程无关。

### DPO 偏好对构建流程

```
HistGen 数据 → COOP 推理 → ┐
                           ├→ BLEU-1/4, ROUGE-L, METEOR 评分
HistGen 数据 → COMP 推理 → ┘       ↓
                              Min-Max 归一化
                                    ↓
                              加权复合分 (默认等权)
                                    ↓
                         COOP vs COMP → 高分者 = chosen，低分者 = rejected
                                    ↓
                         过滤 margin < 0.05 的低质量对
                                    ↓
                         输出 ms-swift 格式 DPO 训练数据
                                    ↓
                         swift rlhf --rlhf_type dpo 微调 LLaVA
```

### 评估指标体系

| 指标 | 说明 |
|------|------|
| BLEU-1 | 1-gram 精度 |
| BLEU-4 | 4-gram 精度 (均匀加权) |
| ROUGE-L | 最长公共子序列 F1 |
| METEOR | 基于 WordNet 的语义匹配 |
| ACC | 选择题: 选项字母匹配; 开放题: ROUGE-L ≥ 0.35 |

---

## 数据集

| 数据集 | 用途 | 样本量 | 路径 |
|--------|------|--------|------|
| **HistGen** (annotation712_update) | DPO 训练数据生成 | 7690 (5383 train + 769 val + 1538 test) | `data/histgen/` |
| **WSI-Bench Test** | COOP/COMP 架构评估 | 208 Report + 多种题型 | `data/wsi-bench/questions/Test.jsonl` |
| **WSI-Bench Test_report** | Report 任务专项评估 | 208 | `data/wsi-bench/questions/Test_report.jsonl` |
| **WSI-Bench Subtype** | BRCA 分子分型 | 162 slides (TCGA-BRCA) | `data/wsi-bench/questions/Subtype.jsonl` |

### 特征文件

| 特征类型 | 提取脚本 | 用于 |
|----------|----------|------|
| GigaPath (SVS → [576, 1024]) | `scripts/extract_gigapath_features.py` | WSI-LLaVA 推理 |
| DINOv2 (.pt) | — | HistGen 数据推理 |

---

## 代码结构

```
yuyu/
├── README.md                          # 本文档
├── project.md                         # 项目结构模板（参考）
│
├── configs/
│   └── llava_agent_config.py          # WSI-LLaVA 推理参数配置
│       #   温度、max_tokens、各阶段 token 预算等
│
├── src/
│   ├── services/                      # 🔥 核心 Agent 实现
│   │   ├── llava_agents.py            # CooperativePipelineLLaVA + OmniPathologistAgentLLaVA
│   │   │   #   COOP: 4-agent 管道 (scan→analysis→diagnosis→report)
│   │   │   #   COMP: 单 agent 端到端 (实际效果优于 COOP, 当前主力)
│   │   │   #   也包含 generate_response(), load_pt_image() 等推理辅助函数
│   │   └── wsivqa_agents.py           # WSI-VQA Agent 实现（早期实验，与主流程无关）
│   │
│   ├── models/
│   │   └── base_agent.py              # WSIVQAAgent 基类（早期实验，与主流程无关）
│   │
│   ├── evaluation/                    # 🔥 评估模块
│   │   ├── metrics.py                 # 纯指标计算 (无 IO)
│   │   │   #   BLEU-1/4, ROUGE-L, METEOR, ACC, normalize_text(), tokenize()
│   │   ├── runner.py                  # 评估流程编排
│   │   │   #   evaluate_system_outputs(), print_results(), save_results()
│   │   └── evaluator.py               # 向后兼容入口 + CLI (重导出)
│   │
│   ├── data_process/
│   │   └── dpo_builder.py             # 🔥 CoopCompAgent: DPO 偏好对构造器
│   │       #   评分 → 归一化 → 加权复合分 → 判优(chosen/rejected) → 过滤 → ms-swift 格式
│   │
│   ├── prompts/
│   │   └── llava_prompts.py           # COOP_ROLES (4 角色) + COMP_PROMPT
│   │       #   回退至简短风格，与 WSI-LLaVA 训练数据风格一致
│   │
│   └── utils/
│       ├── io.py                      # 通用数据加载: load_jsonl/json, load_ground_truth 等
│       └── inference.py               # 推理工具: 特征索引、模型加载、Pipeline 构建
│
├── scripts/                           # 🔥 执行脚本（完整工作流）
│   ├── generate_dpo_pairs.py          # 【核心】HistGen 上 COOP+COMP 推理 → DPO 偏好对
│   │   #   支持: 排重、断点续跑(--skip-inference)、增量处理
│   ├── generate_dpo_pairs_auto.py     # 自动化批量 DPO 对生成（循环推理直到累积目标数量）
│   │   #   跟踪已用 ID 排重，~51% 通过 margin 阈值，默认目标 2000 对
│   ├── compare_base_dpo.py             # Base vs DPO-LoRA 对比（两阶段推理 + 详细 delta 分析）
│   ├── compare_agents.py              # COOP vs COMP 对比实验（WSI-Bench Report）
│   ├── run_eval_wsillava.py           # WSI-LLaVA 在 WSI-Bench 上的评估
│   ├── run_eval_wsivqa.py             # WSI-LLaVA 在 WSI-VQA 数据集上的评估（辅助实验）
│   ├── run_eval_wsivqa_agents.py      # WSI-VQA 后端的多 Agent 评估（辅助实验）
│   ├── run_brca_subtype.py            # BRCA 分子分型分类实验
│   ├── extract_gigapath_features.py   # SVS → GigaPath 特征提取
│   ├── extract_conch_features.py      # SVS → CONCH 特征提取
│   ├── dpo_v2.sh                      # DPO 微调启动脚本 (ms-swift)
│   └── compare_base_dpo.sh            # 基线 vs DPO 模型对比脚本
│
├── lib/
│   └── LLaVA/                         # WSI-LLaVA 库（外部依赖，vendored）
│
├── external_projects/                 # 上游项目参考代码（非直接依赖）
│   ├── WSI-LLaVA/                     # WSI-LLaVA 原始实验脚本
│   ├── WSI-VQA/                       # WSI-VQA 模型源码（ECCV 2024）
│   └── brca_pathclaw/                 # BRCA PathClaw 实验
│
├── data/                              # 数据集和特征文件
├── results/                           # 推理结果和评估输出
├── checkpoints/                       # 模型检查点
└── output-dpo-*/                      # DPO 微调输出
```

---

## 数据准备

### 问题文件生成
```bash
# 从 WSI-Bench 标注中提取按题型分组的 JSONL 问题文件
python src/data_process/question_extractor.py
# 输出: questions/ 目录下按任务类型分组的 JSONL 文件
# (Report.jsonl, Diagnosis.jsonl, Test.jsonl 等)
```

## 完整工作流

### 1. 特征提取
```bash
# GigaPath 特征 (用于 WSI-LLaVA)
python scripts/extract_gigapath_features.py \
    --svs-dir data/wsi-bench/svs/ \
    --output-dir data/wsi-bench/features/gigapath/
```

### 2. DPO 偏好对生成
```bash
# HistGen 数据上 COOP + COMP 推理 → DPO 训练数据
python scripts/generate_dpo_pairs.py \
    --max-samples 100 \
    --margin 0.05 \
    --output-dir results/histgen_dpo_v2/
```
输出文件:
- `coop.jsonl` / `comp.jsonl` — 两套推理结果
- `dpo_train.json` — ms-swift 格式 DPO 数据
- `dpo_train_scored.json` — 中间评分结果

### 3. DPO 微调
```bash
# 使用 ms-swift 进行 DPO 微调
bash scripts/dpo_v2.sh
```

### 4. 评估
```bash
# COOP vs COMP 对比实验
python scripts/compare_agents.py

# WSI-LLaVA 评估
python scripts/run_eval_wsillava.py --mode coop

# BRCA 分型
python scripts/run_brca_subtype.py --mode both
```

---

## 关键设计决策

1. **Prompt 风格**: 简短风格，与 WSI-LLaVA 训练数据一致。冗长结构化 prompt 在 BLEU/ROUGE-L 上全面下降 10-25%。

2. **Allocator 必须在模型加载前创建**: `load_pretrained_model()` 会损坏 PyTorch RNG 状态，导致后续创建的 Linear 层权重为 inf。

3. **DPO 排重机制**: `generate_dpo_pairs.py` 自动排除已有 DPO 数据中已用的 sample ID，支持增量处理。

4. **评估指标选择**: 多指标（BLEU-1/4, ROUGE-L, METEOR）综合评判，Min-Max 归一化后等权复合。margin 阈值过滤低置信度对。

5. **增量处理**: DPO 对生成支持排重和 `--skip-inference`，可分批处理大型数据集。

---

## 运行环境

- **Conda 环境**: `yuyu`
- **Python**: 3.10+
- **GPU**: CUDA (WSI-LLaVA 和 GigaPath 特征提取需 GPU)
- **外部依赖**:
  - `lib/LLaVA/` — WSI-LLaVA 模型库
  - `swift_env` conda 环境 — ms-swift DPO 微调
- **关键包**: `torch`, `nltk`, `rouge_score`, `openslide`, `timm`, `gigapath`

---

## 数据流图

```
SVS 文件
  │
  ├─→ [extract_gigapath_features.py] → GigaPath .pt 特征 [576, 1024]
  │
  ▼
WSI-LLaVA Model + Allocator (MoE, 32 experts, top-k=1)
  │
  ├─→ COOP Pipeline (4-agent) ─→ coop_output
  └─→ COMP Agent (1-agent)   ─→ comp_output
        │
        ▼
  [CoopCompAgent] BLEU-1/4, ROUGE-L, METEOR vs Ground Truth
        │
        ▼
  Min-Max 归一化 → 加权复合分 → chosen/rejected → DPO pairs
        │
        ▼
  [ms-swift dpo] → Fine-tuned LLaVA Model
        │
        ▼
  [run_eval_*.py] → BLEU/ROUGE-L/METEOR/ACC on WSI-Bench Test
```

---

## 对比实验矩阵

| 实验脚本 | 数据 | 任务 | COOP | COMP | 基线 |
|----------|------|------|------|------|------|
| `compare_agents.py` | WSI-Bench Test_report | Report 生成 | ✓ | ✓ | old baseline |
| `run_brca_subtype.py` | WSI-Bench Subtype | BRCA 分型 | ✓ | ✓ | — |
| `run_eval_wsillava.py` | WSI-Bench Test | 全部题型 | ✓ | — | — |
| `generate_dpo_pairs.py` | HistGen | Report 生成 | ✓ | ✓ | — |
| `compare_base_dpo.py` | WSI-Bench | Base vs DPO-LoRA | — | — | ✓ |

---

## 输出目录约定

```
results/
├── report_comparison_reverted/     # compare_agents.py 输出
│   ├── multigent2_coop.jsonl
│   ├── multigent2_comp.jsonl
│   └── multigent2_comparison.json
├── histgen_dpo_v2/                 # DPO 偏好对生成输出
│   ├── sample_ids.json
│   ├── coop.jsonl
│   ├── comp.jsonl
│   ├── dpo_train.json
│   └── dpo_train_scored.json
└── brca_subtype/                   # BRCA 分型结果
    ├── brca_subtype_coop.jsonl
    ├── brca_subtype_comp.jsonl
    └── brca_subtype_summary.json
```

---

## 快速导航

| 想了解... | 先读... |
|-----------|---------|
| Agent 架构和推理逻辑 | `src/services/llava_agents.py` |
| COOP/COMP 的 Prompt 模板 | `src/prompts/llava_prompts.py` |
| DPO 偏好对构造算法 | `src/data_process/dpo_builder.py` |
| 评估指标计算 | `src/evaluation/metrics.py` |
| 模型加载和推理工具 | `src/utils/inference.py` |
| 完整端到端工作流 | `scripts/generate_dpo_pairs.py` |
| 推理超参数配置 | `configs/llava_agent_config.py` |
| ms-swift DPO 训练参数 | `scripts/dpo_v2.sh` |
