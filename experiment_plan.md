# PathClaw 实验计划

> 本文档用于指导项目中的实验实现与结果整理。  
> 当前论文不研究 COOP 内部的阶段级误差累积，重点验证：**不同 Agent 架构产生的跨路径偏好数据，是否能够有效提升共享 WSI-LLaVA 后端。**

---

## 1. 实验目标

PathClaw 包含两条使用同一 WSI-LLaVA 后端的推理路径：

- **COOP**：`Scan → Analysis → Diagnosis → Report` 的四阶段协作式推理。
- **COMP**：单 Agent 端到端生成完整病理报告。

当前实验结果表明，COMP 在多数 Report 生成指标上优于 COOP。因此，本论文不预设 COOP 一定优于 COMP，而是研究：

1. COOP 与 COMP 是否会产生具有明显差异的候选报告；
2. 这些跨架构输出能否构成有效的 DPO 偏好对；
3. 跨架构 ComPO 是否优于不进行 DPO；
4. 跨架构 ComPO 是否优于同架构 Self-DPO；
5. margin 过滤是否能够提升偏好数据质量；
6. DPO 后的共享模型是否能够同时改善 COOP 和 COMP。

---

## 2. 固定实验条件

所有对比实验必须尽量保持以下变量一致：

- 相同的 WSI 特征文件；
- 相同的 WSI-LLaVA checkpoint；
- 相同的 Allocator 初始化方式和参数；
- 相同的 LoRA 配置；
- 相同的训练 epoch、batch size、learning rate 和 `beta`；
- 相同的生成温度、top-p、beam、max tokens；
- 相同的 Prompt 版本；
- 相同的评估脚本；
- 相同的数据划分；
- 相同的随机种子，或报告多随机种子均值和标准差。

除被考察变量外，不应同时修改其他设置。

---

## 3. 数据集与用途

### 3.1 HistGen

| 项目 | 内容 |
|---|---|
| 样本总数 | 7,690 |
| Train | 5,383 |
| Validation | 769 |
| Test | 1,538 |
| 标注类型 | WSI–病理报告 |
| 原计划用途 | ComPO/DPO 偏好对生成 |
| 当前特征 | DINOv2 `.pt` |
| 当前问题 | 与 WSI-LLaVA 原生 GigaPath 特征空间不一致 |

使用规则：

- 仅当获得与 WSI-LLaVA 兼容的 GigaPath 特征后，HistGen 才能作为正式 DPO 主训练集；
- `train` 用于生成偏好对；
- `validation` 用于选择 margin、训练轮数和超参数；
- `test` 只能用于同域评估，不能构造训练偏好对；
- 在特征空间问题解决前，DINOv2 版本只能作为独立探索或消融，不能与原生 GigaPath 主结果混合报告。

### 3.2 WSI-Bench Train Report

| 项目 | 内容 |
|---|---|
| Report 标注 | 9,748 条 |
| 当前已有 GigaPath 特征 | 527 个 slide |
| 标注与特征交集 | 约 319 个 slide |
| 当前用途 | 低资源 ComPO 训练、流程验证、消融实验 |

使用规则：

- 这是目前最适合立即开展原生 WSI-LLaVA DPO 的数据；
- 所有训练、验证划分必须按 `slide_id` 或 `patient_id` 进行；
- 多次采样可以产生多个 preference pairs，但论文中必须分别报告 unique WSI 数量和 preference pair 数量；
- 不得将同一 WSI 的不同采样分到训练集和验证集两侧。

### 3.3 WSI-Bench Test_report

| 项目 | 内容 |
|---|---|
| 样本数 | 208 |
| 任务 | Report 生成 |
| 用途 | 主要测试集 |
| 是否参与训练 | 否 |

主要用于比较：

- Base + COOP；
- Base + COMP；
- ComPO-DPO + COOP；
- ComPO-DPO + COMP；
- Self-DPO + COMP。

### 3.4 WSI-Bench Test

| 项目 | 内容 |
|---|---|
| 内容 | Report 及多种其他题型 |
| 用途 | 多任务与泛化评估 |
| 是否参与训练 | 否 |

主要用于检查：

- Report DPO 是否影响其他题型；
- 是否出现灾难性遗忘；
- DPO 后模型是否仍具备原有 VQA 与诊断能力。

### 3.5 WSI-Bench Subtype

| 项目 | 内容 |
|---|---|
| 样本数 | 162 slides |
| 来源 | TCGA-BRCA |
| 任务 | BRCA 分子分型 |
| 用途 | 辅助分类实验 |

该任务不是论文的核心主实验，但可以用于检查 DPO 后模型的分类能力是否保持或改善。

---

## 4. 偏好对构建

### 4.1 标准 ComPO

对同一张 WSI 分别运行 COOP 和 COMP：

```text
WSI feature
├── COOP → y_coop
└── COMP → y_comp
```

分别计算：

- BLEU-1；
- BLEU-4；
- ROUGE-L；
- METEOR。

经过 Min-Max 归一化后得到综合分：

```text
score_coop
score_comp
```

偏好标签：

```text
chosen   = 分数更高的输出
rejected = 分数更低的输出
margin   = abs(score_coop - score_comp)
```

默认过滤：

```text
margin < 0.05 → 丢弃
margin ≥ 0.05 → 保留
```

注意：

- 不预设 COOP 或 COMP 必须成为 chosen；
- chosen 仅由与 Ground Truth 的综合指标决定；
- 必须保存原始各项指标、归一化指标、综合分和 margin；
- 必须记录 chosen 来自 COOP 还是 COMP。

### 4.2 COMP Self-DPO

作为关键对照，让 COMP 对同一张 WSI 使用不同随机种子生成两次：

```text
COMP(seed_1) → y_comp_1
COMP(seed_2) → y_comp_2
```

使用与 ComPO 完全相同的评分、归一化和 margin 规则构造偏好对。

目的：

> 判断性能提升究竟来自 DPO 本身，还是来自 COOP–COMP 两种异构推理路径提供的跨架构差异。

控制要求：

- 与 ComPO 使用相同的 unique WSI；
- preference pair 数量尽量一致；
- 训练参数完全一致；
- 评估方式完全一致。

---

## 5. 核心实验矩阵

### 5.1 主结果

| ID | 训练模型 | 推理架构 | 用途 |
|---|---|---|---|
| E1 | Base WSI-LLaVA | COMP | 当前强单 Agent 基线 |
| E2 | Base WSI-LLaVA | COOP | 四阶段协作基线 |
| E3 | ComPO-DPO | COMP | 检查 DPO 对强路径的提升 |
| E4 | ComPO-DPO | COOP | 检查 DPO 对协作路径的提升 |
| E5 | COMP Self-DPO | COMP | 同架构 DPO 对照 |

主表建议：

| Method | BLEU-1 | BLEU-4 | ROUGE-L | METEOR | ACC |
|---|---:|---:|---:|---:|---:|
| Base + COMP |  |  |  |  |  |
| Base + COOP |  |  |  |  |  |
| COMP Self-DPO + COMP |  |  |  |  |  |
| ComPO-DPO + COMP |  |  |  |  |  |
| ComPO-DPO + COOP |  |  |  |  |  |

主要结论应围绕以下问题展开：

1. COMP 是否稳定优于 COOP；
2. ComPO 是否优于 Base；
3. ComPO 是否优于 COMP Self-DPO；
4. ComPO 后 COOP 与 COMP 是否都能提升；
5. ComPO 是否缩小或扩大 COOP 与 COMP 的差距。

---

## 6. 必做消融实验

### 6.1 Margin 消融

建议设置：

| 设置 | 说明 |
|---|---|
| `margin = 0.00` | 不过滤近似平局样本 |
| `margin = 0.05` | 当前默认 |
| `margin = 0.10` | 仅保留高置信度偏好 |

每组记录：

- unique WSI 数量；
- preference pair 数量；
- COOP chosen 比例；
- COMP chosen 比例；
- 平均 margin；
- margin 中位数；
- 下游评估指标。

目标：

> 验证过滤低置信度偏好是否能够改善 DPO 效果。

### 6.2 数据规模实验

建议按 unique WSI 或 preference pair 数量构建：

```text
25% / 50% / 75% / 100%
```

或者：

```text
50 pairs / 100 pairs / 200 pairs / all pairs
```

要求：

- 各规模子集应采用相同随机种子；
- 优先按 unique WSI 抽样；
- 不得把同一 WSI 的多个 pair 拆到不同实验组；
- 每组训练参数保持一致。

目标：

> 评估 ComPO 在低资源条件下的样本效率。

### 6.3 偏好来源消融

建议至少比较：

| 方法 | chosen/rejected 来源 |
|---|---|
| COMP Self-DPO | COMP vs COMP |
| ComPO | COOP vs COMP |

可选增加：

| 方法 | chosen/rejected 来源 |
|---|---|
| COOP Self-DPO | COOP vs COOP |
| Random Pair | 随机指定 chosen/rejected |

其中 Random Pair 只用于验证错误偏好是否会破坏训练，不作为正式方法。

---

## 7. 可选算法增强：Conflict-Aware ComPO

当前 ComPO 对所有通过 margin 的样本等权训练。

可选增强为：

> margin 越大，偏好越可靠，训练权重越高。

定义：

```text
delta_i = abs(score_coop_i - score_comp_i)
```

可采用分段权重：

| Margin | Weight |
|---|---:|
| 0.05–0.15 | 1 |
| 0.15–0.30 | 2 |
| > 0.30 | 3 |

若训练框架不支持 sample weight，可以通过重复高 margin 样本近似实现：

```text
低 margin pair   → 保留 1 次
中 margin pair   → 保留 2 次
高 margin pair   → 保留 3 次
```

该实验为可选项。优先完成标准 ComPO、Self-DPO 和 margin 消融。

---

## 8. 偏好数据统计

每次构造偏好数据后，必须输出以下统计：

```text
num_unique_wsi
num_raw_pairs
num_filtered_pairs
pass_rate
coop_chosen_count
comp_chosen_count
coop_chosen_ratio
comp_chosen_ratio
mean_margin
median_margin
margin_q25
margin_q75
mean_coop_length
mean_comp_length
```

还应分别统计各指标胜率：

```text
coop_bleu1_win_ratio
coop_bleu4_win_ratio
coop_rougel_win_ratio
coop_meteor_win_ratio

comp_bleu1_win_ratio
comp_bleu4_win_ratio
comp_rougel_win_ratio
comp_meteor_win_ratio
```

需要特别检查：

- COMP 是否因为输出更短而获得更高指标；
- chosen 是否与输出长度高度相关；
- COOP/COMP 胜率是否极度失衡；
- 不同 margin 阈值是否改变 chosen 来源分布。

---

## 9. 多任务与泛化实验

### 9.1 Report 主任务

数据：

```text
WSI-Bench Test_report
```

比较：

- Base + COOP；
- Base + COMP；
- Self-DPO + COMP；
- ComPO + COOP；
- ComPO + COMP。

### 9.2 全部题型

数据：

```text
WSI-Bench Test
```

目标：

- 检查 Report DPO 对其他任务的影响；
- 检查是否出现能力退化；
- 报告不同题型的分类或生成指标。

### 9.3 BRCA Subtype

数据：

```text
WSI-Bench Subtype
```

比较：

- Base + COOP；
- Base + COMP；
- ComPO + COOP；
- ComPO + COMP。

该实验作为辅助结果，不应替代 Report 主任务。

---

## 10. 训练前检查清单

### 数据检查

- [ ] 每个标注 ID 都能匹配到特征文件；
- [ ] 特征 shape 符合 WSI-LLaVA 输入要求；
- [ ] 特征 dtype 一致；
- [ ] 不混用 DINOv2 和 GigaPath 特征；
- [ ] train/val/test 无 slide-level 重叠；
- [ ] train/val/test 无 patient-level 重叠；
- [ ] Ground Truth 加载无空值；
- [ ] COOP 与 COMP 使用同一张 WSI。

### 模型检查

- [ ] Base checkpoint 一致；
- [ ] Allocator 在模型加载前正确初始化；
- [ ] COOP 与 COMP 共用同一视觉后端；
- [ ] DPO reference model 与 policy model 初始化一致；
- [ ] LoRA target modules 正确；
- [ ] DPO 后 checkpoint 可被正常重新加载；
- [ ] DPO 前后推理 prompt 完全一致。

### 推理检查

- [ ] 随机种子已记录；
- [ ] temperature 已记录；
- [ ] top-p 已记录；
- [ ] max tokens 已记录；
- [ ] batch size 已记录；
- [ ] 生成失败和空输出已单独保存；
- [ ] 支持断点续跑；
- [ ] 已用 sample ID 自动排重。

---

## 11. 结果文件建议

```text
results/
├── base_eval/
│   ├── base_coop.jsonl
│   ├── base_comp.jsonl
│   └── summary.json
│
├── preference_data/
│   ├── compo/
│   │   ├── coop_outputs.jsonl
│   │   ├── comp_outputs.jsonl
│   │   ├── dpo_train.json
│   │   ├── dpo_train_scored.json
│   │   └── statistics.json
│   │
│   └── comp_self_dpo/
│       ├── comp_seed1.jsonl
│       ├── comp_seed2.jsonl
│       ├── dpo_train.json
│       ├── dpo_train_scored.json
│       └── statistics.json
│
├── checkpoints/
│   ├── compo_dpo/
│   └── comp_self_dpo/
│
├── main_results/
│   ├── compo_comp.jsonl
│   ├── compo_coop.jsonl
│   ├── self_dpo_comp.jsonl
│   └── summary.json
│
└── ablations/
    ├── margin_0.00/
    ├── margin_0.05/
    ├── margin_0.10/
    └── data_scale/
```

---

## 12. 推荐执行顺序

### 第一阶段：流程验证

- [ ] 用 20 条数据跑通 COOP 与 COMP；
- [ ] 检查评分与 chosen/rejected；
- [ ] 用少量 pair 跑通 DPO；
- [ ] 检查 LoRA checkpoint 加载；
- [ ] 检查 DPO 后模型可以正常推理。

### 第二阶段：基线实验

- [ ] Base + COOP；
- [ ] Base + COMP；
- [ ] 保存完整输出；
- [ ] 统计 COOP/COMP 性能差异。

### 第三阶段：偏好数据

- [ ] 生成标准 ComPO pairs；
- [ ] 统计 chosen 来源和 margin；
- [ ] 生成 COMP Self-DPO pairs；
- [ ] 控制两组 pair 数量一致。

### 第四阶段：DPO 主实验

- [ ] 训练 ComPO-DPO；
- [ ] 训练 COMP Self-DPO；
- [ ] 分别使用 COOP 和 COMP 推理；
- [ ] 在 Test_report 上评估。

### 第五阶段：消融

- [ ] margin = 0；
- [ ] margin = 0.05；
- [ ] margin = 0.10；
- [ ] 数据规模曲线；
- [ ] 可选 Conflict-Aware ComPO。

### 第六阶段：扩展评估

- [ ] WSI-Bench Test 全部题型；
- [ ] BRCA Subtype；
- [ ] 可选 HistGen 同域测试。

---

## 13. 最小可发表实验组合

当时间和资源有限时，至少完成：

1. Base + COOP；
2. Base + COMP；
3. COOP/COMP winner 与 margin 统计；
4. 标准 ComPO-DPO；
5. ComPO-DPO + COMP；
6. ComPO-DPO + COOP；
7. COMP Self-DPO；
8. `margin = 0 / 0.05 / 0.10` 消融。

需要形成以下完整论证链：

```text
COOP 与 COMP 产生不同输出
        ↓
Ground Truth 可以自动判定跨路径偏好
        ↓
ComPO 优于未进行 DPO 的 Base
        ↓
ComPO 优于同架构 COMP Self-DPO
        ↓
合理的 margin 过滤能够提高训练信号质量
```

---

## 14. 当前论文边界

本篇论文暂不研究：

- COOP 中错误最早出现在哪个阶段；
- 错误如何从 Scan 传播到 Report；
- 中间文本是否稀释视觉特征；
- 阶段级 reward；
- credit assignment；
- 动态回退；
- reviewer Agent；
- 中间输出压缩；
- 错误恢复机制。

这些问题保留为后续研究：

```text
Understanding and Mitigating Error Propagation
in Sequential Multimodal Agent Systems
```

本篇只可将误差累积描述为可能存在的局限，不应声称 ComPO 已经直接解决阶段级误差传播。

---

## 15. 论文中的方法表述

建议统一使用：

- **COOP**：structured cooperative pathway；
- **COMP**：holistic diagnostic pathway；
- **ComPO**：cross-path preference construction and post-training framework；
- **DPO**：preference-based post-training；
- **核心贡献**：利用异构 Agent 拓扑产生的输出差异构建偏好监督。

不要写成：

- COOP 天然比 COMP 更可靠；
- COMP 仅作为消融对照；
- ComPO 提出了全新的 DPO 数学损失；
- BLEU/ROUGE 提升直接证明误差累积被解决；
- COMP 在推理阶段主动审计并纠正了 COOP。

推荐表述：

> COOP and COMP instantiate structured and holistic diagnostic pathways, respectively. ComPO ranks their outputs according to ground-truth alignment and performs preference-based post-training, regardless of which pathway produces the preferred response.
