# yuyu 项目数据集全景分析

> 基于 `data/` 目录当前结构，分析项目现有数据集的任务类型、输入输出格式、Encoder 适配性及 COOP/COMP → DPO 数据流。

---

## 一、目录结构总览

```
data/
├── wsi-bench/                          # WSI-Bench 数据集
│   ├── annotations/                    # 2 个原始标注 (138MB + 1.8MB)
│   │   ├── WSI-Bench-train.json        # 177,173 条训练集
│   │   └── WSI-Bench-open-question.jsonl  # 2,838 条开放测试集
│   ├── questions/                      # 13 个按任务拆分的 JSONL
│   │   ├── Test.jsonl                  # 全部开放测试 (2,838条)
│   │   ├── Report.jsonl                # Report 训练集 (89,088条)
│   │   ├── Subtype.jsonl, Diagnosis.jsonl, ...
│   │   └── Test_report.jsonl           # Report 测试子集 (208条)
│   └── features/gigapath/              # GigaPath 特征, 30 癌种, 527 .pt
│       ├── TCGA-BRCA/ (162), TCGA-LUAD/ (41), ...
│
├── wsi-vqa/                            # WSI-VQA 数据集
│   ├── annotations/                    # 3 个 JSON (train/val/test)
│   │   ├── WsiVQA_train.json (1.2MB)
│   │   ├── WsiVQA_val.json (134KB)
│   │   └── WsiVQA_test.json (121KB, 735条, 86 slides)
│   ├── features/
│   │   ├── raw/                        # 89 .pt (原始 ResNet101 特征)
│   │   ├── conch/                      # 78 .pt (CONCH ViT 特征)
│   │   └── gigapath/                   # 14 .pt (GigaPath 特征)
│   └── slides/                         # 98 .svs (原始切片)
│
├── histgen/                            # HistGen 数据集
│   ├── annotations/
│   │   ├── annotation712_update.json   # v2, 7,690 条 (8.4MB)
│   │   └── annotation.json             # v1 旧版 (28MB)
│   └── features/dinov2/               # DINOv2 特征, 7,690 .pt
│
├── brca-pathclaw/                      # BRCA PathClaw 数据集
│   ├── labels.csv                      # ER / IDC-ILC 分类标签 (28KB)
│   └── features/uni/                   # UNI 特征, 1,131 .pt
│
└── results_data/                       # 保留: 45 个实验输出文件（不移动）
```

---

## 二、各数据集任务类型

### 2.1 WSI-Bench

**来源:** 开源 WSI 病理 VQA 基准数据集，基于 TCGA 30 癌种切片

**规模:** 177,173 train + 2,838 open test

| 任务类型 | Train 数量 | Test 数量 | 问题形式 |
|---------|-----------|----------|---------|
| Morphology | 58,174 | 950 | 选择题 (A/B/C/D) |
| MorDetail | 44,146 | — | 选择题 |
| Conversation | 34,796 | — | 选择题 |
| Diagnosis | 19,306 | — | 选择题 |
| **Report** | **9,748** | **208** | **开放生成** |
| Stage | 6,367 | 191 | 选择题 |
| Prognosis | 1,856 | 48 | 选择题 |
| Subtype | 1,852 | 48 | 选择题 |
| Treatment | 928 | 48 | 选择题 |
| Feature/Caption/Classification/cellular/tissue/Grade | — | 1,187 | 混合 |

**Encoder:** GigaPath → [576, 1024] per slide

**特征覆盖:** 527 个 .pt 覆盖 30 癌种，Test 集 100% 匹配

---

### 2.2 WSI-VQA

**来源:** ECCV 2024 WSI-VQA 论文数据集，**BRCA 乳腺癌专用**

**规模:** Train/Val/Test (test: 735 条问题, 86 个 slide)

| 任务类型 | 问题形式 |
|---------|---------|
| Diagnosis（诊断） | 4 选 1 |
| Tumor size（肿瘤大小） | 4 选 1 |
| Nuclear grade（核分级） | 4 选 1 |
| Histological type（组织学类型） | 4 选 1 |
| Biomarker status（生物标志物状态） | 4 选 1 |

> ⚠️ WSI-VQA **全部为选择题**，无 Report 生成任务。不能直接用于 Report DPO 训练。

**Encoder:** 三种特征并存

| Encoder | 数量 | Shape | 匹配率 |
|---------|------|-------|:---:|
| ResNet101 (raw) | 89 .pt | [2000, 1024] | 81/86 slides |
| CONCH | 78 .pt | [N, 1024] | 78/86 slides |
| GigaPath | 14 .pt | [576, 1024] | 13/86 slides |

---

### 2.3 HistGen

**来源:** 病理报告生成专用数据集（annotation712_update.json）

**规模:** 7,690 条 (5,383 train + 769 val + 1,538 test)

| 任务类型 | 问题形式 |
|---------|---------|
| **Report 生成** | 端到端病理报告（~200-500 词英文段落） |

**Encoder:** DINOv2 → [12781, 1024] per slide

**特征覆盖:** 7,690/7,690 标注与特征 100% 精确匹配（`id` ↔ `{id}.pt`）

> ✅ 这是 COOP/COMP → DPO 的**核心数据集**，全部为 Report 生成任务。

---

### 2.4 BRCA PathClaw

**来源:** 外部 BRCA 分类数据集

**规模:** 1,131 slides

| 任务类型 | 问题形式 |
|---------|---------|
| ER 状态 | ER+ / ER- 二分类 |
| IDC vs ILC | 组织学类型二分类 |

**Encoder:** UNI → [12433, 1024] per slide

> ⚠️ 推理后端是 **AgentMLP**（非 LLM），不属于 COOP/COMP WSI-LLaVA 评测范围。

---

## 三、输入输出格式

### 3.1 WSI-LLaVA Pipeline 统一接口

```
输入:
  - prompt:  纯文本问题（generate_response 内部自动拼接 <image> token）
  - image:   .pt 特征文件 → load_pt_image() → Allocator → [N, 1024] tensor

输出:
  - 生成的文本答案字符串
```

### 3.2 各数据集适配方式

#### WSI-Bench Train (`WSI-Bench-train.json`)

```json
{
  "id": "Report_TCGA-HD-A4C1-01Z-00-DX1.AAE02372-...-1",
  "image": "TCGA-HNSC/TCGA-HD-A4C1-01Z-00-DX1.AAE02372-...pt",
  "conversations": [
    {"from": "human", "value": "<image>\nWhat morphological features..."},
    {"from": "gpt", "value": "Microscopic observation of the pathology slide..."}
  ]
}
```

**适配:** `conversations[0].value`（去 `<image>` 前缀）→ prompt; `conversations[1].value` → GT

#### WSI-Bench Test (`WSI-Bench-open-question.jsonl`)

```json
{
  "question_id": "Subtype_TCGA-BH-A18U-...-1_1",
  "image": "TCGA-BRCA/TCGA-BH-A18U-...pt",
  "question": "Given the immunohistochemical results showing...",
  "T-answer": "The molecular subtype is Luminal B.",
  "metadata": "Subtype"
}
```

**适配:** `question` → prompt; `T-answer` → GT; `image.split("/")[-1]` ↔ `feat_index`

#### WSI-Bench Questions (JSONL, 12 个分任务文件)

```json
{
  "question_id": "Subtype_TCGA-PG-A5BC-...-1",
  "prompt": "Based on the IHC results showing ER negative...",
  "answer": "The molecular subtype is CN_HIGH.",
  "image": "TCGA-UCEC/TCGA-PG-A5BC-...pt",
  "task": "Subtype"                      // 仅 Test.jsonl 有此字段
}
```

**适配:** `prompt` → prompt; `answer` → GT

#### WSI-VQA (`WsiVQA_test.json`)

```json
{
  "Id": "TCGA-LD-A74U",
  "Question": "what is the patient's diagnosis?",
  "Choice": ["ductal carcinoma in situ", "invasive ductal carcinoma",
             "invasive lobular carcinoma", "metastatic carcinoma"],
  "Answer": "invasive lobular carcinoma"
}
```

**适配:** 需手动拼接 prompt → `Question + "\nOptions:\n  A) ... B) ...\nAnswer with just the letter."`; `Answer` → GT; `Id` 前缀 ↔ `.pt` 文件名前缀匹配

#### HistGen (`annotation712_update.json`)

```json
{
  "id": "TCGA-A7-A6VW-01Z-00-DX1.1BC4790C-DB45-4A3D-9C97-92C92C03FF60",
  "report": "The report indicates that the left axillary sentinel node biopsy...",
  "image_path": ["/storage/Pathology/wsi-report/wsi/TCGA-A7-A6VW-...pt"],
  "split": "train"
}
```

**适配:** 固定 prompt → `"Provide a pathology report based on this whole-slide image."`; `report` → GT; `id` ↔ `{id}.pt` 精确匹配

---

## 四、Encoder 特征与 Pipeline 适配性

### 4.1 WSI-LLaVA Allocator 要求

```python
Allocator(
    num_experts=32, top_k=1, expert_capacity=64,
    patchs_num=2048,            # 最大 patch 数
    input_dim=1024,             # 输入特征维度
    expert_ratio=0.25,
)
# 期望输入: [B, N, 1024]
# 输出:      [B, k, 1024]  (k ≤ 2048, 由 Allocator 选择的 salient patches)
```

### 4.2 各 Encoder 适配状态

| Encoder | 特征 Shape | input_dim=1024? | N ≤ 2048? | 适配状态 | 说明 |
|---------|-----------|:---:|:---:|:---:|------|
| **GigaPath** | [576, 1024] | ✅ | ✅ | 🟢 完美适配 | WSI-LLaVA 训练和推理的原生特征格式 |
| **DINOv2** | [12,781, 1024] | ✅ | ❌ | 🟡 需自动截断 | `load_pt_image` → Allocator 会自动从 12781 中选 2048 个 salient patches |
| **UNI** | [12,433, 1024] | ✅ | ❌ | 🟡 需自动截断 | 同上，但 PathClaw 走 MLP 不经过 Allocator |
| **CONCH** | [177, 1024] | ✅ | ✅ | 🟢 可适配 | N 小，当前 pipeline 未使用 CONCH 特征做推理 |
| **WSI-VQA raw** | [2,000, 1024] | ✅ | ✅ | 🟢 边缘适配 | 2000 ≤ 2048，刚好不超；但用于 WSI-VQA native 模型 |

### 4.3 ⚠️ 关键问题：DINOv2 vs GigaPath 特征空间不匹配

你当前 `run_histgen_dpo_v2.py` 使用 **DINOv2 特征**（tile-level, 12,781 patches）输入 WSI-LLaVA。但 WSI-LLaVA 原本使用 **GigaPath 特征**（slide-level, 576 tokens，已由 LongNet slide encoder 聚合）训练和推理。

| 维度 | GigaPath (WSI-LLaVA 原生) | DINOv2 (HistGen 当前) |
|------|--------------------------|----------------------|
| 粒度 | Slide-level (576 tokens) | Tile-level (12,781 patches) |
| 预处理 | ViT tile + LongNet slide aggregation | 仅 ViT tile, 无 slide aggregation |
| 语义 | 全局上下文聚合 | 局部 patch 特征 |
| 分布 | 与 WSI-LLaVA 训练一致 | 分布偏移 |

Allocator 可以物理截断到 2048 个 patch，但 **特征空间语义不同** 可能导致推理质量下降。

**建议处理方案:**

| 方案 | 操作 | 优点 | 缺点 |
|------|------|------|------|
| **A** | 用 GigaPath 重新提取 HistGen 的 SVS → [576, 1024] | 与 WSI-LLaVA 训练分布完全一致 | 需要原始 SVS 文件 + 提取时间 |
| **B** | 确认当前 DINOv2 效果可接受后继续使用 | 无需额外工作 | 推理质量可能非最优 |
| **C** | 对比实验：同一个 slide 分别用 DINOv2 和 GigaPath 特征推理，评估指标差异 | 数据驱动决策 | 需要同时有两种特征 |

---

## 五、数据集完整性

| 数据集 | 原始论文规模 | yuyu 内现状 | 完整度 |
|--------|-----------|-----------|:---:|
| **WSI-Bench** | 177K train + 2.8K open test + 选择题 test | train 全量, open test 全量, 12 个分任务 JSONL | 🟢 完整 |
| **WSI-VQA** | 735 test 问题 (86 slides) | 标注 3 文件全量, SVS 98 片, raw .pt 89, CONCH .pt 78 | 🟢 基本完整 |
| **HistGen** | 7,690 (5383+769+1538) | 标注全量, DINOv2 特征 100% 匹配 | 🟢 完整 |
| **BRCA PathClaw** | UNI 特征 + labels | 1,131 UNI .pt + labels.csv | 🟢 完整 |

**WSI-VQA 特征缺失明细:**

| 特征类型 | 匹配数 | 总数 | 缺失 |
|---------|:---:|:---:|:---:|
| ResNet101 (raw) | 81/86 | 89 .pt | 5 slides 无特征 |
| CONCH | 78/86 | 78 .pt | 8 slides 无特征 |
| GigaPath | 13/86 | 14 .pt | 73 slides 无特征（仅提取了 test 子集） |

---

## 六、COOP/COMP → DPO 完整数据流

```
┌─────────────────────────────────────────────────────────────┐
│                    DPO 训练阶段                                │
├─────────────────────────────────────────────────────────────┤
│                                                              │
│  HistGen (7,690条 Report)                                    │
│  data/histgen/annotations/annotation712_update.json          │
│  data/histgen/features/dinov2/*.pt                           │
│       │                                                      │
│       ├─ DINOv2 .pt [12781, 1024]                           │
│       │     │                                                │
│       │     └─ Allocator(patchs_num=2048) 自动截断           │
│       │           │                                          │
│       │           ├── COOP (4-agent pipeline)                │
│       │           │     scan → analysis → diagnosis → report │
│       │           │     → output_A (注意: 存在误差累积)      │
│       │           │                                          │
│       │           └── COMP (single agent, 主力)              │
│       │                 端到端病理报告生成                     │
│       │                 → output_B (实际效果优于 COOP)        │
│       │                 │                                    │
│       │                 ├─ BLEU-1/4, ROUGE-L, METEOR vs GT  │
│       │                 ├─ Min-Max 归一化 → 加权复合分       │
│       │                 ├─ margin ≥ 0.05 过滤                │
│       │                 └─ 高分→chosen, 低分→rejected        │
│       │                                                      │
│       └─ → ms-swift DPO 格式                                 │
│           → LoRA 微调 WSI-LLaVA                              │
│           → checkpoints 输出                                 │
│                                                              │
└─────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────┐
│                    评测验证阶段                                │
├─────────────────────────────────────────────────────────────┤
│                                                              │
│  WSI-Bench Report 测试 (208条)                                │
│  data/wsi-bench/questions/Test_report.jsonl                  │
│  data/wsi-bench/features/gigapath/ (527 .pt)                │
│       │                                                      │
│       ├─ GigaPath [576, 1024] → Allocator → ✅ 原生适配     │
│       │                                                      │
│       ├── Base Model 推理 → base_predictions.jsonl           │
│       └── DPO LoRA 推理  → dpo_predictions.jsonl            │
│              │                                               │
│              └── BLEU/ROUGE-L/METEOR/ACC 对比               │
│                  → base_vs_dpo_comparison.json               │
│                                                              │
│  扩展评测 (可选):                                             │
│  ├── WSI-Bench Test.jsonl (2,838条, 多任务)                  │
│  └── WSI-VQA test (735条, 选择题, 不适合 Report DPO 评测)    │
│                                                              │
└─────────────────────────────────────────────────────────────┘
```

---

## 七、关键路径速查

```bash
# 数据集标注
data/wsi-bench/annotations/WSI-Bench-train.json          # WSI-Bench 训练
data/wsi-bench/annotations/WSI-Bench-open-question.jsonl  # WSI-Bench 开放测试
data/wsi-bench/questions/Report.jsonl                     # Report 训练 (89K)
data/wsi-bench/questions/Test_report.jsonl                # Report 测试 (208)
data/wsi-bench/questions/Test.jsonl                       # 全任务测试 (2838)
data/wsi-vqa/annotations/WsiVQA_test.json                 # WSI-VQA 测试
data/histgen/annotations/annotation712_update.json        # HistGen v2 (DPO 用)

# 特征文件
data/wsi-bench/features/gigapath/                         # GigaPath [576,1024] ×527
data/histgen/features/dinov2/                             # DINOv2 [12781,1024] ×7690
data/wsi-vqa/features/raw/                                # ResNet101 [2000,1024] ×89
data/wsi-vqa/features/conch/                              # CONCH [N,1024] ×78
data/wsi-vqa/features/gigapath/                           # GigaPath [576,1024] ×14
data/brca-pathclaw/features/uni/                          # UNI [12433,1024] ×1131

# 推理后端
checkpoints/wsi-llava-model/                               # WSI-LLaVA 主模型
checkpoints/model_best.pth                                 # WSI-VQA native 模型
lib/LLaVA/                                                # LLaVA 推理库
```

---

## 八、待确认 / 待处理事项

1. **DINOv2 vs GigaPath 特征空间不匹配** — 见 4.3 节，建议方案 A 或先做对比实验
2. **CONCH 权重未在 yuyu 内** — `/workspace/zhuo/conchv1_5/pytorch_model_vision.bin` (1.2 GB)，如需使用 CONCH 特征提取需拷贝
3. **WSI-VQA GigaPath 特征仅 14/86 slides** — 如需用 GigaPath 统一评测 WSI-VQA，需扩大提取
4. **BRCA PathClaw 使用 MLP 而非 LLM** — 不在当前 COOP/COMP WSI-LLaVA 评测范围内，属于独立子项目
