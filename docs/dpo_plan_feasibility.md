# 方案 A vs B 可行性评估

## 方案 A: 用 GigaPath 重新提取 HistGen 特征

### 目标

用 GigaPath（tile encoder + LongNet slide encoder）重新提取 HistGen 全部 7,690 张 WSI 的特征，输出 `[576, 1024]` 格式，消除当前 DINOv2 特征与 WSI-LLaVA 之间的特征空间不匹配。

### 前置条件

| 条件 | 状态 |
|------|:---:|
| HistGen 标注文件 | ✅ `data/histgen/annotations/annotation712_update.json` |
| SVS 原始切片文件 | ❌ **不存在** |
| GigaPath tile encoder 模型 | ✅ `hf_hub:prov-gigapath/prov-gigapath`（timm 自动下载） |
| GigaPath slide encoder 模型 | ✅ `gigapath.slide_encoder`（需 pip install gigapath） |
| 特征提取脚本 | ✅ `scripts/extract_gigapath_features.py` |

### 关键阻塞

HistGen 标注中的 `image_path` 字段指向 `/storage/Pathology/wsi-report/wsi/`，该路径在当前环境**不可访问**。yuyu 目录内的 98 个 SVS 文件属于 WSI-VQA（BRCA 专用），与 HistGen 的 7,690 个 TCGA 切片**不重叠**。

> **SVS 文件来源待确认：** 需要找到 HistGen 原始 SVS 的存储位置或下载渠道，否则方案 A 无法启动。

### 资源估算（假设 SVS 可获取）

| 阶段 | 耗时 | 说明 |
|------|------|------|
| SVS → tile 提取 | ~15s/slide | 256×256 @20x, max 5000 tiles |
| Tile encoder | ~10s/slide | ViT-g, batch_size=64, float16 |
| Slide encoder | ~5s/slide | LongNet, 1536→768, global_pool |
| **单 slide 总计** | **~30s** | 来自 `extract_gigapath_features.py` 的 estimated time |
| **7,690 slides 总计** | **~64 GPU 小时** | ≈ 2.7 天单卡 |
| 磁盘占用 | ~23 GB | 7,690 × 3MB（576×1024×4 bytes float32） |

**DPO 推理阶段:** 7,690 条 × ~37s/条 ≈ **79 GPU 小时**（≈ 3.3 天单卡）

| 项目 | 时间 | 磁盘 |
|------|------|------|
| 特征提取 | ~64 GPU 小时 (2.7 天) | 23 GB |
| COOP+COMP 推理 | ~79 GPU 小时 (3.3 天) | < 50 MB (JSONL) |
| DPO 对构建 | < 1 分钟 (CPU) | ~20 MB (JSON) |
| **总计** | **~143 GPU 小时 (≈ 6 天单卡)** | **~23 GB** |

预期 DPO pairs: 7,690 × 83% pass rate ≈ **6,380 对**

---

## 方案 B: 用 WSI-Bench Report 训练集构建 DPO 数据

### 目标

使用 WSI-Bench train.json 中的 Report 任务（9,748 条）替代 HistGen，用已有 GigaPath 特征直接跑 COOP+COMP → DPO。

### 前置条件

| 条件 | 状态 |
|------|:---:|
| WSI-Bench Report 标注 | ✅ 9,748 条（`WSI-Bench-train.json` 中 `id.startswith("Report")`） |
| GigaPath 特征文件 | ⚠️ 仅 **527** 个 slide 有特征 |
| Report slide ↔ 特征匹配 | ❌ **319/9,748 (3.3%)** |

### 关键阻塞

WSI-Bench-train.json 的 9,748 条 Report 对应 9,748 个唯一 slide（每个 slide 1 条 Report），但我们只有 527 个 GigaPath 特征文件，匹配率仅 **3.3%**。

```text
WSI-Bench train 中的 Report slide 总数:   9,748
现有 GigaPath 特征 slide:                    527
交集 (可用 Report slide):                    319  ← 仅 3.3%
```

**根本原因：** `data/wsi-bench/features/gigapath/` 的 527 个 .pt 是之前从 TCGA 子集提取的，远不能覆盖 WSI-Bench 原始论文涉及的 9,836 个唯一 slide。

### 如果用现有 319 条强行做 DPO

| 项目 | 数值 |
|------|------|
| 可用 Report 条数 | 319 |
| COOP 推理 | ~1.8 小时 |
| COMP 推理 | ~1.5 小时 |
| DPO pairs (83% pass) | **~260 对** |
| 磁盘占用 | 几乎为零（特征已存在） |

> ⚠️ **260 对不足以支撑有效的 DPO 训练。** 对比：当前 HistGen DINOv2 DPO 已有 413 对（仅 500 条推理），v2 全量预期 ~6,380 对。

### 如果扩展到足够数据量

要获得与方案 A 同等规模的 DPO 数据（~6,000 对），需要补充 **约 7,200 个 slide 的 GigaPath 特征**。

| 项目 | 时间 | 磁盘 |
|------|------|------|
| GigaPath 提取 7,200 slides | ~60 GPU 小时 | ~22 GB |
| COOP+COMP 推理 7,500 条 | ~77 GPU 小时 | < 50 MB |
| **总计** | **~137 GPU 小时 (≈ 5.7 天)** | **~22 GB** |

---

## 方案对比总结

| 维度 | 方案 A (GigaPath 提 HistGen) | 方案 B (GigaPath 提 WSI-Bench Report) |
|------|------|------|
| **核心阻塞** | ❌ SVS 文件缺失 | ❌ 现有特征仅覆盖 3.3% |
| **需要补充的资源** | 7,690 个 SVS 原始切片 | 7,200+ 个 slide 的 GigaPath 特征 |
| **特征提取时间** | ~64 GPU 小时 | ~60 GPU 小时 |
| **推理时间** | ~79 GPU 小时 | ~77 GPU 小时 |
| **总时间** | ~143 GPU 小时 (6 天单卡) | ~137 GPU 小时 (5.7 天单卡) |
| **特征与 WSI-LLaVA 对齐** | ✅ 原生 GigaPath [576,1024] | ✅ 原生 GigaPath [576,1024] |
| **GT 质量** | 专业病理报告段落 | 专业病理报告段落 |
| **DPO pairs 预期** | ~6,380 对 | ~6,200 对 |
| **可操作性** | ⚠️ 需先找到 SVS 源 | ⚠️ 需先补充 GigaPath 特征 |

---

## 推荐方案

### 短期（立即可行）

**保持当前 HistGen DINOv2 方案，继续扩大 DPO 数据规模。**

当前 `run_histgen_dpo_v2_auto.py` 已产出 413 对（500 条推理），全量 7,690 条预期 ~6,380 对。DINOv2 特征空间不匹配的问题可通过以下方式评估：

1. **对比实验：** 挑选 10 个既有 GigaPath 又有 DINOv2 特征的 slide，分别跑 COOP+COMP，对比 BLEU/ROUGE-L 差异
2. 如果差异 < 5%，DINOv2 方案可接受，直接扩展至全量
3. 如果差异大，再考虑投入资源做方案 A 或 B

### 中期（解决阻塞后）

**优先方案 A > 方案 B**，理由：

- HistGen 标注天然适合 DPO（每条一个 GT report，7,690 规模适中）
- WSI-Bench Report train 每个 slide 只有 1 条 Report，利用率低
- 方案 B 需要先找到额外 7,200+ SVS 提取 GigaPath，与方案 A 工作量相当

### 执行步骤

```
1. 确认 HistGen SVS 来源
   ├── 联系数据提供方获取 SVS 访问权限
   ├── 或从 TCGA 公开数据库按 slide ID 下载
   └── 或在 /workspace 其他目录下搜索: find /workspace -name "TCGA-*.svs"

2. SVS 就绪后:
   ├── 运行 scripts/extract_gigapath_features.py --svs-dir <histgen_svs> --output-dir data/histgen/features/gigapath
   ├── 更新 run_histgen_dpo_v2.py 的 HISTGEN_FEAT 指向新路径
   └── 运行全量推理 + DPO 构建

3. 短期替代 (无需 SVS):
   └── 继续 run_histgen_dpo_v2_auto.py --target 6000 用 DINOv2 特征扩大规模
```
