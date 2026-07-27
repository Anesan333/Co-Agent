# 目标 1,500-2,000 DPO Pairs 替代方案

> 基于实测数据：pass rate 82.6%（500条→413对），RMA+HSA 推理速度 ~37s/条

---

## 方案总览

| # | 方案 | 数据源 | Encoder | 可用条数 | 预期pairs | 需推理 | GPU小时 |
|---|------|--------|---------|---------|----------|:---:|:---:|
| **A** | HistGen DINOv2 续跑 | HistGen | DINOv2 | 7,690 | 1,540 (1.5K) | 1,365 条 | **~14h** |
| | | | | | 2,041 (2.0K) | 1,971 条 | **~20h** |
| **C** | WSI-Bench Report+Conv | WSI-Bench | GigaPath | 1,455 | ~1,200 | 1,455 条 | **~15h** |
| **E** | 混合方案 | WSI-Bench + HistGen | GigaPath + DINOv2 | 1,455+~400 | ~1,530 | 1,855 条 | **~19h** |

---

## 方案 A：HistGen DINOv2 续跑（已有 pipeline）

**思路：** 保持当前 `run_histgen_dpo_v2_auto.py`，从已有 500 条（413 对）继续扩量到目标。

```
已有: 500 条 → 413 对 (已跑完, 在 results/histgen_dpo_v2/)
目标 1,500 对: 还需 1,365 条 → ~14 GPU 小时
目标 2,000 对: 还需 1,971 条 → ~20 GPU 小时
```

**优点：**
- 已有成熟脚本，一键执行：`python scripts/run_histgen_dpo_v2_auto.py --target 2000 --resume`
- 自动排重，自动合并，自动标准化
- GT 是完整病理报告（mean 115 词），质量高

**缺点：**
- DINOv2 特征与 WSI-LLaVA 的 GigaPath 训练分布存在差异
- 需实际评估差异大小（建议先做 10-slide 对比实验）

---

## 方案 C：WSI-Bench GigaPath 路径（特征原生对齐）

**思路：** 利用已有 527 个 GigaPath 特征 slide，用 WSI-Bench 中的开放生成类问题跑 RMA+HSA。

```text
数据组成:
  Report 问题:       319 条 (每个 slide 1条, GT 99 词)
  Conversation 问题: 1,136 条 (每个 slide 3-4条, GT 59 词)
  ─────────────────
  合计:             1,455 条 → ~1,200 DPO pairs

推理时间: 1,455 × 37s / 3600 ≈ 15 GPU 小时
```

**Conversation 问题示例：**
> "Based on your examination of the slide, what is the histological classification of the tumor?"
> → Answer: "The histological classification of the tumor is adenocarcinoma. This classification is informed by the presence of glandular structures with moderately..."

**优点：**
- **GigaPath 原生特征**，与 WSI-LLaVA 训练分布完全一致
- 不需要额外特征提取，直接用 `data/wsi-bench/features/gigapath/`
- 不需要补量——1,455 条 ≈ 1,200 对，接近 1,500 目标

**缺点：**
- Conversation 问题不是纯 Report 生成，answer 较短（median 58 vs Report 98 词）
- 需新写加载脚本（适配 WSI-Bench-train.json 的 conversations 格式）
- 1,200 对略低于 1,500，如 margin 放宽至 0.03 可接近 1,300
- 混合问题类型（Report + Conversation）训练在同一 DPO 数据集中，可能稀释 Report 效果

**需新写的脚本：**
```python
# 核心逻辑 (~80行)
# 1. 从 WSI-Bench-train.json 筛选 Report + Conversation 项
# 2. 匹配 data/wsi-bench/features/gigapath/ 中的 .pt 文件
# 3. 提取 human prompt + gpt answer → 适配 RMA/HSA 接口
# 4. 运行推理 → DPO 构建
```

---

## 方案 E：混合方案（GigaPath 为主 + DINOv2 补量）

**思路：** 先用 WSI-Bench GigaPath（方案 C）产出 ~1,200 对，再用 HistGen DINOv2 补齐到目标。

```text
Phase 1: WSI-Bench GigaPath (Report + Conversation)
  → 1,455 条 → ~1,200 pairs → ~15 GPU 小时

Phase 2: HistGen DINOv2 补量 (~300 pairs)
  → ~360 条 → ~4 GPU 小时

合计: ~1,500 pairs, ~19 GPU 小时
```

**优点：**
- 大部分训练数据（80%）用 GigaPath 原生特征
- 达到 1,500 目标，无需担心方案 C 单独不够

**缺点：**
- 两种特征混在同一个 DPO 训练集中
- 运维复杂度略高（两个数据源）

---

## 推荐决策

```
是否需要 Report-only 的纯净数据?
  ├─ 是 → 方案 A (HistGen DINOv2, 20h)
  │        优势: 全部是 Report, GT 质量高
  │        风险: DINOv2 特征不匹配 (建议先做10-slide对比验证)
  │
  └─ 否 → 方案 C (WSI-Bench GigaPath, 15h)
           优势: GigaPath 原生特征, 零特征提取
           劣势: Conversation 答案较短, 1,200 对略不足

稳妥路径:
  1. 先跑方案 C (零风险, GigaPath 原生, 不依赖 SVS)
  2. 如果 1,200 对够用就结束
  3. 如果不够, 再用方案 A 补 300-800 对
```

### 如果选方案 C，具体执行步骤

```bash
# 1. 新建脚本 scripts/run_wsibench_dpo.py
#    - 从 WSI-Bench-train.json 提取 Report + Conversation
#    - 匹配 GigaPath 特征
#    - 适配 conversations 格式 → RMA/HSA prompt
#    - 复用现有 TopologyPreferenceBuilder → DPO 构建

# 2. 运行
python scripts/run_wsibench_dpo.py --max-samples 1455

# 3. 查看结果
ls results/wsibench_dpo/dpo_train.json
```

### 如果选方案 A，直接执行

```bash
python scripts/run_histgen_dpo_v2_auto.py --target 2000 --resume
```
