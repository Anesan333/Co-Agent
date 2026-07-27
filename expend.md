下面这部分可以直接追加到原实验计划中，作为**新增的单 Agent 消融实验**。

````md
# 新增消融：Single-Agent Multi-Prompt

## 1. 实验目的

验证 RMA 的效果究竟来自：

1. 将病理报告生成拆分为多个阶段；
2. 还是来自多个角色 Agent 的独立上下文与信息传递。

新增一个单 Agent 多阶段基线：

```text
Single-Agent Multi-Prompt，简称 SSA
````

SSA 与 RMA 都执行：

```text
Scan → Analysis → Diagnosis → Report
```

但两者区别为：

| 设置            | SSA     | RMA           |
| ------------- | --------- | -------------- |
| 底层模型          | WSI-LLaVA | WSI-LLaVA      |
| 模型调用次数        | 4         | 4              |
| 阶段数量          | 4         | 4              |
| Agent 数量      | 1         | 4              |
| System Prompt | 统一身份      | 每个 Agent 独立角色  |
| 上下文           | 连续共享      | 每阶段独立          |
| 历史信息          | 保留全部历史    | 只接收上一 Agent 输出 |
| 原始 WSI 特征     | 每阶段输入     | 每阶段输入          |

---

## 2. SSA 实现要求

### 2.1 统一 Agent 身份

SSA 只使用一个统一的 system prompt，例如：

```text
You are a whole-slide pathology assistant. Analyze the WSI through
four sequential stages: screening, microscopic analysis, diagnosis,
and final report generation. Maintain a consistent analysis across
all stages and follow the instruction provided at each turn.
```

不要在不同阶段重新设置：

```text
You are a screening specialist.
You are an analysis specialist.
You are a diagnosis specialist.
```

否则会重新引入角色 Agent 的因素。

---

### 2.2 连续保存完整对话历史

SSA 使用同一个 `messages` 对象：

```python
messages = [
    {
        "role": "system",
        "content": single_agent_system_prompt,
    }
]
```

四个阶段依次追加：

```text
user: Scan prompt
assistant: Scan output

user: Analysis prompt
assistant: Analysis output

user: Diagnosis prompt
assistant: Diagnosis output

user: Report prompt
assistant: Final report
```

每次推理后不重置上下文。

伪代码：

```python
def run_single_agent_multi_prompt(
    model,
    feature,
    prompts,
    generation_config,
):
    messages = [
        {
            "role": "system",
            "content": prompts["system"],
        }
    ]

    outputs = {}

    for stage in ["scan", "analysis", "diagnosis", "report"]:
        messages.append(
            {
                "role": "user",
                "content": prompts[stage],
            }
        )

        output = model.generate(
            feature=feature,
            messages=messages,
            **generation_config,
        )

        outputs[stage] = output

        messages.append(
            {
                "role": "assistant",
                "content": output,
            }
        )

    return {
        "scan_output": outputs["scan"],
        "analysis_output": outputs["analysis"],
        "diagnosis_output": outputs["diagnosis"],
        "final_report": outputs["report"],
    }
```

---

## 3. Prompt 对齐

SSA 的四个阶段任务应尽量与 RMA 保持一致。

### Scan

```text
Examine the WSI feature and describe the tissue type, architecture,
cellularity, stromal pattern, and visible abnormalities.
Do not provide a final diagnosis.
```

### Analysis

```text
Based on the WSI feature and all findings already discussed, provide
a detailed microscopic analysis, including nuclear features,
architectural pattern, mitotic activity, necrosis, desmoplasia,
and tumor-infiltrating lymphocytes.
```

### Diagnosis

```text
Based on the WSI feature and the complete previous analysis, provide
the most likely pathological diagnosis and relevant differential
considerations.
```

### Report

```text
Based on the WSI feature and all previous findings, generate the final
pathology report.
```

注意：

* SSA 使用统一 system prompt；
* 阶段任务通过 user prompt 指定；
* 不应直接复制 RMA 中四个角色的 system prompt；
* Report 阶段的输出格式应与 RMA、HSA 一致。

---

## 4. 调试实验

### 4.1 调试数据

使用现有流程中的相同调试数据：

```text
20 条 debug-train
5 条 debug-test
```

单 Agent 消融不需要重新抽取数据。

### 4.2 调试执行

在 20 条 debug-train 上运行：

```text
Base + SSA
```

检查：

* [ ] 四个阶段均正常执行；
* [ ] 对话历史在阶段之间持续保留；
* [ ] 每阶段仍然输入原始 WSI 特征；
* [ ] Report 阶段输出不为空；
* [ ] 输出文件与 sample ID 正确对应；
* [ ] 上下文长度未超过模型限制；
* [ ] 没有错误地重新初始化 Agent context；
* [ ] 没有错误地切换四个独立 system prompt。

### 4.3 五条调试测试

在原有 5 条 debug-test 上补充运行：

```text
Base + SSA
```

调试阶段比较：

```text
Base + HSA
Base + RMA
Base + SSA
```

此阶段只验证流程，不用于形成论文结论。

---

## 5. 正式推理实验

在与原实验完全相同的 WSI-Bench `Test_report` 208 条上运行：

```text
Base WSI-LLaVA + SSA
```

不得更改：

* Base checkpoint；
* WSI 特征；
* 测试样本；
* 随机种子；
* temperature；
* top-p；
* max tokens；
* 评估脚本。

建议输出：

```text
results/base_eval/
├── base_hsa.jsonl
├── base_rma.jsonl
├── base_samp.jsonl
└── base_workflow_summary.json
```

`base_samp.jsonl` 每条记录建议包含：

```json
{
  "sample_id": "",
  "method": "single_agent_multi_prompt",
  "scan_output": "",
  "analysis_output": "",
  "diagnosis_output": "",
  "final_report": "",
  "ground_truth": "",
  "input_tokens": 0,
  "output_tokens": 0,
  "inference_time": 0.0
}
```

---

## 6. 公平性控制

### 6.1 模型调用次数

```text
RMA：4 次模型调用
SSA：4 次模型调用
```

必须保持一致。

### 6.2 每阶段输出长度

SSA 与 RMA 使用相同的阶段级 `max_new_tokens`：

```yaml
scan_max_new_tokens: 256
analysis_max_new_tokens: 384
diagnosis_max_new_tokens: 192
report_max_new_tokens: 512
```

具体数值以项目当前配置为准，不应为了 SSA 单独扩大输出长度。

### 6.3 生成参数

保持一致：

```yaml
temperature: same
top_p: same
do_sample: same
num_beams: same
seed: same
```

### 6.4 原始视觉信息

RMA 每个 Agent 都接收原始 WSI 特征，因此 SSA 每次阶段调用也应继续传入同一原始特征。

不要只在第一阶段输入视觉特征，然后让后续阶段完全依赖历史文本，否则比较的变量不仅是 Agent 架构，还包括视觉信息可见性。

---

## 7. 评估指标

使用与现有 Report 实验完全一致的指标：

```text
BLEU-1
BLEU-4
ROUGE-L
METEOR
```

新增效率统计：

```text
平均模型调用次数
平均输入 token
平均输出 token
平均推理时间
生成失败率
```

只使用 SSA 的 `final_report` 计算报告生成指标。

---

## 8. 主表中新增一行

在原始 Base 对比表中加入 SSA：

| Model | Workflow | Agents | Context                   | BLEU-1 | BLEU-4 | ROUGE-L | METEOR |
| ----- | -------- | -----: | ------------------------- | -----: | -----: | ------: | -----: |
| Base  | HSA     |      1 | One-shot                  |        |        |         |        |
| Base  | SSA    |      1 | Shared sequential context |        |        |         |        |
| Base  | RMA     |      4 | Isolated agent contexts   |        |        |         |        |

主要比较：

```text
RMA − SSA
SSA − HSA
RMA − HSA
```

对应解释：

* `SSA − HSA`：多阶段分解本身的作用；
* `RMA − SSA`：角色分离和上下文隔离的额外作用；
* `RMA − HSA`：完整多 Agent 工作流与整体式推理的差异。

---

## 9. 结果解释规则

### 情况 A：RMA > SSA

可以说明：

> 在控制推理阶段数和模型调用次数后，角色专门化及上下文隔离带来了额外收益。

但仍不能仅凭该结果声称所有多 Agent 方法都优于单 Agent。

### 情况 B：RMA ≈ SSA

应说明：

> 多阶段任务分解是主要影响因素，而 Agent 角色隔离没有在最终报告指标上带来明显额外收益。

此时 RMA 的价值应更多定位为：

* 模块化；
* 中间状态可观察；
* 提供不同的偏好候选；
* 支持未来阶段级分析。

### 情况 C：SSA > RMA

应说明：

> 连续共享上下文可能比阶段间仅传递上一 Agent 输出更有利于保留完整诊断信息。

不能忽略或隐藏该结果。论文主线仍可转向：

```text
不同推理工作流产生互补输出
→ 利用 RMA–HSA 分歧构建偏好数据
```

---

## 10. 可选的后续 DPO 消融

Base 推理消融完成后，再根据资源决定是否增加：

```text
SSA vs HSA
```

构建偏好数据，并训练：

```text
SSA-DPO
```

届时可比较：

| DPO 方法    | 偏好来源          |
| --------- | ------------- |
| ITPL  | HSA vs HSA  |
| SSA-DPO | SSA vs HSA |
| CTPL     | RMA vs HSA  |

但这一部分不是当前新增单 Agent 消融的必做项。

当前最低要求仅为：

```text
在相同 208 条 Test_report 上比较
Base + HSA
Base + SSA
Base + RMA
```

---

## 11. 单 Agent 消融执行清单

* [ ] 新建统一的 SSA system prompt；
* [ ] 将四阶段 Prompt 改为同一 Agent 的 user instructions；
* [ ] 实现持续共享的 `messages` history；
* [ ] 每个阶段继续输入原始 WSI 特征；
* [ ] 保存四个阶段的输出；
* [ ] 在原有 20 条调试数据上跑通；
* [ ] 在原有 5 条调试测试上检查；
* [ ] 确认调用次数与 RMA 相同；
* [ ] 确认阶段级 token budget 与 RMA 相同；
* [ ] 在完整 208 条 Test_report 上运行；
* [ ] 使用相同评估脚本计算指标；
* [ ] 将 SSA 加入 Base 架构对比表；
* [ ] 统计 token、耗时和失败率；
* [ ] 根据结果决定是否继续做 SSA-DPO。

```
```
