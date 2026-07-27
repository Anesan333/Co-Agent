"""
dpo_config.py — DPO 偏好对构建的超参数。

修改方式: 直接编辑此文件即可，无需改动其他代码。
"""

# 最小复合分数差值。chosen 与 rejected 的复合分差 < 此值则丢弃该对。
DPO_MARGIN_THRESHOLD: float = 0.05

# 各指标在复合分数中的权重（需求和为 1.0）。
# 设为 None 则 dpo_builder 默认等权 {m: 0.25}。
DPO_METRIC_WEIGHTS: dict | None = None
