# src/evaluation/ — evaluation metrics, scorers, and evaluation runner
#
# 推荐导入方式:
#   from src.evaluation.metrics import compute_bleu1, compute_bleu4, compute_rouge_l, compute_meteor, compute_accuracy
#   from src.evaluation.runner import evaluate_system_outputs, print_results, save_results
#
# 向后兼容（仍可用但推荐用上述方式）:
#   from src.evaluation.evaluator import compute_bleu1, ...
