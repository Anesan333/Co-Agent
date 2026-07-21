"""
metrics.py — 纯指标计算函数（无 IO、无评估流程）。

提供: BLEU-1, BLEU-4, ROUGE-L, METEOR, Accuracy,
      以及 normalize_text / tokenize 辅助函数。
"""

import re
from typing import List, Tuple, Optional

import nltk
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from rouge_score import rouge_scorer

try:
    from nltk.translate.meteor_score import meteor_score
    _HAS_METEOR = True
except ImportError:
    _HAS_METEOR = False


def normalize_text(text: str) -> str:
    """归一化文本：小写、去多余空白、去标点."""
    text = text.lower().strip()
    text = re.sub(r'[^\w\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text)
    return text


def tokenize(text: str) -> List[str]:
    """分词."""
    return normalize_text(text).split()


def compute_bleu(reference: str, candidate: str, weights: Tuple[float, ...]) -> float:
    """计算 BLEU-n 分数."""
    ref_tokens = [tokenize(reference)]
    cand_tokens = tokenize(candidate)
    if not cand_tokens:
        return 0.0
    smooth = SmoothingFunction().method1
    return sentence_bleu(ref_tokens, cand_tokens, weights=weights, smoothing_function=smooth)


def compute_bleu1(reference: str, candidate: str) -> float:
    return compute_bleu(reference, candidate, (1.0, 0, 0, 0))


def compute_bleu4(reference: str, candidate: str) -> float:
    return compute_bleu(reference, candidate, (0.25, 0.25, 0.25, 0.25))


def compute_rouge_l(reference: str, candidate: str) -> float:
    """计算 ROUGE-L F1 分数."""
    scorer = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=True)
    scores = scorer.score(reference, candidate)
    return scores['rougeL'].fmeasure


def compute_meteor(reference: str, candidate: str) -> float:
    """计算 METEOR 分数."""
    if not _HAS_METEOR:
        return 0.0
    ref_tokens = tokenize(reference)
    cand_tokens = tokenize(candidate)
    if not ref_tokens or not cand_tokens:
        return 0.0
    return meteor_score([ref_tokens], cand_tokens)


def _extract_choice_letter(text: str) -> Optional[str]:
    """从文本中提取选择题答案字母."""
    text = text.strip()
    if len(text) == 1 and text.upper() in "ABCDE":
        return text.upper()
    m = re.match(r'^([A-E])[\)\.\s]', text)
    if m:
        return m.group(1).upper()
    m = re.search(r'(?:answer|option|choice)\s*(?:is|:)?\s*([A-E])\b', text, re.IGNORECASE)
    if m:
        return m.group(1).upper()
    return None


def compute_accuracy(reference: str, candidate: str, task_type: str = "open") -> float:
    """
    计算准确率。
    - choice 类型：比较选项字母 (A/B/C/D)
    - open 类型：基于关键词重叠的软匹配
    """
    is_choice = task_type == "choice" or (
        "\nA)" in reference or "\nA." in reference or reference.strip() in "ABCD"
    )

    if is_choice:
        ref_letter = _extract_choice_letter(reference)
        cand_letter = _extract_choice_letter(candidate)
        if ref_letter and cand_letter:
            return 1.0 if ref_letter == cand_letter else 0.0
        return 1.0 if normalize_text(reference) == normalize_text(candidate) else 0.0

    rouge = compute_rouge_l(reference, candidate)
    return 1.0 if rouge >= 0.35 else 0.0
