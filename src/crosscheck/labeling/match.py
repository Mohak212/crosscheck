"""Automatic correctness matching (SPEC §5 steps 1–2)."""

from __future__ import annotations

from collections import Counter

from ..data.normalize import extract_number, normalize_answer


def token_f1(pred: str, gold: str) -> float:
    p, g = normalize_answer(pred).split(), normalize_answer(gold).split()
    if not p or not g:
        return float(p == g)
    common = sum((Counter(p) & Counter(g)).values())
    if common == 0:
        return 0.0
    precision, recall = common / len(p), common / len(g)
    return 2 * precision * recall / (precision + recall)


def short_answer_match(pred: str, golds: list[str], f1_threshold: float = 0.8) -> bool:
    """Exact match, OR token-F1 ≥ 0.8, OR a gold alias appears as a whole phrase in the answer."""
    npred = normalize_answer(pred)
    if not npred:
        return False
    padded = f" {npred} "
    for gold in golds:
        ng = normalize_answer(gold)
        if not ng:
            continue
        if npred == ng or token_f1(pred, gold) >= f1_threshold or f" {ng} " in padded:
            return True
    return False


def numeric_match(pred: str, gold: str, tol: float = 1e-6) -> bool:
    p, g = extract_number(pred), extract_number(gold)
    return p is not None and g is not None and abs(p - g) <= tol
