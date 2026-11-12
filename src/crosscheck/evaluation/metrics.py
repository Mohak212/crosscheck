"""Selection metrics + bootstrap confidence intervals."""

from __future__ import annotations

import numpy as np


def bootstrap_ci(values, n_resamples: int = 1000, seed: int = 42, alpha: float = 0.05) -> tuple[float, float, float]:
    """Mean and percentile bootstrap CI over questions."""
    v = np.asarray(values, dtype=float)
    if len(v) == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, len(v), size=(n_resamples, len(v)))].mean(axis=1)
    return float(v.mean()), float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def auroc(scores, labels) -> float:
    """Probability a random correct item scores above a random incorrect one (ties count half)."""
    s, y = np.asarray(scores, dtype=float), np.asarray(labels, dtype=int)
    pos, neg = s[y == 1], s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    greater = (pos[:, None] > neg[None, :]).sum()
    ties = (pos[:, None] == neg[None, :]).sum()
    return float((greater + 0.5 * ties) / (len(pos) * len(neg)))


def mrr(rankings: list[list[str]], correct: list[dict[str, int]], all_wrong_zero: bool = False) -> float:
    rr = []
    for ranking, corr in zip(rankings, correct):
        hits = [i for i, m in enumerate(ranking) if corr.get(m) == 1]
        if hits:
            rr.append(1.0 / (hits[0] + 1))
        elif all_wrong_zero:
            rr.append(0.0)
    return float(np.mean(rr)) if rr else float("nan")
