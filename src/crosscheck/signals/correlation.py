"""Pairwise model failure correlation phi (SPEC §6.2).

Demo: `phi: zero` in the config → phi⁺ = 0 for every pair (no calibration split yet).
`failure_phi` is the real computation, used once calibration labels exist.
"""

from __future__ import annotations

import numpy as np


def failure_phi(correct: dict[str, list[int]]) -> dict[str, dict[str, float]]:
    """phi_ij = Pearson correlation of the failure vectors f = 1 - correct over the same questions."""
    models = list(correct)
    fails = {m: 1 - np.asarray(correct[m], dtype=float) for m in models}
    out: dict[str, dict[str, float]] = {m: {} for m in models}
    for i in models:
        for j in models:
            if i == j:
                continue
            a, b = fails[i], fails[j]
            out[i][j] = 0.0 if a.std() == 0 or b.std() == 0 else float(np.corrcoef(a, b)[0, 1])
    return out


def phi_plus(models: list[str], cfg: dict) -> dict[str, dict[str, float]]:
    """phi⁺_ij = max(phi_ij, 0) for the models in play."""
    if cfg.get("phi", "zero") == "zero":
        return {i: {j: 0.0 for j in models if j != i} for i in models}
    raise NotImplementedError("Loading saved phi from the calibration split comes with the full experiments.")
