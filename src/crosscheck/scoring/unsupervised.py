"""Unsupervised scorer (SPEC §7): s = 0.5·agree_div + 0.3·self_cons + 0.2·tok_conf.

Weights are fixed in the config before looking at any data. Missing signals (NaN, or token
features switched off) are dropped and the remaining weights renormalized to sum to 1.
The demo score is NOT calibrated (no isotonic step yet), so it is a ranking score, not a probability.
"""

from __future__ import annotations

import math


def score(features: dict, cfg: dict) -> tuple[float, dict[str, float]]:
    """Returns (score, per-signal contribution) where contributions sum to the score."""
    weights = dict(cfg["scoring"]["weights"])
    if not cfg["scoring"].get("use_token_features", False):
        weights.pop("tok_conf", None)
    available = {k: w for k, w in weights.items() if not math.isnan(float(features.get(k, float("nan"))))}
    total_w = sum(available.values())
    if total_w == 0:
        return 0.0, {}
    contrib = {k: (w / total_w) * float(features[k]) for k, w in available.items()}
    return sum(contrib.values()), contrib
