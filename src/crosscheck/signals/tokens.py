"""Token-level confidence. NaN when the backend returned no logprobs."""

from __future__ import annotations

import math


def token_features(token_logprobs: list[float] | None) -> dict[str, float]:
    if not token_logprobs:
        return {"tok_mean": float("nan"), "tok_min": float("nan")}
    return {"tok_mean": sum(token_logprobs) / len(token_logprobs), "tok_min": min(token_logprobs)}


def token_confidence(tok_mean: float) -> float:
    """exp(mean logprob) = geometric-mean token probability, in [0, 1].

    (SPEC's full version rescales per dataset with calibration-split min/max; no calibration data in the demo.)
    """
    return float("nan") if math.isnan(tok_mean) else math.exp(tok_mean)
