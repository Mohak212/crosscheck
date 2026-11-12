"""Assemble the per-candidate feature rows (candidate = one model's main answer)."""

from __future__ import annotations

import math

from .agreement import agree_div, agree_raw, eff_votes
from .tokens import token_confidence, token_features


def build_features(models: list[str], clusters: dict[str, int], self_cons: dict[str, float],
                   token_logprobs: dict[str, list[float] | None], n_tokens: dict[str, int],
                   phi_p: dict) -> dict[str, dict]:
    members: dict[int, list[str]] = {}
    for m in models:
        members.setdefault(clusters[m], []).append(m)

    rows = {}
    for m in models:
        c = members[clusters[m]]
        tok = token_features(token_logprobs.get(m))
        sc_vals = [self_cons[x] for x in c if not math.isnan(self_cons[x])]
        rows[m] = {
            "cluster": clusters[m],
            "cluster_size": len(c),
            "agree_raw": agree_raw(m, c, models),
            "agree_div": agree_div(m, c, models, phi_p),
            "eff_votes": eff_votes(c, models, phi_p),
            "self_cons": self_cons[m],
            "cluster_self_cons": sum(sc_vals) / len(sc_vals) if sc_vals else float("nan"),
            **tok,
            "tok_conf": token_confidence(tok["tok_mean"]),
            "len_tokens": n_tokens.get(m, 0),
            "n_clusters": len(members),
        }
    return rows
