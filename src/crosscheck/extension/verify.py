"""Claim verification against the other models' answers (SPEC §11.2).

Each other model j votes support / contradict / neutral on claim c (NLI, premise = j's answer),
votes are weighted by diversity w_ij = 1 - phi⁺_ij, and the claim is labelled
contradicted (red) / supported (green) / unverified (yellow).
"""

from __future__ import annotations

from ..cache import DiskCache
from ..data.normalize import extract_number
from ..grouping.nli import NLIStats, nli_probs


def _label(support: float, contra: float, cfg: dict) -> str:
    ext = cfg["extension"]
    if contra > support and contra >= ext["contra_threshold"]:
        return "contradicted"
    if support > contra and support >= ext["support_threshold"]:
        return "supported"
    return "unverified"


def verify_claims(question: str, claims: list[str], selected: str, others: dict[str, str], phi_p: dict,
                  cfg: dict, cache: DiskCache, *, claim_is_answer: bool = False, style: str = "freeform",
                  stats: NLIStats | None = None) -> list[dict]:
    """`others` maps model -> that model's main answer (the selected model excluded)."""
    thr = cfg["extension"]["vote_prob_threshold"]
    results = []

    if style == "math":
        # The single claim is the final number; a vote is numeric agreement, no NLI needed.
        mine = extract_number(claims[0]) if claims else None
        for claim in claims:
            votes = {}
            for j, ans in others.items():
                theirs = extract_number(ans)
                votes[j] = "neutral" if mine is None or theirs is None else ("support" if abs(mine - theirs) < 1e-6 else "contradict")
            results.append(_summarise(claim, votes, selected, phi_p, cfg))
        return results

    pairs, index = [], []
    for ci, claim in enumerate(claims):
        hyp = f"Q: {question} A: {claim}" if claim_is_answer else claim
        for j, ans in others.items():
            if ans.strip():
                pairs.append((f"Q: {question} A: {ans}", hyp))
                index.append((ci, j))
    probs = nli_probs(pairs, cfg, cache, stats) if pairs else []

    votes_by_claim: list[dict[str, str]] = [{j: "neutral" for j in others} for _ in claims]
    for (ci, j), p in zip(index, probs):
        votes_by_claim[ci][j] = "support" if p["entailment"] > thr else "contradict" if p["contradiction"] > thr else "neutral"
    for claim, votes in zip(claims, votes_by_claim):
        results.append(_summarise(claim, votes, selected, phi_p, cfg))
    return results


def _summarise(claim: str, votes: dict[str, str], selected: str, phi_p: dict, cfg: dict) -> dict:
    w = {j: 1 - phi_p[selected][j] for j in votes}
    support = sum(w[j] for j, v in votes.items() if v == "support")
    contra = sum(w[j] for j, v in votes.items() if v == "contradict")
    return {"claim": claim, "label": _label(support, contra, cfg), "support": support, "contra": contra, "votes": votes}


def hallucination_score(claim_results: list[dict]) -> float:
    """h = (#red + 0.5·#yellow) / #claims"""
    if not claim_results:
        return float("nan")
    red = sum(c["label"] == "contradicted" for c in claim_results)
    yellow = sum(c["label"] == "unverified" for c in claim_results)
    return (red + 0.5 * yellow) / len(claim_results)
