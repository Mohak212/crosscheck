"""Ranking, selection and abstention (SPEC §7)."""

from __future__ import annotations


def rank_models(scores: dict[str, float], priority: list[str]) -> list[str]:
    """Highest score first; exact ties broken by the fixed model priority from the config."""
    order = {m: i for i, m in enumerate(priority)}
    return sorted(scores, key=lambda m: (-round(scores[m], 9), order.get(m, len(order))))


def should_abstain(top_score: float, tau: float) -> bool:
    return top_score < tau
