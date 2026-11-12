"""Cross-model agreement signals (SPEC §6.3)."""

from __future__ import annotations


def agree_raw(model: str, cluster_members: list[str], all_models: list[str]) -> float:
    """(|C(i)| - 1) / (|M| - 1)"""
    if len(all_models) <= 1:
        return 0.0
    return (len(cluster_members) - 1) / (len(all_models) - 1)


def agree_div(model: str, cluster_members: list[str], all_models: list[str], phi_p: dict) -> float:
    """Σ_{j∈C(i), j≠i} (1 - phi⁺_ij) / Σ_{j≠i} (1 - phi⁺_ij)"""
    denom = sum(1 - phi_p[model][j] for j in all_models if j != model)
    if denom <= 0:
        return 0.0
    return sum(1 - phi_p[model][j] for j in cluster_members if j != model) / denom


def eff_votes(cluster_members: list[str], all_models: list[str], phi_p: dict) -> float:
    """Σ_{k∈C} 1 / (1 + Σ_{l∈C, l≠k} phi⁺_kl), divided by |M|"""
    total = sum(1.0 / (1.0 + sum(phi_p[k][l] for l in cluster_members if l != k)) for k in cluster_members)
    return total / max(len(all_models), 1)
