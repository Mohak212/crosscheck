"""Self-consistency: fraction of a model's samples equivalent to its own main answer."""

from __future__ import annotations


def self_consistency(equivalent_to_main: list[bool]) -> float:
    if not equivalent_to_main:
        return float("nan")
    return sum(equivalent_to_main) / len(equivalent_to_main)
