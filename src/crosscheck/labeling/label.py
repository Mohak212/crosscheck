"""Apply the SPEC §5 labeling rules to one answer."""

from __future__ import annotations

from ..cache import DiskCache
from .judge import judge
from .match import numeric_match, short_answer_match


def label_answer(row: dict, answer: str, cfg: dict, cache: DiskCache) -> tuple[int | None, str]:
    """Returns (correct ∈ {0, 1} or None if the judge gave no verdict, method)."""
    atype = row["answer_type"]
    if atype == "numeric":
        return int(numeric_match(answer, row["gold"][0])), "numeric"
    if atype == "short" and short_answer_match(answer, row["gold"]):
        return 1, "string_match"
    if not answer.strip():
        return 0, "empty"
    verdict = judge(row["question"], answer, row["gold"], row.get("gold_incorrect", []), cfg, cache)
    return (None if verdict is None else int(verdict)), "judge"
