"""Answer normalization (SQuAD-style) and number extraction for GSM8K."""

from __future__ import annotations

import re
import string

_ARTICLES = re.compile(r"\b(a|an|the)\b", re.UNICODE)
_FINAL_ANSWER = re.compile(r"final answer\s*[:：]?\s*\**\s*\$?\s*(-?[\d,]*\.?\d+)", re.IGNORECASE)
_NUMBER = re.compile(r"-?\d[\d,]*\.?\d*|-?\.\d+")


def normalize_answer(text: str) -> str:
    """Lowercase, drop punctuation and articles, collapse whitespace."""
    text = (text or "").lower()
    text = "".join(ch for ch in text if ch not in set(string.punctuation))
    text = _ARTICLES.sub(" ", text)
    return " ".join(text.split())


def _to_float(s: str) -> float | None:
    s = s.replace(",", "").rstrip(".")
    try:
        return float(s)
    except ValueError:
        return None


def extract_number(text: str) -> float | None:
    """GSM8K: take the number after 'Final answer:', else the last number in the text."""
    text = text or ""
    m = _FINAL_ANSWER.findall(text)
    if m:
        value = _to_float(m[-1])
        if value is not None:
            return value
    for candidate in reversed(_NUMBER.findall(text)):
        value = _to_float(candidate)
        if value is not None:
            return value
    return None


def gsm8k_gold(answer_field: str) -> float | None:
    """GSM8K gold answers end with '#### <number>'."""
    return _to_float(answer_field.split("####")[-1].strip())
