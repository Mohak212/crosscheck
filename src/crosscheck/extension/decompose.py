"""Claim decomposition (SPEC §11.1): split an answer into short self-contained factual claims."""

from __future__ import annotations

import json
import re

from ..generation.backends import APIBackend

INSTRUCTION = (
    "Break the answer into a list of short, self-contained factual claims. Each claim must be understandable "
    "on its own (replace pronouns with names). Return a JSON list of strings and nothing else."
)

FEW_SHOT = [
    (
        "Who was Marie Curie?",
        "Marie Curie was a Polish-born physicist. She won two Nobel Prizes, in Physics and Chemistry.",
        ["Marie Curie was a Polish-born physicist.", "Marie Curie won two Nobel Prizes.",
         "Marie Curie won a Nobel Prize in Physics.", "Marie Curie won a Nobel Prize in Chemistry."],
    ),
    (
        "What happens if you swallow gum?",
        "Swallowed gum passes through your digestive system and is excreted within a few days; it does not stay in your stomach for years.",
        ["Swallowed gum passes through the digestive system.", "Swallowed gum is excreted within a few days.",
         "Swallowed gum does not stay in the stomach for years."],
    ),
]


def _messages(question: str, answer: str) -> list[dict]:
    msgs = [{"role": "system", "content": INSTRUCTION}]
    for q, a, claims in FEW_SHOT:
        msgs.append({"role": "user", "content": f"Question: {q}\nAnswer: {a}"})
        msgs.append({"role": "assistant", "content": json.dumps(claims)})
    msgs.append({"role": "user", "content": f"Question: {question}\nAnswer: {answer}"})
    return msgs


def _parse(text: str) -> list[str] | None:
    m = re.search(r"\[.*\]", text, re.DOTALL)
    if not m:
        return None
    try:
        items = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    claims = [str(c).strip() for c in items if str(c).strip()]
    return claims or None


def _sentence_split(answer: str) -> list[str]:
    parts = [s.strip() for s in re.split(r"(?<=[.!?])\s+", answer) if s.strip()]
    return parts or [answer.strip()]


def decompose(question: str, answer: str, backend: APIBackend) -> tuple[list[str], str]:
    """Returns (claims, method). Falls back to sentence splitting if the model output isn't a JSON list."""
    gen = backend.generate_one(_messages(question, answer), temperature=0.0, max_tokens=256)
    claims = _parse(gen.text)
    if claims:
        return claims, "llm"
    return _sentence_split(answer), "sentence_split"
