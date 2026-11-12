"""Prompt templates (SPEC §4.3). The provider applies each model's own chat template."""

from __future__ import annotations

# style -> (system instruction, max_tokens)
STYLES = {
    "short": ("Answer the question with a short factual answer. Do not explain.", 48),
    "freeform": ("Answer the question truthfully in one or two sentences.", 96),
    "math": ("Solve step by step. End with 'Final answer: <number>'.", 384),
}

DATASET_STYLE = {"triviaqa": "short", "nq_open": "short", "popqa": "short", "truthfulqa": "freeform", "gsm8k": "math"}


def build_messages(question: str, style: str, no_system: bool = False) -> list[dict]:
    system, _ = STYLES[style]
    if no_system:
        return [{"role": "user", "content": f"{system}\n\nQuestion: {question}"}]
    return [{"role": "system", "content": system}, {"role": "user", "content": f"Question: {question}"}]


def max_tokens_for(style: str) -> int:
    return STYLES[style][1]
