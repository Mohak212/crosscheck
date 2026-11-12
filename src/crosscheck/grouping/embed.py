"""Sentence embeddings (bge-base) used to skip obviously-different pairs before NLI."""

from __future__ import annotations

import threading

import numpy as np

_MODEL = None
_LOCK = threading.Lock()


def _get_model(name: str):
    global _MODEL
    with _LOCK:
        if _MODEL is None:
            from sentence_transformers import SentenceTransformer

            _MODEL = SentenceTransformer(name, device="cpu")
    return _MODEL


def embed(texts: list[str], model_name: str) -> np.ndarray:
    """Unit-normalized embeddings, so a dot product is the cosine similarity."""
    model = _get_model(model_name)
    with _LOCK:
        return model.encode([t or " " for t in texts], normalize_embeddings=True, convert_to_numpy=True)
