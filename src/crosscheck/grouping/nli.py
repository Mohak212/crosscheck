"""Batched NLI with DeBERTa-v3-large. Returns entailment / neutral / contradiction probabilities.

Every (premise, hypothesis) pair is cached on disk.
"""

from __future__ import annotations

import threading

from ..cache import DiskCache

_MODEL = None
_TOKENIZER = None
_LABELS: dict[int, str] = {}
_LOCK = threading.Lock()


def _load(name: str):
    global _MODEL, _TOKENIZER, _LABELS
    if _MODEL is None:
        import os

        import torch

        if os.getenv("CROSSCHECK_TORCH_THREADS"):  # cap CPU threads when several processes share the machine
            torch.set_num_threads(int(os.environ["CROSSCHECK_TORCH_THREADS"]))
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        _TOKENIZER = AutoTokenizer.from_pretrained(name)
        _MODEL = AutoModelForSequenceClassification.from_pretrained(name)
        _MODEL.eval()
        if torch.cuda.is_available():
            _MODEL.half().cuda()
        _LABELS = {int(i): lab.lower() for i, lab in _MODEL.config.id2label.items()}


def _run(pairs: list[tuple[str, str]], name: str, batch_size: int) -> list[dict]:
    import torch

    _load(name)
    device = next(_MODEL.parameters()).device
    out = []
    for start in range(0, len(pairs), batch_size):
        batch = pairs[start:start + batch_size]
        enc = _TOKENIZER([p for p, _ in batch], [h for _, h in batch], truncation=True, max_length=512,
                         padding=True, return_tensors="pt").to(device)
        with torch.no_grad():
            probs = torch.softmax(_MODEL(**enc).logits.float(), dim=-1).cpu().numpy()
        for row in probs:
            d = {"entailment": 0.0, "neutral": 0.0, "contradiction": 0.0}
            for idx, p in enumerate(row):
                lab = _LABELS[idx]
                key = "entailment" if lab.startswith("entail") else "contradiction" if lab.startswith("contra") else "neutral"
                d[key] = float(p)
            out.append(d)
    return out


class NLIStats:
    def __init__(self):
        self.pairs = 0
        self.computed = 0


def nli_probs(pairs: list[tuple[str, str]], cfg: dict, cache: DiskCache, stats: NLIStats | None = None) -> list[dict]:
    name = cfg["grouping"]["nli_model"]
    results: list[dict | None] = []
    todo = []
    for i, (p, h) in enumerate(pairs):
        hit = cache.get("nli", {"model": name, "premise": p, "hypothesis": h})
        results.append(hit)
        if hit is None:
            todo.append(i)
    if todo:
        with _LOCK:
            computed = _run([pairs[i] for i in todo], name, cfg["grouping"].get("nli_batch_size", 16))
        for i, probs in zip(todo, computed):
            results[i] = probs
            p, h = pairs[i]
            cache.set("nli", {"model": name, "premise": p, "hypothesis": h}, probs)
    if stats is not None:
        stats.pairs += len(pairs)
        stats.computed += len(todo)
    return results  # type: ignore[return-value]
