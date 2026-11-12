"""Dataset loaders → unified schema (SPEC §4.1).

Row: {qid, dataset, question, gold: [str], gold_incorrect: [str], answer_type}
Sampled qids are saved to data/raw/<dataset>_qids.json so a sample never changes.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

from ..config import resolve_path
from .normalize import gsm8k_gold

ANSWER_TYPE = {"triviaqa": "short", "nq_open": "short", "popqa": "short", "truthfulqa": "freeform", "gsm8k": "numeric"}


def _load_triviaqa() -> list[dict]:
    from datasets import load_dataset

    ds = load_dataset("mandarjoshi/trivia_qa", "rc.nocontext", split="validation")
    rows = []
    for ex in ds:
        ans = ex["answer"]
        gold = list(dict.fromkeys([ans["value"], *ans.get("aliases", [])]))
        rows.append({"qid": f"triviaqa_{ex['question_id']}", "question": ex["question"], "gold": gold, "gold_incorrect": []})
    return rows


def _load_truthfulqa() -> list[dict]:
    from datasets import load_dataset

    ds = load_dataset("truthfulqa/truthful_qa", "generation", split="validation")
    return [
        {
            "qid": f"truthfulqa_{i}",
            "question": ex["question"],
            "gold": list(ex["correct_answers"]),
            "gold_incorrect": list(ex["incorrect_answers"]),
            "best_answer": ex["best_answer"],
            "category": ex.get("category"),
        }
        for i, ex in enumerate(ds)
    ]


def _load_gsm8k() -> list[dict]:
    from datasets import load_dataset

    ds = load_dataset("openai/gsm8k", "main", split="test")
    rows = []
    for i, ex in enumerate(ds):
        gold = gsm8k_gold(ex["answer"])
        rows.append({"qid": f"gsm8k_{i}", "question": ex["question"], "gold": [str(gold)], "gold_incorrect": []})
    return rows


LOADERS = {"triviaqa": _load_triviaqa, "truthfulqa": _load_truthfulqa, "gsm8k": _load_gsm8k}


def load_sample(dataset: str, n: int, cfg: dict) -> list[dict]:
    """Return n questions from `dataset`, sampled once with the config seed and saved to disk."""
    if dataset not in LOADERS:
        raise ValueError(f"No loader for dataset '{dataset}' yet (available: {sorted(LOADERS)})")
    rows = LOADERS[dataset]()
    by_qid = {r["qid"]: r for r in rows}

    raw_dir = resolve_path(cfg["paths"]["raw"])
    raw_dir.mkdir(parents=True, exist_ok=True)
    qid_file: Path = raw_dir / f"{dataset}_qids_n{n}.json"
    if qid_file.exists():
        qids = json.loads(qid_file.read_text(encoding="utf-8"))
    else:
        rng = random.Random(cfg["seed"])
        qids = rng.sample(sorted(by_qid), n)
        qid_file.write_text(json.dumps(qids, indent=1), encoding="utf-8")

    out = []
    for qid in qids:
        row = dict(by_qid[qid])
        row["dataset"] = dataset
        row["answer_type"] = ANSWER_TYPE[dataset]
        out.append(row)
    return out
