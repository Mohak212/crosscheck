"""Validate CrossCheck's RAG ranking against an answer key taken from the circulars.

    python scripts/rag_benchmark.py            # needs both pipelines running (run_rags.bat)

For every question in data/rag_eval/answer_key.yaml:
  1. both pipelines answer it (live, over HTTP);
  2. CrossCheck ranks them WITHOUT seeing the answer key;
  3. each answer is graded against the key (all required facts present; or, for questions the corpus
     cannot answer, a refusal).
Then we measure how often CrossCheck's #1 is the pipeline that was actually right.

Writes results/rag/benchmark.jsonl, results/tables/rag_benchmark.csv and results/rag/summary.json.
"""

from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd
import yaml
from sklearn.metrics import roc_auc_score

from crosscheck.config import load_config
from crosscheck.rag.evaluate import FEATURES, run

REFUSAL = re.compile(r"(not (contain|cover|include|mention|provide|specify|state)|does not|do not|cannot (answer|find)|"
                     r"no information|insufficient|not available)", re.IGNORECASE)


def norm(text: str) -> str:
    """GPT-style output uses non-breaking spaces and hyphens; normalise before matching."""
    text = re.sub(r"[\u00a0\u202f\u2009\u2007\u200b]", " ", text or "")
    return re.sub(r"[\u2010-\u2015]", "-", text)


def grade(item: dict, answer: str) -> bool:
    answer = norm(answer)
    if not item.get("answerable", True):
        return bool(REFUSAL.search(answer))
    return all(any(re.search(p, answer, re.IGNORECASE) for p in group) for group in item["must"])


def main() -> None:
    if "--regrade" in sys.argv:
        return regrade("_v1" if "--v1" in sys.argv else "")
    cfg = load_config()
    key = yaml.safe_load((ROOT / "data" / "rag_eval" / "answer_key.yaml").read_text(encoding="utf-8"))["questions"]
    out_dir = ROOT / "results" / "rag"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    with open(out_dir / "benchmark.jsonl", "w", encoding="utf-8") as f:
        for i, item in enumerate(key, 1):
            t0 = time.time()
            rep = run(item["q"], cfg["rag"]["endpoints"], cfg)
            for n, p in rep["pipelines"].items():
                p["correct"] = grade(item, p["answer"])
                p.pop("contexts", None)
            rep["key"] = item
            f.write(json.dumps(rep, ensure_ascii=False) + "\n")
            verdict = {n: p["correct"] for n, p in rep["pipelines"].items()}
            print(f"[{i}/{len(key)}] {time.time() - t0:.0f}s  #1={rep['ranking'][0]}  correct={verdict}  "
                  f"out_of_scope={rep.get('out_of_scope')}", flush=True)
            for n, p in rep["pipelines"].items():
                rows.append({"qid": item["id"], "question": item["q"], "answerable": item.get("answerable", True),
                             "pipeline": n, "rank": rep["ranking"].index(n) + 1, "correct": p["correct"],
                             "trust": p["trust"], "hallucination": p["hallucination"], "n_claims": p["n_claims"],
                             "declined": p["declined"], "out_of_scope": rep.get("out_of_scope", False),
                             **{f: p["features"].get(f) for f in FEATURES},
                             **{f"n_{k}": v for k, v in p["counts"].items()}})
    summarise(pd.DataFrame(rows))


def _row(item: dict, rep: dict, n: str, p: dict) -> dict:
    return {"qid": item["id"], "question": item["q"], "answerable": item.get("answerable", True),
            "pipeline": n, "rank": rep["ranking"].index(n) + 1, "correct": p["correct"],
            "trust": p["trust"], "hallucination": p["hallucination"], "n_claims": p["n_claims"],
            "declined": p["declined"], "out_of_scope": rep.get("out_of_scope", False),
            "margin": rep.get("margin", 0.0), "close_call": rep.get("close_call", False),
            **{f: p["features"].get(f) for f in FEATURES}, **{f"n_{k}": v for k, v in p["counts"].items()}}


def regrade(tag: str = "") -> None:
    """Re-apply the grading rule to saved answers (no pipeline or API calls). tag="_v1" regrades the v1 run."""
    key = {x["id"]: x for x in yaml.safe_load((ROOT / "data" / "rag_eval" / "answer_key.yaml").read_text(encoding="utf-8"))["questions"]}
    path = ROOT / "results" / "rag" / f"benchmark{tag}.jsonl"
    reps = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    rows = []
    for rep in reps:
        item = key[rep["key"]["id"]]
        rep["key"] = item
        for n, p in rep["pipelines"].items():
            p["correct"] = grade(item, p["answer"])
            rows.append(_row(item, rep, n, p))
    with open(path, "w", encoding="utf-8") as f:
        for rep in reps:
            f.write(json.dumps(rep, ensure_ascii=False) + "\n")
    summarise(pd.DataFrame(rows), tag)


def summarise(df: pd.DataFrame, tag: str = "") -> None:
    out_dir = ROOT / "results" / "rag"
    (ROOT / "results" / "tables").mkdir(parents=True, exist_ok=True)
    df.to_csv(ROOT / "results" / "tables" / f"rag_benchmark{tag}.csv", index=False)

    # ranking validation
    decisive = picked = clear = ties = 0
    for _, d in df.groupby("qid"):
        if d["correct"].sum() == 1:  # exactly one pipeline right: did CrossCheck rank it first?
            decisive += 1
            first_ok = bool(d.loc[d["rank"] == 1, "correct"].iloc[0])
            picked += int(first_ok)
            if bool(d["close_call"].iloc[0]):
                ties += 1
            elif first_ok:
                clear += 1
    summary = {
        "n_questions": int(df["qid"].nunique()),
        "accuracy": {n: float(d["correct"].mean()) for n, d in df.groupby("pipeline")},
        "decisive_questions": decisive,
        "crosscheck_picked_correct": picked,
        "clear_correct": clear,
        "close_calls": ties,
        "clear_wrong": decisive - clear - ties,
        "auroc_trust_vs_correct": float(roc_auc_score(df["correct"], df["trust"])) if df["correct"].nunique() > 1 else None,
        "auroc_low_halluc_vs_correct": (float(roc_auc_score(df["correct"], -df["hallucination"]))
                                        if df["correct"].nunique() > 1 else None),
        "mean_halluc_correct": float(df.loc[df["correct"], "hallucination"].mean()),
        "mean_halluc_wrong": float(df.loc[~df["correct"], "hallucination"].mean()),
    }
    (out_dir / f"summary{tag}.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
