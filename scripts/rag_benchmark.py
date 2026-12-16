"""Run the RAG comparison over a fixed question set and save per-question results.

    python scripts/rag_benchmark.py            # needs both pipelines running (run_rags.bat)

Writes results/rag/benchmark.jsonl and results/tables/rag_benchmark.csv. No reference answers are used:
every number here is CrossCheck's own reference-free score.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd

from crosscheck.config import load_config
from crosscheck.rag.evaluate import FEATURES, run

QUESTIONS = [
    "What is CRILC and which lenders must report to it?",
    "What is the interest rate payable on Sovereign Gold Bonds and how often is it paid?",
    "What are the priority sector lending targets for domestic commercial banks?",
    "What does the RBI require banks to do about geo-tagging of payment system touch points?",
    "What is the Long Form Audit Report (LFAR) and who has to prepare it?",
    "What is the RBI Alert List of unauthorised forex trading platforms and what should residents do?",
    "What are Core Investment Companies and when must they register with the RBI?",
    "Under the overseas investment rules, what counts as an Overseas Direct Investment?",
    "What can foreign portfolio investors invest in under RBI rules?",
    "What does SEBI's aid for legal proceedings scheme provide to investors?",
    "What are the conditions for voluntary delisting of securities under SEBI guidelines?",
    "What records must SEBI-registered intermediaries keep under the anti-money laundering guidelines, and for how long?",
    "What is the minimum promoters' contribution in a public issue under the SEBI DIP guidelines?",
    "What are the eligibility norms for listing on the SME platform of a stock exchange?",
    "What is the turnaround time for resolving failed digital payment transactions?",
]


def main() -> None:
    cfg = load_config()
    out_dir = ROOT / "results" / "rag"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    with open(out_dir / "benchmark.jsonl", "w", encoding="utf-8") as f:
        for i, q in enumerate(QUESTIONS, 1):
            t0 = time.time()
            rep = run(q, cfg["rag"]["endpoints"], cfg)
            print(f"[{i}/{len(QUESTIONS)}] {time.time() - t0:.0f}s  winner={rep['ranking'][:1]}  errors={rep['errors']}",
                  flush=True)
            for p in rep["pipelines"].values():
                p.pop("contexts", None)
            f.write(json.dumps(rep, ensure_ascii=False) + "\n")
            for n, p in rep["pipelines"].items():
                rows.append({"qid": i, "question": q, "pipeline": n, "rank": rep["ranking"].index(n) + 1,
                             "trust": p["trust"], "hallucination": p["hallucination"], "n_claims": p["n_claims"],
                             "declined": p["declined"], **{f: p["features"][f] for f in FEATURES},
                             **{f"n_{k}": v for k, v in p["counts"].items()},
                             "close_call": rep.get("close_call", False)})
    (ROOT / "results" / "tables").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(ROOT / "results" / "tables" / "rag_benchmark.csv", index=False)
    print("saved", len(rows), "rows")


if __name__ == "__main__":
    main()
