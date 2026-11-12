"""Pilot: N questions per dataset through the same live API pipeline, labeled with SPEC §5,
compared against each single model, best single, majority vote and the largest meaning cluster.

Commands: `pilot run` → `pilot label` → `pilot report` (or `pilot all`).
Every number in the outputs is computed here from the files on disk.
"""

from __future__ import annotations

import json
import math
import random
import threading
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from ..cache import get_cache
from ..config import resolve_path
from ..data.loaders import load_sample
from ..data.normalize import extract_number, normalize_answer
from ..generation.prompts import DATASET_STYLE
from ..labeling.label import label_answer
from ..pipeline import check
from .metrics import auroc, bootstrap_ci, mrr

_WRITE_LOCK = threading.Lock()

DATASET_NAMES = {"triviaqa": "TriviaQA", "truthfulqa": "TruthfulQA", "gsm8k": "GSM8K"}


def _paths(cfg: dict) -> dict[str, Path]:
    run_id = cfg["pilot"]["run_id"]
    p = {
        "gen_dir": resolve_path(cfg["paths"]["generations"]) / run_id,  # one JSONL per dataset
        "labels": resolve_path(cfg["paths"]["labels"]) / f"{run_id}_labels.parquet",
        "run_dir": resolve_path(cfg["paths"]["results"]) / "runs" / run_id,
        "tables": resolve_path(cfg["paths"]["results"]) / "tables",
        "results": resolve_path(cfg["paths"]["results"]),
    }
    for key in ("run_dir", "tables"):
        p[key].mkdir(parents=True, exist_ok=True)
    p["gen_dir"].mkdir(parents=True, exist_ok=True)
    p["labels"].parent.mkdir(parents=True, exist_ok=True)
    return p


def _read_records(gen_dir: Path) -> list[dict]:
    by_qid: dict[str, dict] = {}  # one record per question (a resumed or parallel run may append a duplicate)
    for path in sorted(gen_dir.glob("*.jsonl")):
        with open(path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    by_qid.setdefault(rec["qid"], rec)
    return list(by_qid.values())


# --------------------------------------------------------------------------- run

def run(cfg: dict, limit: int | None = None, datasets: list[str] | None = None) -> None:
    paths = _paths(cfg)
    done = {r["qid"] for r in _read_records(paths["gen_dir"])}
    cache = get_cache(cfg)
    failures = 0
    for dataset, n in cfg["pilot"]["datasets"].items():
        if datasets and dataset not in datasets:
            continue
        rows = load_sample(dataset, n, cfg)
        todo = [r for r in rows if r["qid"] not in done][: limit or None]
        print(f"[{dataset}] {len(rows)} sampled, {sum(r['qid'] in done for r in rows)} already done, {len(todo)} to run now")
        for i, row in enumerate(todo, 1):
            hits0, misses0 = cache.hits, cache.misses
            try:
                res = check(row["question"], style=DATASET_STYLE[dataset], use_extension=cfg["pilot"]["extension"], cfg=cfg)
            except Exception as err:  # noqa: BLE001
                failures += 1
                print(f"  ! {row['qid']} failed: {type(err).__name__}: {str(err)[:200]}")
                continue
            with _WRITE_LOCK, open(paths["gen_dir"] / f"{dataset}.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps({"qid": row["qid"], "dataset": dataset, "row": row, "result": res}, ensure_ascii=False) + "\n")
            print(f"  {i}/{len(todo)} {row['qid']}: selected={res['selected']} score={res['trust_score']:.2f} "
                  f"api_calls={res['cost']['api_calls_uncached']} cache_hits={cache.hits - hits0} "
                  f"misses={cache.misses - misses0} {res['cost']['total_wall_s']}s"
                  + (f" errors={list(res['errors'])}" if res["errors"] else ""))
    print(f"Done. {failures} question(s) failed (re-run to retry; finished ones are skipped).")


# --------------------------------------------------------------------------- label

def label(cfg: dict) -> None:
    paths = _paths(cfg)
    cache = get_cache(cfg)
    records = _read_records(paths["gen_dir"])
    out = []
    for n, rec in enumerate(records, 1):
        row, res = rec["row"], rec["result"]
        for cand in res["candidates"]:
            correct, method = label_answer(row, cand["answer"], cfg, cache)
            out.append({"qid": rec["qid"], "dataset": rec["dataset"], "model": cand["model"], "answer": cand["answer"],
                        "correct": correct, "method": method})
        if n % 10 == 0:
            print(f"  labeled {n}/{len(records)} questions")
    df = pd.DataFrame(out)
    df.to_parquet(paths["labels"], index=False)
    print(f"Wrote {len(df)} labels for {len(records)} questions → {paths['labels']}")
    print(df.groupby(["dataset", "method"]).size().rename("n").to_string())
    missing = df["correct"].isna().sum()
    if missing:
        print(f"WARNING: {missing} answers have no judge verdict (excluded from metrics).")


# --------------------------------------------------------------------------- report

def _majority_vote(answers: dict[str, str], dataset: str, priority: list[str]) -> str:
    """Plurality over normalized strings (numbers for GSM8K); ties broken by the fixed priority."""
    def key(a: str):
        return extract_number(a) if dataset == "gsm8k" else normalize_answer(a)

    keys = {m: key(a) for m, a in answers.items()}
    counts = Counter(k for k in keys.values() if k not in (None, ""))
    order = {m: i for i, m in enumerate(priority)}
    if not counts:
        return min(answers, key=lambda m: order.get(m, 99))
    best = max(counts.values())
    winners = [m for m, k in keys.items() if k is not None and k != "" and counts[k] == best]
    return min(winners, key=lambda m: order.get(m, 99))


def _largest_cluster(cands: list[dict], priority: list[str]) -> str:
    order = {m: i for i, m in enumerate(priority)}
    return min(cands, key=lambda c: (-c["features"]["cluster_size"], order.get(c["model"], 99)))["model"]


def _fmt_ci(mean: float, lo: float, hi: float) -> str:
    return "n/a" if math.isnan(mean) else f"{100 * mean:.1f} [{100 * lo:.1f}, {100 * hi:.1f}]"


def report(cfg: dict) -> None:
    paths = _paths(cfg)
    records = _read_records(paths["gen_dir"])
    labels = pd.read_parquet(paths["labels"])
    lab = {(r.qid, r.model): r.correct for r in labels.itertuples()}
    priority = cfg["model_priority"]
    models = list(cfg["models"])
    B, seed = cfg["pilot"]["bootstrap_resamples"], cfg["seed"]

    # One row per question with everything needed for every method
    qrows, excluded = [], Counter()
    for rec in records:
        res = rec["result"]
        cands = res["candidates"]
        correct = {c["model"]: lab.get((rec["qid"], c["model"])) for c in cands}
        if any(v is None or (isinstance(v, float) and math.isnan(v)) for v in correct.values()) or set(correct) != set(models):
            excluded[rec["dataset"]] += 1
            continue
        correct = {m: int(v) for m, v in correct.items()}
        answers = {c["model"]: c["answer"] for c in cands}
        qrows.append({
            "qid": rec["qid"], "dataset": rec["dataset"], "correct": correct, "ranking": res["ranking"],
            "crosscheck": res["selected"], "trust": res["trust_score"], "abstain": res["abstain"],
            "majority": _majority_vote(answers, rec["dataset"], priority),
            "largest_cluster": _largest_cluster(cands, priority),
            "largest_size": max(c["features"]["cluster_size"] for c in cands),
            "n_clusters": res["n_clusters"], "h": res.get("hallucination_score"),
            "self_cons": {c["model"]: c["features"]["self_cons"] for c in cands},
            "latency": {c["model"]: c["latency_s"] for c in cands},
            "tokens": {c["model"]: c["features"]["len_tokens"] for c in cands},
            "cost": res["cost"],
        })
    datasets = [d for d in cfg["pilot"]["datasets"] if any(q["dataset"] == d for q in qrows)]
    by_ds = {d: [q for q in qrows if q["dataset"] == d] for d in datasets}

    # Best single model, chosen on the pilot questions themselves (no calibration split at n=30 → optimistic)
    best_single = {d: max(models, key=lambda m: (np.mean([q["correct"][m] for q in by_ds[d]]), -priority.index(m))) for d in datasets}

    methods: dict[str, callable] = {f"Single: {cfg['models'][m]['label']}": (lambda q, m=m: q["correct"][m]) for m in models}
    methods["Random model (avg of 10 seeds)"] = None  # handled separately
    methods["Best single model (picked on pilot, optimistic)"] = lambda q: q["correct"][best_single[q["dataset"]]]
    methods["Majority vote (string)"] = lambda q: q["correct"][q["majority"]]
    methods[f"Largest meaning cluster (unweighted, {cfg['grouping'].get('equivalence', 'strict')} NLI)"] = lambda q: q["correct"][q["largest_cluster"]]
    eq_name = cfg["grouping"].get("equivalence", "strict")
    methods[f"CrossCheck (unsupervised, phi=0, {eq_name} NLI)"] = lambda q: q["correct"][q["crosscheck"]]
    for extra in cfg["pilot"].get("compare_runs", []):
        # Same generations re-grouped under another equivalence rule (cached, no new API calls)
        other_gen = resolve_path(cfg["paths"]["generations"]) / extra["run_id"]
        other = {r["qid"]: r["result"] for r in _read_records(other_gen)}
        if not all(q["qid"] in other for q in qrows):
            print(f"Skipping compare run {extra['run_id']}: it does not cover every pilot question.")
            continue
        for q in qrows:
            q[f"sel_{extra['run_id']}"] = other[q["qid"]]["selected"]
            q[f"lc_{extra['run_id']}"] = _largest_cluster(other[q["qid"]]["candidates"], priority)
        rid = extra["run_id"]
        methods[f"Largest meaning cluster ({extra['name']})"] = lambda q, rid=rid: q["correct"][q[f"lc_{rid}"]]
        methods[f"CrossCheck ({extra['name']})"] = lambda q, rid=rid: q["correct"][q[f"sel_{rid}"]]
    methods["Oracle (any model correct)"] = lambda q: int(any(q["correct"].values()))

    def random_acc(qs):
        rng = random.Random(seed)
        per_q = []
        for q in qs:
            per_q.append(np.mean([q["correct"][rng.choice(models)] for _ in range(10)]))
        return per_q

    table = []
    for name, fn in methods.items():
        row = {"method": name}
        macro = []
        for d in datasets:
            vals = random_acc(by_ds[d]) if fn is None else [fn(q) for q in by_ds[d]]
            m_, lo, hi = bootstrap_ci(vals, B, seed)
            row[f"{d}_acc"], row[f"{d}_lo"], row[f"{d}_hi"] = m_, lo, hi
            macro.append(m_)
        row["macro_acc"] = float(np.mean(macro))
        table.append(row)
    main_df = pd.DataFrame(table)
    main_df.to_csv(paths["tables"] / "pilot_results.csv", index=False)

    # CrossCheck extras: ranking + score quality + abstention + claim-level score
    extras = []
    for d in datasets:
        qs = by_ds[d]
        sel_correct = [q["correct"][q["crosscheck"]] for q in qs]
        answered = [q for q in qs if not q["abstain"]]
        hs = [(q["h"], c) for q, c in zip(qs, sel_correct) if q["h"] is not None and not math.isnan(q["h"])]
        best = best_single[d]
        acc = np.mean(sel_correct)
        oracle = np.mean([any(q["correct"].values()) for q in qs])
        bs = np.mean([q["correct"][best] for q in qs])
        extras.append({
            "dataset": d, "n_questions": len(qs), "excluded_unlabeled": excluded.get(d, 0),
            "crosscheck_acc": acc, "best_single_model": best, "best_single_acc": bs, "oracle_acc": oracle,
            "oracle_gap_closed": (acc - bs) / (oracle - bs) if oracle > bs else float("nan"),
            "mrr_answerable": mrr([q["ranking"] for q in qs], [q["correct"] for q in qs]),
            "mrr_all": mrr([q["ranking"] for q in qs], [q["correct"] for q in qs], all_wrong_zero=True),
            "auroc_trust_score": auroc([q["trust"] for q in qs], sel_correct),
            "auroc_neg_h": auroc([-h for h, _ in hs], [c for _, c in hs]) if hs else float("nan"),
            "tau": cfg["scoring"]["tau"],
            "coverage_at_tau": len(answered) / len(qs),
            "acc_when_answering": float(np.mean([q["correct"][q["crosscheck"]] for q in answered])) if answered else float("nan"),
            "mean_n_clusters": float(np.mean([q["n_clusters"] for q in qs])),
            "share_all_models_agree": float(np.mean([q["n_clusters"] == 1 for q in qs])),
            "share_3plus_agree_on_wrong": float(np.mean([_wrong_majority(q) for q in qs])),
            "mean_model_calls": float(np.mean([q["cost"]["model_calls"] for q in qs])),
            "mean_generated_tokens": float(np.mean([q["cost"]["generated_tokens"] for q in qs])),
            "mean_nli_pairs": float(np.mean([q["cost"]["nli_pairs"] for q in qs])),
        })
    extras_df = pd.DataFrame(extras)
    extras_df.to_csv(paths["tables"] / "pilot_crosscheck_details.csv", index=False)

    # Per-model comparison
    mrows = []
    for m in models:
        for d in datasets + ["all"]:
            qs = qrows if d == "all" else by_ds[d]
            vals = [q["correct"][m] for q in qs]
            acc, lo, hi = bootstrap_ci(vals, B, seed)
            wrong = [q for q in qs if q["correct"][m] == 0]
            picked = [q for q in qs if q["crosscheck"] == m]
            mrows.append({
                "model": m, "label": cfg["models"][m]["label"], "dataset": d, "n": len(qs),
                "accuracy": acc, "acc_lo": lo, "acc_hi": hi,
                "unique_saves": sum(q["correct"][m] == 1 and sum(q["correct"].values()) == 1 for q in qs),
                "selected_count": len(picked),
                "selected_rate": len(picked) / len(qs) if qs else float("nan"),
                "selected_correct_rate": float(np.mean([q["correct"][m] for q in picked])) if picked else float("nan"),
                "n_wrong": len(wrong),
                "confident_wrong": sum((q["self_cons"][m] or 0) >= 0.8 for q in wrong),
                "confident_wrong_share_of_wrong": (sum((q["self_cons"][m] or 0) >= 0.8 for q in wrong) / len(wrong)) if wrong else float("nan"),
                "mean_latency_s": float(np.mean([q["latency"][m] for q in qs])),
                "mean_answer_tokens": float(np.mean([q["tokens"][m] for q in qs])),
            })
    model_df = pd.DataFrame(mrows)
    model_df.to_csv(paths["tables"] / "pilot_model_comparison.csv", index=False)

    pd.DataFrame([{k: (json.dumps(v) if isinstance(v, dict | list) else v) for k, v in q.items()} for q in qrows]).to_parquet(
        paths["run_dir"] / "predictions.parquet", index=False)

    _write_markdown(cfg, paths, main_df, extras_df, model_df, datasets, excluded, records)
    _write_examples(cfg, paths, records, lab)
    print((paths["results"] / "PILOT_REPORT.md").read_text(encoding="utf-8"))


def _wrong_majority(q: dict) -> bool:
    """≥ 3 models share one meaning cluster and that cluster's answer is wrong."""
    return q["largest_size"] >= 3 and q["correct"][q["largest_cluster"]] == 0


def _write_markdown(cfg, paths, main_df, extras_df, model_df, datasets, excluded, records) -> None:
    names = [DATASET_NAMES.get(d, d) for d in datasets]
    L = []
    L.append("# CrossCheck pilot report (API demo version)\n")
    L.append(f"_Generated by `python -m crosscheck pilot report` on {datetime.now():%Y-%m-%d %H:%M}. "
             "Every number below is computed from `data/generations`, `data/labels` and `results/tables` on disk._\n")
    n_by = extras_df.set_index("dataset")["n_questions"].to_dict()
    L.append("**Setup.** " + ", ".join(f"{DATASET_NAMES.get(d, d)}: {n_by[d]} questions" for d in datasets)
             + f". {len(cfg['models'])} hosted models, 1 greedy + {cfg['generation']['k_samples']} sampled answers each. "
             "Scorer: unsupervised `0.5·agree_div + 0.3·self_cons` (token features off: hosted APIs return no logprobs), "
             "no calibration, phi = 0 (so diversity weighting is not active yet and `agree_div` = `agree_raw`). "
             "Labels: numeric match (GSM8K), string match then LLM judge (TriviaQA), LLM judge (TruthfulQA), judge = "
             f"`{cfg['judge']['litellm']}`.\n")
    if sum(excluded.values()):
        L.append(f"Questions excluded because a label was missing: {dict(excluded)}.\n")
    L.append("**Caveats.** n ≤ 30 per dataset, so confidence intervals are wide (often ±15 points); differences "
             "smaller than that are not evidence of anything. \"Best single\" is picked on the same 30 questions it is "
             "scored on, which flatters it. The score is uncalibrated: the trust score ranks answers; it is not a probability. "
             "The LLM-judge labels have not been hand-audited yet (SPEC §5 step 4).\n")
    judge_in_pool = any(m["litellm"] == cfg["judge"]["litellm"] for m in cfg["models"].values())
    L.append("**Models.** The free Groq account has no Llama / Mistral / Gemma / Phi, so the pool is "
             + ", ".join(f"{m['label']} (`{m['litellm']}`)" for m in cfg["models"].values())
             + ". Two of these are from the same family (GPT-OSS), which limits diversity. "
             + f"**Judge:** `{cfg['judge']['litellm']}`"
             + (", which is also a pool model, so labels may favour its own answers.\n" if judge_in_pool else ".\n"))

    L.append("## Selection accuracy (%) with 95% bootstrap CI\n")
    hdr = "| Method | " + " | ".join(names) + " | Macro avg |"
    L.append(hdr)
    L.append("|" + "---|" * (len(datasets) + 2))
    for r in main_df.itertuples():
        cells = [_fmt_ci(getattr(r, f"{d}_acc"), getattr(r, f"{d}_lo"), getattr(r, f"{d}_hi")) for d in datasets]
        L.append(f"| {r.method} | " + " | ".join(cells) + f" | {100 * r.macro_acc:.1f} |")
    L.append("")

    L.append("## CrossCheck details\n")
    L.append("| Dataset | CrossCheck | Best single | Oracle | Oracle gap closed | MRR | AUROC (trust score) | AUROC (claim score h) | Coverage at τ | Acc. when answering | All models agree |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for r in extras_df.itertuples():
        f = lambda x, pct=True: "n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else (f"{100 * x:.1f}" if pct else f"{x:.2f}")
        L.append(f"| {DATASET_NAMES.get(r.dataset, r.dataset)} | {f(r.crosscheck_acc)} | {f(r.best_single_acc)} ({r.best_single_model}) | "
                 f"{f(r.oracle_acc)} | {f(r.oracle_gap_closed, False)} | {f(r.mrr_answerable, False)} | {f(r.auroc_trust_score, False)} | "
                 f"{f(r.auroc_neg_h, False)} | {f(r.coverage_at_tau)} | {f(r.acc_when_answering)} | {f(r.share_all_models_agree)} |")
    L.append("")
    for r in extras_df.itertuples():
        if r.oracle_acc <= r.best_single_acc + 0.03:
            L.append(f"> ⚠ Headroom warning ({DATASET_NAMES.get(r.dataset, r.dataset)}): oracle {100 * r.oracle_acc:.1f}% is within 3 points "
                     f"of the best single model ({100 * r.best_single_acc:.1f}%), so there is little room for any selector to help.\n")

    L.append("## Per-model comparison (all pilot questions)\n")
    allm = model_df[model_df.dataset == "all"].sort_values("accuracy", ascending=False)
    L.append("| Model | Accuracy % [95% CI] | " + " | ".join(f"{n} %" for n in names) + " | Unique saves | Picked by CrossCheck | Pick correct % | Confidently wrong* | Mean latency (s) |")
    L.append("|" + "---|" * (len(datasets) + 7))
    for r in allm.itertuples():
        per = [model_df[(model_df.model == r.model) & (model_df.dataset == d)].accuracy.iloc[0] for d in datasets]
        sc = "n/a" if math.isnan(r.selected_correct_rate) else f"{100 * r.selected_correct_rate:.0f}"
        L.append(f"| {r.label} | {_fmt_ci(r.accuracy, r.acc_lo, r.acc_hi)} | " + " | ".join(f"{100 * p:.1f}" for p in per)
                 + f" | {r.unique_saves} | {r.selected_count} | {sc} | {r.confident_wrong}/{r.n_wrong} | {r.mean_latency_s:.2f} |")
    L.append("\n\\* wrong answers where the model gave the same answer in ≥ 80% of its own samples.\n")

    # Plain-language observations generated strictly from the numbers above
    L.append("## What the numbers say\n")
    top, second = allm.iloc[0], allm.iloc[1]
    overlap = top.acc_lo <= second.acc_hi
    L.append(f"- Highest overall accuracy: **{top.label}** at {100 * top.accuracy:.1f}%. "
             + (f"Its CI overlaps with the runner-up ({second.label}, {100 * second.accuracy:.1f}%), so with this sample size there is **no clear winner**."
                if overlap else f"Its CI does not overlap with the runner-up ({second.label}, {100 * second.accuracy:.1f}%)."))
    for d in datasets:
        sub = model_df[model_df.dataset == d].sort_values("accuracy", ascending=False)
        L.append(f"- {DATASET_NAMES.get(d, d)}: best model {sub.iloc[0].label} ({100 * sub.iloc[0].accuracy:.1f}%), "
                 f"worst {sub.iloc[-1].label} ({100 * sub.iloc[-1].accuracy:.1f}%).")
    cc = main_df[main_df.method.str.startswith("CrossCheck")].iloc[0]
    mv = main_df[main_df.method.str.startswith("Majority")].iloc[0]
    bs = main_df[main_df.method.str.startswith("Best single")].iloc[0]
    L.append(f"- Macro-average: CrossCheck {100 * cc.macro_acc:.1f}% vs majority vote {100 * mv.macro_acc:.1f}% "
             f"vs best single (optimistic) {100 * bs.macro_acc:.1f}%.")
    us = allm.sort_values("unique_saves", ascending=False).iloc[0]
    L.append(f"- Most unique saves (only model right): {us.label} with {us.unique_saves}.")
    L.append(f"- These are pilot numbers on {int(extras_df.n_questions.sum())} questions; they show the pipeline works "
             "end to end, not a final result.\n")
    (paths["results"] / "PILOT_REPORT.md").write_text("\n".join(L), encoding="utf-8")


def _write_examples(cfg, paths, records, lab) -> None:
    rng = random.Random(cfg["seed"])
    L = ["# Pilot examples (3 random questions per dataset)\n"]
    for d in cfg["pilot"]["datasets"]:
        recs = [r for r in records if r["dataset"] == d]
        for rec in rng.sample(recs, min(3, len(recs))):
            res = rec["result"]
            L.append(f"## {rec['qid']}\n\n**Q:** {rec['row']['question']}\n\n**Gold:** {'; '.join(rec['row']['gold'][:4])}\n")
            L.append("| Rank | Model | Answer | Cluster | agree | self_cons | score | correct |")
            L.append("|---|---|---|---|---|---|---|---|")
            for i, c in enumerate(res["candidates"], 1):
                ans = c["answer"].replace("\n", " ").replace("|", "/")
                ans = ans if len(ans) < 160 else ans[:157] + "…"
                L.append(f"| {i} | {c['model']} | {ans} | {c['features']['cluster']} | {c['features']['agree_raw']:.2f} | "
                         f"{c['features']['self_cons']:.2f} | {c['score']:.2f} | {lab.get((rec['qid'], c['model']))} |")
            if res.get("claims"):
                L.append("\nClaims of the selected answer: " + "; ".join(f"[{c['label']}] {c['claim']}" for c in res["claims"]))
            L.append("")
    (paths["results"] / "pilot_examples.md").write_text("\n".join(L), encoding="utf-8")
