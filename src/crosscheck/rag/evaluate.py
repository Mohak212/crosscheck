"""RAG mode: rank two or more RAG pipelines built for the same business, and score their hallucinations.

Each pipeline is a black box behind an HTTP endpoint (see rag_services/server.py for the contract).
No reference answers are used. For every pipeline we compute four features, all in [0, 1]:

  faithfulness       share of the answer's claims that its OWN retrieved passages entail (NLI)
  cross_agreement    share of its claims that the other pipelines' answers also entail, minus contradictions
  context_relevance  how on-topic its retrieved passages are (bge cosine to the question, rescaled)
  answer_relevance   how on-topic the answer is (bge cosine to the question, rescaled)

trust = sum(weight_f * feature_f). Claim labels:
  grounded      entailed by one of its own passages                               (green)
  corroborated  not in its passages, but another pipeline states it               (amber)
  contradicted  contradicted by its own passages or by another pipeline           (red)
  unsupported   not in its passages and no other pipeline backs it                (red)
hallucination rate h = (#contradicted + #unsupported + 0.5 * #corroborated) / #claims.
"""

from __future__ import annotations

import re
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed

import httpx
import numpy as np

from ..cache import get_cache
from ..config import load_config
from ..extension.decompose import decompose
from ..generation.backends import APIBackend
from ..grouping.embed import embed
from ..grouping.nli import nli_probs

FEATURES = ["faithfulness", "cross_agreement", "context_relevance", "answer_relevance"]
FEATURE_LABELS = {
    "faithfulness": "Faithfulness to own sources",
    "cross_agreement": "Agreement with other pipeline",
    "context_relevance": "Retrieval relevance",
    "answer_relevance": "Answer relevance",
}

_REFUSAL = re.compile(
    r"(context (does not|doesn't|did not)|not (contain|mention|provide)|insufficient|cannot (find|answer)|"
    r"no information|not available in the|do(es)? not (specify|include|cover|state)|no source contains)", re.IGNORECASE)


# ---------------------------------------------------------------- endpoints

def pipeline_info(url: str, timeout: float = 10) -> dict:
    r = httpx.get(url.rstrip("/") + "/info", timeout=timeout)
    r.raise_for_status()
    return r.json()


def query_pipeline(url: str, question: str, timeout: float = 120) -> dict:
    t0 = time.perf_counter()
    r = httpx.post(url.rstrip("/") + "/query", json={"question": question}, timeout=timeout)
    r.raise_for_status()
    out = r.json()
    out.setdefault("contexts", [])
    out.setdefault("meta", {})
    out["meta"]["roundtrip_s"] = round(time.perf_counter() - t0, 2)
    return out


# ---------------------------------------------------------------- text helpers

def clean_answer(text: str) -> str:
    """Drop citation markers, a trailing source list and markdown, keeping the prose."""
    text = re.split(r"\n\s*(\*\*)?\s*(sources?|references?)\s*(\*\*)?\s*:?", text, flags=re.IGNORECASE)[0]
    text = re.sub(r"\[S\d+(?:\s*,\s*S?\d+)*\]", "", text)
    text = re.sub(r"【[^】]*】", "", text)
    text = re.sub(r"[*_#`>]+", "", text)
    text = re.sub(r"^\s*[-•]\s+", "", text, flags=re.MULTILINE)
    return " ".join(text.split())


def _windows(text: str, size: int) -> list[str]:
    text = re.sub(r"[ \t]*[•▪●]\s*", "\n", text)
    sents = [s.strip() for s in re.split(r"(?<=[.;:!?])\s+|\n+", text) if s.strip()]
    sents = [" ".join(x.split()) for x in sents]
    out, cur = [], ""
    for s in sents:
        if cur and len(cur) + len(s) > size:
            out.append(cur)
            cur = s
        else:
            cur = f"{cur} {s}".strip()
    if cur:
        out.append(cur)
    return out or [text[:size]]


def _rescale(cos: float, rcfg: dict) -> float:
    lo, hi = rcfg["cosine_floor"], rcfg["cosine_ceil"]
    return float(min(1.0, max(0.0, (cos - lo) / (hi - lo))))


# ---------------------------------------------------------------- core

def _claims(question: str, answer: str, cfg: dict, cache) -> tuple[list[str], str]:
    if not answer or _REFUSAL.search(answer) and len(answer.split()) < 60:
        return [], "declined"
    if len(answer.split()) <= cfg["extension"]["skip_if_tokens_leq"]:
        return [answer], "answer_is_claim"
    key = cfg["extension"]["decomposer"]
    backend = APIBackend(key, cfg["models"][key], cfg["generation"], cache)
    return decompose(question, answer, backend)


def evaluate(question: str, responses: dict[str, dict], cfg: dict | None = None,
             progress: Callable[[str], None] | None = None) -> dict:
    """`responses`: pipeline name -> /query response. Returns the full report used by the UI."""
    cfg = cfg or load_config()
    rcfg = cfg["rag"]
    cache = get_cache(cfg)
    emb_model = cfg["grouping"]["embed_model"]
    say = progress or (lambda _m: None)
    names = list(responses)
    clean = {n: clean_answer(responses[n].get("answer", "")) for n in names}

    say("Breaking each answer into claims")
    with ThreadPoolExecutor(max_workers=len(names)) as pool:
        futs = {n: pool.submit(_claims, question, clean[n], cfg, cache) for n in names}
        claims = {n: futs[n].result() for n in names}

    say("Checking every claim against the pipeline's own sources and against the other pipeline")
    q_vec = embed([question], emb_model)[0]
    report: dict = {"question": question, "pipelines": {}, "weights": rcfg["weights"]}
    for n in names:
        resp = responses[n]
        ctxs = resp["contexts"]
        cl, method = claims[n]
        cl = cl[: rcfg.get("max_claims", 6)]
        peers = [p for p in names if p != n]

        ctx_cos = [float(v @ q_vec) for v in embed([c["text"] for c in ctxs], emb_model)] if ctxs else []
        ans_cos = float(embed([clean[n] or " "], emb_model)[0] @ q_vec)

        # evidence windows from its own passages
        # passage windows at two granularities: a fact can sit in one sentence or span a few
        wins, win_src = [], []
        sizes = rcfg["window_chars"] if isinstance(rcfg["window_chars"], list) else [rcfg["window_chars"]]
        for size in sizes:
            for c in ctxs:
                for w in _windows(c["text"], size):
                    if w not in wins:
                        wins.append(w)
                        win_src.append(c["id"])
        rows = []
        if cl:
            c_vecs = embed(cl, emb_model)
            w_vecs = embed(wins, emb_model) if wins else np.zeros((0, c_vecs.shape[1]))
            pairs, index = [], []
            for i, c in enumerate(cl):
                if len(wins):
                    top = np.argsort(-(w_vecs @ c_vecs[i]))[: rcfg["evidence_windows_per_claim"]]
                    for j in top:
                        if float(w_vecs[j] @ c_vecs[i]) < rcfg.get("nli_min_cosine", 0.5):
                            continue  # clearly unrelated passage: cannot entail the claim, skip the NLI call
                        pairs.append((wins[j], c))
                        index.append(("src", i, int(j)))
                for p in peers:
                    if clean[p]:
                        pairs.append((clean[p], c))
                        index.append(("peer", i, p))
            probs = nli_probs(pairs, cfg, cache, model_name=rcfg.get("nli_model")) if pairs else []
            per = [{"claim": c, "src_e": 0.0, "src_c": 0.0, "evidence": None, "evidence_id": None,
                    "peer_support": [], "peer_contra": []} for c in cl]
            for (kind, i, ref), pr in zip(index, probs):
                r = per[i]
                if kind == "src":
                    if pr["entailment"] > r["src_e"]:
                        r["src_e"], r["evidence"], r["evidence_id"] = pr["entailment"], wins[ref], win_src[ref]
                    if not r.get("_c_set"):  # contradiction only from the single most similar window:
                        r["src_c"], r["_c_set"] = pr["contradiction"], True  # max over many windows is too noisy
                else:
                    if pr["entailment"] > rcfg["entail_threshold"]:
                        r["peer_support"].append(ref)
                    elif pr["contradiction"] > rcfg["contra_threshold"]:
                        r["peer_contra"].append(ref)
            for r in per:
                if r["src_e"] > rcfg["entail_threshold"]:
                    r["label"] = "grounded"
                elif r["src_c"] > rcfg["contra_threshold"] or r["peer_contra"]:
                    r["label"] = "contradicted"
                elif r["peer_support"]:
                    r["label"] = "corroborated"
                else:
                    r["label"] = "unsupported"
                r["src_e"], r["src_c"] = round(r["src_e"], 3), round(r["src_c"], 3)
                r.pop("_c_set", None)
            rows = per

        n_cl = len(rows)
        counts = {k: sum(r["label"] == k for r in rows) for k in ["grounded", "corroborated", "contradicted", "unsupported"]}
        if n_cl:
            faith = counts["grounded"] / n_cl
            agree = max(0.0, (sum(bool(r["peer_support"]) for r in rows) - sum(bool(r["peer_contra"]) for r in rows)) / n_cl)
            h = (counts["contradicted"] + counts["unsupported"] + 0.5 * counts["corroborated"]) / n_cl
        else:  # declined to answer: nothing hallucinated, but nothing agreed either
            faith, agree, h = 1.0, 0.0, 0.0
        feats = {
            "faithfulness": faith,
            "cross_agreement": agree,
            "context_relevance": _rescale(float(np.mean(ctx_cos)), rcfg) if ctx_cos else 0.0,
            "answer_relevance": _rescale(ans_cos, rcfg),
        }
        contrib = {f: rcfg["weights"][f] * feats[f] for f in FEATURES}
        report["pipelines"][n] = {
            "answer": responses[n].get("answer", ""), "answer_clean": clean[n], "contexts": ctxs,
            "ctx_cos": [round(x, 3) for x in ctx_cos], "answer_cos": round(ans_cos, 3),
            "meta": responses[n].get("meta", {}), "claims": rows, "claim_method": method,
            "declined": method == "declined", "counts": counts, "n_claims": n_cl,
            "features": {k: round(v, 3) for k, v in feats.items()},
            "contrib": {k: round(v, 3) for k, v in contrib.items()},
            "trust": round(sum(contrib.values()), 3), "hallucination": round(h, 3),
        }

    ranking = sorted(names, key=lambda n: (-report["pipelines"][n]["trust"], report["pipelines"][n]["hallucination"]))
    report["ranking"] = ranking
    if len(ranking) > 1:
        gap = report["pipelines"][ranking[0]]["trust"] - report["pipelines"][ranking[1]]["trust"]
        report["margin"] = round(gap, 3)
        report["close_call"] = gap < rcfg["close_call_margin"]
    return report


def run(question: str, endpoints: list[dict], cfg: dict | None = None,
        on_response: Callable[[str, dict | None, str | None], None] | None = None,
        progress: Callable[[str], None] | None = None) -> dict:
    """Query every endpoint in parallel (callback fires in the caller's thread as each lands), then evaluate."""
    cfg = cfg or load_config()
    responses, errors = {}, {}
    with ThreadPoolExecutor(max_workers=max(1, len(endpoints))) as pool:
        futs = {pool.submit(query_pipeline, e["url"], question, cfg["rag"]["timeout_s"]): e["name"] for e in endpoints}
        for f in as_completed(futs):
            name = futs[f]
            try:
                responses[name] = f.result()
                if on_response:
                    on_response(name, responses[name], None)
            except Exception as err:  # noqa: BLE001
                errors[name] = f"{type(err).__name__}: {str(err)[:200]}"
                if on_response:
                    on_response(name, None, errors[name])
    responses = {e["name"]: responses[e["name"]] for e in endpoints if e["name"] in responses}
    report = evaluate(question, responses, cfg, progress) if responses else {"pipelines": {}, "ranking": []}
    report["errors"] = errors
    return report
