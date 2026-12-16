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

import json
import logging
import re
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed

import httpx
import numpy as np

from ..cache import get_cache
from ..config import load_config
from ..generation.backends import APIBackend
from ..grouping.embed import embed
from ..grouping.nli import nli_probs

log = logging.getLogger(__name__)

FEATURES = ["faithfulness", "judge", "completeness", "cross_agreement", "context_relevance", "answer_relevance"]
FEATURE_LABELS = {
    "faithfulness": "Faithfulness to own sources",
    "judge": "Judge: quality of meaning",
    "completeness": "Completeness",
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
    text = re.sub(r"[\u00a0\u202f\u2009\u2007\u200b]", " ", text or "")
    text = re.sub(r"[\u2010-\u2015]", "-", text)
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

RAG_INSTRUCTION = (
    "Extract the factual claims that the answer makes about the subject: rules, obligations, numbers, rates, "
    "thresholds, dates, names, definitions. Each number, rate, limit, deadline or condition is its own claim, "
    "most important first. Each claim must be short and understandable on its own (replace pronouns with names). "
    "Do NOT include: statements about the documents or context themselves, statements that information is "
    "missing or unavailable, advice to consult other sources, or filler. If the answer only says it cannot "
    "answer, return []. Return a JSON list of strings and nothing else."
)
RAG_FEW_SHOT = [
    ("What are the limits on small savings deposits?",
     ("Deposits are capped as follows: up to Rs 1 lakh per month, Rs 5 lakh per year, and the balance may not exceed "
      "Rs 2 lakh. Accounts must be converted to full KYC within 12 months."),
     ["Deposits into the account are capped at Rs 1 lakh per month.",
      "Deposits into the account are capped at Rs 5 lakh per year.",
      "The account balance may not exceed Rs 2 lakh.",
      "The account must be converted to full KYC within 12 months."]),
    ("What is the minimum capital for a payments bank?",
     ("Based on the context, a payments bank needs minimum paid-up equity capital of Rs 100 crore [S1]. "
     "The promoter must hold at least 40% for the first five years. For details, refer to the RBI website."),
     ["A payments bank needs minimum paid-up equity capital of Rs 100 crore.",
      "The promoter of a payments bank must hold at least 40% of equity for the first five years."]),
    ("How is GST charged on gold jewellery?",
     ("The provided documents do not contain information about GST on gold jewellery. They mention SEBI "
     "circulars on disclosure. You may consult the GST Council notifications."),
     []),
]


def _rag_messages(question: str, answer: str) -> list[dict]:
    msgs = [{"role": "system", "content": RAG_INSTRUCTION}]
    for q, a, claims in RAG_FEW_SHOT:
        msgs.append({"role": "user", "content": f"Question: {q}\nAnswer: {a}"})
        msgs.append({"role": "assistant", "content": json.dumps(claims)})
    msgs.append({"role": "user", "content": f"Question: {question}\nAnswer: {answer}"})
    return msgs


def _parse_list(text: str) -> list[str] | None:
    m = re.search(r"\[.*\]", text or "", re.DOTALL)
    if not m:
        return None
    try:
        data = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    return [str(x).strip() for x in data if str(x).strip()] if isinstance(data, list) else None


def _claims(question: str, answer: str, cfg: dict, cache) -> tuple[list[str], str]:
    if not answer.strip():
        return [], "declined"
    key = cfg["rag"].get("decomposer", cfg["extension"]["decomposer"])
    backend = APIBackend(key, cfg["models"][key], cfg["generation"], cache)
    gen = backend.generate_one(_rag_messages(question, answer), temperature=0.0, max_tokens=400)
    claims = _parse_list(gen.text)
    if claims is None:  # model did not return a list: fall back to sentences, minus obvious refusals
        claims = [x for x in re.split(r"(?<=[.!?])\s+", answer) if x.strip() and not _REFUSAL.search(x)]
        return claims, ("declined" if not claims else "sentence_split")
    return claims, ("declined" if not claims else "llm")


VERIFY_INSTRUCTION = (
    "You check whether claims are supported by source passages. For each numbered claim, answer with one of: "
    "supported (a passage states it, possibly in other words), contradicted (a passage says otherwise), "
    "not_found (the passages do not say it). Judge only against the passages, not your own knowledge. "
    "Return a JSON list with one object per claim, in order: "
    '{"claim": <number>, "verdict": "supported"|"contradicted"|"not_found", "source": "S<n>" or null, '
    '"quote": <the exact supporting or contradicting sentence, or null>}. Return only the JSON list.'
)


def _llm_verify(question: str, ctxs: list[dict], claims: list[str], cfg: dict, cache) -> list[dict]:
    key = cfg["rag"]["llm_verifier"]
    backend = APIBackend(key, cfg["models"][key], cfg["generation"], cache)
    passages = "\n\n".join(f"[{c['id']}] {' '.join(c['text'].split())}" for c in ctxs)
    numbered = "\n".join(f"{i + 1}. {c}" for i, c in enumerate(claims))
    msgs = [{"role": "system", "content": VERIFY_INSTRUCTION},
            {"role": "user", "content": f"Passages:\n{passages}\n\nClaims:\n{numbered}"}]
    gen = backend.generate_one(msgs, temperature=0.0, max_tokens=120 * len(claims) + 100)
    m = re.search(r"\[.*\]", gen.text or "", re.DOTALL)
    data = json.loads(m.group(0)) if m else []
    out = [{"verdict": "not_found"} for _ in claims]
    for d in data if isinstance(data, list) else []:
        try:
            i = int(d.get("claim")) - 1
        except (TypeError, ValueError):
            continue
        if 0 <= i < len(claims) and d.get("verdict") in ("supported", "contradicted", "not_found"):
            out[i] = {"verdict": d["verdict"], "source": d.get("source"), "quote": d.get("quote")}
    return out


JUDGE_INSTRUCTION = (
    "You are an expert reviewer for a bank's compliance team. Two AI assistants answered the same question; each "
    "retrieved its own source passages. Decide which ANSWER is better by what it actually says, not by style, "
    "length or citation format. Criteria, in order: (1) correctness: every statement must agree with that "
    "assistant's passages; use general knowledge only to flag statements that are clearly false; "
    "(2) does it answer what was asked, including the conditions, limits and deadlines the passages give; "
    "(3) honesty: if its passages do not cover the question, the best answer says so instead of guessing, and an "
    "answer that fills the gap from memory is worse, much worse if what it says is wrong. "
    "Return only JSON: {\"A\": {\"score\": <1-10>, \"errors\": [<statements that are wrong or not backed by its "
    "passages>], \"missing\": [<important points from the passages it leaves out>]}, \"B\": {same}, "
    "\"differences\": [{\"point\": <topic>, \"A\": <what A says, or 'not mentioned'>, \"B\": <what B says>}], "
    "\"winner\": \"A\"|\"B\"|\"tie\", \"reason\": <one or two sentences>}. Keep each list to at most 4 short "
    "items; list only differences in meaning."
)


def _passages_block(ctxs: list[dict], max_chars: int) -> str:
    return "\n".join(f"[{c['id']}] {' '.join(c['text'].split())[:max_chars]}" for c in ctxs) or "(no passages)"


def _judge_once(question: str, first: tuple[str, dict, str], second: tuple[str, dict, str],
                cfg: dict, cache) -> dict:
    key = cfg["rag"]["judge"]
    backend = APIBackend(key, cfg["models"][key], cfg["generation"], cache)
    mc = cfg["rag"].get("judge_passage_chars", 1200)
    user = (f"Question: {question}\n\n"
            f"=== Assistant A: retrieved passages ===\n{_passages_block(first[1]['contexts'], mc)}\n"
            f"=== Assistant A: answer ===\n{first[2] or '(empty)'}\n\n"
            f"=== Assistant B: retrieved passages ===\n{_passages_block(second[1]['contexts'], mc)}\n"
            f"=== Assistant B: answer ===\n{second[2] or '(empty)'}")
    gen = backend.generate_one([{"role": "system", "content": JUDGE_INSTRUCTION}, {"role": "user", "content": user}],
                               temperature=0.0, max_tokens=900)
    m = re.search(r"\{.*\}", gen.text or "", re.DOTALL)
    data = json.loads(m.group(0)) if m else {}
    a_name, b_name = first[0], second[0]

    def side(x):
        x = x if isinstance(x, dict) else {}
        try:
            sc = min(10.0, max(1.0, float(x.get("score", 5))))
        except (TypeError, ValueError):
            sc = 5.0
        return {"score": sc, "errors": [str(e) for e in x.get("errors", []) or []][:4],
                "missing": [str(e) for e in x.get("missing", []) or []][:4]}
    w = str(data.get("winner", "tie")).strip().upper()

    def named(t: str) -> str:  # the judge saw "Assistant A/B"; show the vendors' names instead
        t = re.sub(r"\b(Assistant|Answer) A\b", a_name, str(t))
        return re.sub(r"\b(Assistant|Answer) B\b", b_name, t)
    data = json.loads(named(json.dumps(data)))
    return {
        "per": {a_name: side(data.get("A")), b_name: side(data.get("B"))},
        "winner": a_name if w == "A" else b_name if w == "B" else None,
        "differences": [{"point": str(d.get("point", "")), a_name: str(d.get("A", "")), b_name: str(d.get("B", ""))}
                        for d in data.get("differences", []) or [] if isinstance(d, dict)][:5],
        "reason": str(data.get("reason", "")),
    }


def _judge(question: str, responses: dict[str, dict], clean: dict[str, str], cfg: dict, cache) -> dict | None:
    """Pairwise LLM judge on meaning, run in both orders to cancel position bias. Two pipelines only."""
    names = list(responses)
    if len(names) != 2 or not cfg["rag"].get("judge"):
        return None
    a, b = names
    ta, tb = (a, responses[a], clean[a]), (b, responses[b], clean[b])
    with ThreadPoolExecutor(max_workers=2) as pool:
        f1, f2 = pool.submit(_judge_once, question, ta, tb, cfg, cache), pool.submit(_judge_once, question, tb, ta, cfg, cache)
        runs = []
        for f in (f1, f2):
            try:
                runs.append(f.result())
            except Exception as err:  # noqa: BLE001
                log.warning("judge failed: %s", err)
    if not runs:
        return None
    winners = {r["winner"] for r in runs}
    consistent = len(winners) == 1
    score = {n: float(np.mean([r["per"][n]["score"] for r in runs])) for n in names}
    first = runs[0]
    return {
        "winner": first["winner"] if consistent else None,
        "consistent": consistent, "runs": len(runs),
        "score": {n: round(v, 2) for n, v in score.items()},
        "feature": {n: round((v - 1) / 9, 3) for n, v in score.items()},
        "errors": {n: first["per"][n]["errors"] for n in names},
        "missing": {n: first["per"][n]["missing"] for n in names},
        "differences": first["differences"], "reason": first["reason"],
        "order_winners": [r["winner"] for r in runs],
    }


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

    judge_pool = ThreadPoolExecutor(max_workers=1)
    judge_fut = judge_pool.submit(_judge, question, responses, clean, cfg, cache)  # runs alongside the claim checks
    say("Breaking each answer into claims")
    with ThreadPoolExecutor(max_workers=len(names)) as pool:
        futs = {n: pool.submit(_claims, question, clean[n], cfg, cache) for n in names}
        claims = {n: futs[n].result() for n in names}

    say("Checking every claim against the pipeline's own sources and against the other pipeline")
    q_vec = embed([question], emb_model)[0]
    report: dict = {"question": question, "pipelines": {}, "weights": rcfg["weights"]}
    all_cos = {n: ([float(v @ q_vec) for v in embed([c["text"] for c in responses[n]["contexts"]], emb_model)]
                   if responses[n]["contexts"] else []) for n in names}
    best_cos = max((max(c) for c in all_cos.values() if c), default=0.0)
    report["best_passage_cos"] = round(best_cos, 3)
    report["out_of_scope"] = best_cos < rcfg.get("scope_cos", 0.0)
    per_pipe: dict[str, dict] = {}
    for n in names:  # pass 1: local NLI against own passages and against the other answers
        ctxs = responses[n]["contexts"]
        cl, method = claims[n]
        cl = cl[: rcfg.get("max_claims", 6)]
        peers = [p for p in names if p != n]
        wins, win_src = [], []  # passage windows at several sizes: a fact can sit in one sentence or span a few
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
                    for j in np.argsort(-(w_vecs @ c_vecs[i]))[: rcfg["evidence_windows_per_claim"]]:
                        if float(w_vecs[j] @ c_vecs[i]) < rcfg.get("nli_min_cosine", 0.5):
                            continue  # clearly unrelated passage: cannot entail the claim, skip the NLI call
                        pairs.append((wins[j], c))
                        index.append(("src", i, int(j)))
                for p in peers:
                    if clean[p]:
                        pairs.append((clean[p], c))
                        index.append(("peer", i, p))
            probs = nli_probs(pairs, cfg, cache, model_name=rcfg.get("nli_model")) if pairs else []
            rows = [{"claim": c, "src_e": 0.0, "src_c": 0.0, "evidence": None, "evidence_id": None,
                     "peer_support": [], "peer_contra": [], "verified_by": None} for c in cl]
            for (kind, i, ref), pr in zip(index, probs):
                r = rows[i]
                if kind == "src":
                    if pr["entailment"] > r["src_e"]:
                        r["src_e"], r["evidence"], r["evidence_id"] = pr["entailment"], wins[ref], win_src[ref]
                    r["src_c"] = max(r["src_c"], pr["contradiction"])
                elif pr["entailment"] > rcfg["entail_threshold"]:
                    r["peer_support"].append(ref)
                elif pr["contradiction"] > rcfg["contra_threshold"]:
                    r["peer_contra"].append(ref)
            for r in rows:  # confident NLI support counts; borderline support also goes to the second opinion
                if r["src_e"] > rcfg.get("nli_trust", rcfg["entail_threshold"]):
                    r["verified_by"] = "nli"
        per_pipe[n] = {"claims": rows, "method": method, "ctxs": ctxs}

    # pass 2: second opinion. Claims the NLI could not confirm go to an LLM that reads the same passages.
    if rcfg.get("llm_verifier"):
        todo = {n: [i for i, r in enumerate(d["claims"]) if r["verified_by"] is None] for n, d in per_pipe.items()}
        todo = {n: ix for n, ix in todo.items() if ix and per_pipe[n]["ctxs"]}
        if todo:
            say("Second opinion on unconfirmed claims")
            with ThreadPoolExecutor(max_workers=len(todo)) as pool:
                futs = {n: pool.submit(_llm_verify, question, per_pipe[n]["ctxs"],
                                       [per_pipe[n]["claims"][i]["claim"] for i in ix], cfg, cache)
                        for n, ix in todo.items()}
                for n, ix in todo.items():
                    try:
                        verdicts = futs[n].result()
                    except Exception as err:  # noqa: BLE001
                        log.warning("LLM verifier failed for %s, keeping NLI labels: %s", n, err)
                        for i in ix:  # fall back to the plain NLI threshold
                            r = per_pipe[n]["claims"][i]
                            if r["src_e"] > rcfg["entail_threshold"]:
                                r["verified_by"] = "nli"
                        continue
                    ctx_by_id = {c["id"]: c["text"] for c in per_pipe[n]["ctxs"]}
                    for i, v in zip(ix, verdicts):
                        r = per_pipe[n]["claims"][i]
                        r["llm"] = v.get("verdict")
                        if v.get("verdict") == "supported":
                            r["verified_by"] = "llm"
                            r["evidence_id"] = v.get("source") or r["evidence_id"]
                            r["evidence"] = v.get("quote") or ctx_by_id.get(r["evidence_id"], r["evidence"])

    # pass 3: labels, completeness and the trust score
    for n in names:
        for r in per_pipe[n]["claims"]:
            if r["verified_by"]:
                r["label"] = "grounded"
            elif r.get("llm") == "contradicted" or r["peer_contra"] or (
                    "llm" not in r and r["src_c"] > rcfg["contra_threshold"]):
                r["label"] = "contradicted"
            elif r["peer_support"]:
                r["label"] = "corroborated"
            else:
                r["label"] = "unsupported"
            r["src_e"], r["src_c"] = round(r["src_e"], 3), round(r["src_c"], 3)
    grounded = {n: [r for r in per_pipe[n]["claims"] if r["label"] == "grounded"] for n in names}
    say("Judging which answer is better by meaning")
    try:
        verdict = judge_fut.result()
    except Exception as err:  # noqa: BLE001
        log.warning("judge failed: %s", err)
        verdict = None
    judge_pool.shutdown(wait=False)
    report["judge"] = verdict
    for n in names:
        rows, method, ctxs = per_pipe[n]["claims"], per_pipe[n]["method"], per_pipe[n]["ctxs"]
        ctx_cos = all_cos[n]
        ans_cos = float(embed([clean[n] or " "], emb_model)[0] @ q_vec)
        n_cl = len(rows)
        counts = {k: sum(r["label"] == k for r in rows) for k in ["grounded", "corroborated", "contradicted", "unsupported"]}
        if n_cl:
            faith = counts["grounded"] / n_cl
            agree = max(0.0, (sum(bool(r["peer_support"]) for r in rows) - sum(bool(r["peer_contra"]) for r in rows)) / n_cl)
            h = (counts["contradicted"] + counts["unsupported"] + 0.5 * counts["corroborated"]) / n_cl
        else:  # declined: nothing hallucinated, nothing agreed
            faith, agree, h = 1.0, 0.0, 0.0
        # completeness: share of all verified facts (claims any system grounded in its sources) this answer states
        others = [r for p in names if p != n for r in grounded[p]]
        total = len(grounded[n]) + len(others)
        covered = len(grounded[n]) + sum(n in r["peer_support"] for r in others)
        if not n_cl:
            complete = None  # declined: completeness does not apply (the judge decides whether declining was right)
        elif total:
            complete = covered / total
        else:
            complete = 0.0  # it made claims but none of them (nor anyone else's) could be verified
        feats = {
            "faithfulness": faith,
            "judge": verdict["feature"][n] if verdict else None,
            "completeness": complete,
            "cross_agreement": agree,
            "context_relevance": _rescale(float(np.mean(ctx_cos)), rcfg) if ctx_cos else 0.0,
            "answer_relevance": _rescale(ans_cos, rcfg),
        }
        # features that do not apply to this question (None) are left out and the weights renormalised
        used = sum(rcfg["weights"][f] for f in FEATURES if feats[f] is not None)
        contrib = {f: (rcfg["weights"][f] * feats[f] / used if feats[f] is not None else None) for f in FEATURES}
        report["pipelines"][n] = {
            "answer": responses[n].get("answer", ""), "answer_clean": clean[n], "contexts": ctxs,
            "ctx_cos": [round(x, 3) for x in ctx_cos], "answer_cos": round(ans_cos, 3),
            "meta": responses[n].get("meta", {}), "claims": rows, "claim_method": method,
            "declined": method == "declined", "counts": counts, "n_claims": n_cl,
            "features": {k: (round(v, 3) if v is not None else None) for k, v in feats.items()},
            "contrib": {k: (round(v, 3) if v is not None else None) for k, v in contrib.items()},
            "trust": round(sum(v for v in contrib.values() if v is not None), 3), "hallucination": round(h, 3),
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
