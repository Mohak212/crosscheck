"""'Compare RAG pipelines' tab: connect two live RAG endpoints, ask one question, rank them, score hallucinations."""

from __future__ import annotations

import hashlib
import html
import json
import time
from pathlib import Path

import pandas as pd
import streamlit as st

from crosscheck.rag.evaluate import FEATURE_LABELS, FEATURES, pipeline_info, run

ROOT = Path(__file__).resolve().parents[1]
RUNS_DIR = ROOT / "data" / "rag_runs"

PIPE_COLORS = ["#1d4ed8", "#c2410c", "#7c3aed"]
FEATURE_COLORS = {"faithfulness": "#15803d", "cross_agreement": "#1d4ed8",
                  "context_relevance": "#a16207", "answer_relevance": "#6b7280"}
FEATURE_HELP = {
    "faithfulness": "Share of the answer's claims that one of the pipeline's own retrieved passages entails (NLI).",
    "cross_agreement": "Share of the claims that the other pipeline's answer also states, minus the ones it contradicts (NLI).",
    "context_relevance": "How on-topic the retrieved passages are: embedding similarity to the question, rescaled to 0-1.",
    "answer_relevance": "How on-topic the answer itself is: embedding similarity to the question, rescaled to 0-1.",
}
# label -> (solid, tint, tag, meaning)
LABEL_STYLE = {
    "grounded": ("#15803d", "#dcfce7", "GROUNDED", "found in its own sources"),
    "corroborated": ("#b45309", "#fef3c7", "NOT IN SOURCES", "not in its sources, but the other pipeline says the same"),
    "contradicted": ("#b91c1c", "#fee2e2", "CONTRADICTED", "sources or the other pipeline say otherwise"),
    "unsupported": ("#b91c1c", "#fee2e2", "UNSUPPORTED", "not in its sources and nobody backs it"),
}

# Questions over the shared RBI / SEBI corpus where the two demo pipelines behave differently.
RAG_PRESETS = [
    ("CRILC reporting", "What is CRILC and which lenders must report to it?"),
    ("Sovereign Gold Bonds", "What is the interest rate payable on Sovereign Gold Bonds and how often is it paid?"),
    ("Priority sector", "What are the priority sector lending targets for domestic commercial banks?"),
    ("Geo-tagging", "What does the RBI require banks to do about geo-tagging of payment system touch points?"),
    ("Long Form Audit Report", "What is the Long Form Audit Report (LFAR) and who has to prepare it?"),
]


def _esc(s: str) -> str:
    return html.escape(s or "")


def _save_run(report: dict, endpoints: list[dict]) -> None:
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256(json.dumps([report["question"], [e["url"] for e in endpoints]]).encode()).hexdigest()[:16]
    slim = {"question": report["question"], "ranking": report["ranking"], "margin": report.get("margin"),
            "endpoints": endpoints, "time": time.strftime("%Y-%m-%d %H:%M"),
            "pipelines": {n: {k: p[k] for k in ["features", "contrib", "trust", "hallucination", "counts",
                                                 "n_claims", "declined", "meta"]}
                          for n, p in report["pipelines"].items()}}
    (RUNS_DIR / f"{key}.json").write_text(json.dumps(slim, indent=1), encoding="utf-8")


@st.cache_data(ttl=20, show_spinner=False)
def _probe(url: str) -> dict | None:
    try:
        return pipeline_info(url, timeout=3)
    except Exception:  # noqa: BLE001
        return None


def _connect_panel(cfg: dict) -> list[dict]:
    if "rag_endpoints" not in st.session_state:
        st.session_state["rag_endpoints"] = [dict(e) for e in cfg["rag"]["endpoints"]]
    eps = st.session_state["rag_endpoints"]
    cols = st.columns(len(eps))
    live = []
    for i, (col, ep) in enumerate(zip(cols, eps)):
        with col:
            color = PIPE_COLORS[i % len(PIPE_COLORS)]
            url = st.text_input(f"Pipeline {chr(65 + i)} endpoint", value=ep["url"], key=f"rag_url_{i}")
            ep["url"] = url.strip()
            info = _probe(ep["url"]) if ep["url"] else None
            if info:
                ep["name"] = info.get("name", ep["name"])
                st.markdown(
                    f'<div class="rg-conn" style="border-left:5px solid {color}">'
                    f'<div><span class="rg-dot on"></span><b>{_esc(ep["name"])}</b> <span class="rg-muted">online</span></div>'
                    f'<div class="rg-muted">{_esc(info.get("description", ""))}</div>'
                    f'<div class="rg-chips"><span>retriever: {_esc(str(info.get("retriever")))}</span>'
                    f'<span>top-k: {_esc(str(info.get("top_k")))}</span><span>generator: {_esc(str(info.get("model")))}</span></div>'
                    "</div>", unsafe_allow_html=True)
                live.append({"name": ep["name"], "url": ep["url"], "color": color})
            else:
                st.markdown(
                    f'<div class="rg-conn" style="border-left:5px solid #9ca3af">'
                    f'<div><span class="rg-dot"></span><b>{_esc(ep.get("name", "Pipeline"))}</b> '
                    f'<span class="rg-muted">not reachable</span></div>'
                    f'<div class="rg-muted">Start it with <code>run_rags.bat</code>, or point this at any RAG that '
                    f'implements <code>POST /query</code>.</div></div>', unsafe_allow_html=True)
    with st.expander("How do I plug in my own RAG pipeline?"):
        st.markdown(
            "Any RAG system can be compared if it exposes two HTTP routes:\n\n"
            "```\nGET  /info   -> {\"name\", \"description\", \"retriever\", \"top_k\", \"model\"}\n"
            "POST /query  {\"question\": \"...\"}\n"
            "          -> {\"answer\": \"...\", \"contexts\": [{\"id\": \"S1\", \"source\": \"...\", \"text\": \"...\"}]}\n```\n"
            "CrossCheck never looks inside the pipeline. It only needs the answer and the passages it retrieved, "
            "so the same check works for any vendor, model or vector store.")
    return live


def _live_card(slot, name: str, color: str, state: dict) -> None:
    s = state[name]
    if s["err"]:
        body = f'<div class="rg-err">{_esc(s["err"])}</div>'
        chip = '<span class="rg-chip" style="background:#b91c1c">failed</span>'
    elif s["resp"] is None:
        body = '<div class="rg-muted"><i>retrieving passages and generating…</i></div>'
        chip = '<span class="rg-chip" style="background:#6b7280">waiting</span>'
    else:
        r = s["resp"]
        meta = r.get("meta", {})
        ans = r.get("answer", "")
        body = (f'<div class="rg-ans">{_esc(ans[:700] + ("…" if len(ans) > 700 else ""))}</div>'
                f'<div class="rg-muted">{len(r.get("contexts", []))} passages retrieved · '
                f'{meta.get("roundtrip_s", "?")}s{" · cached" if meta.get("cached") else ""}</div>')
        chip = '<span class="rg-chip" style="background:#15803d">answered</span>'
    slot.markdown(f'<div class="rg-card" style="border-top:5px solid {color}">'
                  f'<div class="rg-head"><b>{_esc(name)}</b>{chip}</div>{body}</div>', unsafe_allow_html=True)


def _verdict(report: dict, colors: dict) -> None:
    rk = report["ranking"]
    P = report["pipelines"]
    if len(rk) < 2:
        return
    if report.get("close_call"):
        head = f"Too close to call: {_esc(rk[0])} and {_esc(rk[1])} score within {report['margin']:.2f}"
    else:
        head = f"{_esc(rk[0])} is the more trustworthy pipeline for this question"
    tiles = ""
    for i, n in enumerate(rk):
        p = P[n]
        hc = "#15803d" if p["hallucination"] < 0.2 else "#b45309" if p["hallucination"] < 0.5 else "#b91c1c"
        tiles += (f'<div class="rg-tile" style="border-top:5px solid {colors[n]}">'
                  f'<div class="rg-rank">#{i + 1}</div><div class="rg-tname">{_esc(n)}</div>'
                  f'<div class="rg-big">{p["trust"]:.2f}</div><div class="rg-muted">trust score</div>'
                  f'<div class="rg-big" style="color:{hc}">{p["hallucination"] * 100:.0f}%</div>'
                  f'<div class="rg-muted">hallucination rate · {p["n_claims"]} claims checked'
                  f'{" · declined to answer" if p["declined"] else ""}</div></div>')
    st.markdown(f'<div class="rg-verdict"><div class="rg-vhead">{head}</div>'
                f'<div class="rg-tiles">{tiles}</div></div>', unsafe_allow_html=True)


def _features_section(report: dict, colors: dict) -> None:
    rk = report["ranking"]
    P = report["pipelines"]
    w = report["weights"]
    st.markdown("### How the ranking was computed")
    st.caption("Trust = weighted sum of four features, each between 0 and 1. The weights are fixed in "
               "configs/default.yaml and were set before any testing, not tuned on these questions.")

    rows = []
    for f in FEATURES:
        row = {"Feature": FEATURE_LABELS[f], "Weight": f"{w[f]:.2f}"}
        for n in rk:
            row[n] = f'{P[n]["features"][f]:.2f}  (+{P[n]["contrib"][f]:.3f})'
        rows.append(row)
    total = {"Feature": "Trust score", "Weight": "1.00"}
    for n in rk:
        total[n] = f'{P[n]["trust"]:.3f}'
    rows.append(total)
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)

    bars = ""
    for n in rk:
        segs = ""
        for f in FEATURES:
            v = P[n]["contrib"][f]
            if v <= 0:
                continue
            txt = f"{v:.2f}" if v >= 0.05 else ""
            segs += (f'<div class="rg-seg" style="width:{v * 100:.2f}%;background:{FEATURE_COLORS[f]}" '
                     f'title="{FEATURE_LABELS[f]}: {P[n]["features"][f]:.2f} x {w[f]:.2f} = {v:.3f}">{txt}</div>')
        bars += (f'<div class="rg-brow"><div class="rg-bname" style="border-left:5px solid {colors.get(n, "#111")}">'
                 f'{_esc(n)}</div><div class="rg-btrack">{segs}</div><div class="rg-bval">{P[n]["trust"]:.2f}</div></div>')
    legend = "".join(f'<span><i style="background:{FEATURE_COLORS[f]}"></i>{FEATURE_LABELS[f]}</span>' for f in FEATURES)
    st.markdown(f'<div class="rg-bars"><div class="rg-legend">{legend}</div>{bars}'
                '<div class="rg-muted" style="margin-top:4px">bar length = trust score (0 to 1); '
                'each segment = feature value x weight</div></div>', unsafe_allow_html=True)
    cols = st.columns(len(FEATURES))
    for c, f in zip(cols, FEATURES):
        c.markdown(f'<div class="rg-fdef" style="border-left:4px solid {FEATURE_COLORS[f]}">'
                   f'<b>{FEATURE_LABELS[f]}</b> · weight {w[f]:.2f}<br>{FEATURE_HELP[f]}</div>',
                   unsafe_allow_html=True)


def _pipeline_detail(name: str, p: dict, color: str, rank: int) -> None:
    counts = p["counts"]
    legend = " ".join(
        f'<span class="rg-pill" style="background:{LABEL_STYLE[k][0]}">{counts[k]} {LABEL_STYLE[k][2].lower()}</span>'
        for k in ["grounded", "corroborated", "contradicted", "unsupported"] if counts.get(k))
    st.markdown(f'<div class="rg-dhead" style="border-left:6px solid {color}">#{rank} {_esc(name)}'
                f'<span class="rg-muted"> · {p["meta"].get("model", "")}</span><div>{legend}</div></div>',
                unsafe_allow_html=True)
    if p["declined"]:
        st.info("This pipeline said its sources do not contain the answer. Nothing was hallucinated, "
                "but it also gave the user nothing to act on.")
        st.markdown(f'<div class="rg-ans">{_esc(p["answer_clean"])}</div>', unsafe_allow_html=True)
    for r in p["claims"]:
        solid, tint, tag, meaning = LABEL_STYLE[r["label"]]
        ev = ""
        if r["label"] == "grounded" and r.get("evidence"):
            snippet = r["evidence"][:240] + ("…" if len(r["evidence"]) > 240 else "")
            ev = (f'<div class="rg-ev">[{_esc(r["evidence_id"])}] “{_esc(snippet)}” '
                  f'<span class="rg-muted">(entailment {r["src_e"]:.2f})</span></div>')
        else:
            bits = [f"best match in its sources: entailment {r['src_e']:.2f}"]
            if r["peer_support"]:
                bits.append("stated by " + ", ".join(r["peer_support"]))
            if r["peer_contra"]:
                bits.append("contradicted by " + ", ".join(r["peer_contra"]))
            ev = f'<div class="rg-ev rg-muted">{_esc(" · ".join(bits))}</div>'
        st.markdown(f'<div class="rg-claim" style="background:{tint};border-left:6px solid {solid}">'
                    f'<span class="rg-tag" style="background:{solid}">{tag}</span>{_esc(r["claim"])}'
                    f'<div class="rg-muted" style="font-size:.8rem">{meaning}</div>{ev}</div>',
                    unsafe_allow_html=True)
    with st.expander(f"Passages {name} retrieved ({len(p['contexts'])})"):
        for c, cos in zip(p["contexts"], p["ctx_cos"] or [None] * len(p["contexts"])):
            st.markdown(f"**[{c['id']}]** {c.get('source', '')}  \n"
                        f"<span class='rg-muted'>similarity to question: {cos:.2f}</span>", unsafe_allow_html=True)
            st.caption(c["text"][:900])
    with st.expander("Full answer as returned"):
        st.write(p["answer"])


def render_rag(cfg: dict) -> None:
    st.markdown('<div class="rg-hero"><div class="rg-htitle">Compare RAG pipelines</div>'
                '<div class="rg-hsub">Two RAG systems built for the same business answer the same question. '
                'CrossCheck ranks them and measures how much of each answer is hallucinated, with no reference '
                'answer and no access to the pipelines\' internals.</div></div>', unsafe_allow_html=True)

    st.markdown("#### 1 · Connected pipelines")
    live = _connect_panel(cfg)
    colors = {e["name"]: e["color"] for e in live}

    st.markdown("#### 2 · Ask a question")
    cols = st.columns(len(RAG_PRESETS))
    for col, (label, q) in zip(cols, RAG_PRESETS):
        if col.button(label, use_container_width=True, key=f"rp_{label}"):
            st.session_state["rag_q"] = q
            st.rerun()
    question = st.text_area("Question for both pipelines", key="rag_q", height=80,
                            placeholder="e.g. What is CRILC and which lenders must report to it?")
    go = st.button("Run comparison", type="primary", disabled=len(live) < 2 or not question.strip(), key="rag_go")
    if len(live) < 2:
        st.warning("Two pipelines need to be online to compare them.")

    if go:
        st.session_state.pop("rag_report", None)
        st.markdown("#### 3 · Live answers")
        slots = dict(zip([e["name"] for e in live], st.columns(len(live))))
        state = {e["name"]: {"resp": None, "err": None} for e in live}
        holders = {e["name"]: slots[e["name"]].empty() for e in live}  # one placeholder per pipeline, redrawn in place
        for e in live:
            _live_card(holders[e["name"]], e["name"], e["color"], state)

        def on_response(name, resp, err):
            state[name]["resp"], state[name]["err"] = resp, err
            _live_card(holders[name], name, colors[name], state)

        status = st.status("Querying both pipelines…", expanded=True)

        def progress(msg):
            status.write(msg + "…")

        t0 = time.monotonic()
        report = run(question.strip(), [{"name": e["name"], "url": e["url"]} for e in live], cfg,
                     on_response=on_response, progress=progress)
        status.update(label=f"Done in {time.monotonic() - t0:.0f}s", state="complete", expanded=False)
        if report.get("pipelines"):
            _save_run(report, [{"name": e["name"], "url": e["url"]} for e in live])
        st.session_state["rag_report"] = report
        st.session_state["rag_colors"] = colors

    report = st.session_state.get("rag_report")
    if not report:
        return
    colors = {**st.session_state.get("rag_colors", {}), **colors}
    for i, n in enumerate(report.get("pipelines", {})):
        colors.setdefault(n, PIPE_COLORS[i % len(PIPE_COLORS)])
    for n, err in report.get("errors", {}).items():
        st.error(f"{n}: {err}")
    if len(report.get("ranking", [])) < 2:
        return

    st.markdown("#### 4 · Verdict")
    _verdict(report, colors)
    _features_section(report, colors)

    st.markdown("### Claim-by-claim hallucination check")
    st.caption("Each answer is split into short factual claims. Every claim is checked by an NLI model against the "
               "passages that pipeline itself retrieved, and against the other pipeline's answer.")
    cols = st.columns(len(report["ranking"]))
    for i, (c, n) in enumerate(zip(cols, report["ranking"])):
        with c:
            _pipeline_detail(n, report["pipelines"][n], colors[n], i + 1)


def render_rag_results() -> None:
    """Summary of scripts/rag_benchmark.py, written in the same plain style as the pilot write-up."""
    path = ROOT / "results" / "tables" / "rag_benchmark.csv"
    st.header("RAG pipeline comparison")
    if not path.exists():
        st.info("No RAG benchmark yet. Run `python scripts/rag_benchmark.py` with both pipelines online.")
        return
    df = pd.read_csv(path)
    nq = df["qid"].nunique()
    names = list(dict.fromkeys(df["pipeline"]))
    st.markdown(
        f"**Setup.** {len(names)} RAG pipelines built for the same use case (a compliance helpdesk over "
        f"RBI and SEBI circulars) answered the same {nq} questions. They share the document store but differ in "
        "retriever, number of passages, prompt and generator. Each was queried only through its HTTP endpoint. "
        "No reference answers were used: every number below is CrossCheck's own score, computed from the answers "
        "and the passages each pipeline retrieved.")

    rows = []
    for n in names:
        d = df[df["pipeline"] == n]
        claims = d["n_claims"].sum()
        rows.append({
            "Pipeline": n,
            "Ranked first": f"{int((d['rank'] == 1).sum())} / {nq}",
            "Mean trust": f"{d['trust'].mean():.2f}",
            "Mean hallucination rate": f"{d['hallucination'].mean() * 100:.0f}%",
            "Claims checked": int(claims),
            "Grounded in own sources": f"{d['n_grounded'].sum() / claims * 100:.0f}%" if claims else "n/a",
            "Contradicted": int(d["n_contradicted"].sum()),
            "Declined to answer": int(d["declined"].sum()),
        })
    st.markdown("**Table R1.** Per-pipeline summary.")
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)

    feat = df.groupby("pipeline")[FEATURES].mean().reindex(names).T
    feat.index = [FEATURE_LABELS[f] for f in feat.index]
    st.markdown("**Table R2.** Mean value of each ranking feature (0 to 1).")
    st.dataframe(feat.style.format("{:.2f}"), use_container_width=True)

    per_q = []
    for qid, d in df.groupby("qid", sort=True):
        r = {"#": qid, "Question": d["question"].iloc[0],
             "Ranked first": d.sort_values("rank")["pipeline"].iloc[0] + (" (close call)" if d["close_call"].iloc[0] else "")}
        for n in names:
            x = d[d["pipeline"] == n].iloc[0]
            r[f"{n}: trust"] = round(x["trust"], 2)
            r[f"{n}: halluc."] = "declined" if x["declined"] else f"{x['hallucination'] * 100:.0f}%"
        per_q.append(r)
    st.markdown("**Table R3.** Per question.")
    st.dataframe(pd.DataFrame(per_q), hide_index=True, use_container_width=True)

    st.markdown(
        "**Reading the numbers.** A claim counts as hallucinated when the pipeline's own retrieved passages do not "
        "entail it. A claim can be true and still count here: if the generator added it from memory, the user cannot "
        "trace it to a source, which is the failure a compliance team cares about. When a pipeline says its sources "
        "do not cover the question, nothing is counted as hallucinated, but it gets no credit for agreement either. "
        "The NLI checker is a DeBERTa-v3-base cross-encoder and can miss paraphrases of badly formatted PDF text, so "
        "rates are upper bounds; a manual audit of a sample of claim labels is the next step.")
