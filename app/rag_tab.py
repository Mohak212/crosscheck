"""'Evaluate RAG vendors' tab: two live RAG systems for the same business answer one question; CrossCheck ranks
them and finds the hallucinated claims, with no answer key and no access to the systems' internals."""

from __future__ import annotations

import hashlib
import html
import json
import time
from pathlib import Path

import pandas as pd
import streamlit as st
import yaml

from crosscheck.rag.evaluate import FEATURE_LABELS, FEATURES, pipeline_info, run

ROOT = Path(__file__).resolve().parents[1]
RUNS_DIR = ROOT / "data" / "rag_runs"
KEY_PATH = ROOT / "data" / "rag_eval" / "answer_key.yaml"

PIPE_COLORS = ["#1d4ed8", "#c2410c", "#7c3aed"]
FEATURE_COLORS = {"faithfulness": "#15803d", "completeness": "#0e7490", "cross_agreement": "#1d4ed8",
                  "context_relevance": "#a16207", "answer_relevance": "#64748b"}
FEATURE_HELP = {
    "faithfulness": "Share of the answer's claims that one of the system's own retrieved passages supports (NLI).",
    "completeness": "Share of all verified facts (claims any system backed with its sources) that this answer also states.",
    "cross_agreement": "Share of its claims that the other system's answer also makes, minus contradictions (NLI).",
    "context_relevance": "How closely the retrieved passages match the question (embedding similarity, rescaled).",
    "answer_relevance": "How closely the answer addresses the question (embedding similarity, rescaled).",
}
# label -> (solid, tint, tag, meaning)
LABEL_STYLE = {
    "grounded": ("#15803d", "#f0fdf4", "SUPPORTED", "backed by a passage this system retrieved"),
    "corroborated": ("#b45309", "#fffbeb", "NOT IN SOURCES", "not in its own passages, but the other system says the same"),
    "contradicted": ("#b91c1c", "#fef2f2", "CONTRADICTED", "its passages or the other system say otherwise"),
    "unsupported": ("#b91c1c", "#fef2f2", "UNSUPPORTED", "not in its passages and nobody backs it"),
}
PRESET_IDS = ["dsib_bucket3", "forex_alert", "ppi_small", "p2p_lender", "sgb_rate", "income_tax"]
PRESET_LABELS = {"dsib_bucket3": "D-SIB capital buffer", "forex_alert": "Forex Alert List", "ppi_small": "Prepaid card limits",
                 "p2p_lender": "P2P lending cap", "income_tax": "Income tax (not covered)", "card_activation": "Unused credit card", "crilc_who": "CRILC reporting", "lfar": "Audit report (LFAR)",
                 "kyc_update": "KYC re-verification", "p2p_borrower": "P2P lending limits",
                 "sgb_rate": "Gold bond rate (not in docs)"}


def _esc(s: str) -> str:
    return html.escape(s or "")


@st.cache_data(show_spinner=False)
def _answer_key() -> dict[str, dict]:
    if not KEY_PATH.exists():
        return {}
    return {x["id"]: x for x in yaml.safe_load(KEY_PATH.read_text(encoding="utf-8"))["questions"]}


def _save_run(report: dict, endpoints: list[dict]) -> None:
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256(json.dumps([report["question"], [e["url"] for e in endpoints]]).encode()).hexdigest()[:16]
    slim = {"question": report["question"], "ranking": report["ranking"], "time": time.strftime("%Y-%m-%d %H:%M"),
            "pipelines": {n: {k: p[k] for k in ["features", "trust", "hallucination", "counts", "n_claims", "declined"]}
                          for n, p in report["pipelines"].items()}}
    (RUNS_DIR / f"{key}.json").write_text(json.dumps(slim, indent=1), encoding="utf-8")


@st.cache_data(ttl=20, show_spinner=False)
def _probe(url: str) -> dict | None:
    try:
        return pipeline_info(url, timeout=3)
    except Exception:  # noqa: BLE001
        return None


@st.cache_data(ttl=600, show_spinner=False)
def _documents(url: str) -> list[dict]:
    import httpx

    try:
        return httpx.get(url.rstrip("/") + "/documents", timeout=5).json()
    except Exception:  # noqa: BLE001
        return []


# ------------------------------------------------------------------ vendors + knowledge base

def _vendors(cfg: dict) -> list[dict]:
    if "rag_endpoints" not in st.session_state:
        st.session_state["rag_endpoints"] = [dict(e) for e in cfg["rag"]["endpoints"]]
    eps = st.session_state["rag_endpoints"]
    cols = st.columns(len(eps))
    live = []
    for i, (col, ep) in enumerate(zip(cols, eps)):
        color = PIPE_COLORS[i % len(PIPE_COLORS)]
        with col:
            info = _probe(ep["url"]) if ep["url"] else None
            if info:
                ep["name"] = info.get("name", ep["name"])
                live.append({"name": ep["name"], "url": ep["url"], "color": color})
            status = ('<span class="rg-dot on"></span>online' if info else '<span class="rg-dot"></span>offline')
            st.markdown(
                f'<div class="rg-vendor" style="border-top:5px solid {color if info else "#9ca3af"}">'
                f'<div class="rg-vtop"><span class="rg-vlabel">Vendor {chr(65 + i)}</span>'
                f'<span class="rg-muted">{status}</span></div>'
                f'<div class="rg-vname">{_esc(ep.get("name", "Pipeline"))}</div>'
                f'<div class="rg-muted">{_esc((info or {}).get("description", "Start it with run_rags.bat"))}</div>'
                + (f'<div class="rg-chips"><span>{_esc(str(info.get("retriever")))} retrieval</span>'
                   f'<span>top-{_esc(str(info.get("top_k")))} passages</span>'
                   f'<span>{_esc(str(info.get("model")))}</span></div>'
                   f'<a class="rg-open" href="{_esc(ep["url"])}" target="_blank">Open vendor app ↗</a>' if info else "")
                + "</div>", unsafe_allow_html=True)
            with st.popover("Change endpoint"):
                ep["url"] = st.text_input("Endpoint URL", value=ep["url"], key=f"rag_url_{i}").strip()
                st.caption("Any RAG system can be evaluated if it exposes POST /query returning its answer and the "
                           "passages it retrieved, plus GET /info.")
    if live:
        docs = _documents(live[0]["url"])
        if docs:
            with st.expander(f"Shared knowledge base: {len(docs)} RBI and SEBI documents. Ask about any of these."):
                rbi = [d for d in docs if d["domain"] == "RBI"]
                sebi = [d for d in docs if d["domain"] != "RBI"]
                c1, c2 = st.columns(2)
                c1.markdown("**RBI circulars and master directions**\n\n" + "\n".join(
                    f"- {_esc(d['title'])} <span class='rg-muted'>{_esc(str(d['date']))}</span>" for d in rbi),
                    unsafe_allow_html=True)
                c2.markdown("**SEBI guidelines and circulars**\n\n" + "\n".join(
                    f"- {_esc(d['title'])}" for d in sebi), unsafe_allow_html=True)
    return live


# ------------------------------------------------------------------ live cards

def _live_card(slot, name: str, color: str, state: dict) -> None:
    s = state[name]
    if s["err"]:
        body, chip = f'<div class="rg-err">{_esc(s["err"])}</div>', ("failed", "#b91c1c")
    elif s["resp"] is None:
        body, chip = '<div class="rg-muted"><i>retrieving passages and generating…</i></div>', ("waiting", "#6b7280")
    else:
        r = s["resp"]
        meta = r.get("meta", {})
        ans = r.get("answer", "")
        body = (f'<div class="rg-ans">{_esc(ans[:900] + ("…" if len(ans) > 900 else ""))}</div>'
                f'<div class="rg-muted">{len(r.get("contexts", []))} passages · {meta.get("roundtrip_s", "?")}s'
                f'{" · cached" if meta.get("cached") else ""}</div>')
        chip = ("answered", "#15803d")
    slot.markdown(f'<div class="rg-card" style="border-top:5px solid {color}"><div class="rg-head"><b>{_esc(name)}</b>'
                  f'<span class="rg-chip" style="background:{chip[1]}">{chip[0]}</span></div>{body}</div>',
                  unsafe_allow_html=True)


# ------------------------------------------------------------------ results

def _meter(value: float, good_low: bool = True) -> str:
    color = ("#15803d" if value < 0.2 else "#b45309" if value < 0.5 else "#b91c1c") if good_low else \
            ("#15803d" if value >= 0.6 else "#b45309" if value >= 0.4 else "#b91c1c")
    return (f'<div class="rg-meter"><div style="width:{max(value, 0.02) * 100:.0f}%;background:{color}"></div></div>')


def _scorecards(report: dict, colors: dict) -> None:
    rk, P = report["ranking"], report["pipelines"]
    if report.get("out_of_scope"):
        decl = [n for n in rk if P[n]["declined"]]
        head = ("Neither knowledge base covers this question. The right behaviour is to decline"
                + (f": {', '.join(decl)} did." if decl else ", and neither system did."))
        st.markdown(f'<div class="rg-banner warn">{_esc(head)}</div>', unsafe_allow_html=True)
    elif report.get("close_call"):
        st.markdown(f'<div class="rg-banner">Too close to call: the trust scores differ by only '
                    f'{report["margin"]:.2f}. Review both answers.</div>', unsafe_allow_html=True)
    else:
        st.markdown(f'<div class="rg-banner good">Trust <b>{_esc(rk[0])}</b> for this question</div>',
                    unsafe_allow_html=True)
    cols = st.columns(len(rk))
    for i, (c, n) in enumerate(zip(cols, rk)):
        p = P[n]
        h = p["hallucination"]
        feats = "".join(
            f'<div class="rg-frow"><span>{FEATURE_LABELS[f]}</span>{_meter(p["features"][f], good_low=False)}'
            f'<b>{p["features"][f]:.2f}</b></div>' for f in FEATURES)
        cnt = p["counts"]
        pills = " ".join(f'<span class="rg-pill" style="background:{LABEL_STYLE[k][0]}">{cnt[k]} {LABEL_STYLE[k][2].lower()}</span>'
                         for k in LABEL_STYLE if cnt.get(k))
        note = "declined to answer" if p["declined"] else f"{p['n_claims']} claims checked"
        c.markdown(
            f'<div class="rg-score" style="border-top:6px solid {colors[n]}">'
            f'<div class="rg-vtop"><span class="rg-rankb">#{i + 1}</span><span class="rg-muted">{_esc(p["meta"].get("model", ""))}</span></div>'
            f'<div class="rg-vname">{_esc(n)}</div>'
            f'<div class="rg-kpis"><div><div class="rg-big">{p["trust"]:.2f}</div><div class="rg-muted">trust score</div></div>'
            f'<div><div class="rg-big" style="color:{"#15803d" if h < 0.2 else "#b45309" if h < 0.5 else "#b91c1c"}">{h * 100:.0f}%</div>'
            f'<div class="rg-muted">hallucinated · {note}</div></div></div>'
            f'{_meter(h)}<div style="margin:6px 0 10px 0">{pills}</div>{feats}</div>', unsafe_allow_html=True)


def _claims_column(name: str, p: dict, color: str) -> None:
    st.markdown(f'<div class="rg-dhead" style="border-left:6px solid {color}">{_esc(name)}</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="rg-answer">{_esc(p["answer_clean"])}</div>', unsafe_allow_html=True)
    if p["declined"]:
        st.markdown('<div class="rg-muted">No factual claims: the system said its sources do not cover the question.</div>',
                    unsafe_allow_html=True)
    rows = []
    for r in p["claims"]:
        solid, tint, tag, meaning = LABEL_STYLE[r["label"]]
        if r.get("evidence") and r["label"] == "grounded":
            how = "second-opinion check" if r.get("verified_by") == "llm" else f'NLI support {r["src_e"]:.2f}'
            detail = (f'<b>Source [{_esc(str(r["evidence_id"]))}]</b> ({how}):<br>“{_esc(str(r["evidence"])[:500])}”')
        else:
            bits = [f"best match in its own passages: support {r['src_e']:.2f}"]
            if r.get("evidence"):
                bits.append(f"closest passage [{r['evidence_id']}]: “{r['evidence'][:300]}”")
            if r["peer_support"]:
                bits.append("the other system also says this: " + ", ".join(r["peer_support"]))
            if r["peer_contra"]:
                bits.append("contradicted by: " + ", ".join(r["peer_contra"]))
            detail = "<br>".join(_esc(b) for b in bits)
        rows.append(f'<details class="rg-claim" style="background:{tint};border-left:6px solid {solid}">'
                    f'<summary><span class="rg-tag" style="background:{solid}">{tag}</span>{_esc(r["claim"])}</summary>'
                    f'<div class="rg-ev">{meaning}.<br>{detail}</div></details>')
    st.markdown("".join(rows), unsafe_allow_html=True)
    with st.expander(f"Passages {name} retrieved ({len(p['contexts'])})"):
        for c, cos in zip(p["contexts"], p["ctx_cos"] or [0.0] * len(p["contexts"])):
            st.markdown(f"**[{c['id']}]** {c.get('source', '')} <span class='rg-muted'>· match {cos:.2f}</span>",
                        unsafe_allow_html=True)
            st.caption(c["text"][:900])


def _how_scored(report: dict, colors: dict) -> None:
    rk, P, w = report["ranking"], report["pipelines"], report["weights"]
    rows = []
    for f in FEATURES:
        row = {"Feature": FEATURE_LABELS[f], "Weight": f"{w[f]:.2f}"}
        for n in rk:
            row[n] = f'{P[n]["features"][f]:.2f} → +{P[n]["contrib"][f]:.3f}'
        rows.append(row)
    rows.append({"Feature": "Trust score", "Weight": "1.00", **{n: f'{P[n]["trust"]:.3f}' for n in rk}})
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    bars = ""
    for n in rk:
        segs = "".join(
            f'<div class="rg-seg" style="width:{P[n]["contrib"][f] * 100:.2f}%;background:{FEATURE_COLORS[f]}" '
            f'title="{FEATURE_LABELS[f]}: {P[n]["features"][f]:.2f} x {w[f]:.2f}">'
            f'{P[n]["contrib"][f]:.2f}</div>' if P[n]["contrib"][f] >= 0.04 else
            f'<div class="rg-seg" style="width:{P[n]["contrib"][f] * 100:.2f}%;background:{FEATURE_COLORS[f]}"></div>'
            for f in FEATURES if P[n]["contrib"][f] > 0)
        bars += (f'<div class="rg-brow"><div class="rg-bname" style="border-left:5px solid {colors[n]}">{_esc(n)}</div>'
                 f'<div class="rg-btrack">{segs}</div><div class="rg-bval">{P[n]["trust"]:.2f}</div></div>')
    legend = "".join(f'<span><i style="background:{FEATURE_COLORS[f]}"></i>{FEATURE_LABELS[f]} '
                     f'(weight {w[f]:.2f})</span>' for f in FEATURES)
    st.markdown(f'<div class="rg-bars"><div class="rg-legend">{legend}</div>{bars}</div>', unsafe_allow_html=True)
    st.markdown(
        "<div class='rg-muted'>Each answer is split into short factual claims. A DeBERTa-v3-large NLI model checks "
        "every claim against the passages that system itself retrieved, and against the other system's answer; "
        "claims the NLI cannot confirm get a second opinion from an LLM that reads the same passages. "
        "Hallucination rate = (contradicted + unsupported + ½ × not-in-sources) ÷ claims. Weights are fixed in "
        "configs/default.yaml and were not tuned on the demo questions. "
        + " ".join(f"<b>{FEATURE_LABELS[f]}:</b> {FEATURE_HELP[f]}" for f in FEATURES) + "</div>",
        unsafe_allow_html=True)


def _report_md(report: dict) -> str:
    rk, P = report["ranking"], report["pipelines"]
    lines = ["# CrossCheck vendor evaluation", "", f"Question: {report['question']}", "",
             "| Rank | System | Trust | Hallucinated | Claims | " + " | ".join(FEATURE_LABELS[f] for f in FEATURES) + " |",
             "|---|---|---|---|---|" + "---|" * len(FEATURES)]
    for i, n in enumerate(rk, 1):
        p = P[n]
        lines.append(f"| {i} | {n} | {p['trust']:.2f} | {p['hallucination'] * 100:.0f}% | {p['n_claims']} | "
                     + " | ".join(f"{p['features'][f]:.2f}" for f in FEATURES) + " |")
    for n in rk:
        p = P[n]
        lines += ["", f"## {n}", "", p["answer_clean"], ""]
        for r in p["claims"]:
            lines.append(f"- **{LABEL_STYLE[r['label']][2]}** {r['claim']}"
                         + (f"  (source {r['evidence_id']})" if r["label"] == "grounded" else ""))
    return "\n".join(lines)


# ------------------------------------------------------------------ page

def render_rag(cfg: dict) -> None:
    st.markdown(
        '<div class="rg-hero"><div class="rg-eyebrow">Vendor evaluation · Compliance helpdesk</div>'
        '<div class="rg-htitle">Which RAG assistant should your compliance team trust?</div>'
        '<div class="rg-hsub">Two vendors built AI assistants on the same RBI and SEBI documents. Ask them anything. '
        'CrossCheck ranks the answers and marks every claim that is not backed by the vendor\'s own sources. It needs '
        'no answer key and never sees inside the vendors\' systems.</div></div>', unsafe_allow_html=True)

    live = _vendors(cfg)
    colors = {e["name"]: e["color"] for e in live}

    st.markdown('<div class="rg-step">Ask a question</div>', unsafe_allow_html=True)
    key = _answer_key()
    presets = [(PRESET_LABELS[i], key[i]["q"]) for i in PRESET_IDS if i in key]
    cols = st.columns(len(presets))
    for col, (label, q) in zip(cols, presets):
        if col.button(label, use_container_width=True, key=f"rp_{label}"):
            st.session_state["rag_q"] = q
            st.rerun()
    question = st.text_area("Question for both vendors", key="rag_q", height=80, label_visibility="collapsed",
                            placeholder="Ask about any topic in the knowledge base, e.g. What must a bank do if a "
                                        "credit card is not activated for 30 days?")
    go = st.button("Evaluate both vendors", type="primary", disabled=len(live) < 2 or not question.strip(), key="rag_go")
    if len(live) < 2:
        st.warning("Both vendor systems need to be online. Start them with run_rags.bat.")

    if go:
        st.session_state.pop("rag_report", None)
        st.markdown('<div class="rg-step">Live answers</div>', unsafe_allow_html=True)
        slots = dict(zip([e["name"] for e in live], st.columns(len(live))))
        holders = {e["name"]: slots[e["name"]].empty() for e in live}
        state = {e["name"]: {"resp": None, "err": None} for e in live}
        for e in live:
            _live_card(holders[e["name"]], e["name"], e["color"], state)

        def on_response(name, resp, err):
            state[name]["resp"], state[name]["err"] = resp, err
            _live_card(holders[name], name, colors[name], state)

        status = st.status("Querying both vendors…", expanded=True)
        t0 = time.monotonic()
        report = run(question.strip(), [{"name": e["name"], "url": e["url"]} for e in live], cfg,
                     on_response=on_response, progress=lambda m: status.write(m + "…"))
        status.update(label=f"Evaluated in {time.monotonic() - t0:.0f}s", state="complete", expanded=False)
        if report.get("pipelines"):
            _save_run(report, live)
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

    st.markdown('<div class="rg-step">Verdict</div>', unsafe_allow_html=True)
    _scorecards(report, colors)

    gold = next((x for x in key.values() if x["q"].strip() == report["question"].strip()), None)
    if gold:
        st.markdown(f'<div class="rg-gold"><b>Answer key</b> <span class="rg-muted">(from the circular text; shown '
                    f'for the audience, never given to CrossCheck)</span><br>{_esc(gold["gold"])}</div>',
                    unsafe_allow_html=True)

    st.markdown('<div class="rg-step">Claim-by-claim check</div>', unsafe_allow_html=True)
    st.caption("Click a claim to see the passage it was checked against.")
    cols = st.columns(len(report["ranking"]))
    for c, n in zip(cols, report["ranking"]):
        with c:
            _claims_column(n, report["pipelines"][n], colors[n])

    with st.expander("How the trust score was computed"):
        _how_scored(report, colors)
    st.download_button("Download evaluation report (.md)", _report_md(report), file_name="crosscheck_evaluation.md")


# ------------------------------------------------------------------ results tab

def render_rag_results() -> None:
    path = ROOT / "results" / "tables" / "rag_benchmark.csv"
    summ_path = ROOT / "results" / "rag" / "summary.json"
    if not path.exists() or not summ_path.exists():
        st.info("No validation run yet. Run `python scripts/rag_benchmark.py` with both vendors online.")
        return
    df = pd.read_csv(path)
    s = json.loads(summ_path.read_text(encoding="utf-8"))
    names = list(dict.fromkeys(df["pipeline"]))
    st.markdown("#### Does CrossCheck pick the right vendor?")
    st.markdown(
        f"We wrote an answer key for {s['n_questions']} questions straight from the circular text "
        f"({sum(~df.drop_duplicates('qid')['answerable'])} of them are not answered by the documents, so the right "
        "response is to decline). Both vendors answered every question live. CrossCheck ranked them without seeing "
        "the key; we then graded each answer against it.")
    acc = s["accuracy"]
    tiles = [
        (f"{s.get('clear_wrong', 0)} / {s['decisive_questions']} wrong picks",
         (f"on the {s['decisive_questions']} questions where only one vendor was right: {s.get('clear_correct', 0)} "
          f"ranked correctly, {s.get('close_calls', 0)} flagged as too close to call")),
        (" vs ".join(f"{acc[n] * 100:.0f}%" for n in names), "answers correct: " + " vs ".join(names)),
        (f"{s['mean_halluc_correct'] * 100:.0f}% vs {s['mean_halluc_wrong'] * 100:.0f}%",
         "mean hallucination score of correct vs wrong answers"),
        (f"{s['auroc_trust_vs_correct']:.2f}" if s.get("auroc_trust_vs_correct") else "n/a",
         "AUROC of the trust score for telling correct from wrong answers (0.5 = chance)"),
    ]
    st.markdown('<div class="rg-tiles">' + "".join(
        f'<div class="rg-ktile"><div class="rg-big">{_esc(v)}</div><div class="rg-muted">{_esc(t)}</div></div>'
        for v, t in tiles) + "</div>", unsafe_allow_html=True)

    v1p = ROOT / "results" / "rag" / "summary_v1.json"
    if v1p.exists():
        v1 = json.loads(v1p.read_text(encoding="utf-8"))
        def _it(name, x):
            return {"Scorer": name,
                    "Correct vendor clearly first": f"{x.get('clear_correct', '?')} / {x['decisive_questions']}",
                    "Flagged too close": x.get("close_calls", "?"), "Wrong vendor clearly first": x.get("clear_wrong", "?"),
                    "AUROC (trust vs correct)": f"{x['auroc_trust_vs_correct']:.2f}",
                    "Hallucination: correct vs wrong answers":
                        f"{x['mean_halluc_correct'] * 100:.0f}% vs {x['mean_halluc_wrong'] * 100:.0f}%"}
        it = pd.DataFrame([_it("v1: NLI only, 4 features", v1),
                           _it("v2: + completeness, + LLM second opinion", s)])
        st.markdown("**Iteration.** The first version of the scorer failed on incomplete answers; what we changed and the effect:")
        st.dataframe(it, hide_index=True, use_container_width=True)

    per_q = []
    for qid, d in df.groupby("qid", sort=False):
        first = d.sort_values("rank").iloc[0]
        r = {"Question": d["question"].iloc[0]}
        for n in names:
            x = d[d["pipeline"] == n].iloc[0]
            r[n] = ("✓ correct" if x["correct"] else "✗ wrong") + f" · trust {x['trust']:.2f} · halluc. " + (
                "declined" if x["declined"] else f"{x['hallucination'] * 100:.0f}%")
        r["CrossCheck #1"] = first["pipeline"] + (" ✓" if first["correct"] else (" ✗" if d["correct"].any() else "")) + (
            " (too close to call)" if bool(d["close_call"].iloc[0]) else "")
        per_q.append(r)
    st.markdown("**Per question.** ✓/✗ is the grade against the answer key; CrossCheck never saw it.")
    st.dataframe(pd.DataFrame(per_q), hide_index=True, use_container_width=True)

    with st.expander("Mean ranking features per vendor"):
        feat = df.groupby("pipeline")[FEATURES].mean().reindex(names).T
        feat.index = [FEATURE_LABELS[f] for f in feat.index]
        st.dataframe(feat.style.format("{:.2f}"), use_container_width=True)
    with st.expander("Method, grading rule and limitations"):
        st.markdown(
            "- **Iteration.** v1 of the scorer (NLI only, four features) picked the correct vendor in only half of "
            "the decisive questions: the weaker vendor gave short, true but incomplete answers, and the NLI model missed "
            "facts inside long list-style passages. v2 added the completeness feature and an LLM second opinion for "
            "claims the NLI could not confirm. Both versions were scored on the same 13 questions, so v2 is not an "
            "independent test; a held-out question set is the next step.\n"
            "- **Vendors.** Vendor A: hybrid BM25 + dense retrieval, 6 passages, grounded prompt, GPT-OSS 120B. "
            "Vendor B: dense retrieval, 2 short passages, permissive prompt, ALLaM 7B. Same document store.\n"
            "- **Grading.** An answer is correct if it contains every required fact from the answer key "
            "(data/rag_eval/answer_key.yaml, regex alternatives per fact); for unanswerable questions, if it declines. "
            "Grades were spot-checked by hand.\n"
            "- **What counts as hallucinated.** A claim not supported by the system's *own* retrieved passages. A claim "
            "can be true and still count, if the model added it from memory: the user cannot trace it to a source.\n"
            "- **Limitations.** Small question set; the vendors are our own builds; NLI can miss paraphrases of badly "
            "extracted PDF text. CrossCheck cannot tell which vendor is right when both are faithful to different "
            "documents (e.g. one uses a superseded circular); it shows that as a disagreement instead.")
