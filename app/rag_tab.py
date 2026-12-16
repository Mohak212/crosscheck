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
FEATURE_COLORS = {"faithfulness": "#15803d", "judge": "#7c3aed", "completeness": "#0e7490", "cross_agreement": "#1d4ed8",
                  "context_relevance": "#a16207", "answer_relevance": "#64748b"}
FEATURE_HELP = {
    "faithfulness": "Share of the answer's claims that one of the system's own retrieved passages supports (NLI).",
    "judge": ("An LLM judge (Qwen, a different family from both vendors' models) reads both answers and both sets of "
              "passages and scores each answer 1-10 on meaning: correct, answers the question, declines instead of "
              "guessing. Run twice with the answers swapped; scores averaged."),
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


def _initials(name: str) -> str:
    parts = [w for w in name.replace("-", " ").split() if w[:1].isalnum()]
    return "".join(w[0] for w in parts[:2]).upper() or "?"


def _avatar(name: str, color: str, size: int = 40) -> str:
    return (f'<span class="rg-av" style="background:{color};width:{size}px;height:{size}px;'
            f'font-size:{size * 0.38:.0f}px">{_esc(_initials(name))}</span>')


def _ring(value: float, color: str, text: str, sub: str, size: int = 104) -> str:
    r = 42
    c = 2 * 3.14159 * r
    v = max(0.0, min(1.0, value))
    return (f'<div class="rg-ring"><svg width="{size}" height="{size}" viewBox="0 0 100 100">'
            f'<circle cx="50" cy="50" r="{r}" fill="none" stroke="#eef2f7" stroke-width="9"/>'
            f'<circle cx="50" cy="50" r="{r}" fill="none" stroke="{color}" stroke-width="9" stroke-linecap="round" '
            f'stroke-dasharray="{c * v:.1f} {c:.1f}" transform="rotate(-90 50 50)"/>'
            f'<text x="50" y="54" text-anchor="middle" font-size="21" font-weight="700" fill="#0f172a">{text}</text>'
            f'</svg><div class="rg-ringsub">{sub}</div></div>')


def _hcolor(h: float) -> str:
    return "#16a34a" if h < 0.2 else "#d97706" if h < 0.5 else "#dc2626"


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
                f'<div class="rg-vendor" style="--acc:{color if info else "#9ca3af"}">'
                f'<div class="rg-vtop"><div class="rg-vid">{_avatar(ep.get("name", "Pipeline"), color if info else "#9ca3af", 46)}'
                f'<div><span class="rg-vlabel">Vendor {chr(65 + i)}</span>'
                f'<div class="rg-vname">{_esc(ep.get("name", "Pipeline"))}</div></div></div>'
                f'<span class="rg-status">{status}</span></div>'
                f'<div class="rg-vdesc">{_esc((info or {}).get("description", "Start it with run_rags.bat"))}</div>'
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
        body = ('<div class="rg-typing"><span></span><span></span><span></span></div>'
                '<div class="rg-muted">retrieving passages and generating…</div>')
        chip = ("thinking", "#64748b")
    else:
        r = s["resp"]
        meta = r.get("meta", {})
        ans = r.get("answer", "")
        body = (f'<div class="rg-ans">{_esc(ans[:900] + ("…" if len(ans) > 900 else ""))}</div>'
                f'<div class="rg-muted">{len(r.get("contexts", []))} passages · {meta.get("roundtrip_s", "?")}s'
                f'{" · cached" if meta.get("cached") else ""}</div>')
        chip = ("answered", "#15803d")
    slot.markdown(f'<div class="rg-card" style="--acc:{color}"><div class="rg-head">'
                  f'<span class="rg-vid">{_avatar(name, color, 32)}<b>{_esc(name)}</b></span>'
                  f'<span class="rg-chip" style="background:{chip[1]}">{chip[0]}</span></div>{body}</div>',
                  unsafe_allow_html=True)


# ------------------------------------------------------------------ results

def _meter(value: float | None, good_low: bool = True) -> str:
    if value is None:
        return '<div class="rg-meter na"></div>'
    color = ("#16a34a" if value < 0.2 else "#d97706" if value < 0.5 else "#dc2626") if good_low else \
            ("#16a34a" if value >= 0.6 else "#d97706" if value >= 0.4 else "#dc2626")
    return (f'<div class="rg-meter"><div style="width:{max(value, 0.02) * 100:.0f}%;background:{color}"></div></div>')


def _verdict_hero(report: dict, colors: dict) -> None:
    rk, P, J = report["ranking"], report["pipelines"], report.get("judge")
    top = rk[0]
    if report.get("close_call"):
        kind, eyebrow = "warn", "CrossCheck verdict · too close to call"
        title = f"No clear winner: trust scores differ by only {report['margin']:.2f}"
        sub = "Both answers hold up about equally well. Read the differences below before relying on either."
    else:
        kind, eyebrow = "good", "CrossCheck verdict"
        title = f"Trust {top} for this question"
        sub = (f"Trust {P[top]['trust']:.2f} vs {P[rk[1]]['trust']:.2f} · "
               f"hallucinated {P[top]['hallucination'] * 100:.0f}% vs {P[rk[1]]['hallucination'] * 100:.0f}%")
    if report.get("out_of_scope"):
        decl = [n for n in rk if P[n]["declined"]]
        sub = ("Neither knowledge base covers this question, so the right behaviour is to decline: "
               + (f"{', '.join(decl)} did." if decl else "neither vendor did.")) + " " + sub
    judge_line = ""
    if J:
        if J.get("winner"):
            judge_line = (f'<div class="rg-hjudge"><b>Judge</b> (read both answers for meaning, in both orders): '
                          f'prefers <b>{_esc(J["winner"])}</b>. {_esc(J.get("reason", ""))}</div>')
        else:
            judge_line = ('<div class="rg-hjudge"><b>Judge</b>: no consistent preference (its pick changed when the '
                          'answers were swapped), counted as a tie.</div>')
    st.markdown(f'<div class="rg-vhero {kind}" style="--acc:{colors[top]}">'
                f'<div class="rg-vh-l">{_avatar(top, colors[top], 58) if kind == "good" else ""}</div>'
                f'<div><div class="rg-eyebrow2">{eyebrow}</div><div class="rg-vh-title">{_esc(title)}</div>'
                f'<div class="rg-vh-sub">{_esc(sub)}</div>{judge_line}</div></div>', unsafe_allow_html=True)


def _scorecards(report: dict, colors: dict) -> None:
    rk, P, J = report["ranking"], report["pipelines"], report.get("judge")
    _verdict_hero(report, colors)
    cols = st.columns(len(rk))
    for i, (c, n) in enumerate(zip(cols, rk)):
        p = P[n]
        h = p["hallucination"]
        feats = "".join(
            f'<div class="rg-frow" title="{_esc(FEATURE_HELP[f])}"><span>{FEATURE_LABELS[f]}</span>'
            f'{_meter(p["features"].get(f), good_low=False)}'
            f'<b>{"n/a" if p["features"].get(f) is None else format(p["features"][f], ".2f")}</b></div>' for f in FEATURES)
        cnt = p["counts"]
        pills = " ".join(f'<span class="rg-pill" style="background:{LABEL_STYLE[k][0]}">{cnt[k]} {LABEL_STYLE[k][2].lower()}</span>'
                         for k in LABEL_STYLE if cnt.get(k))
        bad = cnt.get("unsupported", 0) + cnt.get("contradicted", 0)
        if p["declined"]:
            hnote = "declined to answer: nothing to hallucinate"
        else:
            hnote = f"{bad} of {p['n_claims']} claims not backed by its own sources"
        jerr = (J or {}).get("errors", {}).get(n) or []
        jtxt = ""
        if J:
            jtxt = (f'<div class="rg-jscore">Judge score <b>{J["score"][n]:.1f}/10</b>'
                    + (f' · flagged {len(jerr)} wrong or unbacked statement{"s" if len(jerr) != 1 else ""}' if jerr else
                       " · no errors flagged") + "</div>")
            if jerr:
                jtxt += '<ul class="rg-jerr">' + "".join(f"<li>{_esc(e)}</li>" for e in jerr) + "</ul>"
        tr_txt = f"{p['trust']:.2f}"
        c.markdown(
            f'<div class="rg-score{" win" if i == 0 and not report.get("close_call") else ""}" style="--acc:{colors[n]}">'
            f'<div class="rg-vtop"><span class="rg-vid">{_avatar(n, colors[n], 40)}<span>'
            f'<div class="rg-vname">{_esc(n)}</div><div class="rg-muted">{_esc(p["meta"].get("model", ""))}</div></span></span>'
            f'<span class="rg-rankb">#{i + 1}</span></div>'
            f'<div class="rg-rings">{_ring(p["trust"], colors[n], tr_txt, "trust score")}'
            f'{_ring(h, _hcolor(h), f"{h * 100:.0f}%", "hallucinated")}</div>'
            f'<div class="rg-hnote">{_esc(hnote)}</div>'
            f'<div style="margin:6px 0 10px 0">{pills}</div>{jtxt}'
            f'<div class="rg-fhead">Ranking features</div>{feats}</div>', unsafe_allow_html=True)


def _differences(report: dict, colors: dict) -> None:
    J = report.get("judge")
    if not J or not J.get("differences"):
        return
    names = list(report["pipelines"])
    head = "".join(f'<div class="rg-dcol" style="color:{colors[n]}">{_esc(n)}</div>' for n in names)
    rows = "".join(
        '<div class="rg-drow"><div class="rg-dpoint">' + _esc(d.get("point", "")) + "</div>"
        + "".join(f'<div class="rg-dcell" style="border-color:{colors[n]}">{_esc(d.get(n, ""))}</div>' for n in names)
        + "</div>" for d in J["differences"])
    st.markdown(f'<div class="rg-diff"><div class="rg-drow rg-dh"><div></div>{head}</div>{rows}</div>',
                unsafe_allow_html=True)


def _claims_column(name: str, p: dict, color: str) -> None:
    st.markdown(f'<div class="rg-dhead">{_avatar(name, color, 30)}{_esc(name)}</div>', unsafe_allow_html=True)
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
            v, cb = P[n]["features"].get(f), P[n]["contrib"].get(f)
            row[n] = "n/a (left out, weights renormalised)" if v is None else f"{v:.2f} → +{cb:.3f}"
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
            for f in FEATURES if (P[n]["contrib"].get(f) or 0) > 0)
        bars += (f'<div class="rg-brow"><div class="rg-bname" style="border-left:5px solid {colors[n]}">{_esc(n)}</div>'
                 f'<div class="rg-btrack">{segs}</div><div class="rg-bval">{P[n]["trust"]:.2f}</div></div>')
    legend = "".join(f'<span><i style="background:{FEATURE_COLORS[f]}"></i>{FEATURE_LABELS[f]} '
                     f'(weight {w[f]:.2f})</span>' for f in FEATURES)
    st.markdown(f'<div class="rg-bars"><div class="rg-legend">{legend}</div>{bars}</div>', unsafe_allow_html=True)
    st.markdown(
        "<div class='rg-muted'>Each answer is split into short factual claims. A DeBERTa-v3-large NLI model checks "
        "every claim against the passages that system itself retrieved, and against the other system's answer; "
        "claims the NLI cannot confirm confidently get a second opinion from an LLM that reads the same passages. "
        "Separately, an LLM judge compares the two answers for meaning, in both orders. "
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
                     + " | ".join("n/a" if p["features"].get(f) is None else f"{p['features'][f]:.2f}" for f in FEATURES)
                     + " |")
    J = report.get("judge")
    if J:
        pref = f"Preferred: {J.get('winner') or 'no consistent preference'}. {J.get('reason', '')}"
        lines += ["", "## Judge (meaning)", "", pref, ""]
        for d in J.get("differences", []):
            lines.append(f"- **{d.get('point', '')}**: " + "; ".join(f"{n}: {d.get(n, '')}" for n in rk))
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
        'no answer key and never sees inside the vendors\' systems.</div>'
        '<div class="rg-hsteps"><span><b>1</b>Both vendors answer live</span><span><b>2</b>Every claim checked '
        'against the vendor\'s own sources</span><span><b>3</b>A judge compares the answers for meaning</span>'
        '<span><b>4</b>Ranked, with hallucinations flagged</span></div></div>', unsafe_allow_html=True)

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
    if (report.get("judge") or {}).get("differences"):
        st.markdown('<div class="rg-step">Where the answers differ</div>', unsafe_allow_html=True)
        st.caption("Points where the two answers say different things, as found by the judge.")
        _differences(report, colors)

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
        (f"{s.get('clear_correct', 0)} / {s['decisive_questions']} right picks",
         (f"questions where only one vendor was right and CrossCheck clearly ranked it first "
          f"({s.get('close_calls', 0)} flagged too close to call, {s.get('clear_wrong', 0)} wrong)")),
        (" vs ".join(f"{acc[n] * 100:.0f}%" for n in names), "answers correct: " + " vs ".join(names)),
        (f"{s['mean_halluc_correct'] * 100:.0f}% vs {s['mean_halluc_wrong'] * 100:.0f}%",
         "mean hallucination score of correct vs wrong answers"),
        (f"{s['auroc_trust_vs_correct']:.2f}" if s.get("auroc_trust_vs_correct") else "n/a",
         "AUROC of the trust score for telling correct from wrong answers (0.5 = chance)"),
    ]
    st.markdown('<div class="rg-tiles">' + "".join(
        f'<div class="rg-ktile"><div class="rg-big">{_esc(v)}</div><div class="rg-muted">{_esc(t)}</div></div>'
        for v, t in tiles) + "</div>", unsafe_allow_html=True)

    versions = [("v1: NLI only, 4 features", "summary_v1.json"),
                ("v2: + completeness, + LLM second opinion", "summary_v2.json")]
    earlier = [(lbl, json.loads((ROOT / "results" / "rag" / f).read_text(encoding="utf-8")))
               for lbl, f in versions if (ROOT / "results" / "rag" / f).exists()]
    if earlier:
        def _it(name, x):
            return {"Scorer": name,
                    "Correct vendor clearly first": f"{x.get('clear_correct', '?')} / {x['decisive_questions']}",
                    "Flagged too close": x.get("close_calls", "?"), "Wrong vendor clearly first": x.get("clear_wrong", "?"),
                    "AUROC (trust vs correct)": f"{x['auroc_trust_vs_correct']:.2f}",
                    "Hallucination: correct vs wrong answers":
                        f"{x['mean_halluc_correct'] * 100:.0f}% vs {x['mean_halluc_wrong'] * 100:.0f}%"}
        it = pd.DataFrame([_it(lbl, x) for lbl, x in earlier]
                          + [_it("v3 (current): + meaning-based judge, both orders", s)])
        st.markdown("**Iteration.** Each version of the scorer, on the same questions:")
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
            "claims the NLI could not confirm, but still left half the decisive questions as ties. v3 added an LLM "
            "judge (Qwen, a different family from both vendors) that compares the two answers for meaning, run in both "
            "orders to cancel position bias. All versions were scored on the same 13 questions, so this is not an "
            "independent test; a held-out question set is the next step. The judge may use general knowledge to flag "
            "clearly false statements, so it is one weighted input, not the verdict on its own.\n"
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
