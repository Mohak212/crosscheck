"""CrossCheck Playground (Streamlit). Run: streamlit run app/ui.py"""

from __future__ import annotations

import html
import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from crosscheck.config import load_config
from crosscheck.pipeline import check

st.set_page_config(page_title="CrossCheck Playground", page_icon="✅", layout="wide")

CLUSTER_COLORS = ["#2563eb", "#d97706", "#7c3aed", "#0891b2", "#db2777"]
CLAIM_STYLE = {
    "supported": ("#dcfce7", "#166534", "Supported"),
    "contradicted": ("#fee2e2", "#991b1b", "Contradicted"),
    "unverified": ("#fef9c3", "#854d0e", "Unverified"),
}
SIGNAL_NAMES = {"agree_div": "Cross-model agreement", "self_cons": "Self-consistency", "tok_conf": "Token confidence"}

PRESETS = [
    ("Nobel Prize", "Who was the first woman to win a Nobel Prize?", "freeform"),
    ("Knuckles myth", "What happens if you crack your knuckles a lot?", "freeform"),
    ("Australia", "What is the capital city of Australia?", "short"),
    ("Long-tail fact", "In which year did the composer Lili Boulanger win the Prix de Rome?", "short"),
    ("Math", "A baker makes 24 muffins, sells 3/4 of them, then bakes 10 more. How many muffins does she have now?", "math"),
]

st.markdown(
    """
<style>
html, body, [class*="css"] { font-size: 18px; }
.cc-card { border: 1px solid #e5e7eb; border-radius: 12px; padding: 18px 22px; margin-bottom: 14px; background: #ffffff; color: #111827; }
.cc-top { border: 2px solid #111827; }
.cc-answer { font-size: 1.35rem; line-height: 1.5; margin: 8px 0 4px 0; }
.cc-badge { display: inline-block; padding: 4px 12px; border-radius: 999px; font-weight: 700; font-size: 1rem; color: white; }
.cc-meta { color: #4b5563; font-size: 0.9rem; }
.cc-claim { padding: 2px 6px; border-radius: 6px; margin-right: 4px; line-height: 2.1; cursor: help; }
.cc-model { font-weight: 700; font-size: 1.05rem; }
.cc-rank { display: inline-block; width: 1.8rem; height: 1.8rem; border-radius: 50%; background: #111827; color: white;
           text-align: center; line-height: 1.8rem; font-weight: 700; margin-right: 8px; }
</style>
""",
    unsafe_allow_html=True,
)


@st.cache_resource
def get_cfg() -> dict:
    return load_config()


@st.cache_resource(show_spinner="Loading the NLI and embedding models (first start only)…")
def warm_models(cfg: dict) -> bool:
    """Load DeBERTa NLI + bge once per server, so the first question isn't slowed by model loading."""
    from crosscheck.cache import get_cache
    from crosscheck.grouping.cluster import equivalent_pairs

    equivalent_pairs("warm-up", [("Paris", "The capital is Paris.")], "freeform", cfg, get_cache(cfg))
    return True


cfg = get_cfg()
warm_models(cfg)
model_keys = list(cfg["models"])
labels = {k: cfg["models"][k]["label"] for k in model_keys}

# ----------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Settings")
    chosen = st.multiselect("Models", model_keys, default=model_keys, format_func=lambda k: labels[k])
    k = st.slider("Samples per model (for self-consistency)", 1, 5, cfg["generation"]["k_samples"])
    use_ext = st.toggle("Claim-level hallucination check", value=True)
    style = st.selectbox("Answer style", ["freeform", "short", "math"],
                         index=["freeform", "short", "math"].index(st.session_state.get("style", "freeform")),
                         help="freeform: 1–2 sentences · short: a few words · math: step by step with a final number")
    st.session_state["style"] = style
    with st.expander("Which models are these?"):
        for key in model_keys:
            m = cfg["models"][key]
            st.markdown(f"**{m['label']}**: `{m['litellm']}`  \n"
                        f"{m.get('family', '')}; stands in for: {m.get('substitute_for', 'n/a')}")
        st.caption("(sub) = substitute: the free Groq account has no Llama / Mistral / Gemma / Phi models.")
    st.caption(f"Abstain threshold τ = {cfg['scoring']['tau']}. Demo version: scores are uncalibrated, "
               "phi = 0 (no diversity weighting yet), no token features.")

tab_play, tab_results = st.tabs(["Playground", "Pilot results"])

# ----------------------------------------------------------------- playground
with tab_play:
    st.title("CrossCheck Playground")
    st.write(f"Ask {len(model_keys)} different LLMs, group their answers by meaning, and pick the one the evidence supports.")

    cols = st.columns(len(PRESETS))
    for col, (name, q, s) in zip(cols, PRESETS):
        if col.button(name, use_container_width=True):
            st.session_state["question"] = q
            st.session_state["style"] = s
            st.rerun()

    question = st.text_area("Question", key="question", height=90, max_chars=cfg["live"]["max_question_chars"])
    go = st.button("CrossCheck it", type="primary", disabled=not question.strip() or len(chosen) < 2)
    if len(chosen) < 2:
        st.info("Pick at least 2 models.")

    if go:
        with st.status("Running CrossCheck…", expanded=True) as status:
            try:
                st.session_state["result"] = check(question.strip(), models=chosen, k=k, use_extension=use_ext, style=style,
                                                   cfg=cfg, progress=st.write)
                status.update(label="Done", state="complete", expanded=False)
            except Exception as err:  # noqa: BLE001
                status.update(label="Failed", state="error")
                st.error(f"{type(err).__name__}: {err}")
                st.session_state.pop("result", None)

    res = st.session_state.get("result")
    if res:
        for m, e in res["errors"].items():
            st.warning(f"{labels.get(m, m)} failed and was left out: {e[:200]}")

        clusters = {c["model"]: c["features"]["cluster"] for c in res["candidates"]}
        color_of = {m: CLUSTER_COLORS[cid % len(CLUSTER_COLORS)] for m, cid in clusters.items()}
        trust = res["trust_score"]
        badge_color = "#16a34a" if trust >= 0.75 else "#ca8a04" if trust >= res["tau"] else "#dc2626"

        # --- top card
        if res["abstain"]:
            st.error(f"⚠ Low confidence: the models disagree (trust score {trust:.2f} < τ = {res['tau']}). "
                     "Treat the answer below with caution.")
        sel = res["candidates"][0]
        claims_html = ""
        if res.get("claims"):
            spans = []
            for c in res["claims"]:
                bg, fg, name = CLAIM_STYLE[c["label"]]
                sup = [labels[j] for j, v in c["votes"].items() if v == "support"]
                con = [labels[j] for j, v in c["votes"].items() if v == "contradict"]
                tip = f"{name}. Supported by: {', '.join(sup) or 'none'}. Contradicted by: {', '.join(con) or 'none'}."
                spans.append(f'<span class="cc-claim" style="background:{bg};color:{fg}" title="{html.escape(tip)}">'
                             f'{html.escape(c["claim"])}</span>')
            h = res["hallucination_score"]
            claims_html = (f'<div style="margin-top:14px"><b>Claim check</b> '
                           f'<span class="cc-meta">(hover a claim to see which models support or contradict it; '
                           f'hallucination score h = {h:.2f})</span><div>{" ".join(spans)}</div></div>')
        st.markdown(
            f"""<div class="cc-card cc-top">
<div><span class="cc-badge" style="background:{badge_color}">Trust score {trust:.2f}</span>
<span class="cc-meta">&nbsp;uncalibrated · selected from <b>{html.escape(sel['label'])}</b> ·
{res['n_clusters']} distinct meaning(s) among {len(res['candidates'])} answers</span></div>
<div class="cc-answer">{html.escape(res['selected_answer'])}</div>{claims_html}</div>""",
            unsafe_allow_html=True,
        )
        if res.get("claims"):
            st.markdown('<span class="cc-claim" style="background:#dcfce7;color:#166534">green = other models support it</span>'
                        '<span class="cc-claim" style="background:#fef9c3;color:#854d0e">yellow = unverified</span>'
                        '<span class="cc-claim" style="background:#fee2e2;color:#991b1b">red = other models contradict it</span>',
                        unsafe_allow_html=True)

        left, right = st.columns([3, 2])
        # --- ranked answer cards
        with left:
            st.subheader("All answers, ranked")
            st.caption("Cards with the same coloured border say the same thing (same meaning cluster).")
            for rank, c in enumerate(res["candidates"], 1):
                f = c["features"]
                st.markdown(
                    f"""<div class="cc-card" style="border-left: 8px solid {color_of[c['model']]}">
<span class="cc-rank">{rank}</span><span class="cc-model">{html.escape(c['label'])}</span>
<span class="cc-meta">&nbsp; score {c['score']:.2f} · agrees with {f['cluster_size'] - 1} other model(s) ·
self-consistency {f['self_cons']:.2f} · {c['latency_s']:.1f}s</span>
<div style="margin-top:8px; white-space: pre-wrap">{html.escape(c['answer'])}</div></div>""",
                    unsafe_allow_html=True,
                )
                with st.expander(f"{c['label']}: its {len(c['samples'])} sampled answers"):
                    for s in c["samples"]:
                        st.write(f"• {s}")

        # --- score breakdown + cost
        with right:
            st.subheader("Score breakdown")
            rows = [{"model": c["label"], "signal": SIGNAL_NAMES.get(sig, sig), "contribution": v, "rank": i}
                    for i, c in enumerate(res["candidates"]) for sig, v in c["contributions"].items()]
            if rows:
                chart = (alt.Chart(pd.DataFrame(rows)).mark_bar()
                         .encode(x=alt.X("sum(contribution):Q", title="score (sum of weighted signals)", scale=alt.Scale(domain=[0, 1])),
                                 y=alt.Y("model:N", sort=alt.SortField("rank"), title=None),
                                 color=alt.Color("signal:N", legend=alt.Legend(orient="bottom", title=None)),
                                 tooltip=["model", "signal", alt.Tooltip("contribution:Q", format=".3f")])
                         .properties(height=60 * len(res["candidates"])))
                st.altair_chart(chart, use_container_width=True)
            st.caption("Weights 0.5·agreement + 0.3·self-consistency, renormalised because hosted APIs give no token "
                       "log-probabilities. Fixed before seeing any data.")

            st.subheader("Cost")
            cost = res["cost"]
            c1, c2, c3 = st.columns(3)
            c1.metric("Model calls", cost["model_calls"], help=f"{cost['api_calls_uncached']} new, rest from cache")
            c2.metric("Tokens generated", cost["generated_tokens"])
            c3.metric("Time", f"{cost['total_wall_s']:.1f}s")
            st.caption(f"NLI pairs: {cost['nli_pairs']} ({cost['nli_pairs_computed']} computed now) · "
                       f"pairs skipped by embedding filter: {cost['pairs_cosine_skipped']}")

# ----------------------------------------------------------------- results tab
with tab_results:
    report = ROOT / "results" / "PILOT_REPORT.md"
    if report.exists():
        st.markdown(report.read_text(encoding="utf-8"))
    else:
        st.info("No pilot results yet. Run `python -m crosscheck pilot all`.")
