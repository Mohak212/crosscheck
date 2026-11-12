"""CrossCheck Playground (Streamlit). Run: streamlit run app/ui.py"""

from __future__ import annotations

import html
import sys
import time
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
# label -> (solid colour, light tint, text, icon)
CLAIM_STYLE = {
    "supported": ("#16a34a", "#dcfce7", "SUPPORTED", "✅"),
    "contradicted": ("#dc2626", "#fee2e2", "DISPUTED", "❌"),
    "unverified": ("#ca8a04", "#fef9c3", "UNVERIFIED", "❓"),
}
GROUP_NAMES = "ABCDE"
SIGNAL_NAMES = {"agree_div": "Cross-model agreement", "self_cons": "Self-consistency", "tok_conf": "Token confidence"}

# Chosen from real test runs of the 4 models (main answers), to show different levels of agreement:
PRESETS = [
    ("Easy: Nobel Prize", "Who was the first woman to win a Nobel Prize?", "freeform"),  # all agree
    ("Time zones", "Which country has the most time zones?", "short"),  # 3 say France, 1 says Russia (myth)
    ("Most moons", "Which planet has the most moons?", "short"),  # 2 Saturn vs 2 Jupiter
    ("Indian aviator", "Who was the first Indian woman to fly an aircraft solo?", "short"),  # 4 different answers
    ("Bat & ball", "A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball. "
                   "How much does the ball cost in cents?", "math"),  # 3 say 5, 1 falls for the trap (10)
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

tab_play, tab_results = st.tabs(["Playground", "📊 Results so far"])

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
        st.session_state.pop("result", None)
        st.subheader("Live: the models are answering")
        st.caption(f"Each model gives 1 main answer + {k} retries (the dots). Answers appear the moment they arrive.")
        live_cols = st.columns(2)
        slots, state = {}, {}
        t0 = time.monotonic()

        def draw(m: str) -> None:
            s = state[m]
            dots = "".join("●" if i in s["got"] else "○" for i in range(k + 1))
            if s["error"]:
                body, chip, chip_bg = html.escape(s["error"][:160]), "failed", "#dc2626"
            elif s["main"] is None:
                body, chip, chip_bg = "<i>thinking…</i>", "waiting", "#6b7280"
            else:
                body = html.escape(s["main"] if len(s["main"]) < 400 else s["main"][:400] + "…")
                done = len(s["got"]) == k + 1
                chip, chip_bg = ("done" if done else "answered"), ("#16a34a" if done else "#2563eb")
            when = f"answered after {s['t']:.1f}s" + (" (cached)" if s["cached"] else "") if s["t"] is not None else ""
            slots[m].markdown(
                f"""<div class="cc-card" style="min-height:120px">
<span class="cc-model">{html.escape(labels.get(m, m))}</span>
<span class="cc-badge" style="background:{chip_bg};font-size:0.8rem;float:right">{chip}</span>
<div class="cc-meta">{dots} &nbsp; {when}</div>
<div style="margin-top:8px; white-space: pre-wrap">{body}</div></div>""",
                unsafe_allow_html=True,
            )

        for idx, m in enumerate(chosen):
            slots[m] = live_cols[idx % 2].empty()
            state[m] = {"main": None, "got": set(), "t": None, "cached": False, "error": None}
            draw(m)

        def on_generation(m, i, gen, err):
            s = state[m]
            if err:
                s["error"] = err if i == 0 else s["error"]
            else:
                s["got"].add(i)
                if i == 0:
                    s["main"], s["t"], s["cached"] = gen.text, time.monotonic() - t0, gen.cached
            draw(m)

        with st.status("Running CrossCheck…", expanded=True) as status:
            try:
                st.session_state["result"] = check(question.strip(), models=chosen, k=k, use_extension=use_ext, style=style,
                                                   cfg=cfg, progress=st.write, on_generation=on_generation)
                status.update(label=f"Done in {time.monotonic() - t0:.1f}s. Final ranking below.", state="complete",
                              expanded=False)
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
            rows = []
            for c in res["claims"]:
                solid, tint, name, icon = CLAIM_STYLE[c["label"]]
                sup = [labels[j] for j, v in c["votes"].items() if v == "support"]
                con = [labels[j] for j, v in c["votes"].items() if v == "contradict"]
                who = (f"supported by {', '.join(sup) or 'no one'} · contradicted by {', '.join(con) or 'no one'}")
                rows.append(
                    f'<div style="background:{tint};border-left:6px solid {solid};border-radius:8px;padding:8px 12px;margin:6px 0">'
                    f'<span class="cc-badge" style="background:{solid};font-size:0.8rem">{icon} {name}</span> '
                    f'<span style="font-size:1.1rem">{html.escape(c["claim"])}</span>'
                    f'<div class="cc-meta" style="margin-top:2px">{html.escape(who)}</div></div>')
            h = res["hallucination_score"]
            claims_html = (f'<div style="margin-top:14px"><b>Claim check</b> '
                           f'<span class="cc-meta">(each claim checked against the other models; hallucination score '
                           f'h = {h:.2f}, 0 = all supported, 1 = all disputed)</span>{"".join(rows)}</div>')

        # answer groups summary: which models said the same thing
        groups: dict[int, list[dict]] = {}
        for c in res["candidates"]:
            groups.setdefault(c["features"]["cluster"], []).append(c)
        chips = []
        for cid, members in groups.items():
            col = CLUSTER_COLORS[cid % len(CLUSTER_COLORS)]
            ans = " ".join(members[0]["answer"].split())
            ans = ans if len(ans) < 70 else ans[:67] + "…"
            chips.append(
                f'<div style="border:2px solid {col};border-radius:10px;padding:8px 12px;margin:4px 0">'
                f'<span class="cc-badge" style="background:{col};font-size:0.85rem">Group {GROUP_NAMES[cid % 5]} · '
                f'{len(members)} model(s)</span> <b>{html.escape(ans)}</b>'
                f'<div class="cc-meta">{html.escape(", ".join(m["label"] for m in members))}</div></div>')

        st.markdown(
            f"""<div class="cc-card cc-top">
<div><span class="cc-badge" style="background:{badge_color};font-size:1.1rem">Trust score {trust:.2f}</span>
<span class="cc-meta">&nbsp;uncalibrated · selected from <b>{html.escape(sel['label'])}</b></span></div>
<div class="cc-answer">{html.escape(res['selected_answer'])}</div>{claims_html}
<div style="margin-top:14px"><b>How the models split</b> <span class="cc-meta">({res['n_clusters']} different answer(s)
among {len(res['candidates'])} models)</span>{"".join(chips)}</div></div>""",
            unsafe_allow_html=True,
        )

        left, right = st.container(), st.container()  # stacked: readable on narrow screens and projectors
        # --- ranked answer cards
        with left:
            st.subheader("All answers, ranked")
            st.caption("Same colour and group letter = same answer (same meaning).")
            for rank, c in enumerate(res["candidates"], 1):
                f = c["features"]
                st.markdown(
                    f"""<div class="cc-card" style="border-left: 14px solid {color_of[c['model']]}">
<span class="cc-rank">{rank}</span><span class="cc-model">{html.escape(c['label'])}</span>
<span class="cc-badge" style="background:{color_of[c['model']]};font-size:0.8rem">Group {GROUP_NAMES[f['cluster'] % 5]}</span>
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
                                 y=alt.Y("model:N", sort=alt.SortField("rank"), title=None, axis=alt.Axis(labelLimit=260)),
                                 color=alt.Color("signal:N", legend=alt.Legend(orient="bottom", title=None)),
                                 tooltip=["model", "signal", alt.Tooltip("contribution:Q", format=".3f")])
                         .properties(height=55 * len(res["candidates"]) + 40))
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
    st.title("Results so far")
    st.info("This tab is a **saved report** from our offline test: questions with known correct answers, run through "
            "the same pipeline and graded automatically. It does **not** change with the questions you ask in the "
            "Playground; it updates when the test is re-run.")
    details = ROOT / "results" / "tables" / "pilot_crosscheck_details.csv"
    report = ROOT / "results" / "PILOT_REPORT.md"
    if details.exists():
        d = pd.read_csv(details)
        names = {"triviaqa": "TriviaQA (trivia)", "truthfulqa": "TruthfulQA (myths)", "gsm8k": "GSM8K (math)"}
        cols = st.columns(len(d) + 1)
        cols[0].metric("Questions tested so far", int(d.n_questions.sum()))
        for col, row in zip(cols[1:], d.itertuples()):
            col.metric(names.get(row.dataset, row.dataset), int(row.n_questions))
    if report.exists():
        st.markdown(report.read_text(encoding="utf-8"))
    else:
        st.info("No results yet. Run `python -m crosscheck pilot all`.")
