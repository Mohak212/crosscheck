"""CrossCheck Playground (Streamlit). Run: streamlit run app/ui.py"""

from __future__ import annotations

import html
import json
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
DATASET_INFO = {
    "triviaqa": ("🧠", "General knowledge", "TriviaQA: quiz questions"),
    "truthfulqa": ("🪤", "Common myths", "TruthfulQA: questions that tempt a popular wrong answer"),
    "gsm8k": ("🔢", "Math reasoning", "GSM8K: school word problems"),
}


def big_number(value: str, caption: str, color: str) -> str:
    return (f'<div class="cc-card" style="text-align:center;border-top:6px solid {color}">'
            f'<div style="font-size:2.6rem;font-weight:800;color:{color}">{value}</div>'
            f'<div style="font-size:1rem">{caption}</div></div>')


def cfg_pilot_run_id() -> str:
    try:
        return load_config(ROOT / "configs" / "pilot.yaml")["pilot"]["run_id"]
    except Exception:  # noqa: BLE001
        return "pilot_api_v1"


def render_results() -> None:
    tables = ROOT / "results" / "tables"
    try:
        main = pd.read_csv(tables / "pilot_results.csv")
        details = pd.read_csv(tables / "pilot_crosscheck_details.csv")
        per_model = pd.read_csv(tables / "pilot_model_comparison.csv")
    except FileNotFoundError:
        st.info("No results yet. Run `python -m crosscheck pilot all`.")
        return
    datasets = list(details.dataset)
    n_total = int(details.n_questions.sum())
    run_id = cfg_pilot_run_id()

    st.title("Can AI models check each other?")
    st.markdown(f"We asked **{len(cfg['models'])} different AI models** the same **{n_total} questions whose correct "
                "answers we already knew**, ran every answer through CrossCheck, and graded the results automatically.")
    cols = st.columns(len(datasets))
    for col, d in zip(cols, datasets):
        icon, short, long = DATASET_INFO.get(d, ("❔", d, d))
        n = int(details.set_index("dataset").loc[d, "n_questions"])
        col.markdown(f'<div class="cc-card" style="text-align:center"><div style="font-size:2rem">{icon}</div>'
                     f'<b>{short}</b><div class="cc-meta">{long} · {n} questions</div></div>', unsafe_allow_html=True)

    # ---- 1. does the trust score mean anything?
    preds_path = ROOT / "results" / "runs" / run_id / "predictions.parquet"
    if preds_path.exists():
        preds = pd.read_parquet(preds_path)
        preds["selected_correct"] = [json.loads(c)[m] for c, m in zip(preds.correct, preds.crosscheck)]
        hi = preds[~preds.abstain]
        lo = preds[preds.abstain]
        st.header("1 · When it's confident, can you trust it?")
        c1, c2 = st.columns(2)
        c1.markdown(big_number(f"{100 * hi.selected_correct.mean():.0f}%",
                               f"right when the trust score was high<br><span class='cc-meta'>{len(hi)} questions</span>",
                               "#16a34a"), unsafe_allow_html=True)
        if len(lo):
            c2.markdown(big_number(f"{100 * lo.selected_correct.mean():.0f}%",
                                   "right when it showed the low-confidence warning<br><span class='cc-meta'>"
                                   f"{len(lo)} questions</span>", "#dc2626"), unsafe_allow_html=True)
        st.caption("The trust score comes only from how much the models agree with each other and with themselves. "
                   "It never sees the correct answer.")

        bins = pd.cut(preds.trust, [-0.01, 0.25, 0.5, 0.75, 1.0], labels=["0–0.25", "0.25–0.5", "0.5–0.75", "0.75–1"])
        bucket = (preds.groupby(bins, observed=True)
                  .agg(accuracy=("selected_correct", "mean"), n=("selected_correct", "size")).reset_index())
        bucket["accuracy"] *= 100
        chart = (alt.Chart(bucket).mark_bar(color="#2563eb")
                 .encode(x=alt.X("trust:N", title="trust score", sort=None, axis=alt.Axis(labelAngle=0)),
                         y=alt.Y("accuracy:Q", title="% of answers that were right", scale=alt.Scale(domain=[0, 105])),
                         tooltip=["trust", alt.Tooltip("accuracy:Q", format=".0f"), "n"])
                 .properties(height=240))
        text = chart.mark_text(dy=-8).encode(text=alt.Text("n:Q", format="d"))
        st.altair_chart(chart + text, use_container_width=True)
        st.caption("Higher trust score → more often right. Number above each bar = questions in that range.")

    # ---- 2. combining vs trusting one model
    st.header("2 · Several models vs. trusting just one")
    pick = {
        "Random model": "Random model",
        "Best single model": "Best single model",
        "Majority vote (exact words)": "Majority vote",
        "CrossCheck": "CrossCheck (unsupervised, phi=0, relaxed",
        "Ceiling: any model right": "Oracle",
    }
    rows = []
    for label, prefix in pick.items():
        m = main[main.method.str.startswith(prefix)]
        if len(m):
            for d in datasets:
                rows.append({"method": label, "dataset": DATASET_INFO.get(d, ("", d, ""))[1],
                             "accuracy": 100 * m.iloc[0][f"{d}_acc"]})
    comp = pd.DataFrame(rows)
    chart = (alt.Chart(comp).mark_bar()
             .encode(y=alt.Y("method:N", sort=list(pick), title=None, axis=alt.Axis(labelLimit=260)),
                     x=alt.X("accuracy:Q", title="% answered correctly", scale=alt.Scale(domain=[0, 100])),
                     color=alt.condition(alt.datum.method == "CrossCheck", alt.value("#dc2626"), alt.value("#9ca3af")),
                     row=alt.Row("dataset:N", title=None, header=alt.Header(labelFontSize=15, labelFontWeight="bold")),
                     tooltip=["method", "dataset", alt.Tooltip("accuracy:Q", format=".1f")])
             .properties(height=150))
    st.altair_chart(chart, use_container_width=True)
    st.caption("The ceiling is the best any answer-picker could do with these models. The gap between the best single "
               "model and the ceiling is the room there is to improve.")

    # ---- 3. knowing when to say "not sure"
    st.header('3 · Saying "not sure" when the models disagree')
    cols = st.columns(len(datasets))
    for col, r in zip(cols, details.itertuples()):
        _, short, _ = DATASET_INFO.get(r.dataset, ("", r.dataset, ""))
        col.markdown(
            f'<div class="cc-card"><b>{short}</b>'
            f'<div style="margin-top:6px">Answers everything: <b>{100 * r.crosscheck_acc:.0f}%</b> right</div>'
            f'<div>Only when confident: <b style="color:#16a34a">{100 * r.acc_when_answering:.0f}%</b> right</div>'
            f'<div class="cc-meta">answered {100 * r.coverage_at_tau:.0f}% of questions, flagged the rest</div></div>',
            unsafe_allow_html=True)

    # ---- 4. the models themselves
    st.header("4 · How the individual models did")
    bym = per_model[per_model.dataset != "all"].copy()
    bym["dataset"] = bym.dataset.map(lambda d: DATASET_INFO.get(d, ("", d, ""))[1])
    bym["accuracy"] *= 100
    chart = (alt.Chart(bym).mark_bar()
             .encode(x=alt.X("label:N", title=None, axis=alt.Axis(labelAngle=0, labelLimit=160)),
                     xOffset="dataset:N",
                     y=alt.Y("accuracy:Q", title="% correct", scale=alt.Scale(domain=[0, 100])),
                     color=alt.Color("dataset:N", legend=alt.Legend(orient="bottom", title=None)),
                     tooltip=["label", "dataset", alt.Tooltip("accuracy:Q", format=".1f"), "n"])
             .properties(height=280))
    st.altair_chart(chart, use_container_width=True)
    overall = per_model[per_model.dataset == "all"].sort_values("accuracy", ascending=False)
    cols = st.columns(len(overall))
    for col, r in zip(cols, overall.itertuples()):
        col.markdown(
            f'<div class="cc-card"><b>{html.escape(r.label)}</b>'
            f'<div style="font-size:1.6rem;font-weight:800">{100 * r.accuracy:.0f}%</div>'
            f'<div class="cc-meta">only model right: {r.unique_saves}×<br>confidently wrong: {r.confident_wrong}×</div></div>',
            unsafe_allow_html=True)
    st.caption('"Confidently wrong" = a wrong answer the model repeated in at least 80% of its own retries.')

    # ---- 5. failure overlap: which models make the same mistakes
    labels_path = ROOT / "data" / "labels" / f"{run_id}_labels.parquet"
    if labels_path.exists():
        from crosscheck.signals.correlation import failure_phi

        lab = pd.read_parquet(labels_path).dropna(subset=["correct"])
        wide = lab.pivot_table(index="qid", columns="model", values="correct").dropna()
        phi = failure_phi({m: wide[m].astype(int).tolist() for m in wide.columns})
        cells = [{"model A": labels.get(i, i), "model B": labels.get(j, j), "phi": phi[i][j] if i != j else 1.0}
                 for i in wide.columns for j in wide.columns]
        st.header("5 · Do the models make the same mistakes?")
        heat = (alt.Chart(pd.DataFrame(cells)).mark_rect()
                .encode(x=alt.X("model A:N", title=None, axis=alt.Axis(labelAngle=0, labelLimit=140)),
                        y=alt.Y("model B:N", title=None, axis=alt.Axis(labelLimit=160)),
                        color=alt.Color("phi:Q", scale=alt.Scale(scheme="reds", domain=[0, 1]), title="fail together"),
                        tooltip=["model A", "model B", alt.Tooltip("phi:Q", format=".2f")])
                .properties(height=260))
        st.altair_chart(heat + heat.mark_text().encode(text=alt.Text("phi:Q", format=".2f"), color=alt.value("black")),
                        use_container_width=True)
        st.caption("Darker = the two models tend to get the same questions wrong (correlation of their mistakes, "
                   f"over {len(wide)} questions). When such models agree, their agreement is weaker evidence.")

    # ---- open questions (computed where possible)
    st.header("What this raises")
    tq = details.set_index("dataset")
    bullets = []
    if "truthfulqa" in tq.index:
        r = tq.loc["truthfulqa"]
        bullets.append(f"On the **myth** questions, {100 * r.share_3plus_agree_on_wrong:.0f}% of the time three or more "
                       "models agreed on the **same wrong answer**. Counting votes can't catch a mistake everyone shares. "
                       "Should models that tend to fail together count as fewer votes?")
    bullets.append('Today\'s trust score ranks answers. Could it be tuned so that 0.8 really means '
                   '"right 8 times out of 10"?')
    bullets.append(f"These results come from {len(cfg['models'])} freely available models, two from the same family. "
                   "How much does a more varied group of models help?")
    bullets.append("Can the claim-by-claim check point to the exact sentence that is wrong in a longer answer?")
    for b in bullets:
        st.markdown(f"- {b}")

    with st.expander("Full numbers, method and caveats"):
        report = ROOT / "results" / "PILOT_REPORT.md"
        if report.exists():
            st.markdown(report.read_text(encoding="utf-8"))


with tab_results:
    render_results()
