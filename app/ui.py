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

sys.path.insert(0, str(ROOT / "app"))
from rag_tab import render_rag, render_rag_results

st.set_page_config(page_title="CrossCheck", page_icon="✅", layout="wide", initial_sidebar_state="collapsed")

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
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
html, body, [class*="css"], .stMarkdown, .stButton button, input, textarea { font-family: 'Inter', system-ui, sans-serif; }
html, body { font-size: 17px; }
.block-container { padding-top: 3.2rem; max-width: 1400px; }
h1, h2, h3, h4 { letter-spacing: -0.01em; }
.stTabs [data-baseweb="tab-list"] { gap: 6px; border-bottom: 1px solid #e5e7eb; }
.stTabs [data-baseweb="tab"] { font-weight: 600; font-size: 1rem; padding: 10px 18px; }
.stButton button { border-radius: 8px; font-weight: 500; }
.stButton button[kind="primary"] { padding: 0.55rem 1.6rem; font-weight: 600; }
/* top bar */
.cc-bar { display:flex; align-items:baseline; justify-content:space-between; border-bottom:1px solid #e5e7eb;
          padding: 4px 0 10px 0; margin-bottom: 6px; }
.cc-brand { font-size: 1.55rem; font-weight: 700; color:#111827; }
.cc-brand span { color:#dc2626; }
.cc-tagline { color:#6b7280; font-size: .92rem; }
/* LLM playground */
.cc-card { border: 1px solid #e5e7eb; border-radius: 12px; padding: 18px 22px; margin-bottom: 14px; background: #ffffff;
           color: #111827; box-shadow: 0 1px 2px rgba(16,24,40,.05); }
.cc-top { border: 2px solid #111827; }
.cc-answer { font-size: 1.3rem; line-height: 1.5; margin: 8px 0 4px 0; }
.cc-badge { display: inline-block; padding: 4px 12px; border-radius: 999px; font-weight: 700; font-size: 1rem; color: white; }
.cc-meta { color: #4b5563; font-size: 0.9rem; }
.cc-model { font-weight: 700; font-size: 1.05rem; }
.cc-rank { display: inline-block; width: 1.8rem; height: 1.8rem; border-radius: 50%; background: #111827; color: white;
           text-align: center; line-height: 1.8rem; font-weight: 700; margin-right: 8px; }
/* RAG comparison */
.rg-hero { background: linear-gradient(135deg,#0f172a 0%,#1e293b 100%); color:#f8fafc; border-radius:14px;
           padding: 22px 26px; margin: 8px 0 18px 0; }
.rg-htitle { font-size: 1.6rem; font-weight: 700; }
.rg-hsub { color:#cbd5e1; font-size: 1rem; margin-top: 6px; max-width: 900px; line-height:1.5; }
.rg-muted { color:#6b7280; font-size:.88rem; }
.rg-conn { background:#fff; border:1px solid #e5e7eb; border-radius:10px; padding:12px 14px; line-height:1.6;
           box-shadow: 0 1px 2px rgba(16,24,40,.05); }
.rg-dot { display:inline-block; width:10px; height:10px; border-radius:50%; background:#9ca3af; margin-right:6px; }
.rg-dot.on { background:#16a34a; box-shadow:0 0 0 3px #dcfce7; }
.rg-chips span { display:inline-block; background:#f3f4f6; border-radius:6px; padding:1px 8px; margin:4px 6px 0 0;
                 font-size:.8rem; color:#374151; }
.rg-card { background:#fff; border:1px solid #e5e7eb; border-radius:12px; padding:14px 18px; min-height:150px;
           box-shadow: 0 1px 2px rgba(16,24,40,.05); }
.rg-head { display:flex; justify-content:space-between; align-items:center; font-size:1.05rem; margin-bottom:8px; }
.rg-chip { color:#fff; border-radius:999px; padding:2px 10px; font-size:.78rem; font-weight:600; }
.rg-ans { white-space: pre-wrap; line-height:1.55; margin-bottom:6px; }
.rg-err { color:#b91c1c; }
.rg-verdict { border:1px solid #e5e7eb; border-radius:14px; padding:18px 22px; background:#fafafa; margin-bottom:14px; }
.rg-vhead { font-size:1.3rem; font-weight:700; margin-bottom:12px; color:#111827; }
.rg-tiles { display:flex; gap:16px; flex-wrap:wrap; }
.rg-tile { flex:1; min-width:240px; background:#fff; border:1px solid #e5e7eb; border-radius:12px; padding:14px 18px; }
.rg-rank { font-weight:700; color:#6b7280; }
.rg-tname { font-size:1.15rem; font-weight:700; margin-bottom:6px; }
.rg-big { font-size:2rem; font-weight:700; line-height:1.1; margin-top:6px; }
.rg-fdef { font-size:.85rem; line-height:1.45; padding:6px 10px; color:#374151; }
.rg-dhead { font-size:1.15rem; font-weight:700; padding:6px 12px; margin:6px 0 10px 0; }
.rg-pill { display:inline-block; color:#fff; border-radius:999px; padding:1px 10px; font-size:.75rem; font-weight:600;
           margin:6px 4px 0 0; }
.rg-claim { border-radius:8px; padding:8px 12px; margin:6px 0; line-height:1.45; }
.rg-tag { color:#fff; border-radius:5px; padding:1px 7px; font-size:.72rem; font-weight:700; margin-right:8px;
          letter-spacing:.03em; }
.rg-ev { font-size:.83rem; margin-top:4px; color:#374151; }
.rg-bars { margin: 10px 0 16px 0; }
.rg-legend span { display:inline-flex; align-items:center; margin-right:16px; font-size:.85rem; color:#374151; }
.rg-legend i { display:inline-block; width:12px; height:12px; border-radius:3px; margin-right:6px; }
.rg-brow { display:flex; align-items:center; gap:12px; margin-top:10px; }
.rg-bname { width:190px; font-weight:700; padding-left:8px; }
.rg-btrack { flex:1; display:flex; height:34px; background:#f3f4f6; border-radius:8px; overflow:hidden; }
.rg-seg { color:#fff; font-size:.8rem; font-weight:600; display:flex; align-items:center; justify-content:center;
          border-right:2px solid #fff; }
.rg-bval { width:60px; font-size:1.3rem; font-weight:700; text-align:right; }
.rg-eyebrow { text-transform:uppercase; letter-spacing:.08em; font-size:.75rem; color:#93c5fd; font-weight:600; margin-bottom:6px; }
.rg-step { font-size:1.25rem; font-weight:700; margin:22px 0 8px 0; color:#0f172a; }
.rg-vendor { background:#fff; border:1px solid #e5e7eb; border-radius:12px; padding:14px 18px; line-height:1.55;
             box-shadow:0 1px 3px rgba(16,24,40,.06); min-height:150px; }
.rg-vtop { display:flex; justify-content:space-between; align-items:center; }
.rg-vlabel { font-size:.72rem; font-weight:700; letter-spacing:.08em; text-transform:uppercase; color:#64748b; }
.rg-vname { font-size:1.3rem; font-weight:700; margin:2px 0 2px 0; color:#0f172a; }
.rg-open { font-size:.85rem; font-weight:600; text-decoration:none; }
.rg-banner { border-radius:12px; padding:14px 20px; font-size:1.15rem; font-weight:600; margin:6px 0 14px 0;
             background:#f1f5f9; color:#0f172a; border:1px solid #e2e8f0; }
.rg-banner.good { background:#f0fdf4; border-color:#bbf7d0; color:#14532d; }
.rg-banner.warn { background:#fffbeb; border-color:#fde68a; color:#78350f; }
.rg-score { background:#fff; border:1px solid #e5e7eb; border-radius:14px; padding:16px 20px; box-shadow:0 1px 3px rgba(16,24,40,.06); }
.rg-rankb { background:#0f172a; color:#fff; border-radius:999px; padding:1px 10px; font-weight:700; font-size:.85rem; }
.rg-kpis { display:flex; gap:28px; margin:8px 0 8px 0; }
.rg-meter { height:8px; background:#f1f5f9; border-radius:999px; overflow:hidden; flex:1; }
.rg-meter div { height:100%; border-radius:999px; }
.rg-frow { display:flex; align-items:center; gap:10px; font-size:.83rem; color:#334155; margin:5px 0; }
.rg-frow span { width:190px; }
.rg-frow b { width:34px; text-align:right; }
.rg-answer { background:#f8fafc; border:1px solid #e2e8f0; border-radius:10px; padding:12px 14px; line-height:1.55;
             margin-bottom:10px; font-size:.95rem; }
.rg-claim summary { cursor:pointer; list-style:none; }
.rg-claim summary::-webkit-details-marker { display:none; }
.rg-claim[open] { box-shadow:0 1px 4px rgba(0,0,0,.08); }
.rg-gold { background:#eff6ff; border:1px solid #bfdbfe; border-radius:12px; padding:12px 18px; margin:14px 0 4px 0; line-height:1.5; }
.rg-ktile { flex:1; min-width:200px; background:#fff; border:1px solid #e5e7eb; border-radius:12px; padding:14px 18px; }
/* ---------- v3 visual layer ---------- */
.stApp { background: radial-gradient(1200px 400px at 10% -10%, #eef2ff 0%, transparent 60%),
         radial-gradient(900px 400px at 100% 0%, #fdf2f8 0%, transparent 55%), #f7f8fb; }
.cc-bar { border-bottom: none !important; }
.cc-brand { letter-spacing:-.02em; }
.stTabs [data-baseweb="tab-list"] { gap: 6px; background:#ffffffcc; padding:5px; border-radius:12px; border:1px solid #e6e8ef;
  width: fit-content; }
.stTabs [data-baseweb="tab"] { border-radius:9px; padding:6px 14px; height:auto; }
.stTabs [aria-selected="true"] { background:#0f172a; color:#fff !important; }
.stTabs [aria-selected="true"] p { color:#fff !important; }
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] { display:none; }
.stButton button { border-radius:999px; border:1px solid #dfe3ec; background:#fff; font-weight:500;
  transition: all .15s ease; box-shadow:0 1px 2px rgba(16,24,40,.04); }
.stButton button:hover { border-color:#6366f1; color:#4338ca; transform: translateY(-1px);
  box-shadow:0 4px 12px rgba(99,102,241,.15); }
.stButton button[kind="primary"] { background: linear-gradient(135deg,#4f46e5,#7c3aed); border:none; color:#fff;
  padding:.55rem 1.6rem; font-weight:600; box-shadow:0 6px 18px rgba(79,70,229,.30); }
.stButton button[kind="primary"]:hover { color:#fff; box-shadow:0 8px 22px rgba(79,70,229,.40); }
.stTextArea textarea { border-radius:12px; background:#fff; font-size:1rem; }
[data-testid="stExpander"] { background:#fff; border-radius:12px; border:1px solid #e6e8ef; }

.rg-hero { background: linear-gradient(120deg,#0b1024 0%,#1e1b4b 55%,#3b0764 100%); border-radius:18px;
  padding:26px 30px; box-shadow:0 18px 40px rgba(30,27,75,.25); position:relative; overflow:hidden; }
.rg-hero:after { content:""; position:absolute; right:-80px; top:-80px; width:280px; height:280px; border-radius:50%;
  background: radial-gradient(circle, rgba(167,139,250,.35), transparent 70%); }
.rg-htitle { font-size:1.9rem; letter-spacing:-.02em; }
.rg-eyebrow { color:#a5b4fc; }
.rg-hsteps { display:flex; flex-wrap:wrap; gap:10px; margin-top:18px; }
.rg-hsteps span { background:rgba(255,255,255,.08); border:1px solid rgba(255,255,255,.14); border-radius:999px;
  padding:5px 14px 5px 6px; font-size:.86rem; color:#e0e7ff; }
.rg-hsteps b { display:inline-flex; align-items:center; justify-content:center; width:22px; height:22px; border-radius:50%;
  background:#a78bfa; color:#1e1b4b; margin-right:8px; font-size:.78rem; }

.rg-av { display:inline-flex; align-items:center; justify-content:center; border-radius:12px; color:#fff; font-weight:700;
  flex-shrink:0; box-shadow: inset 0 -2px 0 rgba(0,0,0,.15); }
.rg-vid { display:inline-flex; align-items:center; gap:12px; }
.rg-vendor, .rg-card, .rg-score { position:relative; border:1px solid #e6e8ef !important; border-top:none !important;
  border-radius:16px; background:#fff; box-shadow:0 6px 20px rgba(15,23,42,.06); overflow:hidden; }
.rg-vendor:before, .rg-card:before, .rg-score:before { content:""; position:absolute; left:0; right:0; top:0; height:5px;
  background: linear-gradient(90deg, var(--acc), color-mix(in srgb, var(--acc) 40%, white)); }
.rg-vendor { padding:20px 22px 16px 22px; }
.rg-vdesc { color:#475569; font-size:.9rem; margin:10px 0 2px 0; }
.rg-status { font-size:.82rem; color:#475569; background:#f1f5f9; border-radius:999px; padding:3px 10px; }
.rg-chips span { background:#eef2ff; color:#3730a3; border-radius:999px; padding:2px 10px; font-size:.78rem; }
.rg-open { display:inline-block; margin-top:10px; color:#4f46e5 !important; }
.rg-step { font-size:1.35rem; letter-spacing:-.01em; margin:30px 0 10px 0; display:flex; align-items:center; gap:10px; }
.rg-step:before { content:""; width:6px; height:22px; border-radius:4px; background:linear-gradient(#6366f1,#a855f7); }

.rg-card { padding:18px 20px; min-height:170px; }
.rg-head { margin-bottom:10px; }
.rg-chip { text-transform:uppercase; letter-spacing:.04em; font-size:.7rem; }
.rg-typing { display:flex; gap:6px; margin:16px 0 8px 2px; }
.rg-typing span { width:9px; height:9px; border-radius:50%; background:#a5b4fc; animation: rgbounce 1.1s infinite ease-in-out; }
.rg-typing span:nth-child(2) { animation-delay:.15s; } .rg-typing span:nth-child(3) { animation-delay:.3s; }
@keyframes rgbounce { 0%,80%,100% { transform:translateY(0); opacity:.4 } 40% { transform:translateY(-6px); opacity:1 } }

.rg-vhero { display:flex; gap:20px; align-items:center; border-radius:18px; padding:22px 26px; margin:8px 0 18px 0;
  border:1px solid #e6e8ef; box-shadow:0 10px 30px rgba(15,23,42,.08); }
.rg-vhero.good { background: linear-gradient(120deg,#f0fdf4 0%,#ffffff 60%); border-color:#bbf7d0; }
.rg-vhero.warn { background: linear-gradient(120deg,#fffbeb 0%,#ffffff 60%); border-color:#fde68a; }
.rg-eyebrow2 { text-transform:uppercase; letter-spacing:.08em; font-size:.74rem; font-weight:700; color:#15803d; }
.rg-vhero.warn .rg-eyebrow2 { color:#b45309; }
.rg-vh-title { font-size:1.65rem; font-weight:700; letter-spacing:-.02em; color:#0f172a; margin:2px 0 4px 0; }
.rg-vh-sub { color:#334155; font-size:.98rem; }
.rg-hjudge { margin-top:10px; font-size:.92rem; color:#334155; background:#ffffffb3; border:1px dashed #c7d2fe;
  border-radius:10px; padding:8px 12px; line-height:1.5; }

.rg-score { padding:22px 22px 16px 22px; }
.rg-score.win { box-shadow:0 0 0 2px color-mix(in srgb, var(--acc) 55%, white), 0 14px 34px rgba(15,23,42,.10); }
.rg-rankb { font-size:.95rem; padding:3px 12px; }
.rg-score.win .rg-rankb { background: linear-gradient(135deg,#f59e0b,#d97706); }
.rg-rings { display:flex; gap:26px; margin:16px 0 4px 0; }
.rg-ring { text-align:center; }
.rg-ringsub { font-size:.78rem; color:#64748b; text-transform:uppercase; letter-spacing:.05em; margin-top:-2px; }
.rg-hnote { font-size:.88rem; color:#334155; margin-top:6px; }
.rg-jscore { font-size:.88rem; color:#4c1d95; background:#f5f3ff; border-radius:10px; padding:7px 11px; margin:4px 0 6px 0; }
.rg-jerr { margin:0 0 8px 0; padding-left:20px; font-size:.84rem; color:#7f1d1d; }
.rg-jerr li { margin:3px 0; }
.rg-fhead { font-size:.72rem; text-transform:uppercase; letter-spacing:.07em; color:#94a3b8; font-weight:700; margin:12px 0 4px 0; }
.rg-meter { height:7px; }
.rg-meter.na { background: repeating-linear-gradient(45deg,#f1f5f9,#f1f5f9 4px,#e2e8f0 4px,#e2e8f0 8px); }
.rg-frow span { width:200px; }
.rg-frow b { width:36px; }

.rg-diff { background:#fff; border:1px solid #e6e8ef; border-radius:16px; padding:6px 18px 12px 18px;
  box-shadow:0 6px 20px rgba(15,23,42,.05); }
.rg-drow { display:grid; grid-template-columns: 200px 1fr 1fr; gap:14px; padding:10px 0; border-bottom:1px solid #f1f5f9; }
.rg-drow:last-child { border-bottom:none; }
.rg-dh { font-weight:700; }
.rg-dcol { font-weight:700; }
.rg-dpoint { font-weight:600; color:#0f172a; }
.rg-dcell { border-left:3px solid; padding-left:10px; color:#334155; font-size:.93rem; line-height:1.5; }

.rg-dhead { display:flex; align-items:center; gap:10px; padding:0; }
.rg-answer { background:#fff; border:1px solid #e6e8ef; border-radius:12px; }
.rg-claim { border-left-width:4px !important; border-radius:10px; transition: box-shadow .15s; }
.rg-claim:hover { box-shadow:0 3px 10px rgba(15,23,42,.08); }
.rg-gold { border-radius:14px; }
.rg-ktile { border-radius:14px; box-shadow:0 6px 20px rgba(15,23,42,.05); border:1px solid #e6e8ef; }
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
    from crosscheck.grouping.nli import _load

    equivalent_pairs("warm-up", [("Paris", "The capital is Paris.")], "freeform", cfg, get_cache(cfg))
    _load(cfg["rag"]["nli_model"])  # the smaller NLI model used in RAG mode
    return True


cfg = get_cfg()
warm_models(cfg)
model_keys = list(cfg["models"])
labels = {k: cfg["models"][k]["label"] for k in model_keys}

st.markdown('<div class="cc-bar"><div class="cc-brand">Cross<span>Check</span></div>'
            '<div class="cc-tagline">Reference-free answer ranking and hallucination detection across LLMs and RAG pipelines</div></div>',
            unsafe_allow_html=True)

tab_rag, tab_play, tab_results = st.tabs(["Evaluate RAG vendors", "Compare LLMs", "Results so far"])

with tab_rag:
    render_rag(cfg)

# ----------------------------------------------------------------- LLM playground
with tab_play:
    st.markdown('<div class="rg-hero"><div class="rg-htitle">Compare LLMs</div>'
                f'<div class="rg-hsub">Ask {len(model_keys)} different LLMs the same question, group their answers by '
                'meaning, and pick the one the evidence supports. Claims the models dispute are flagged.</div></div>',
                unsafe_allow_html=True)
    with st.expander("Settings", expanded=False):
        s1, s2, s3 = st.columns([2, 1, 1])
        chosen = s1.multiselect("Models", model_keys, default=model_keys, format_func=lambda k: labels[k])
        k = s2.slider("Samples per model (self-consistency)", 1, 5, cfg["generation"]["k_samples"])
        style = s3.selectbox("Answer style", ["freeform", "short", "math"],
                             index=["freeform", "short", "math"].index(st.session_state.get("style", "freeform")),
                             help="freeform: 1-2 sentences · short: a few words · math: step by step with a final number")
        st.session_state["style"] = style
        use_ext = st.toggle("Claim-level hallucination check", value=True)
        for key in model_keys:
            m = cfg["models"][key]
            st.caption(f"**{m['label']}**: `{m['litellm']}` · {m.get('family', '')} · stands in for: "
                       f"{m.get('substitute_for', 'n/a')}")
        st.caption("(sub) = substitute: the free Groq account has no Llama / Mistral / Gemma / Phi models. "
                   f"Abstain threshold τ = {cfg['scoring']['tau']}; scores uncalibrated, phi = 0, no token features.")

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
DATASET_NAMES = {"triviaqa": "TriviaQA", "truthfulqa": "TruthfulQA", "gsm8k": "GSM8K"}
DATASET_DESC = {
    "triviaqa": "general-knowledge quiz questions",
    "truthfulqa": "questions written to provoke common misconceptions",
    "gsm8k": "grade-school math word problems",
}
METHOD_ROWS = [  # (label shown, prefix in pilot_results.csv)
    ("Random model", "Random model"),
    ("Best single model*", "Best single model"),
    ("Majority vote (exact string)", "Majority vote"),
    ("Largest meaning cluster", "Largest meaning cluster (unweighted, relaxed"),
    ("CrossCheck", "CrossCheck (unsupervised, phi=0, relaxed"),
    ("Oracle (any model correct)", "Oracle"),
]
MUTED = "#4b5563"


def caption(text: str) -> None:
    st.markdown(f'<div style="color:{MUTED};font-size:0.9rem;margin:-4px 0 18px 0"><i>{text}</i></div>',
                unsafe_allow_html=True)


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
    run_id = cfg_pilot_run_id()
    datasets = list(details.dataset)
    det = details.set_index("dataset")
    n_total = int(details.n_questions.sum())
    report = ROOT / "results" / "PILOT_REPORT.md"
    updated = time.strftime("%d %b %Y", time.localtime(report.stat().st_mtime)) if report.exists() else "n/a"

    st.markdown("#### Picking the right answer across LLMs")
    st.markdown(f'<div style="color:{MUTED}">{n_total} questions · {len(cfg["models"])} models · last updated {updated}</div>',
                unsafe_allow_html=True)

    preds_t = ROOT / "results" / "runs" / run_id / "predictions.parquet"
    if preds_t.exists():
        pt = pd.read_parquet(preds_t)
        pt["ok"] = [json.loads(c)[m] for c, m in zip(pt.correct, pt.crosscheck)]
        hi_t, lo_t = pt[~pt.abstain], pt[pt.abstain]
        cc_t = main[main.method.str.startswith("CrossCheck (unsupervised")].iloc[0]
        bs_t = main[main.method.str.startswith("Best single")].iloc[0]
        kt = [(f"{100 * cc_t.macro_acc:.1f}%", f"CrossCheck accuracy (best single model: {100 * bs_t.macro_acc:.1f}%)"),
              (f"{100 * hi_t.ok.mean():.0f}% vs {100 * lo_t.ok.mean():.0f}%", "accuracy of high-trust vs low-trust answers"),
              (f"{det.auroc_trust_score.min():.2f}–{det.auroc_trust_score.max():.2f}", "AUROC of the trust score across datasets"),
              (f"{n_total}", f"questions from {len(datasets)} benchmarks, {len(cfg['models'])} models")]
        st.markdown('<div class="rg-tiles">' + "".join(
            f'<div class="rg-ktile"><div class="rg-big">{v}</div><div class="rg-muted">{t}</div></div>' for v, t in kt)
            + "</div>", unsafe_allow_html=True)

    st.subheader("Setup")
    parts = [f"{int(det.loc[d, 'n_questions'])} from {DATASET_NAMES.get(d, d)} ({DATASET_DESC.get(d, '')})" for d in datasets]
    st.markdown(
        f"We sampled {n_total} questions with known answers: {', '.join(parts[:-1])} and {parts[-1]}. "
        f"Each question was sent to {len(cfg['models'])} models "
        f"({', '.join(m['label'].replace(' (sub)', '') for m in cfg['models'].values())}), each giving one main answer "
        f"and {cfg['generation']['k_samples']} sampled answers. CrossCheck picked one answer per question without seeing "
        "the reference answer. Afterwards, every answer was graded against the dataset's reference: numeric match for "
        "GSM8K, string match for TriviaQA, and an LLM grader where string matching could not decide.")

    # Table 1
    st.subheader("Selection accuracy")
    rows = []
    for label, prefix in METHOD_ROWS:
        m = main[main.method.str.startswith(prefix)]
        if not len(m):
            continue
        r = m.iloc[0]
        row = {"Method": label}
        for d in datasets:
            row[DATASET_NAMES.get(d, d)] = f"{100 * r[f'{d}_acc']:.1f}"
        row["Average"] = f"{100 * r.macro_acc:.1f}"
        rows.append(row)
    t1 = pd.DataFrame(rows).set_index("Method")
    st.table(t1)
    best_names = sorted({labels.get(m, m).replace(" (sub)", "") for m in details.best_single_model})
    caption("Table 1. Percentage of questions where the selected answer was correct. *Best single model is chosen "
            f"after seeing the results ({', '.join(best_names)}), so it is an optimistic baseline. With "
            f"{int(details.n_questions.min())} questions per set, one question is "
            f"{100 / details.n_questions.min():.1f} points.")

    cc = main[main.method.str.startswith("CrossCheck (unsupervised")].iloc[0]
    mv = main[main.method.str.startswith("Majority vote")].iloc[0]
    bs = main[main.method.str.startswith("Best single")].iloc[0]
    st.markdown(
        f"On average CrossCheck scored {100 * cc.macro_acc:.1f}%, the same as majority vote ({100 * mv.macro_acc:.1f}%) "
        f"and {100 * (cc.macro_acc - bs.macro_acc):.1f} points above the best single model. The oracle row shows how "
        "little room there was: on GSM8K the best model was already at the ceiling, and on TriviaQA the gap was "
        f"{100 * (det.loc['triviaqa', 'oracle_acc'] - det.loc['triviaqa', 'best_single_acc']):.1f} points. "
        "At this sample size we read the accuracy results as a tie.")

    # Figure 1: trust score vs correctness
    preds_path = ROOT / "results" / "runs" / run_id / "predictions.parquet"
    if preds_path.exists():
        preds = pd.read_parquet(preds_path)
        preds["selected_correct"] = [json.loads(c)[m] for c, m in zip(preds.correct, preds.crosscheck)]
        hi, lo = preds[~preds.abstain], preds[preds.abstain]
        st.subheader("Does the trust score mean anything?")
        bins = pd.cut(preds.trust, [-0.01, 0.25, 0.5, 0.75, 1.0], labels=["0–0.25", "0.25–0.5", "0.5–0.75", "0.75–1.0"])
        b = (preds.groupby(bins, observed=True)
             .agg(correct=("selected_correct", "sum"), n=("selected_correct", "size")).reset_index())
        b["accuracy"] = 100 * b.correct / b.n
        b["label"] = [f"{c}/{n}" for c, n in zip(b.correct, b.n)]
        base = alt.Chart(b).encode(x=alt.X("trust:N", title="trust score of the selected answer", sort=None,
                                           axis=alt.Axis(labelAngle=0)))
        bars = base.mark_bar(color="#6b7280", size=48).encode(
            y=alt.Y("accuracy:Q", title="selected answer correct (%)", scale=alt.Scale(domain=[0, 100])))
        text = base.mark_text(dy=-8, color="#111827").encode(y="accuracy:Q", text="label:N")
        st.altair_chart((bars + text).properties(height=260), use_container_width=True)
        caption(f"Figure 1. Accuracy of the selected answer, grouped by its trust score (all {len(preds)} questions). "
                "Labels show correct / total in each bin.")
        st.markdown(
            f"The score separates right from wrong answers reasonably well. Above the abstention threshold "
            f"(τ = {cfg['scoring']['tau']}) the selected answer was correct in {int(hi.selected_correct.sum())} of "
            f"{len(hi)} questions ({100 * hi.selected_correct.mean():.0f}%); below it, in "
            f"{int(lo.selected_correct.sum())} of {len(lo)} ({100 * lo.selected_correct.mean():.0f}%). "
            f"AUROC was {det.auroc_trust_score.min():.2f}–{det.auroc_trust_score.max():.2f} across the three sets. "
            "The score is not calibrated yet, so it should be read as a ranking, not a probability.")

    with st.expander("More results: abstention, individual models, error correlation"):
        # Table 2: abstention
        st.markdown("**Abstaining on low-trust questions**")
        t2 = pd.DataFrame([{
            "Dataset": DATASET_NAMES.get(r.dataset, r.dataset),
            "Accuracy, answering all": f"{100 * r.crosscheck_acc:.1f}",
            "Questions answered": f"{100 * r.coverage_at_tau:.0f}%",
            "Accuracy on answered": f"{100 * r.acc_when_answering:.1f}",
        } for r in details.itertuples()]).set_index("Dataset")
        st.table(t2)
        caption(f"Table 2. Effect of withholding answers whose trust score is below τ = {cfg['scoring']['tau']}.")

        # Table 3: per model
        st.markdown("**Individual models**")
        rows = []
        for m in per_model[per_model.dataset == "all"].sort_values("accuracy", ascending=False).itertuples():
            row = {"Model": m.label.replace(" (sub)", "")}
            for d in datasets:
                v = per_model[(per_model.model == m.model) & (per_model.dataset == d)].accuracy.iloc[0]
                row[DATASET_NAMES.get(d, d)] = f"{100 * v:.1f}"
            row["Overall"] = f"{100 * m.accuracy:.1f} [{100 * m.acc_lo:.0f}–{100 * m.acc_hi:.0f}]"
            row["Only one right"] = m.unique_saves
            row["Confidently wrong"] = f"{m.confident_wrong}/{m.n_wrong}"
            rows.append(row)
        st.table(pd.DataFrame(rows).set_index("Model"))
        caption("Table 3. Accuracy of each model's main answer, with 95% bootstrap interval. \"Only one right\": questions "
                "where no other model was correct. \"Confidently wrong\": wrong answers the model repeated in at least 80% "
                "of its own samples.")

        # Figure 2: error correlation
        labels_path = ROOT / "data" / "labels" / f"{run_id}_labels.parquet"
        if labels_path.exists():
            from crosscheck.signals.correlation import failure_phi

            lab = pd.read_parquet(labels_path).dropna(subset=["correct"])
            wide = lab.pivot_table(index="qid", columns="model", values="correct").dropna()
            phi = failure_phi({m: wide[m].astype(int).tolist() for m in wide.columns})
            short = {m: labels.get(m, m).replace(" (sub)", "") for m in wide.columns}
            cells = [{"a": short[i], "b": short[j], "phi": phi[i][j]} for i in wide.columns for j in wide.columns if i != j]
            st.markdown("**Do the models fail on the same questions?**")
            heat = alt.Chart(pd.DataFrame(cells)).encode(
                x=alt.X("a:N", title=None, axis=alt.Axis(labelAngle=0, labelLimit=140)),
                y=alt.Y("b:N", title=None, axis=alt.Axis(labelLimit=160)))
            rect = heat.mark_rect().encode(color=alt.Color("phi:Q", scale=alt.Scale(scheme="greys", domain=[0, 1]),
                                                           legend=alt.Legend(title="φ")))
            txt = heat.mark_text().encode(text=alt.Text("phi:Q", format=".2f"),
                                          color=alt.condition(alt.datum.phi > 0.5, alt.value("white"), alt.value("black")))
            st.altair_chart((rect + txt).properties(height=260), use_container_width=True)
            top = max(((i, j) for i in wide.columns for j in wide.columns if i < j), key=lambda p: phi[p[0]][p[1]])
            low = min(((i, j) for i in wide.columns for j in wide.columns if i < j), key=lambda p: phi[p[0]][p[1]])
            caption(f"Figure 2. Correlation (φ) between the models' errors over {len(wide)} questions. Higher means the two "
                    "models tend to get the same questions wrong.")
            st.markdown(
                f"Errors are clearly correlated. The strongest pair is {short[top[0]]} and {short[top[1]]} "
                f"(φ = {phi[top[0]][top[1]]:.2f})"
                + (", which come from the same model family" if cfg["models"].get(top[0], {}).get("family")
                   and cfg["models"][top[0]].get("family") == cfg["models"].get(top[1], {}).get("family") else "")
                + f"; the weakest is {short[low[0]]} and "
                f"{short[low[1]]} (φ = {phi[low[0]][low[1]]:.2f}). When two correlated models agree, their agreement is "
                "weaker evidence than agreement between independent ones. The current scorer treats every model as "
                "independent (φ = 0).")

    with st.expander("Limitations and next steps"):
        tq = det.loc["truthfulqa"] if "truthfulqa" in det.index else None
        items = [
            "Small sample: 30 questions per dataset, so intervals are wide.",
            "The model pool is limited to what the free API offered, including two models from the same family. "
            "The planned pool has five models from different families.",
            "The LLM grader is also one of the four models. A hand-checked sample of labels is still to be done.",
        ]
        if tq is not None:
            items.append(f"On TruthfulQA, {100 * tq.share_3plus_agree_on_wrong:.0f}% of questions had three or more models "
                         "agreeing on the same wrong answer, which plain agreement cannot catch. The next version weights "
                         "agreement by the error correlation in Figure 2.")
        items.append("Calibrate the trust score on a held-out split so it reads as a probability of being correct.")
        for it in items:
            st.markdown(f"- {it}")

    with st.expander("Full report (all methods, intervals and per-dataset details)"):
        if report.exists():
            st.markdown(report.read_text(encoding="utf-8"))


with tab_results:
    sub_rag, sub_llm = st.tabs(["RAG vendor evaluation", "LLM pilot (90 questions)"])
    with sub_rag:
        render_rag_results()
    with sub_llm:
        render_results()
