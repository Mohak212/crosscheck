# CrossCheck

**Reference-free answer reranking across multiple LLMs, with claim-level hallucination detection.**
RVCE EL 2026-27 · Mohak Natarajan, Tanvi Karalingannavar, Hriti Ahuja, Manas Singh Rajput · Mentor: Hemavathy R

A question goes to 5 LLMs from different families. Each gives 1 greedy answer and k sampled answers.
Answers are grouped **by meaning** (embedding pre-filter + bidirectional DeBERTa-v3 NLI). Each model's answer
is scored by cross-model agreement and self-consistency; the best one is selected, or the system abstains
when the score is low. The extension splits the selected answer into atomic claims and checks each one
against the other models: green (supported), red (contradicted) or yellow (unverified).

> **Status: demo version for the partial review.** It implements the live pipeline (SPEC §12.1), the
> claim-level extension (§11), the Streamlit UI (§12.3, without batch mode or the Model Insights tab), and a
> 90-question pilot. Not yet done: GPU generation with open weights, calibration, learned scorers,
> diversity weighting from real phi (phi = 0 for now), the full baselines, ablations and deployment.
> See [SPEC.md](SPEC.md) for the full plan.

### RAG mode: rank RAG pipelines and measure their hallucinations

The same idea applied to retrieval-augmented generation. Two RAG pipelines built for the **same business**
answer the same question; CrossCheck ranks them and scores how much of each answer is hallucinated, without
reference answers and without looking inside the pipelines. Each pipeline is a black box behind an HTTP
endpoint (`GET /info`, `POST /query` returning the answer **and the passages it retrieved**).

| Ranking feature (0-1) | Weight | How it is measured |
|---|---|---|
| Faithfulness to own sources | 0.30 | share of the answer's claims backed by its own retrieved passages: DeBERTa-v3-large NLI; claims it cannot confirm with ≥ 0.8 confidence get an LLM second opinion (Qwen) |
| Judge: quality of meaning | 0.30 | pairwise LLM judge (Qwen, a different family from both vendors' models) reads both answers and both sets of passages and scores each 1-10 on correctness, whether it answers the question, and declining instead of guessing; run in both orders and averaged, and a pick that flips with the order counts as a tie |
| Completeness | 0.15 | share of all verified facts (claims any pipeline grounded in its sources) that this answer also states; n/a for an answer that declines |
| Agreement with other pipeline | 0.10 | share of its claims the other pipeline's answer also entails, minus contradictions (NLI) |
| Retrieval relevance | 0.075 | bge cosine between the question and its retrieved passages, rescaled |
| Answer relevance | 0.075 | bge cosine between the question and the answer, rescaled |

A feature that does not apply to a question is left out and the other weights renormalised. The judge also lists
the points where the two answers differ in meaning and the statements it considers wrong; the UI shows both.

Claims are labelled **grounded** (in its own sources), **not in sources** (another pipeline says the same),
**contradicted**, or **unsupported**; hallucination rate h = (contradicted + unsupported + 0.5·not-in-sources) / claims.
An answer that declines has no claims and h = 0. If no pipeline retrieved a passage close to the question
(best cosine < 0.66) the question is flagged as out of scope of the knowledge base. A trust gap under 0.05 is
shown as "too close to call" rather than a winner.
Weights are fixed in `configs/default.yaml` (`rag:` block). Code: `src/crosscheck/rag/evaluate.py`,
UI: `app/rag_tab.py`, demo pipelines: `rag_services/server.py` + `configs/rag_pipelines.yaml`.

**Validation against an answer key.** `data/rag_eval/answer_key.yaml` holds 13 questions with answers taken
from the circular text (2 are not answered by the documents; the right response is to decline). CrossCheck never
sees the key; `scripts/rag_benchmark.py` grades each answer against it afterwards (`--regrade` re-grades saved
answers without API calls). Of the 8 questions where exactly one vendor was right:

| Scorer | Correct vendor clearly first | Flagged too close | Wrong vendor first | AUROC trust vs correct | Mean h, correct vs wrong answers |
|---|---|---|---|---|---|
| v1: NLI only, 4 features | 3 | 2 | 3 | 0.60 | 25% vs 50% |
| v2: + completeness, + LLM second opinion | 4 | 4 | 0 | 0.80 | 5% vs 41% |
| v3: + meaning-based judge (both orders) | 8 | 0 | 0 | 0.93 | 8% vs 40% |

v1 failed on short answers that were true but incomplete, and missed facts inside long list-style passages.
v2 fixed that but left half the decisive questions as ties. v3 adds the judge, which reads the answers for meaning;
the remaining "too close to call" results are all on questions where both vendors were right. All versions were tuned and scored on the same 13 questions, so this is not an independent test; a held-out
question set is the next step. Files: `results/rag/summary.json`, `summary_v1.json`, `summary_v2.json`, `results/tables/rag_benchmark*.csv`.

The two demo pipelines are built on our RBI/SEBI regulatory RAG
([rag-regulatory-intelligence](https://github.com/Mohak212/rag-regulatory-intelligence), `FinancialRag/`):
**RegBot Pro** (hybrid BM25 + dense retrieval, top-6, strict grounded prompt, GPT-OSS 120B) and
**QuickAnswer RAG** (dense-only, top-2 short passages, permissive prompt, ALLaM 7B).

## Quick start (teammates)

```bash
git clone https://github.com/Mohak212/crosscheck.git
cd crosscheck
pip install -e ".[dev]"
copy .env.example .env      # then paste your own free Groq key (console.groq.com/keys) after GROQ_API_KEY=
run_app.bat                 # or: streamlit run app/ui.py   → open http://localhost:8501
```

For the RAG tab, clone the regulatory RAG next to this repo so the folders sit side by side
(`Codex/crosscheck` and `Codex/rag_regulatory_merged`), or set `FINANCIALRAG_DIR` to its `FinancialRag` folder, then:

```bash
git clone https://github.com/Mohak212/rag-regulatory-intelligence.git ../rag_regulatory_merged
run_rags.bat                       # starts RegBot Pro on :8101 and QuickAnswer RAG on :8102
python scripts/rag_benchmark.py    # optional: 13-question answer-key validation → results/rag/summary.json
```

The repo includes the pilot's model answers, grades and the response cache (`data/`), so the five preset
questions answer instantly and `python -m crosscheck pilot report` rebuilds every result without any API calls.
New questions need a Groq key. Python 3.11; the first start downloads ~2 GB of NLI/embedding models.

## Setup

```bash
pip install -e ".[dev]"
cp .env.example .env      # then fill in GROQ_API_KEY (and OPENROUTER_API_KEY for the OpenRouter models)
python -m crosscheck probe   # one tiny call per model, to check keys and model IDs
```

The first run downloads the NLI model (~1.7 GB) and bge-base (~0.4 GB) from Hugging Face. Both run on CPU.

## Use

```bash
streamlit run app/ui.py                                                     # CrossCheck Playground
python -m crosscheck check "Who was the first woman to win a Nobel Prize?"  # terminal demo
python -m crosscheck pilot all                                              # pilot: run → label → report
```

Every generation, NLI and judge call is cached in `data/cache/cache.sqlite`, keyed by a hash of its inputs,
so re-running never repeats a call. `pilot run` is resumable: finished questions are skipped.

## Pilot outputs

- `results/PILOT_REPORT.md`: accuracy table with 95% bootstrap CIs, CrossCheck details, per-model comparison
- `results/pilot_examples.md`: 3 example questions per dataset with every answer, cluster, score and label
- `results/tables/pilot_results.csv`, `pilot_crosscheck_details.csv`, `pilot_model_comparison.csv`

## Model substitutions and other demo deviations from SPEC

The free Groq account used for the demo hosts no Llama, Mistral, Gemma or Phi models, so the current pool
(`configs/default.yaml`) is made of **substitutes** (labeled "(sub)" in the UI):

| Slot | Hosted model | Notes |
|---|---|---|
| gpt_oss_120b | `groq/openai/gpt-oss-120b` | reasoning effort low |
| qwen | `groq/qwen/qwen3.8-27b` | same family as SPEC's Qwen2.5-7B; thinking off |
| gpt_oss_20b | `groq/openai/gpt-oss-20b` | same family as the 120B, so less diversity |
| allam | `groq/allam-2-7b` | Llama-style 7B, stands in for the Llama/Mistral slot |

`configs/openrouter_pool.yaml` holds the spec-family pool (Llama 3.1 8B, Qwen 2.5, Mistral Nemo, Gemma 3,
Phi-4) for when OpenRouter credit is added: `--config configs/openrouter_pool.yaml`.

Other deviations in the demo:
- **4 models, k = 3 samples** (SPEC: 5 models, k = 5).
- **Judge** = GPT-OSS 120B, which is also a pool model (no other model was available); it may favour its own answers.
- **Equivalence rule**: `relaxed` by default (entailment in either direction and no contradiction), because SPEC's
  strict bidirectional rule splits free-form answers that agree but where one adds detail. The pilot reports
  CrossCheck under both rules (`configs/pilot_strict.yaml` re-groups the cached answers with the strict rule).
- **No calibration, phi = 0, no token features**: the score ranks answers; it is not a probability.
- NLI (DeBERTa-v3-large) runs on CPU: about 1 s per pair, so a fresh free-form question takes 30–60 s.
  Repeat questions are instant from the cache. Set `CROSSCHECK_TORCH_THREADS` when several processes share the CPU.

## Layout

Follows SPEC §3: `src/crosscheck/{data,generation,labeling,grouping,signals,scoring,extension,evaluation}`,
`pipeline.py` (check one question), `app/ui.py` (Streamlit), `configs/`, `tests/`.

## License

MIT
