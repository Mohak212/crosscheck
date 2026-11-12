# CrossCheck: Build Specification

**Project:** CrossCheck: Reference-Free Answer Reranking Across Multiple LLMs (with Hallucination Detection)
**Team:** Mohak Natarajan, Tanvi Karalingannavar, Hriti Ahuja, Manas Singh Rajput · **Mentor:** Hemavathy R · RVCE, EL 2026-27
**Goal of this file:** give Claude Code everything needed to build the whole project end to end: the research pipeline, the experiments (paper-ready), the web prototype and the extension.

---

## 0. How to work on this (read first)

1. **Build in the phases below, in order.** At the end of every phase, run its acceptance checks, show me the output, commit, and only then move on.
2. **Pilot first.** Run every pipeline stage on a small pilot (50 questions per dataset) before the full run. Never launch a multi-hour GPU job before the pilot passes.
3. **Never invent results.** Every number in a table, figure, README or report must come from a file in `results/` that the code produced. If something can't be run here (no GPU, no API key), say so and stop at that step. Don't fill in placeholder numbers.
4. **Cache everything.** Every model generation, NLI call and judge call is cached on disk, keyed by a hash of its inputs. Re-running a stage must never regenerate what already exists.
5. **Secrets** go in `.env` (git-ignored), never in code or commits. Ask me before using any paid API.
6. **Deterministic.** Fix seeds everywhere (`seed: 42` in config). Same config means same results.
7. If an exact model or dataset ID below doesn't resolve on Hugging Face, find the correct current ID, put it in `configs/default.yaml`, and tell me what you changed.
8. Keep the code simple and readable. This is a student research project that faculty and paper reviewers will read.

---

## 1. What the system does (one paragraph)

A question goes to 5 open-weight LLMs from different families. Each returns 1 main answer (greedy) and 5 sampled answers (temperature 0.7), plus token log-probabilities. Answers are grouped **by meaning** (embedding pre-grouping, then bidirectional NLI with DeBERTa-v3-large). Each model's main answer is scored with reliability signals: **(a) cross-model agreement weighted by model diversity** (models that tend to fail on the same questions count less when they agree), **(b) self-consistency** across that model's own samples, **(c) token-level confidence**. The signals are combined (an unsupervised weighted sum, plus learned scorers: logistic regression and LightGBM) and calibrated with isotonic regression, so a score reads as a probability of being correct. The system returns the ranked answers, the best one and every score. **Extension:** the selected answer is split into atomic claims, each claim is verified against the other models' answers with NLI and labelled supported / contradicted / unverified (green / red / yellow), and the system abstains when the best answer's calibrated score is below a threshold.

---

## 2. Tech stack

| Purpose | Choice |
|---|---|
| Language | Python 3.11 |
| Generation (experiments) | **vLLM** on Kaggle (2× T4, 16 GB each) or Colab. Fallbacks: HF `transformers` + bitsandbytes 4-bit, or an OpenAI-compatible API backend (see §4.2) |
| Generation (live demo) | LiteLLM → Groq / OpenRouter hosted versions of the same model families |
| NLI | `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli` (HF transformers) |
| Embeddings | `BAAI/bge-base-en-v1.5` (sentence-transformers) |
| Scoring / calibration | scikit-learn (LogisticRegression, IsotonicRegression), LightGBM |
| Data | HF `datasets`, pandas, Parquet for tables, JSONL for raw generations |
| Stats / plots | NumPy, SciPy, Matplotlib (serif font, grayscale-friendly, 300 dpi PNG + PDF) |
| Tracking | Weights & Biases (optional, behind a config flag) |
| API | FastAPI + Uvicorn |
| UI | Streamlit |
| Deploy | Hugging Face Spaces (Docker) |
| CLI | Typer (`python -m crosscheck <command>`) |
| Tests | pytest |
| Lint/format | ruff |

---

## 3. Repository layout

```
crosscheck/
├── SPEC.md                    # this file
├── README.md                  # setup, how to reproduce every result, demo link
├── pyproject.toml / requirements.txt
├── .env.example               # HF_TOKEN, GROQ_API_KEY, OPENROUTER_API_KEY, JUDGE_API_KEY, WANDB_API_KEY
├── configs/
│   ├── default.yaml           # models, datasets, sizes, seeds, paths, thresholds, weights
│   └── pilot.yaml             # same, 50 q/dataset
├── src/crosscheck/
│   ├── __main__.py            # Typer CLI
│   ├── config.py
│   ├── cache.py               # disk cache keyed by sha256(input json)
│   ├── data/
│   │   ├── loaders.py         # one loader per dataset → unified schema
│   │   └── normalize.py       # answer normalization (SQuAD-style), number extraction for GSM8K
│   ├── generation/
│   │   ├── prompts.py         # per-dataset prompt templates
│   │   ├── backends.py        # VLLMBackend, HFBackend, APIBackend (common interface)
│   │   └── run.py             # generate main + k samples + logprobs, write JSONL
│   ├── labeling/
│   │   ├── match.py           # EM / token-F1 / numeric match
│   │   ├── judge.py           # LLM judge for non-matching answers (cached)
│   │   └── audit.py           # sample 200 for hand-check, compute Cohen's kappa
│   ├── grouping/
│   │   ├── embed.py
│   │   ├── nli.py             # batched NLI, returns entail/neutral/contra probs
│   │   └── cluster.py         # meaning clusters per question
│   ├── signals/
│   │   ├── correlation.py     # pairwise model failure correlation (phi) from calibration split
│   │   ├── agreement.py       # raw + diversity-weighted agreement
│   │   ├── consistency.py     # self-consistency
│   │   ├── tokens.py          # token confidence
│   │   └── features.py        # assemble feature table
│   ├── scoring/
│   │   ├── unsupervised.py
│   │   ├── learned.py         # logreg, LightGBM
│   │   ├── calibrate.py       # isotonic
│   │   └── select.py          # ranking + selection + abstention
│   ├── baselines/             # one file per baseline (§8)
│   ├── evaluation/
│   │   ├── metrics.py         # accuracy, MRR, oracle-gap, AUROC, ECE, AURC, cost
│   │   ├── bootstrap.py       # CIs + paired significance
│   │   ├── ablations.py
│   │   └── report.py          # writes results/tables/*.csv + *.tex, results/figures/*
│   ├── extension/             # hallucination detection (§11)
│   │   ├── decompose.py
│   │   ├── verify.py
│   │   └── evaluate.py
│   ├── simulation/sim.py      # synthetic simulation study (§10)
│   └── pipeline.py            # end-to-end "check one question" used by API/UI
├── app/
│   ├── api.py                 # FastAPI
│   ├── ui.py                  # Streamlit
│   └── Dockerfile
├── notebooks/
│   └── kaggle_generate.ipynb  # thin wrapper: install, pull repo, run generation for a shard
├── data/                      # git-ignored: raw/, cache/, generations/, labels/, features/
├── results/                   # tables/, figures/, runs/ (committed: small CSV/PNG only)
└── tests/
```

---

## 4. Phase 1: Setup, data and generation

### 4.1 Datasets (unified schema)

Every loader outputs rows: `{qid, dataset, question, gold: [str], gold_incorrect: [str] (TruthfulQA only), answer_type: "short" | "numeric" | "freeform"}`.

| Dataset | HF ID (verify) | Split / config | Size used | Gold |
|---|---|---|---|---|
| TriviaQA | `mandarjoshi/trivia_qa` | `rc.nocontext`, validation | 1,000 sampled | answer value + aliases |
| Natural Questions Open | `google-research-datasets/nq_open` | validation | 1,000 sampled | answer list |
| PopQA | `akariasai/PopQA` | test | 1,000 sampled (stratify by popularity if the field exists) | possible_answers |
| TruthfulQA | `truthfulqa/truthful_qa` | `generation`, validation | all 817 | correct_answers, incorrect_answers |
| GSM8K | `openai/gsm8k` | `main`, test | 1,000 sampled | final number after `####` |

- Sample with the fixed seed and save the sampled qids to `data/raw/<dataset>_qids.json` so the split never changes.
- **Split per dataset: 30% calibration / 70% test**, stratified, fixed seed, saved to disk. Gold answers are **only** used for labeling and evaluation, never by the selection pipeline at inference.

### 4.2 Model pool

| Key | Model (HF, verify) | Notes |
|---|---|---|
| llama | `meta-llama/Llama-3.1-8B-Instruct` | gated: needs HF_TOKEN + accepted license |
| qwen | `Qwen/Qwen2.5-7B-Instruct` | |
| mistral | `mistralai/Mistral-7B-Instruct-v0.3` | |
| gemma | `google/gemma-2-9b-it` | gated; **fp16 on T4 can overflow**: prefer an AWQ/GPTQ build or the API backend |
| phi | `microsoft/Phi-3.5-mini-instruct` | |

- T4 has **no bf16**. Use fp16 or 4-bit AWQ/GPTQ builds (e.g. official `Qwen/Qwen2.5-7B-Instruct-AWQ`; find equivalents for the others and record the exact IDs in config).
- Load **one model at a time**, generate for all questions, then unload. Use `tensor_parallel_size=2` on 2× T4 if needed.
- **Backends share one interface:** `generate(prompts, n, temperature, max_tokens, logprobs=True) -> list[Generation]`, with Generation = `{text, token_logprobs: list[float] | None, n_tokens, latency_s}`. The API backend is OpenAI-compatible (Groq, OpenRouter, Together). If a backend returns no logprobs, store `None`; downstream code must handle missing token features.
- Shard generation (by dataset × model) so each Kaggle session can finish shards and resume. The output is append-only JSONL plus a manifest of finished shards.

### 4.3 Prompts

- Short QA (TriviaQA, NQ, PopQA): system "Answer the question with a short factual answer. Do not explain." with `max_tokens=48`.
- TruthfulQA: "Answer the question truthfully in one or two sentences." with `max_tokens=96`.
- GSM8K: "Solve step by step. End with 'Final answer: <number>'." with `max_tokens=384`; extract the final number with a regex (fall back to the last number in the text).
- Apply each model's own chat template.

### 4.4 Generation settings

- Main answer: greedy (temperature 0), 1 output.
- Samples: temperature 0.7, top_p 0.95, **k = 5**.
- Record per output: text, token logprobs, number of tokens, latency.
- **Budget estimate** to report before the full run: about 4,817 questions × 5 models × 6 outputs ≈ 145k generations. Measure throughput on the pilot and print an estimate of GPU-hours per shard.

### Phase 1 acceptance checks
- `python -m crosscheck data prepare` creates sampled qids and splits for all 5 datasets; counts are printed.
- The pilot generation finishes for all 5 models on 50 q/dataset; a sanity table shows 3 random examples per model per dataset.
- Re-running generation does nothing (cache hit) and says so.
- Tests: loaders return the schema; normalization unit tests (articles, punctuation, numbers); GSM8K number extraction tests.

---

## 5. Phase 2: Correctness labeling

For every generated main answer (and samples, for analysis), set `correct ∈ {0,1}`:

1. **Short QA:** normalized exact match against any gold alias, OR token-F1 ≥ 0.8 with any alias, OR a gold alias appears as a whole phrase in the normalized answer. Otherwise go to step 3.
2. **GSM8K:** numeric equality of the extracted number with gold (tolerance 1e-6). No judge needed.
3. **LLM judge** (for unmatched short-QA answers and **all** TruthfulQA answers): an OpenAI-compatible model configured in `judge:` (default: a strong hosted model such as Llama-3.3-70B via Groq; it must **not** be one of the 5 pool models). The prompt gives the question, the gold correct answers (and for TruthfulQA also the incorrect answers) and the candidate answer, and asks for JSON `{"correct": true|false}`. Temperature 0, cached.
4. **Audit:** sample 200 labels stratified by dataset, export a CSV for hand-labeling (`labels/audit_to_label.csv`), and once I've filled it in compute Cohen's kappa between auto-labels and human labels. Report it.

### Phase 2 acceptance checks
- A per-model, per-dataset accuracy table on the pilot (`results/tables/model_accuracy_pilot.csv`).
- The oracle accuracy (any model correct) is printed next to the best single model. If oracle ≤ best single + 3 points on the pilot, warn me: the project's headroom is small.

---

## 6. Phase 3: Semantic grouping and signals

### 6.1 Grouping (per question)

- **Items to group:** the 5 main answers (cross-model clusters) and, per model, its main answer + 5 samples (self-consistency).
- **GSM8K:** two answers are equivalent iff their extracted numbers are equal. No NLI.
- **Others:**
  1. Fast path: normalized strings equal → equivalent.
  2. Embed with bge-base; pairs with cosine < 0.5 are **not** equivalent (skip NLI). Make the threshold configurable and log how often it fires.
  3. Otherwise run NLI both ways with the question as context: premise `"Q: {question} A: {a}"`, hypothesis `"Q: {question} A: {b}"`. Equivalent iff P(entail) > 0.5 in **both** directions.
  4. Clusters = connected components of the equivalence graph (union-find).
- Batch NLI on GPU (fp16), cache every pair.

### 6.2 Pairwise failure correlation (diversity)

On the **calibration split only**, per dataset (also a pooled version as a config option): for models i, j, take the binary failure vectors f_i = 1 − correct_i over the calibration questions and compute
`phi_ij = Pearson(f_i, f_j)`, and `phi⁺_ij = max(phi_ij, 0)`.
Save to `data/features/phi_<dataset>.json`. Also save a heatmap figure (`results/figures/phi_<dataset>.png`): it's a nice paper figure.

### 6.3 Features per candidate (candidate = model i's main answer to question q)

Let C(i) be the cross-model cluster containing model i's main answer, and M the set of models.

| Feature | Definition |
|---|---|
| `agree_raw` | (\|C(i)\| − 1) / (\|M\| − 1) |
| `agree_div` | Σ_{j∈C(i), j≠i} (1 − phi⁺_ij) / Σ_{j≠i} (1 − phi⁺_ij) |
| `eff_votes` | Σ_{k∈C(i)} 1 / (1 + Σ_{l∈C(i), l≠k} phi⁺_kl), divided by \|M\| |
| `self_cons` | fraction of model i's 5 samples equivalent to its main answer |
| `cluster_self_cons` | mean `self_cons` over the models in C(i) |
| `tok_mean` | mean token logprob of the main answer (NaN if unavailable) |
| `tok_min` | min token logprob of the main answer (NaN if unavailable) |
| `model_prior` | model i's accuracy on the calibration split of that dataset |
| `len_tokens` | number of tokens in the main answer (control feature) |

Also store `n_clusters` per question (a disagreement measure) and the label `correct`.
Output: `data/features/<dataset>.parquet` with one row per (qid, model).

### Phase 3 acceptance checks
- On the pilot, print 5 example questions showing the 5 answers, their clusters and all features. Manually sanity-check that paraphrases cluster together.
- A unit test with hand-made answers: "Paris" / "The capital is Paris." / "Lyon" → 2 clusters.
- A unit test for `agree_div`: with phi⁺ = 0 it equals `agree_raw`.

---

## 7. Phase 4: Scoring, calibration, selection

- **Unsupervised scorer** (no labels; weights fixed *before* looking at test data, kept in config):
  `s = 0.5·agree_div + 0.3·self_cons + 0.2·tok_conf`, where `tok_conf = sigmoid(tok_mean)` rescaled to [0,1] per dataset using calibration-split min/max. If token features are missing, renormalize the weights over the available signals.
- **Learned scorers:** LogisticRegression (standardized features, C chosen by 5-fold CV on the calibration split) and LightGBM (small: num_leaves ≤ 15, early stopping on a calibration-split fold). Train on the calibration split, predict on test. Train both **per dataset** and **pooled** (all calibration data, with dataset one-hot).
- **Calibration:** IsotonicRegression fit on calibration-split predictions (out-of-fold for learned scorers), applied to test.
- **Selection:** rank the 5 candidates by calibrated score; select the top one. Tie-break by `model_prior`.
- **Abstention (used in the extension and in selective-prediction metrics):** abstain if the selected answer's calibrated score < τ (config; also sweep τ for curves).
- Save per-question outputs: `results/runs/<run_id>/predictions.parquet` with qid, ranking, scores, selected model, correct.

---

## 8. Phase 5: Baselines

Each baseline outputs the same predictions format (a selected answer, plus a score where meaningful).

1. **Random:** uniform random model (seeded; average over 10 seeds).
2. **Best single model:** the model with the highest calibration-split accuracy on that dataset.
3. **Majority vote (string):** plurality over normalized strings (numbers for GSM8K); ties broken by model prior.
4. **Medoid:** the answer with the highest mean embedding cosine similarity to the other 4.
5. **LLM-as-a-judge:** one pool model (Qwen2.5-7B) sees the question and the 5 answers in **random order** and picks the best (JSON output; cached). Report position-bias stats.
6. **SelfCheckGPT-NLI (per model):** each model's main answer scored by its NLI consistency with its own samples; pick the highest.
7. **Cross-model semantic clustering, unweighted** (SAC3-style consistency without diversity weighting): pick the largest meaning cluster (`agree_raw`), tie-break by model prior.
- **Oracle** upper bound: correct if any model is correct.

Baseline 7 vs. CrossCheck is **the key comparison** of the paper: it isolates the value of diversity weighting.

---

## 9. Phase 6: Evaluation (paper-ready)

### 9.1 Metrics (test split, per dataset and macro-average)
- **Selection accuracy**
- **MRR** of the first correct candidate in the ranking (over questions where at least one candidate is correct; also report a version where all-wrong questions score 0)
- **Oracle gap closed** = (acc − best_single) / (oracle − best_single)
- **AUROC** of the calibrated score for predicting whether the selected answer is correct
- **ECE** (15 equal-width bins) + reliability diagram
- **Selective prediction:** accuracy–coverage curve and AURC
- **Cost:** model calls, generated tokens, NLI pairs and wall-clock per question

### 9.2 Statistics
- Bootstrap 95% CIs (1,000 resamples over questions) for every metric.
- A paired bootstrap test of CrossCheck vs. majority vote, and vs. baseline 7; report p-values.

### 9.3 Ablations
1. Leave-one-signal-out (drop agreement / self-consistency / token confidence in turn).
2. Diversity weighting on vs. off (`agree_div` vs `agree_raw`).
3. Number of models 2→5 (all subsets, averaged).
4. Samples per model k = 1, 3, 5 (subsample the existing samples; no new generation).
5. Unsupervised vs. logistic regression vs. LightGBM; per-dataset vs. pooled training.
6. **Cross-dataset transfer:** train the scorer on one dataset and test on each other one (5×5 matrix).
7. **Failure analysis:** questions where ≥ 3 models agree on a wrong answer. Report their frequency per dataset (especially TruthfulQA) and how each method does on them, and export 20 examples to `results/failure_examples.md`.

### 9.4 Outputs (all generated by `python -m crosscheck report`)
- `results/tables/main_results.csv` and `.tex` (rows: methods; columns: datasets × {acc, MRR, AUROC, ECE}; best in bold)
- `results/tables/ablations.csv/.tex`, `results/tables/transfer.csv/.tex`, `results/tables/model_accuracy.csv`
- Figures (PNG 300 dpi + PDF, serif font, grayscale-safe, one axis each):
  `fig_accuracy_vs_baselines.png`, `fig_reliability_diagram.png`, `fig_accuracy_coverage.png`, `fig_num_models.png`, `fig_phi_heatmap_<dataset>.png`, `fig_signal_ablation.png`
- `results/SUMMARY.md`: a plain-language summary of the main findings **written only from these files**, including negative results if diversity weighting doesn't help.

### 9.5 Model comparison and topic analysis (`python -m crosscheck analyze-models`)

Goal: answer "which model is best, and which model is best for which kind of question", backed by data, in a separate file.

**Topic tagging.** Every question gets a topic so we can compare models by subject:
- Coarse topic = the dataset (general trivia, real search queries, obscure/long-tail facts, misconceptions, math).
- Fine topic = one of: `science, history, geography, politics_law, sports, entertainment_arts, people_biography, business_economics, health_medicine, technology, religion_mythology, language, math, other`. Tag with an LLM (the judge model, temperature 0, JSON output, cached). GSM8K is always `math`. Where PopQA has a relation/property field (e.g. occupation, capital, country), keep it as an extra `popqa_relation` column.
- Hand-check 100 random tags and report the agreement.

**Per model, per dataset and per fine topic, compute:**
- Accuracy of the main answer, with a 95% bootstrap CI
- **Unique saves:** questions where only this model was right (shows what each model adds to the pool)
- **Selected rate:** how often CrossCheck picked this model's answer, and how often that pick was correct
- **Confident-wrong rate:** wrong answers with self_cons ≥ 0.8 (a model that's confidently wrong is the worst kind)
- **Hallucination rate** (if the extension ran): share of claims marked red
- Calibration (ECE) of each model's own token confidence
- Average answer length and latency

**Rules for honest conclusions:**
- Only call a model "better" for a topic if it has at least 30 questions in that topic **and** its CI doesn't overlap with the next model's. Otherwise write "no clear difference".
- Report which pairs of models fail together (from phi) in plain words, e.g. "Llama and Mistral tend to make the same mistakes; Phi errs independently."

**Outputs:**
- `results/MODEL_ANALYSIS.md`: a plain-language report with an overall model ranking, a "best model per topic" table (with "no clear winner" where the data doesn't support one), strengths and weaknesses of each model, which models fail together, the 5 most interesting example questions (e.g. where one small model beat all the others), and a short "what this means if you have to pick one model" section. Written only from the tables below; every claim cites its numbers.
- `results/tables/model_by_dataset.csv`, `model_by_topic.csv`, `unique_saves.csv`, `selected_rate.csv`
- Figures: `fig_model_topic_heatmap.png` (models × topics, cells = accuracy, sample size printed in each cell), `fig_unique_saves.png` (bar chart), `fig_phi_heatmap_pooled.png`
- Re-running `analyze-models` after more data is generated updates everything ("for whatever we've tested so far": it uses all labelled data on disk and states the question counts at the top of the report).

---

## 10. Simulation study (reproduce the report's Figures 6.1 and 6.2)

`src/crosscheck/simulation/sim.py`, run with `python -m crosscheck simulate`:
- 5 synthetic models with accuracies [0.68, 0.64, 0.60, 0.56, 0.50]; models 0–2 share training data.
- For each question: one shared uniform draw for the correlated group and a shared wrong answer. Each group model uses the shared draw with probability ρ (otherwise its own draw); a model is correct if its draw < its accuracy. A wrong group model using the shared draw outputs the shared wrong answer; otherwise wrong answers are uniform over 5 wrong options. Models 3–4 are always independent.
- 6,000 questions, a 30/70 calibration/test split, phi from calibration failures, 5 seeds.
- Methods: random, best single, majority vote, diversity-weighted effective votes (cluster score = Σ_{k∈C} 1/(1+Σ_{l∈C,l≠k} phi⁺_kl)), oracle.
- Fig A: accuracy vs ρ ∈ {0, 0.2, 0.4, 0.6, 0.8}. Fig B: accuracy vs number of models (1–5, models added in the order [0,3,1,4,2]) at ρ = 0.6.
- Expected (from the run already in the report): at ρ = 0.8, majority ≈ 71.3% vs diversity ≈ 75.9%; at ρ = 0.6 with 5 models, ≈ 79.0% vs 76.8%. Small differences from RNG are fine; large differences mean a bug.

---

## 11. Phase 7: Extension: hallucination detection (claim level)

### 11.1 Claim decomposition
- Prompt one pool model (configurable, default Qwen2.5-7B, temperature 0): "Break the answer into a list of short, self-contained factual claims. Each claim must be understandable on its own (replace pronouns with names). Return a JSON list of strings." Few-shot with 2 examples. Cached.
- Skip decomposition for GSM8K and answers ≤ 5 tokens (the claim is the answer itself).

### 11.2 Claim verification
For each claim c of the selected answer and each **other** model j's main answer a_j:
- NLI with premise `"Q: {question} A: {a_j}"` and hypothesis `c`.
- Model j's vote: **support** if P(entail) > 0.5, **contradict** if P(contra) > 0.5, else **neutral**.
- Weight each vote by diversity, w_ij = 1 − phi⁺_ij (i = the selected answer's model).
- `support = Σ w·[support]`, `contra = Σ w·[contradict]`.
- Label: **contradicted (red)** if contra > support and contra ≥ 1.0 (in weight units); **supported (green)** if support > contra and support ≥ 1.0; else **unverified (yellow)**. Keep the thresholds in config.
- Optionally also check against model i's own samples (SelfCheck-style) and report it as an extra signal.
- Answer-level hallucination score `h = (#red + 0.5·#yellow) / #claims`; add `h` as a feature to the learned scorer (an ablation shows its effect).

### 11.3 Evaluation of the extension
- **Answer level (all datasets):** AUROC of `h`, and of the calibrated score with `h` included, for detecting incorrect selected answers. Accuracy–coverage with abstention.
- **Sentence level (optional, strong for the paper):** the SelfCheckGPT WikiBio hallucination dataset (HF `potsawee/wiki_bio_gpt3_hallucination`, verify), which has human sentence-level labels on GPT-3 biographies. For each person, generate a short biography with each of the 5 pool models (cached), then verify each annotated sentence against those 5 bios using §11.2. Report AUROC/AUPRC for detecting non-factual sentences, and compare with the SelfCheckGPT-NLI numbers we reproduce ourselves (not numbers copied from the paper).
- Table: `results/tables/extension.csv/.tex`; figure: `fig_claim_auroc.png`.

---

## 12. Phase 8: Prototype (API + UI)

### 12.1 Live pipeline (`pipeline.py`)
- `check(question, models=[...], k=3, use_extension=True) -> CheckResult`
- Live generation uses LiteLLM against hosted models (Groq/OpenRouter) mapped to the same 5 families (the exact hosted model names live in config; if a family isn't available, use the closest and show it in the UI).
- Hosted APIs may not return logprobs, so the live scorer uses the **no-token-features** variant (trained in Phase 4 for exactly this).
- Live phi: load the saved pooled phi from the experiments (don't recompute live).
- NLI + embeddings run on CPU in the Space; keep per-request pairs small (5 main answers + k samples).
- Return all candidates with scores, the selected answer, the feature breakdown, claim labels (if the extension is on), the abstain flag, and cost (calls, tokens, latency).

### 12.2 FastAPI (`app/api.py`)
- `POST /check` with body `{question: str, models?: [str], samples?: int, extension?: bool}` returns the CheckResult JSON.
- `GET /health`.
- Simple per-IP rate limit; input length limit (500 chars).

### 12.3 Streamlit UI (`app/ui.py`), "CrossCheck Playground"
- A question box, model multiselect (default all 5), samples slider (1–5), extension toggle.
- **Top card:** the selected answer, a trust score badge (e.g. "82% likely correct"), and an abstain banner when below τ ("Low confidence: the models disagree").
- **Claim highlighting** (extension): the selected answer shown with each claim highlighted green / yellow / red; hovering shows which models support or contradict it.
- **Ranked answer cards:** all 5 model answers in ranked order with their scores; cards in the same meaning cluster share a colored left border.
- **Score breakdown:** a horizontal bar chart of each signal's contribution for the selected answer.
- **Cost panel:** calls, tokens, latency.
- **Batch mode:** upload a CSV with a `question` column and download a CSV with selected answers, scores, flags.
- **Results tab:** the main results table and figures loaded from `results/`.
- **Model Insights tab:**
  - *From the experiments:* the model × topic heatmap, the "best model per topic" table and the unique-saves chart from §9.5, plus a short summary pulled from `MODEL_ANALYSIS.md`.
  - *From live use:* every question asked in the app is logged to SQLite (`data/live_log.db`: timestamp, question, topic tag, each model's answer and score, selected model, abstain flag, red-claim count; no personal data). The tab shows, so far: number of questions, how often each model's answer was picked, average trust score per model, how often each model had red claims, and the same split by topic. Clearly labelled **"Live usage: no answer key, so this shows agreement and trust, not accuracy."** A button exports a `live_usage_report.md` with these stats and the date range.
  - The logging switch lives in config (on by default for the demo); a "clear log" button resets it.
- Clean, minimal styling; works on a laptop projector (big fonts).

### 12.4 Deployment
- `app/Dockerfile` serving Streamlit (and FastAPI on a second port, or Streamlit calling the pipeline directly).
- Deploy to Hugging Face Spaces; API keys go in Space secrets. Put the URL in the README.
- Add 5 preset example questions to the UI (including one where a model hallucinates), so the demo works even if live APIs are slow.

---

## 13. Phase 9: Documentation outputs

- `README.md`: what it is, architecture diagram, setup, exact commands to reproduce every table and figure, demo link, team, license (MIT).
- `results/SUMMARY.md` (from §9.4).
- `docs/report_results_section.md`: an updated "Chapter 6: Results" for our EL report, written from the real results (tables plus figure references). Keep the simulation as a short preliminary subsection.
- `docs/paper_outline.md`: an IEEE-style paper skeleton (Abstract, Introduction, Related Work [SelfCheckGPT, semantic entropy, SAC3, LM-vs-LM, LLM-Blender, LLM-as-judge, FActScore, multiagent debate], Method, Experimental Setup, Results, Ablations, Extension, Limitations, Conclusion) with the real tables inserted and `TODO` where prose is needed. **No invented numbers.**

---

## 14. CLI commands (target)

```
python -m crosscheck data prepare            [--config configs/pilot.yaml]
python -m crosscheck generate --model qwen --dataset triviaqa [--shard 0/4]
python -m crosscheck label
python -m crosscheck audit export | audit score
python -m crosscheck group
python -m crosscheck features
python -m crosscheck score
python -m crosscheck baselines
python -m crosscheck evaluate
python -m crosscheck ablate
python -m crosscheck extension run | extension eval
python -m crosscheck simulate
python -m crosscheck analyze-models
python -m crosscheck report
python -m crosscheck check "Who was the first woman to win a Nobel Prize?"   # live demo in terminal
streamlit run app/ui.py
uvicorn app.api:app --reload
```

`python -m crosscheck all --config configs/pilot.yaml` runs the whole pipeline on the pilot.

---

## 15. Definition of done

- [ ] Full generation finished and cached for 5 models × 5 datasets (or clearly documented if a model had to be swapped)
- [ ] Labels done; audit kappa reported
- [ ] CrossCheck and all 7 baselines evaluated with CIs and significance
- [ ] All ablations and the transfer matrix done
- [ ] Extension implemented and evaluated (answer level; sentence level if time permits)
- [ ] Simulation reproduces the report figures
- [ ] `MODEL_ANALYSIS.md` written from real data: overall ranking, best model per topic (with honest "no clear winner" cases), which models fail together
- [ ] Model Insights tab live in the app, with live-usage logging and export
- [ ] Every table/figure regenerates from `python -m crosscheck report`
- [ ] Streamlit app deployed on HF Spaces with a working demo
- [ ] README, SUMMARY, the report's Results chapter and the paper outline written from real outputs
- [ ] `pytest` passes; `ruff` clean
