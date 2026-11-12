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

## Model substitutions

The hosted model actually used for each slot is in `configs/default.yaml` and is shown in the UI.
Hosted APIs don't carry every exact model from SPEC §4.2, so the closest available one is used and labeled.

## Layout

Follows SPEC §3: `src/crosscheck/{data,generation,labeling,grouping,signals,scoring,extension,evaluation}`,
`pipeline.py` (check one question), `app/ui.py` (Streamlit), `configs/`, `tests/`.

## License

MIT
