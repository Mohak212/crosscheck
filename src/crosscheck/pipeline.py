"""End-to-end "check one question" (SPEC §12.1). Used by the CLI, the Streamlit UI and the pilot.

Demo version: hosted models via LiteLLM, unsupervised scorer without calibration, phi = 0,
token features skipped when the provider returns no logprobs.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed

from .cache import get_cache
from .config import load_config
from .data.normalize import extract_number
from .extension.decompose import decompose
from .extension.verify import hallucination_score, verify_claims
from .generation.backends import APIBackend, Generation
from .generation.prompts import build_messages, max_tokens_for
from .grouping.cluster import GroupingStats, cluster_answers, equivalent_pairs
from .scoring.select import rank_models, should_abstain
from .scoring.unsupervised import score
from .signals.consistency import self_consistency
from .signals.correlation import phi_plus
from .signals.features import build_features

log = logging.getLogger(__name__)


def _generate_all(question: str, models: list[str], k: int, style: str, cfg: dict, backends: dict[str, APIBackend],
                  on_generation: Callable | None = None):
    gen_cfg = cfg["generation"]
    max_tokens = max_tokens_for(style)

    def job(m: str, i: int) -> Generation:
        msgs = build_messages(question, style, backends[m].no_system)
        temp = 0.0 if i == 0 else gen_cfg["temperature"]
        return backends[m].generate_one(msgs, temperature=temp, max_tokens=max_tokens, sample_idx=i)

    jobs = [(m, i) for m in models for i in range(k + 1)]  # i = 0 is the greedy main answer
    outputs: dict[str, dict[int, Generation]] = {m: {} for m in models}
    errors: dict[str, str] = {}
    with ThreadPoolExecutor(max_workers=gen_cfg.get("max_workers", 12)) as pool:
        futures = {pool.submit(job, m, i): (m, i) for m, i in jobs}
        # as_completed runs in the caller's thread, so a UI callback can update the page as each answer lands
        for fut in as_completed(futures):
            m, i = futures[fut]
            try:
                outputs[m][i] = fut.result()
                if on_generation:
                    on_generation(m, i, outputs[m][i], None)
            except Exception as err:  # noqa: BLE001
                errors[m] = f"{type(err).__name__}: {str(err)[:300]}"
                log.warning("generation failed for %s (output %d): %s", m, i, errors[m])
                if on_generation:
                    on_generation(m, i, None, errors[m])
    return outputs, errors


def _claims_for(question: str, answer: str, style: str, cfg: dict, cache) -> tuple[list[str], str, bool]:
    """Returns (claims, method, claim_is_answer)."""
    if style == "math":
        num = extract_number(answer)
        return ([f"Final answer: {num:g}"] if num is not None else [answer]), "final_number", True
    if style == "short" or len(answer.split()) <= cfg["extension"]["skip_if_tokens_leq"]:
        return [answer], "answer_is_claim", True
    dec_key = cfg["extension"]["decomposer"]
    backend = APIBackend(dec_key, cfg["models"][dec_key], cfg["generation"], cache)
    claims, method = decompose(question, answer, backend)
    return claims, method, False


def check(question: str, models: list[str] | None = None, k: int | None = None, use_extension: bool = True,
          style: str | None = None, cfg: dict | None = None,
          progress: Callable[[str], None] | None = None,
          on_generation: Callable | None = None) -> dict:
    """`on_generation(model, output_idx, Generation | None, error | None)` fires as each answer arrives
    (output_idx 0 = the greedy main answer, 1..k = samples)."""
    cfg = cfg or load_config()
    models = list(models or cfg["models"])
    k = cfg["generation"]["k_samples"] if k is None else k
    style = style or cfg["live"]["default_style"]
    cache = get_cache(cfg)
    say = progress or (lambda _msg: None)
    t_start = time.monotonic()

    # 1. Generation: 1 greedy + k sampled answers per model
    say(f"Asking {len(models)} models ({k + 1} answers each)…")
    backends = {m: APIBackend(m, cfg["models"][m], cfg["generation"], cache) for m in models}
    outputs, errors = _generate_all(question, models, k, style, cfg, backends, on_generation)
    active = [m for m in models if 0 in outputs[m]]
    if not active:
        raise RuntimeError(f"Every model failed: {errors}")
    t_gen = time.monotonic() - t_start

    main = {m: outputs[m][0].text for m in active}
    samples = {m: [outputs[m][i].text for i in range(1, k + 1) if i in outputs[m]] for m in active}

    # 2. Meaning clusters across models, and self-consistency within each model
    say("Grouping answers by meaning (embeddings + NLI)…")
    gstats = GroupingStats()
    labels = cluster_answers(question, [main[m] for m in active], style, cfg, cache, gstats)
    clusters = dict(zip(active, labels))
    sc_pairs, owners = [], []
    for m in active:
        for s in samples[m]:
            sc_pairs.append((main[m], s))
            owners.append(m)
    sc_eq = equivalent_pairs(question, sc_pairs, style, cfg, cache, gstats) if sc_pairs else []
    self_cons = {m: self_consistency([e for o, e in zip(owners, sc_eq) if o == m]) for m in active}

    # 3. Features → unsupervised score → ranking → selection / abstention
    phi_p = phi_plus(active, cfg)
    feats = build_features(active, clusters, self_cons,
                           {m: outputs[m][0].token_logprobs for m in active},
                           {m: outputs[m][0].n_tokens for m in active}, phi_p)
    scores, contribs = {}, {}
    for m in active:
        scores[m], contribs[m] = score(feats[m], cfg)
    ranking = rank_models(scores, cfg.get("model_priority", models))
    selected = ranking[0]
    tau = cfg["scoring"]["tau"]
    abstain = should_abstain(scores[selected], tau)

    # 4. Extension: claim-level verification of the selected answer
    claims_out, h = None, None
    claim_method = None
    if use_extension and len(active) > 1 and main[selected].strip():
        say("Checking each claim against the other models…")
        claims, claim_method, claim_is_answer = _claims_for(question, main[selected], style, cfg, cache)
        others = {j: main[j] for j in active if j != selected}
        claims_out = verify_claims(question, claims, selected, others, phi_p, cfg, cache,
                                   claim_is_answer=claim_is_answer, style=style, stats=gstats.nli)
        h = hallucination_score(claims_out)

    gens = [g for m in active for g in outputs[m].values()]
    candidates = [
        {
            "model": m,
            "label": cfg["models"][m].get("label", m),
            "answer": main[m],
            "samples": samples[m],
            "score": scores[m],
            "contributions": contribs[m],
            "features": feats[m],
            "latency_s": outputs[m][0].latency_s,
        }
        for m in ranking
    ]
    return {
        "question": question,
        "style": style,
        "k": k,
        "models_requested": models,
        "models_answered": active,
        "errors": errors,
        "candidates": candidates,
        "ranking": ranking,
        "selected": selected,
        "selected_answer": main[selected],
        "trust_score": scores[selected],
        "calibrated": False,
        "tau": tau,
        "abstain": abstain,
        "n_clusters": len(set(labels)),
        "claims": claims_out,
        "claim_method": claim_method,
        "hallucination_score": h,
        "cost": {
            "model_calls": len(gens),
            "api_calls_uncached": sum(not g.cached for g in gens),
            "generated_tokens": sum(g.n_tokens for g in gens),
            "nli_pairs": gstats.nli.pairs,
            "nli_pairs_computed": gstats.nli.computed,
            "pairs_string_equal": gstats.string_equal,
            "pairs_cosine_skipped": gstats.cosine_skipped,
            "generation_wall_s": round(t_gen, 2),
            "total_wall_s": round(time.monotonic() - t_start, 2),
        },
    }
