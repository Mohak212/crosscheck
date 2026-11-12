"""Meaning-level equivalence and clustering (SPEC §6.1).

- math: equivalent iff the extracted numbers are equal (no NLI)
- otherwise: (1) normalized strings equal → equivalent;
             (2) embedding cosine < threshold → not equivalent (NLI skipped);
             (3) bidirectional NLI with the question as context, P(entail) > 0.5 both ways.
Clusters are connected components of the equivalence graph (union-find).
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ..cache import DiskCache
from ..data.normalize import extract_number, normalize_answer
from .embed import embed
from .nli import NLIStats, nli_probs


@dataclass
class GroupingStats:
    pairs: int = 0
    string_equal: int = 0
    cosine_skipped: int = 0
    nli_checked: int = 0
    nli: NLIStats = field(default_factory=NLIStats)


def equivalent_pairs(question: str, pairs: list[tuple[str, str]], style: str, cfg: dict, cache: DiskCache,
                     stats: GroupingStats | None = None) -> list[bool]:
    """Decide equivalence for every (a, b) pair, batching the NLI calls."""
    stats = stats or GroupingStats()
    stats.pairs += len(pairs)
    result: list[bool | None] = [None] * len(pairs)

    if style == "math":
        for i, (a, b) in enumerate(pairs):
            na, nb = extract_number(a), extract_number(b)
            result[i] = na is not None and nb is not None and abs(na - nb) < 1e-6
        return result  # type: ignore[return-value]

    need_embed = []
    for i, (a, b) in enumerate(pairs):
        if not a.strip() or not b.strip():
            result[i] = False
        elif normalize_answer(a) == normalize_answer(b):
            result[i] = True
            stats.string_equal += 1
        else:
            need_embed.append(i)

    need_nli = []
    if need_embed:
        texts = sorted({t for i in need_embed for t in pairs[i]})
        vecs = dict(zip(texts, embed(texts, cfg["grouping"]["embed_model"])))
        thr = cfg["grouping"]["cosine_skip_threshold"]
        for i in need_embed:
            a, b = pairs[i]
            if float(vecs[a] @ vecs[b]) < thr:
                result[i] = False
                stats.cosine_skipped += 1
            else:
                need_nli.append(i)

    if need_nli:
        nli_inputs = []
        for i in need_nli:
            a, b = pairs[i]
            pa, pb = f"Q: {question} A: {a}", f"Q: {question} A: {b}"
            nli_inputs += [(pa, pb), (pb, pa)]
        probs = nli_probs(nli_inputs, cfg, cache, stats.nli)
        thr = cfg["grouping"]["entail_threshold"]
        relaxed = cfg["grouping"].get("equivalence", "strict") == "relaxed"
        for j, i in enumerate(need_nli):
            fwd, bwd = probs[2 * j], probs[2 * j + 1]
            if relaxed:
                # one answer implies the other (e.g. it only adds detail) and neither contradicts the other
                result[i] = max(fwd["entailment"], bwd["entailment"]) > thr and max(fwd["contradiction"], bwd["contradiction"]) < thr
            else:
                result[i] = fwd["entailment"] > thr and bwd["entailment"] > thr
        stats.nli_checked += len(need_nli)
    return result  # type: ignore[return-value]


def union_find_clusters(n: int, edges: list[tuple[int, int]]) -> list[int]:
    """Connected components; returns a cluster id per item (ids numbered by first appearance)."""
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in edges:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra
    ids: dict[int, int] = {}
    return [ids.setdefault(find(i), len(ids)) for i in range(n)]


def cluster_answers(question: str, answers: list[str], style: str, cfg: dict, cache: DiskCache,
                    stats: GroupingStats | None = None) -> list[int]:
    idx_pairs = [(i, j) for i in range(len(answers)) for j in range(i + 1, len(answers))]
    eq = equivalent_pairs(question, [(answers[i], answers[j]) for i, j in idx_pairs], style, cfg, cache, stats)
    return union_find_clusters(len(answers), [p for p, e in zip(idx_pairs, eq) if e])
