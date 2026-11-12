import math

import pytest

from crosscheck.data.normalize import extract_number, gsm8k_gold, normalize_answer
from crosscheck.extension.verify import hallucination_score
from crosscheck.grouping.cluster import union_find_clusters
from crosscheck.labeling.match import numeric_match, short_answer_match, token_f1
from crosscheck.scoring.select import rank_models
from crosscheck.scoring.unsupervised import score
from crosscheck.signals.agreement import agree_div, agree_raw, eff_votes


def test_normalize():
    assert normalize_answer("The  Eiffel Tower!") == "eiffel tower"
    assert normalize_answer("An apple, a day.") == "apple day"


def test_extract_number():
    assert extract_number("so 3 + 4 = 7.\nFinal answer: 1,234") == 1234
    assert extract_number("Final answer: $18.50") == 18.5
    assert extract_number("The result is 42 apples") == 42
    assert extract_number("Final Answer: -3") == -3
    assert extract_number("no numbers") is None
    assert gsm8k_gold("She has 5 left.\n#### 5") == 5


def test_matching():
    assert short_answer_match("Paris, France", ["Paris"])
    assert short_answer_match("the beatles", ["The Beatles"])
    assert not short_answer_match("Lyon", ["Paris"])
    assert token_f1("New York City", "New York") == pytest.approx(0.8)
    assert numeric_match("Final answer: 72", "72.0")


def test_agree_div_equals_raw_when_phi_zero():
    models = ["a", "b", "c", "d", "e"]
    phi = {i: {j: 0.0 for j in models if j != i} for i in models}
    for cluster in (["a"], ["a", "b"], ["a", "b", "c", "d", "e"]):
        assert agree_div("a", cluster, models, phi) == pytest.approx(agree_raw("a", cluster, models))
    assert eff_votes(["a", "b"], models, phi) == pytest.approx(2 / 5)


def test_agree_div_downweights_correlated():
    models = ["a", "b", "c"]
    phi = {"a": {"b": 0.8, "c": 0.0}, "b": {"a": 0.8, "c": 0.0}, "c": {"a": 0.0, "b": 0.0}}
    assert agree_div("a", ["a", "b"], models, phi) < agree_div("a", ["a", "c"], models, phi)


def test_union_find():
    assert union_find_clusters(4, [(0, 1), (2, 3)]) == [0, 0, 1, 1]
    assert union_find_clusters(3, []) == [0, 1, 2]


def test_score_renormalizes_without_tokens():
    cfg = {"scoring": {"weights": {"agree_div": 0.5, "self_cons": 0.3, "tok_conf": 0.2}, "use_token_features": False}}
    s, contrib = score({"agree_div": 1.0, "self_cons": 1.0, "tok_conf": float("nan")}, cfg)
    assert s == pytest.approx(1.0)
    assert set(contrib) == {"agree_div", "self_cons"}


def test_rank_tie_break():
    assert rank_models({"x": 0.5, "y": 0.5, "z": 0.9}, ["y", "x", "z"]) == ["z", "y", "x"]


def test_hallucination_score():
    claims = [{"label": "contradicted"}, {"label": "unverified"}, {"label": "supported"}, {"label": "supported"}]
    assert hallucination_score(claims) == pytest.approx(1.5 / 4)
    assert math.isnan(hallucination_score([]))


@pytest.mark.slow
def test_paraphrases_cluster_together(tmp_path):
    from crosscheck.cache import DiskCache
    from crosscheck.config import load_config
    from crosscheck.grouping.cluster import cluster_answers

    cfg = load_config()
    cache = DiskCache(tmp_path / "cache.sqlite")
    labels = cluster_answers("What is the capital of France?", ["Paris", "The capital is Paris.", "Lyon"], "freeform", cfg, cache)
    assert labels[0] == labels[1] != labels[2]
