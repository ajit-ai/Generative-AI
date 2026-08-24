import math

import pytest

from genai_demos.ngram_lm import END, START, NGramLanguageModel


@pytest.fixture()
def bigram_model():
    return NGramLanguageModel(["a b a c"], n=2, k=1)


def test_laplace_bigram_probability(bigram_model):
    # V = 4 observed tokens {a,b,c,</s>} + 1 unseen slot = 5.
    # P(b | a) = (count(a,b) + k) / (count(a) + k*V) = (1+1)/(2+5).
    assert bigram_model.prob("b", ("a",)) == pytest.approx((1 + 1) / (2 + 1 * 5))
    assert bigram_model.prob("a", (START,)) == pytest.approx((1 + 1) / (1 + 1 * 5))


def test_unseen_events_get_positive_mass(bigram_model):
    assert bigram_model.prob("z", ("a",)) > 0.0
    assert bigram_model.prob("a", ("unseen-context",)) > 0.0


def test_distribution_sums_to_one(bigram_model):
    context = ("a",)
    total = sum(bigram_model.prob(word, context) for word in bigram_model.tokens)
    total += bigram_model.prob("__never_seen__", context)
    assert total == pytest.approx(1.0)


def test_unigram_model_has_empty_context():
    model = NGramLanguageModel(["a a b"], n=1, k=1)
    # events: a, a, b, </s> -> count(()) = 4; V = {a,b,</s>} + 1 = 4.
    assert model.prob("a", ()) == pytest.approx(3 / 8)


def test_invalid_ngram_order_raises():
    with pytest.raises(ValueError):
        NGramLanguageModel(["some words"], n=0)


def test_empty_corpus_raises():
    with pytest.raises(ValueError):
        NGramLanguageModel([], n=2)


def test_perplexity_prefers_memorised_text():
    model = NGramLanguageModel(["the quick brown fox jumps"], n=2, k=0.01)
    seen = model.perplexity(["the", "quick", "brown", "fox", "jumps"])
    novel = model.perplexity(["purple", "zebra", "dances", "wildly", "today"])
    assert seen < novel
    assert seen > 1.0
    assert math.isfinite(seen) and math.isfinite(novel)


def test_sequence_log_probability_matches_manual_sum(bigram_model):
    manual = (
        bigram_model.log_prob("b", (START,))
        + bigram_model.log_prob("b", ("b",))
        + bigram_model.log_prob("c", ("b",))
        + bigram_model.log_prob(END, ("c",))
    )
    assert bigram_model.sequence_log_probability(["b", "b", "c"]) == pytest.approx(
        manual
    )
