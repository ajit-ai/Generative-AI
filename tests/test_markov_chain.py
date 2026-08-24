import random

import pytest

from genai_demos.markov_chain import MarkovChainTextGenerator, tokenize

CORPUS = "the cat sat the cat ran"


@pytest.fixture()
def model():
    return MarkovChainTextGenerator(CORPUS, order=1, rng=random.Random(0))


def test_tokenize_splits_on_whitespace():
    assert tokenize("a  b\tc\nd") == ["a", "b", "c", "d"]


def test_transition_counts_order_one(model):
    assert model.next_word_distribution(("the",)) == {"cat": 2}
    assert model.next_word_distribution(("cat",)) == {"sat": 1, "ran": 1}
    assert model.next_word_distribution(("sat",)) == {"the": 1}


def test_transition_counts_order_two():
    model = MarkovChainTextGenerator(CORPUS, order=2)
    assert model.states == {
        ("the", "cat"),
        ("cat", "sat"),
        ("sat", "the"),
    }
    assert model.next_word_distribution(("the", "cat")) == {"sat": 1, "ran": 1}


def test_unknown_state_has_empty_distribution(model):
    assert model.next_word_distribution(("missing",)) == {}


def test_seeded_generation_is_reproducible_and_bounded():
    first = MarkovChainTextGenerator(CORPUS, rng=random.Random(42)).generate(20)
    second = MarkovChainTextGenerator(CORPUS, rng=random.Random(42)).generate(20)
    assert first == second
    assert 0 < len(first.split()) <= 20


def test_generation_stops_at_dead_end():
    model = MarkovChainTextGenerator("a b c", order=1, rng=random.Random(0))
    assert model.generate(max_words=10, seed="a") == "a b c"


def test_generation_respects_length_and_seed_state():
    model = MarkovChainTextGenerator(CORPUS, order=1, rng=random.Random(7))
    out = model.generate(max_words=6, seed=["cat"]).split()
    assert len(out) == 6
    assert out[0] == "cat"
    for first, second in zip(out, out[1:]):
        assert second in model.next_word_distribution((first,))


def test_generation_accepts_string_seed(model):
    assert model.generate(max_words=4, seed="cat").startswith("cat")


def test_corpus_shorter_than_order_raises():
    with pytest.raises(ValueError):
        MarkovChainTextGenerator("only three tokens here", order=5)


def test_bad_seed_raises(model):
    with pytest.raises(ValueError):
        model.generate(seed=("nope",))
    with pytest.raises(ValueError):
        model.generate(seed=["too", "many"])
