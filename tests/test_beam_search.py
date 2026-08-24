import pytest

from genai_demos.beam_search import beam_search
from genai_demos.ngram_lm import NGramLanguageModel

CORPUS = "start a x start a z start b y" + " q b y" * 10


@pytest.fixture()
def model():
    return NGramLanguageModel(CORPUS, n=2, k=1)


def test_beam_width_one_matches_greedy(model):
    result = beam_search(model, max_len=3, beam_width=1)
    assert result[0]["tokens"] == ["start", "a", "x"]


def test_wider_beam_escapes_greedy_trap(model):
    greedy_run = beam_search(model, max_len=3, beam_width=1)[0]
    best = beam_search(model, max_len=3, beam_width=4)[0]
    assert greedy_run["tokens"] == ["start", "a", "x"]
    assert best["tokens"] == ["b", "y", "q"]
    assert best["score"] > greedy_run["score"]


def test_results_sorted_descending_and_complete(model):
    runs = beam_search(model, max_len=3, beam_width=4)
    scores = [run["score"] for run in runs]
    assert scores == sorted(scores, reverse=True)
    assert len(runs) <= 4
    allowed = set(model.tokens)
    assert all(len(run["tokens"]) == 3 for run in runs)
    assert all(token in allowed for run in runs for token in run["tokens"])


def test_quality_is_monotonic_in_beam_width(model):
    best_scores = [
        beam_search(model, max_len=3, beam_width=width)[0]["score"]
        for width in (1, 2, 4, 8)
    ]
    assert best_scores == sorted(best_scores)


def test_invalid_arguments_raise(model):
    with pytest.raises(ValueError):
        beam_search(model, max_len=0)
    with pytest.raises(ValueError):
        beam_search(model, beam_width=0)
