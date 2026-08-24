import math
import random

import pytest

from genai_demos.sampling import (
    greedy,
    sample,
    softmax,
    temperature_softmax,
    top_k_filter,
    top_p_filter,
)

LOGITS = [1.0, 2.0, 0.5]


def test_softmax_normalises_and_matches_reference():
    probs = softmax(LOGITS)
    m = max(LOGITS)
    expected = [
        math.exp(z - m) / sum(math.exp(x - m) for x in LOGITS) for z in LOGITS
    ]
    assert probs == pytest.approx(expected)
    assert sum(probs) == pytest.approx(1.0)


def test_softmax_is_numerically_stable():
    assert softmax([1000.0, 1000.0]) == pytest.approx([0.5, 0.5])


def test_greedy_picks_argmax_and_breaks_ties_by_index():
    assert greedy(LOGITS) == 1
    assert greedy([3.0, 3.0, 1.0]) == 0


def test_temperature_sharpens_and_flattens():
    cold = temperature_softmax(LOGITS, 0.5)
    hot = temperature_softmax(LOGITS, 2.0)
    base = softmax(LOGITS)
    assert cold[1] > base[1] > hot[1]


def test_low_temperature_approximates_greedy():
    probs = temperature_softmax([1.0, 5.0], 1e-6)
    assert probs[1] == pytest.approx(1.0)


def test_invalid_temperature_raises():
    with pytest.raises(ValueError):
        temperature_softmax(LOGITS, 0.0)


def test_top_k_keeps_only_best_k():
    filtered = top_k_filter(softmax(LOGITS), 2)
    assert filtered[2] == 0.0
    assert sum(filtered) == pytest.approx(1.0)
    assert filtered[1] > filtered[0] > 0.0


def test_top_k_validates_range():
    probs = softmax(LOGITS)
    with pytest.raises(ValueError):
        top_k_filter(probs, 0)
    with pytest.raises(ValueError):
        top_k_filter(probs, 4)


def test_top_p_full_value_keeps_everything():
    probs = softmax(LOGITS)
    assert top_p_filter(probs, 1.0) == pytest.approx(probs)


def test_top_p_small_value_keeps_single_best():
    filtered = top_p_filter(softmax(LOGITS), 1e-9)
    assert filtered == pytest.approx([0.0, 1.0, 0.0])


def test_top_p_cumulative_mass_reaches_threshold():
    probs = softmax(LOGITS)
    filtered = top_p_filter(probs, 0.8)
    assert sum(filtered) == pytest.approx(1.0)
    kept_mass = sum(o for o, f in zip(probs, filtered) if f > 0)
    assert kept_mass >= 0.8


def test_sample_is_seeded_and_within_support():
    probs = softmax(LOGITS)
    assert sample(probs, random.Random(123)) == sample(probs, random.Random(123))
    assert sample(probs, random.Random(1)) in range(len(probs))


def test_sample_frequency_matches_distribution():
    rng = random.Random(2024)
    draws = [sample([0.1, 0.6, 0.3], rng) for _ in range(20000)]
    freq = [draws.count(i) / len(draws) for i in range(3)]
    assert freq[1] == pytest.approx(0.6, abs=0.02)


def test_sample_rejects_unnormalised_distribution():
    with pytest.raises(ValueError):
        sample([0.5, 0.4], random.Random(0))
    with pytest.raises(ValueError):
        sample([], random.Random(0))
