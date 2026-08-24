import pytest

from genai_demos.mini_transformer import MiniTransformer, _softmax


@pytest.fixture()
def model():
    return MiniTransformer(vocab_size=20, d_model=8, n_heads=2, d_ff=16, seed=42)


def test_output_shapes(model):
    tokens = [1, 2, 3, 4]
    hidden, weights = model.forward(tokens)
    assert len(hidden) == len(tokens)
    assert all(len(row) == model.d_model for row in hidden)
    assert len(weights) == model.n_heads
    assert all(len(matrix) == len(tokens) for matrix in weights)

    logits = model.logits(tokens)
    assert len(logits) == len(tokens)
    assert all(len(row) == model.vocab_size for row in logits)


def test_attention_rows_sum_to_one_and_are_causal(model):
    _, weights = model.forward([3, 1, 4, 1, 5])
    for matrix in weights:
        for i, row in enumerate(matrix):
            assert sum(row) == pytest.approx(1.0)
            future = row[i + 1 :]
            assert all(w == 0.0 for w in future)


def test_causal_mask_blocks_future_information(model):
    prefix = [7, 2, 5]
    hidden_a, _ = model.forward(prefix + [9])
    hidden_b, _ = model.forward(prefix + [18])
    assert hidden_a[0] == pytest.approx(hidden_b[0])
    assert hidden_a[1] == pytest.approx(hidden_b[1])
    assert hidden_a[2] == pytest.approx(hidden_b[2])
    assert hidden_a[3] != pytest.approx(hidden_b[3])


def test_same_seed_produces_identical_model():
    a = MiniTransformer(10, d_model=4, n_heads=1, d_ff=8, seed=7)
    b = MiniTransformer(10, d_model=4, n_heads=1, d_ff=8, seed=7)
    ha, _ = a.forward([0, 1, 2])
    hb, _ = b.forward([0, 1, 2])
    assert all(row_a == pytest.approx(row_b) for row_a, row_b in zip(ha, hb))


def test_different_seeds_diverge():
    a = MiniTransformer(10, d_model=4, n_heads=1, d_ff=8, seed=7)
    b = MiniTransformer(10, d_model=4, n_heads=1, d_ff=8, seed=8)
    ha, _ = a.forward([0, 1, 2])
    hb, _ = b.forward([0, 1, 2])
    assert ha != hb


def test_invalid_configuration_raises():
    with pytest.raises(ValueError):
        MiniTransformer(vocab_size=5, d_model=6, n_heads=4)
    with pytest.raises(ValueError):
        MiniTransformer(vocab_size=5, d_model=5)


def test_invalid_tokens_raise(model):
    with pytest.raises(ValueError):
        model.forward([])
    with pytest.raises(ValueError):
        model.forward([25])
    with pytest.raises(ValueError):
        model.forward([-1])


def test_softmax_handles_masked_scores():
    probs = _softmax([1.0, -1e12, 0.5])
    assert probs[1] == 0.0
    assert sum(probs) == pytest.approx(1.0)
