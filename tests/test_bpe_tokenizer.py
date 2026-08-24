import pytest

from genai_demos.bpe_tokenizer import END_OF_WORD, UNKNOWN, BPETokenizer

CORPUS = "low low low lower lowest newest newest newest widest widest widest"


@pytest.fixture()
def tokenizer():
    return BPETokenizer(vocab_size=24).train(CORPUS)


def _pair_counts(text):
    stats = {}
    for word in text.split():
        rep = list(word) + [END_OF_WORD]
        for pair in zip(rep, rep[1:]):
            stats[pair] = stats.get(pair, 0) + 1
    return stats


def test_training_creates_multi_character_merges(tokenizer):
    assert tokenizer.merges
    assert any(len(a + b) > 2 for a, b in tokenizer.merges)


def test_most_frequent_pair_merged_first():
    tok = BPETokenizer(vocab_size=15).train(CORPUS)
    stats = _pair_counts(CORPUS)
    best = min(stats.items(), key=lambda kv: (-kv[1], kv[0]))[0]
    assert tok.merges[0] == best


def test_encode_decode_round_trip(tokenizer):
    text = "newest low widelow"
    assert tokenizer.decode(tokenizer.encode(text)) == text


def test_encode_maps_everything_into_vocab(tokenizer):
    ids = tokenizer.encode("lowest newest")
    assert ids
    assert all(0 <= i < len(tokenizer.vocab) for i in ids)


def test_unknown_characters_map_to_unk_id(tokenizer):
    ids = tokenizer.encode("zzz")
    assert tokenizer.vocab[UNKNOWN] in ids


def test_decode_handles_foreign_ids(tokenizer):
    assert tokenizer.decode([999]) == ""


def test_untrained_tokenizer_rejects_encoding():
    with pytest.raises(RuntimeError):
        BPETokenizer().encode("hi")


def test_vocabulary_never_exceeds_target():
    tok = BPETokenizer(vocab_size=16).train(CORPUS)
    assert len(tok.vocab) <= 16


def test_too_small_vocab_size_raises():
    with pytest.raises(ValueError):
        BPETokenizer(vocab_size=5).train(CORPUS)


def test_empty_corpus_raises():
    with pytest.raises(ValueError):
        BPETokenizer().train("   ")


def test_training_is_deterministic():
    first = BPETokenizer(vocab_size=25).train(CORPUS)
    second = BPETokenizer(vocab_size=25).train(CORPUS)
    assert first.merges == second.merges
    assert first.vocab == second.vocab
