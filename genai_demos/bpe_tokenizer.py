"""Byte Pair Encoding (BPE) sub-word tokenizer.

Algorithm (Gage 1994; Sennrich et al. 2016 for NLP)
---------------------------------------------------
Training:
1. Split the corpus into whitespace-separated words and represent every
   word as a tuple of characters terminated by the end-of-word marker
   ``</w>``.
2. Count every adjacent symbol pair, weighting occurrences by word
   frequency.
3. Merge the most frequent pair into a single new symbol everywhere and
   record the merge rule.
4. Repeat until ``vocab_size - base_alphabet`` merges exist.

Encoding new text:
    Turn each word into characters + ``</w>``, then repeatedly apply the
    earliest-learned merge rule that still applies until none applies,
    and finally map symbols to integer ids (unknown symbols map to
    ``<unk>``).

Decoding:
    Join symbols back to words, strip ``</w>`` markers, and insert single
    spaces between words (original spacing is not preserved).

Complexity: naive training recomputes pair statistics each round,
O(merges * corpus); encoding a word is O(len^2 * merges) worst case --
perfectly fine for demonstration purposes.
"""

from __future__ import annotations

from collections import Counter

END_OF_WORD = "</w>"
UNKNOWN = "<unk>"


def _word_frequencies(text: str) -> Counter[str]:
    return Counter(text.split())


def _initial_representation(word: str) -> tuple[str, ...]:
    return tuple(list(word) + [END_OF_WORD])


def _pair_statistics(
    representations: list[tuple[str, ...]], frequencies: list[int]
) -> Counter[tuple[str, str]]:
    stats: Counter[tuple[str, str]] = Counter()
    for rep, freq in zip(representations, frequencies):
        for pair in zip(rep, rep[1:]):
            stats[pair] += freq
    return stats


def _merge_in_representation(
    rep: tuple[str, ...], pair: tuple[str, str], merged: str
) -> tuple[str, ...]:
    out: list[str] = []
    i = 0
    while i < len(rep):
        if i < len(rep) - 1 and rep[i] == pair[0] and rep[i + 1] == pair[1]:
            out.append(merged)
            i += 2
        else:
            out.append(rep[i])
            i += 1
    return tuple(out)


class BPETokenizer:
    """Small, deterministic BPE trainer/encoder/decoder."""

    def __init__(self, vocab_size: int = 60):
        if vocab_size < 1:
            raise ValueError("vocab_size must be positive")
        self.target_vocab_size = vocab_size
        self.vocab: dict[str, int] = {}
        self.merges: list[tuple[str, str]] = []
        self._merge_ranks: dict[tuple[str, str], int] = {}

    def train(self, text: str) -> "BPETokenizer":
        frequencies = _word_frequencies(text)
        if not frequencies:
            raise ValueError("cannot train on an empty corpus")
        words = sorted(frequencies)
        weights = [frequencies[w] for w in words]
        reps = [_initial_representation(w) for w in words]

        alphabet = sorted({sym for rep in reps for sym in rep})
        base = alphabet + [UNKNOWN]
        if self.target_vocab_size < len(base):
            raise ValueError(
                f"vocab_size={self.target_vocab_size} is smaller than the "
                f"base alphabet ({len(base)} symbols)"
            )

        self.merges = []
        self.vocab = {sym: idx for idx, sym in enumerate(base)}
        for _ in range(self.target_vocab_size - len(base)):
            stats = _pair_statistics(reps, weights)
            if not stats:
                break
            best, _count = min(stats.items(), key=lambda kv: (-kv[1], kv[0]))
            merged = best[0] + best[1]
            reps = [_merge_in_representation(rep, best, merged) for rep in reps]
            self.merges.append(best)
            self.vocab.setdefault(merged, len(self.vocab))

        self._merge_ranks = {pair: rank for rank, pair in enumerate(self.merges)}
        return self

    def encode_to_symbols(self, text: str) -> list[str]:
        """Encode text with learned merges; returns raw symbols."""
        self._require_trained()
        symbols: list[str] = []
        for word in text.split():
            rep = _initial_representation(word)
            while True:
                applicable = [
                    (self._merge_ranks[pair], pair)
                    for pair in zip(rep, rep[1:])
                    if pair in self._merge_ranks
                ]
                if not applicable:
                    break
                _, pair = min(applicable)
                rep = _merge_in_representation(rep, pair, pair[0] + pair[1])
            symbols.extend(rep)
        return symbols

    def encode(self, text: str) -> list[int]:
        self._require_trained()
        unk_id = self.vocab[UNKNOWN]
        return [
            self.vocab.get(symbol, unk_id)
            for symbol in self.encode_to_symbols(text)
        ]

    def decode(self, ids) -> str:
        """Map ids back to text; unknown/foreign ids are skipped."""
        self._require_trained()
        id_to_symbol = {idx: symbol for symbol, idx in self.vocab.items()}
        words: list[str] = []
        current: list[str] = []
        for idx in ids:
            symbol = id_to_symbol.get(idx)
            if symbol is None or symbol == UNKNOWN:
                continue
            current.append(symbol.removesuffix(END_OF_WORD))
            if symbol.endswith(END_OF_WORD):
                words.append("".join(current))
                current = []
        if current:
            words.append("".join(current))
        return " ".join(words)

    def _require_trained(self) -> None:
        if not self.vocab:
            raise RuntimeError("tokenizer is not trained yet; call train() first")
