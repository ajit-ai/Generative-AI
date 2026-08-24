"""N-gram language model with Laplace (add-k) smoothing.

Algorithm
---------
Sequences are padded with ``(n - 1)`` start markers ``<s>`` and one end
marker ``</s>``.  Training counts

    count(context)        -- occurrences of the (n-1)-gram context
    count(context, token) -- occurrences of context followed by token

and the smoothed conditional probability is estimated as

    P(token | context) = (count(context, token) + k)
                         / (count(context) + k * V)

where ``k`` is the smoothing strength and ``V`` is the vocabulary size
(all distinct training tokens including ``</s>``) plus one reserved slot
so that completely unseen words still get non-zero probability.

Perplexity of tokens w_1..w_N (including the end marker):

    PP = exp(-(1/N') * sum_i log P(w_i | context_i))

Lower is better; a model that memorised the text scores far below one
that has not.

Complexity: training O(N); scoring O(N).
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict

START = "<s>"
END = "</s>"


class NGramLanguageModel:
    """Back-off-free n-gram model with add-k smoothing."""

    def __init__(self, corpus, n: int = 2, k: float = 1.0):
        if n < 1:
            raise ValueError("n must be >= 1")
        self.n = n
        self.k = float(k)
        self._context_totals: Counter[tuple[str, ...]] = Counter()
        self._ngram_counts: dict[tuple[tuple[str, ...], str], int] = defaultdict(int)
        self._vocab: set[str] = set()
        self._train(corpus)

    def _padded_sequences(self, corpus) -> list[list[str]]:
        docs = [corpus] if isinstance(corpus, str) else list(corpus)
        seqs = []
        for doc in docs:
            tokens = doc.split()
            if not tokens:
                continue
            seqs.append([START] * (self.n - 1) + tokens + [END])
        if not seqs:
            raise ValueError("corpus is empty")
        return seqs

    def _train(self, corpus) -> None:
        for seq in self._padded_sequences(corpus):
            self._vocab.update(t for t in seq if t != START)
            for i in range(self.n - 1, len(seq)):
                context = tuple(seq[i - self.n + 1 : i])
                self._context_totals[context] += 1
                self._ngram_counts[(context, seq[i])] += 1

    @property
    def tokens(self) -> list[str]:
        """Sorted scoring vocabulary (every possible next token)."""
        return sorted(self._vocab)

    @property
    def vocab_size(self) -> int:
        """Vocabulary size used in the smoothed denominator."""
        return len(self._vocab) + 1

    def prob(self, token: str, context) -> float:
        """Smoothed P(token | context); context is right-aligned to n-1."""
        ctx = tuple(context)[max(0, len(context) - (self.n - 1)) :]
        ctx = (START,) * (self.n - 1 - len(ctx)) + ctx
        numerator = self._ngram_counts.get((ctx, token), 0) + self.k
        denominator = self._context_totals.get(ctx, 0) + self.k * self.vocab_size
        return numerator / denominator

    def log_prob(self, token: str, context) -> float:
        return math.log(self.prob(token, context))

    def sequence_log_probability(self, tokens) -> float:
        """Total log probability of tokens plus the end marker."""
        seq = [START] * (self.n - 1) + list(tokens) + [END]
        return sum(
            self.log_prob(seq[i], seq[:i]) for i in range(self.n - 1, len(seq))
        )

    def perplexity(self, tokens) -> float:
        """exp(mean negative log likelihood) over tokens + end marker."""
        seq = [START] * (self.n - 1) + list(tokens) + [END]
        steps = len(seq) - (self.n - 1)
        total = sum(
            self.log_prob(seq[i], seq[:i]) for i in range(self.n - 1, len(seq))
        )
        return math.exp(-total / steps)
