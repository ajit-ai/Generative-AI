"""Markov chain text generator.

Algorithm
---------
Build (training):
1. Tokenise the corpus on whitespace.
2. Slide a window of ``order`` tokens over the stream; every window is a
   state.
3. Count, for each state, how often each following token occurs.  The
   result is an empirical transition table ``state -> {next: count}``.

Generate (sampling):
1. Choose a start state (an explicit ``seed`` or a uniformly random state
   observed during training).
2. Draw the next token proportionally to the transition counts of the
   current state and slide the state forward one token.
3. Stop after ``max_words`` tokens or when the state has no outgoing
   transitions (dead end).

Complexity: training is O(N) over N corpus tokens; each generated token
costs O(successors of the current state).
"""

from __future__ import annotations

import random
from collections import Counter, defaultdict


def tokenize(text: str) -> list[str]:
    """Split text into whitespace-delimited tokens."""
    return text.split()


class MarkovChainTextGenerator:
    """Order-k Markov chain over words."""

    def __init__(self, corpus, order: int = 1, rng: random.Random | None = None):
        self.order = max(1, int(order))
        self.rng = rng if rng is not None else random.Random()
        self._transitions: dict[tuple[str, ...], Counter[str]] = defaultdict(Counter)
        self._build(corpus)

    def _build(self, corpus) -> None:
        chunks = [corpus] if isinstance(corpus, str) else list(corpus)
        tokens: list[str] = []
        for chunk in chunks:
            tokens.extend(tokenize(chunk))
        if len(tokens) <= self.order:
            raise ValueError(
                f"corpus needs more than 'order' ({self.order}) tokens, "
                f"got {len(tokens)}"
            )
        for i in range(len(tokens) - self.order):
            state = tuple(tokens[i : i + self.order])
            self._transitions[state][tokens[i + self.order]] += 1

    @property
    def states(self) -> set[tuple[str, ...]]:
        return set(self._transitions)

    def next_word_distribution(self, state) -> dict[str, int]:
        """Raw transition counts leaving ``state`` (may be empty)."""
        key = tuple(state)
        return dict(self._transitions.get(key, Counter()))

    def generate(self, max_words: int = 30, seed=None) -> str:
        if max_words < self.order:
            raise ValueError("max_words must be >= order")
        if seed is None:
            if not self._transitions:
                raise ValueError("cannot generate from an empty model")
            state = self.rng.choice(sorted(self._transitions))
        else:
            seed_tokens = tokenize(seed) if isinstance(seed, str) else list(seed)
            if len(seed_tokens) != self.order:
                raise ValueError(f"seed must contain exactly {self.order} token(s)")
            state = tuple(seed_tokens)
            if state not in self._transitions:
                raise ValueError(
                    f"seed state {state!r} was never observed during training"
                )
        words = list(state)
        while len(words) < max_words:
            counts = self._transitions.get(state)
            if not counts:
                break
            next_word = self.rng.choices(
                list(counts), weights=list(counts.values())
            )[0]
            words.append(next_word)
            state = tuple(words[-self.order :])
        return " ".join(words)
