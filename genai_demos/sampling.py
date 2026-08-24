"""Sampling strategies for choosing the next token from logits.

Given raw model scores (logits) ``z_1..z_V`` over the vocabulary, the
canonical conversion to probabilities is the softmax

    p_i = exp((z_i - max z) / T) / sum_j exp((z_j - max z) / T)

(the max-shift avoids overflow).  Strategies implemented here:

- ``greedy``            always picks the arg-max token (T -> 0 limit).
- ``temperature``       rescales logits by T before the softmax;
                        T < 1 sharpens the distribution, T > 1 flattens it.
- ``top-k``             zeroes out everything outside the k most likely
                        tokens, then renormalises.
- ``top-p`` (nucleus)   keeps the smallest prefix of tokens sorted by
                        descending probability whose cumulative mass
                        reaches p, then renormalises.
- ``sample``            draws an index proportionally to probabilities.

All functions are dependency-free and operate on plain lists.
"""

from __future__ import annotations

import math
import random


def softmax(logits) -> list[float]:
    if not logits:
        raise ValueError("logits must be non-empty")
    m = max(logits)
    exps = [math.exp(z - m) for z in logits]
    total = sum(exps)
    return [e / total for e in exps]


def temperature_softmax(logits, temperature: float) -> list[float]:
    if temperature <= 0:
        raise ValueError("temperature must be > 0")
    return softmax([z / temperature for z in logits])


def greedy(logits) -> int:
    """Index of the highest logit; ties break toward the lowest index."""
    if not logits:
        raise ValueError("logits must be non-empty")
    best = 0
    for i, z in enumerate(logits):
        if z > logits[best]:
            best = i
    return best


def top_k_filter(probs, k: int) -> list[float]:
    """Keep the k largest probabilities; renormalise; zero the rest."""
    if not probs:
        raise ValueError("probs must be non-empty")
    if not 1 <= k <= len(probs):
        raise ValueError(f"k must be in [1, {len(probs)}]")
    order = sorted(range(len(probs)), key=lambda i: probs[i], reverse=True)
    keep = set(order[:k])
    kept_total = sum(probs[i] for i in keep)
    return [(probs[i] / kept_total) if i in keep else 0.0 for i in range(len(probs))]


def top_p_filter(probs, p: float) -> list[float]:
    """Nucleus filtering: smallest high-probability set with mass >= p."""
    if not probs:
        raise ValueError("probs must be non-empty")
    if not 0 < p <= 1:
        raise ValueError("p must be in (0, 1]")
    order = sorted(range(len(probs)), key=lambda i: probs[i], reverse=True)
    out = [0.0] * len(probs)
    cumulative = 0.0
    for index in order:
        out[index] = probs[index]
        cumulative += probs[index]
        if cumulative >= p:
            break
    total = sum(out)
    return [x / total for x in out]


def sample(probs, rng: random.Random | None = None) -> int:
    """Draw one index proportionally to ``probs``."""
    if not probs or abs(sum(probs) - 1.0) > 1e-6:
        raise ValueError("probs must be a non-empty normalised distribution")
    rng = rng if rng is not None else random.Random()
    return rng.choices(range(len(probs)), weights=probs)[0]
