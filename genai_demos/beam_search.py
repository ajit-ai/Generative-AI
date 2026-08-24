"""Beam search decoding over an n-gram language model.

Algorithm
---------
1. Every hypothesis starts from the padded start context ``<s> * (n-1)``
   with accumulated score 0.
2. Each step expands every surviving hypothesis with **every** vocabulary
   token; children score ``parent_score + log P(child | context)``.
3. All children are pooled and pruned to the ``beam_width`` best.
4. After ``max_len`` generated tokens the search stops; hypotheses are
   returned sorted by score, best first.

Unlike greedy decoding (beam width 1) several competing prefixes stay
alive, so a wider beam finds sequences whose score is greater than or
equal to those of narrower beams.  Unlike sampling it is fully
deterministic.
"""

from __future__ import annotations

from .ngram_lm import START, NGramLanguageModel


def beam_search(
    model: NGramLanguageModel, max_len: int = 10, beam_width: int = 3
) -> list[dict]:
    if max_len < 1:
        raise ValueError("max_len must be >= 1")
    if beam_width < 1:
        raise ValueError("beam_width must be >= 1")

    beams: list[tuple[list[str], float]] = [([START] * (model.n - 1), 0.0)]
    for _ in range(max_len):
        candidates: list[tuple[list[str], float]] = []
        for tokens, score in beams:
            context = tokens[len(tokens) - (model.n - 1) :] if model.n > 1 else []
            for token in model.tokens:
                candidates.append(
                    (tokens + [token], score + model.log_prob(token, context))
                )
        candidates.sort(key=lambda item: item[1], reverse=True)
        beams = candidates[:beam_width]

    return [
        {"tokens": tokens[model.n - 1 :], "score": score}
        for tokens, score in beams
    ]
