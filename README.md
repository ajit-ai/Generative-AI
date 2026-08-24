# Generative-AI

[![CI](https://github.com/ajit-ai/Generative-AI/actions/workflows/ci.yml/badge.svg)](https://github.com/ajit-ai/Generative-AI/actions/workflows/ci.yml)

A collection of hand-written, dependency-free Python programs that
demonstrate the core algorithms behind Generative AI: text generation,
language modelling, sub-word tokenisation, decoding strategies,
transformer internals, and evolutionary search. Every program documents
its algorithm in the module docstring and ships with a pytest test suite.

## Programs

| # | Program | Algorithm | Module |
|---|---------|-----------|--------|
| 1 | Markov chain text generator | order-k transition tables + proportional sampling | `genai_demos/markov_chain.py` |
| 2 | N-gram language model | MLE counts + Laplace (add-k) smoothing, perplexity | `genai_demos/ngram_lm.py` |
| 3 | BPE tokenizer | iterative most-frequent-pair merging (Sennrich et al. 2016) | `genai_demos/bpe_tokenizer.py` |
| 4 | Sampling strategies | softmax, temperature, top-k, top-p (nucleus) filtering | `genai_demos/sampling.py` |
| 5 | Beam search decoding | breadth-first hypothesis expansion + score pruning | `genai_demos/beam_search.py` |
| 6 | Mini transformer | causal multi-head self-attention + FFN forward pass (Vaswani et al. 2017) | `genai_demos/mini_transformer.py` |
| 7 | Genetic algorithm | tournament selection, crossover, mutation, elitism (Holland 1975) | `genai_demos/genetic_algorithm.py` |

## Project layout

```
genai_demos/        library modules (stdlib only)
examples/           runnable demo scripts, one per program
tests/              pytest suites, one per program
```

## Getting started

Requires Python 3.10+. The runtime has **no third-party dependencies**;
pytest is only needed for the tests.

```bash
pip install -r requirements.txt   # installs pytest

python examples/demo_markov_chain.py
python examples/demo_ngram_lm.py
python examples/demo_bpe_tokenizer.py
python examples/demo_sampling.py
python examples/demo_beam_search.py
python examples/demo_mini_transformer.py
python examples/demo_genetic_algorithm.py

python -m pytest                  # run all tests
```

## Program summaries

### 1. Markov chain text generator
Builds an empirical transition table `state -> {next word: count}` by
sliding an order-k window over the corpus, then generates text by
sampling each next word proportionally to those counts. Deterministic
reproducibility is supported via an injected `random.Random`.

### 2. N-gram language model
Maximum-likelihood n-gram counts with Laplace smoothing:
`P(w | ctx) = (count(ctx, w) + k) / (count(ctx) + k * V)` where `V`
includes one reserved slot for unseen words. Sequences are padded with
`<s>` / `</s>`. Also computes sequence log-probability and perplexity.

### 3. BPE tokenizer
Trains byte-pair-encoding merges: repeatedly merge the most frequent
adjacent symbol pair (words are split into characters plus a `</w>`
end-of-word marker). Encoding applies learned merges lowest-rank-first;
decoding reverses them. Unseen characters fall back to `<unk>`.

### 4. Sampling strategies
Implements the decoding-time distribution manipulators used by modern
LLMs: temperature scaling (`T < 1` sharpens, `T > 1` flattens), top-k
cutoff with renormalisation, and top-p / nucleus sampling that keeps the
smallest high-probability prefix reaching mass `p`.

### 5. Beam search decoding
Expands partial hypotheses over the n-gram model one token at a time,
scoring children by accumulated log-probability and keeping only the
best `beam_width` candidates. With width 1 it reduces to greedy search;
wider beams provably find sequences at least as good (see
`tests/test_beam_search.py::test_quality_is_monotonic_in_beam_width`).

### 6. Mini transformer
A GPT-style decoder block implemented with plain Python lists: sinusoidal
positional encodings, multi-head causal self-attention with the
scaled-dot-product formula, residual + LayerNorm, and a position-wise
ReLU feed-forward network. Weights are random Gaussians (untrained);
tests verify causality (future tokens cannot influence the past) and
that attention rows are proper probability distributions.

### 7. Genetic algorithm
Evolves random strings toward a target using tournament selection,
single-point crossover, per-gene mutation, and elitism. Fitness is the
fraction of matching characters. Elitism makes the best fitness
monotonically non-decreasing across generations -- a property the test
suite checks explicitly.

## Continuous Integration

GitHub Actions runs `pytest` on every push and pull request targeting
`main` or `develop`, across Python 3.10-3.13
(`.github/workflows/ci.yml`).

## Adding a new demo

1. Add the algorithm module under `genai_demos/` with an *Algorithm*
   docstring.
2. Add a runnable script under `examples/`.
3. Add `tests/test_<module>.py` covering behaviour, edge cases, and
   error handling.
4. Register the module in `genai_demos/__init__.py` and the table above.

## License

See [LICENSE](LICENSE).
