"""Hand-written, dependency-free Generative AI demo algorithms.

Modules
-------
markov_chain      -- order-k Markov chain text generation
ngram_lm          -- n-gram language modelling with Laplace smoothing
bpe_tokenizer     -- byte pair encoding sub-word tokenisation
sampling          -- decoding-time sampling strategies (temperature/top-k/top-p)
beam_search       -- deterministic beam search decoding over the n-gram model
mini_transformer  -- GPT-style transformer block forward pass in pure Python
genetic_algorithm -- string evolution with elitism, crossover and mutation
"""

__version__ = "0.2.0"

__all__ = [
    "beam_search",
    "bpe_tokenizer",
    "genetic_algorithm",
    "markov_chain",
    "mini_transformer",
    "ngram_lm",
    "sampling",
]
