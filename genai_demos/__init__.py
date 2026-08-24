"""Hand-written, dependency-free Generative AI demo algorithms.

Modules
-------
markov_chain  -- order-k Markov chain text generation
ngram_lm      -- n-gram language modelling with Laplace smoothing
bpe_tokenizer -- byte pair encoding sub-word tokenisation
sampling      -- decoding-time sampling strategies (temperature/top-k/top-p)
beam_search   -- deterministic beam search decoding over the n-gram model
"""

__version__ = "0.1.0"

__all__ = [
    "beam_search",
    "bpe_tokenizer",
    "markov_chain",
    "ngram_lm",
    "sampling",
]
