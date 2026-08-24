"""Demo: bigram language model probabilities and perplexity."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from genai_demos.ngram_lm import NGramLanguageModel

CORPUS = [
    "language models predict the next word",
    "the next word is predicted by language models",
    "models of language predict words",
]


def main() -> None:
    model = NGramLanguageModel(CORPUS, n=2, k=1.0)
    print(f"vocabulary size (incl. unseen slot): {model.vocab_size}")
    print(f"P('word' | 'next')   = {model.prob('word', ('next',)):.4f}")
    print(f"P('word' | 'banana') = {model.prob('word', ('banana',)):.4f} (smoothed)")
    print()
    for sentence in ("the next word", "purple banana dreams"):
        ppl = model.perplexity(sentence.split())
        print(f"perplexity({sentence!r:24}) = {ppl:8.2f}")


if __name__ == "__main__":
    main()
