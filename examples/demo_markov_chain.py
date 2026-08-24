"""Demo: train an order-2 Markov chain and sample text from it."""

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from genai_demos.markov_chain import MarkovChainTextGenerator

CORPUS = """
the quick brown fox jumps over the lazy dog
the lazy dog sleeps while the quick brown fox runs
a quick fox and a lazy dog met the brown fox
"""


def main() -> None:
    model = MarkovChainTextGenerator(CORPUS, order=2, rng=random.Random(42))
    print("Order-2 Markov chain trained on", len(CORPUS.split()), "tokens")
    print("P(next | 'the quick'):", model.next_word_distribution(("the", "quick")))
    print()
    for i in range(1, 4):
        print(f"[{i}] {model.generate(max_words=12)}")
    print(f"[seeded] {model.generate(max_words=12, seed='the lazy')}")


if __name__ == "__main__":
    main()
