"""Demo: compare decoding strategies on the same logits."""

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from genai_demos.sampling import (
    greedy,
    sample,
    softmax,
    temperature_softmax,
    top_k_filter,
    top_p_filter,
)

LOGITS = [2.0, 1.2, 0.9, 0.1, -0.5]
WORDS = ["fox", "dog", "cat", "emu", "owl"]


def show(name: str, probs) -> None:
    pairs = ", ".join(f"{word}:{prob:.3f}" for word, prob in zip(WORDS, probs))
    print(f"{name:<14}{pairs}")


def main() -> None:
    show("softmax", softmax(LOGITS))
    show("temp 0.5", temperature_softmax(LOGITS, 0.5))
    show("temp 2.0", temperature_softmax(LOGITS, 2.0))
    show("top-k 2", top_k_filter(softmax(LOGITS), 2))
    show("top-p 0.6", top_p_filter(softmax(LOGITS), 0.6))

    rng = random.Random(7)
    nucleus = top_p_filter(softmax(LOGITS), 0.9)
    picks = [WORDS[sample(nucleus, rng)] for _ in range(8)]
    print("\ntop-p 0.9 sampled 8 times:", " ".join(picks))
    print("greedy pick              :", WORDS[greedy(LOGITS)])


if __name__ == "__main__":
    main()
