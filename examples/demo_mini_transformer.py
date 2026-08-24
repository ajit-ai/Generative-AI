"""Demo: forward pass through a tiny decoder-only transformer."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from genai_demos.mini_transformer import MiniTransformer

TEXT = "attention"


def main() -> None:
    chars = sorted(set(TEXT))
    char_to_id = {ch: i for i, ch in enumerate(chars)}
    tokens = [char_to_id[ch] for ch in TEXT]

    model = MiniTransformer(vocab_size=len(chars), d_model=16, n_heads=2,
                            d_ff=32, seed=7)
    hidden, weights = model.forward(tokens)
    print(f"sequence      : {TEXT}")
    print(f"d_model       : {model.d_model}  heads: {model.n_heads}")
    print(f"hidden shape  : {len(hidden)} x {model.d_model}")
    print()

    head0 = weights[0]
    print("causal attention (head 0, rounded):")
    header = "      " + " ".join(f"{ch:>5}" for ch in TEXT)
    print(header)
    for i, row in enumerate(head0):
        cells = " ".join(f"{w:5.2f}" for w in row)
        print(f"{TEXT[i]:>4}  {cells}")
    print()

    logits = model.logits(tokens[:3])
    last = logits[-1]
    best = sorted(range(len(last)), key=lambda i: last[i], reverse=True)[:3]
    context = TEXT[:3]
    predictions = ", ".join(f"'{chars[i]}' ({last[i]:+.2f})" for i in best)
    print(f"next-char logits after {context!r}: top-3 -> {predictions}")


if __name__ == "__main__":
    main()
