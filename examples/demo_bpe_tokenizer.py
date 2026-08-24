"""Demo: train a small BPE vocabulary and inspect the learned merges."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from genai_demos.bpe_tokenizer import BPETokenizer

CORPUS = (
    "low low low low lower lowest newest newest newest "
    "widest widest widest new new new newer newer"
)


def main() -> None:
    tokenizer = BPETokenizer(vocab_size=32).train(CORPUS)
    print(f"{len(tokenizer.merges)} learned merges:")
    for rank, (left, right) in enumerate(tokenizer.merges, start=1):
        print(f"  #{rank:02d} {left!r} + {right!r} -> {left + right!r}")

    sample = "newest lowest mystery"
    ids = tokenizer.encode(sample)
    print(f"\nsample  : {sample}")
    print(f"symbols : {tokenizer.encode_to_symbols(sample)}")
    print(f"ids     : {ids}")
    print(f"decoded : {tokenizer.decode(ids)!r}")


if __name__ == "__main__":
    main()
