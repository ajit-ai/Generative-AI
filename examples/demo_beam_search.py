"""Demo: beam search versus greedy decoding on a toy corpus.

The corpus is built so that greedy decoding picks the locally best first
token 'a', while beam search with width >= 3 discovers that the slightly
less likely prefix 'b' leads to a globally higher-probability sequence.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from genai_demos.beam_search import beam_search
from genai_demos.ngram_lm import NGramLanguageModel

DOCS = "start a x start a z start b y" + " q b y" * 10


def main() -> None:
    model = NGramLanguageModel(DOCS, n=2, k=1.0)
    print("corpus:", DOCS)
    print()
    greedy_run = beam_search(model, max_len=3, beam_width=1)[0]
    tokens = " ".join(greedy_run["tokens"])
    print(f"greedy        : {tokens}  (score {greedy_run['score']:.4f})")
    for width in (2, 4, 8):
        best = beam_search(model, max_len=3, beam_width=width)[0]
        tokens = " ".join(best["tokens"])
        print(f"beam width={width} : {tokens}  (score {best['score']:.4f})")


if __name__ == "__main__":
    main()
