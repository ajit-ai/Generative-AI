"""Minimal decoder-only transformer: forward pass in pure Python.

Algorithm (Vaswani et al., 2017, "Attention Is All You Need")
-------------------------------------------------------------
1. Token ids map to learned embeddings, summed with sinusoidal
   positional encodings:

       PE(pos, 2i)   = sin(pos / 10000^(2i/d_model))
       PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))

2. Multi-head causal self-attention: the input is projected to queries
   Q, keys K and values V and split across ``n_heads`` heads of size
   ``d_head = d_model / n_heads``.  Per head:

       scores_ij = Q_i . K_j / sqrt(d_head)    (j <= i, else masked)
       attn_i    = softmax(scores_i)
       head_i    = sum_j attn_ij * V_j

   Heads are concatenated and projected with W_O.  The causal mask
   (scores above the diagonal set to -inf) makes every position depend
   only on itself and its past -- the property that enables
   autoregressive generation.

3. Residual connection followed by LayerNorm.
4. Position-wise feed-forward network: W2 @ relu(W1 @ x).
5. Second residual + LayerNorm.

Next-token logits use weight tying: ``logits = H @ E^T`` with E the
embedding matrix.  All weights are random Gaussians (untrained); the
module demonstrates structure and information flow, not learned
behaviour.

Complexity per sequence of length L: O(L^2 * d_model) for attention.
"""

from __future__ import annotations

import math
import random

NEG_INF = -1e12


def _matmul(a, b):
    """Matrix product of two list-of-list matrices."""
    inner = len(b)
    cols = len(b[0])
    out = []
    for row in a:
        new_row = []
        for c in range(cols):
            total = 0.0
            for k in range(inner):
                total += row[k] * b[k][c]
            new_row.append(total)
        out.append(new_row)
    return out


def _transpose(m):
    return [list(col) for col in zip(*m)]


def _softmax(values):
    m = max(values)
    exps = [math.exp(v - m) for v in values]
    total = sum(exps)
    return [e / total for e in exps]


def _layer_norm(vector, eps=1e-6):
    n = len(vector)
    mean = sum(vector) / n
    variance = sum((v - mean) ** 2 for v in vector) / n
    std = math.sqrt(variance + eps)
    return [(v - mean) / std for v in vector]


def _relu(matrix):
    return [[max(0.0, v) for v in row] for row in matrix]


class MiniTransformer:
    """Tiny untrained GPT-style block, implemented with plain lists."""

    def __init__(self, vocab_size: int, d_model: int = 16, n_heads: int = 2,
                 d_ff: int = 64, seed: int = 0):
        if vocab_size < 1:
            raise ValueError("vocab_size must be >= 1")
        if d_model < 2 or d_model % 2 != 0:
            raise ValueError("d_model must be an even number >= 2")
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.d_ff = d_ff

        rng = random.Random(seed)

        def gauss_matrix(rows: int, cols: int, scale: float):
            return [[rng.gauss(0.0, scale) for _ in range(cols)] for _ in range(rows)]

        scale = 1.0 / math.sqrt(d_model)
        self.embedding = gauss_matrix(vocab_size, d_model, scale)
        self.w_q = gauss_matrix(d_model, d_model, scale)
        self.w_k = gauss_matrix(d_model, d_model, scale)
        self.w_v = gauss_matrix(d_model, d_model, scale)
        self.w_o = gauss_matrix(d_model, d_model, scale)
        self.w_1 = gauss_matrix(d_model, d_ff, scale)
        self.w_2 = gauss_matrix(d_ff, d_model, scale)

    def _positional_encodings(self, seq_len: int):
        pe = [[0.0] * self.d_model for _ in range(seq_len)]
        for pos in range(seq_len):
            for i in range(0, self.d_model, 2):
                angle = pos / (10000 ** (i / self.d_model))
                pe[pos][i] = math.sin(angle)
                pe[pos][i + 1] = math.cos(angle)
        return pe

    def _split_heads(self, matrix):
        size = self.d_head
        return [
            [row[h * size : (h + 1) * size] for row in matrix]
            for h in range(self.n_heads)
        ]

    def _attention(self, x):
        seq = len(x)
        q_heads = self._split_heads(_matmul(x, self.w_q))
        k_heads = self._split_heads(_matmul(x, self.w_k))
        v_heads = self._split_heads(_matmul(x, self.w_v))

        context = [[0.0] * self.d_model for _ in range(seq)]
        all_weights = []
        scale = math.sqrt(self.d_head)
        for h in range(self.n_heads):
            weights = []
            for i in range(seq):
                scores = [
                    (
                        sum(qh * kh for qh, kh in zip(q_heads[h][i], k_heads[h][j]))
                        / scale
                        if j <= i
                        else NEG_INF
                    )
                    for j in range(seq)
                ]
                row_weights = _softmax(scores)
                weights.append(row_weights)
                for j in range(seq):
                    weight = row_weights[j]
                    if weight == 0.0:
                        continue
                    value_row = v_heads[h][j]
                    ctx_row = context[i]
                    for c in range(self.d_head):
                        ctx_row[h * self.d_head + c] += weight * value_row[c]
            all_weights.append(weights)
        return _matmul(context, self.w_o), all_weights

    def forward(self, tokens):
        """Return (hidden_states, attention_weights) for a token list."""
        if not tokens:
            raise ValueError("tokens must be non-empty")
        for token in tokens:
            if not 0 <= token < self.vocab_size:
                raise ValueError(f"token {token} outside vocab [0, {self.vocab_size})")
        pe = self._positional_encodings(len(tokens))
        x = [
            [self.embedding[token][c] + pe[pos][c] for c in range(self.d_model)]
            for pos, token in enumerate(tokens)
        ]

        attn_out, all_weights = self._attention(x)
        x = [
            _layer_norm([x[i][c] + attn_out[i][c] for c in range(self.d_model)])
            for i in range(len(tokens))
        ]

        ff_hidden = _relu(_matmul(x, self.w_1))
        ff_out = _matmul(ff_hidden, self.w_2)
        hidden = [
            _layer_norm([x[i][c] + ff_out[i][c] for c in range(self.d_model)])
            for i in range(len(tokens))
        ]
        return hidden, all_weights

    def logits(self, tokens):
        """Next-token logits via tied embeddings; shape len x vocab_size."""
        hidden, _ = self.forward(tokens)
        return _matmul(hidden, _transpose(self.embedding))
