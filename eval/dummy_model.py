"""Synthetic dummy models for testing the evaluation and plotting pipelines."""
from __future__ import annotations

import zlib

import numpy as np
import torch
import torch.nn as nn

from data.vocab import A, EQ, PAD, Q

DECAY = {
    ("learned", "none"): 40,
    ("sinusoidal", "none"): 150,
    ("rope", "none"): 350,
    ("rope", "pi"): 1500,
    ("rope", "ntk"): 900,
}


class FakeModel(nn.Module):
    """Mock decoder implementing the evaluation contract with synthetic length decay."""

    def __init__(self, scheme, seed, vocab_size, key_len=4, val_len=4, unigram=None):
        super().__init__()
        self.scheme = scheme
        self.seed = seed
        self.V = vocab_size
        self.kl = key_len
        self.vl = val_len
        self.mode = "none"
        self.factor = 1.0
        u = np.ones(vocab_size) if unigram is None else np.asarray(unigram, dtype=float)
        self.register_buffer("log_unigram", torch.log(torch.tensor(u / u.sum(), dtype=torch.float32)))
        self.n_layers, self.n_heads = 2, 2

    def set_rope_scaling(self, mode, factor):
        self.mode = mode
        self.factor = float(factor)

    @property
    def _eff_mode(self):
        return self.mode if self.factor > 1.0 else "none"

    def _scale(self):
        return DECAY.get((self.scheme, self._eff_mode), 300)

    def _p_correct(self, T, frac, n_pairs):
        if self.scheme == "perfect":
            return 1.0
        if self.scheme == "zero":
            return 0.0
        base = 0.97 - 0.30 * np.exp(-((frac - 0.5) / 0.2) ** 2)
        keep = np.exp(-max(0, T - 256) / self._scale())
        chance = 1.0 / n_pairs
        return chance + (base - chance) * keep

    def _find(self, row):
        kl = self.kl
        qs = (row == Q).nonzero().flatten()
        if len(qs) == 0:
            return None
        q = int(qs[-1])
        key = row[q + 1: q + 1 + kl]
        eqs = (row[:q] == EQ).nonzero().flatten().tolist()
        n_pad = int((row == PAD).sum())
        for j, e in enumerate(eqs):
            if torch.equal(row[e - kl: e], key):
                return n_pad, len(eqs), j, eqs
        return n_pad, len(eqs), None, eqs

    @torch.no_grad()
    def forward(self, idx, return_attn=False):
        B, T = idx.shape
        dev = idx.device
        pos = torch.arange(T, device=dev)
        sigma = 0.3 + 3.0 * (1 - torch.exp(-torch.clamp(pos - 256, min=0).float() / self._scale()))
        g = torch.Generator().manual_seed(int(idx.sum()) % (2 ** 31) + self.seed)
        noise = torch.randn(B, T, self.V, generator=g).to(dev)
        logits = self.log_unigram[None, None, :] + noise * sigma[None, :, None]

        attn = None
        if return_attn:
            causal = torch.tril(torch.ones(T, T, device=dev))
            uniform = (causal / causal.sum(1, keepdim=True))[None, None]
            attn = [uniform.repeat(B, self.n_heads, 1, 1) for _ in range(self.n_layers)]

        for b in range(B):
            ans_at = (idx[b] == A).nonzero().flatten()
            if len(ans_at) == 0:
                continue
            a_pos = int(ans_at[-1])
            # Slice strictly up to <a> so predictions cannot peek at ground-truth answer tokens.
            prompt = idx[b, :a_pos + 1]
            length = a_pos + self.vl
            found = self._find(prompt)
            if found is None:
                continue
            _, n_pairs, j, eqs = found
            if j is None:
                continue
            e = eqs[j]
            frac = j / max(1, n_pairs - 1)
            seed_b = (
                zlib.crc32(f"{self.scheme}{self._eff_mode}".encode())
                + self.seed * 7919
                + int(prompt.sum()) * 31
            ) % (2 ** 31)
            rg = np.random.default_rng(seed_b)
            ok = rg.random() < self._p_correct(length, frac, n_pairs)
            truth = idx[b, e + 1: e + 1 + self.vl].cpu().numpy()
            if ok:
                ans = truth
            elif n_pairs > 1 and rg.random() < 0.5:
                e2 = eqs[j + 1] if j + 1 < n_pairs else eqs[j - 1]
                ans = idx[b, e2 + 1: e2 + 1 + self.vl].cpu().numpy()
            else:
                ans = rg.integers(5, self.V, size=self.vl)
                if np.array_equal(ans, truth):
                    ans = (truth + 1) % self.V
            for k in range(min(self.vl, T - a_pos)):
                logits[b, a_pos + k, :] = -10.0
                logits[b, a_pos + k, int(ans[k])] = 10.0
            if return_attn:
                row = torch.zeros(T, device=dev)
                row[:a_pos + 1] = 0.2 / (a_pos + 1)
                row[e - self.kl: e + 1 + self.vl] += 0.8 / (self.kl + 1 + self.vl)
                attn[1][b, 0, a_pos, :] = row / row.sum()

        return (logits, attn) if return_attn else logits
