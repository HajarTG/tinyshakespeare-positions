"""Synthetic key-value retrieval task for measuring long-context positional accuracy.

Sequence layout (with default key_len=4, val_len=4, pair_len=10):
  [<pad>...] | k1..k4 <eq> v1..v4 <sep> | ... | <q> k1..k4 <a> v1..v4

Only the value tokens after <a> are scored in the loss. Keys and values are
unique within each sequence so the target answer is unambiguous.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from data.vocab import A, EQ, PAD, Q, SEP, CharTokenizer

N_LETTERS = 26
N_DECILES = 11
EDGE_DECILES = (0, 1, 9, 10)
MIDDLE_DECILES = (4, 5, 6)


@dataclass
class KVExample:
    tokens: np.ndarray
    target_idx: int
    n_pairs: int
    n_pad: int
    target_offset: int


class KVTask:
    def __init__(self, tok: CharTokenizer, key_len: int = 4, val_len: int = 4):
        if key_len < 1 or val_len < 1:
            raise ValueError("key_len and val_len must be >= 1")
        self.tok = tok
        self.kl = key_len
        self.vl = val_len
        self.pair_len = key_len + val_len + 2
        self.letters = tok.letter_ids

    def layout(self, total_len: int):
        """Return (n_pairs, n_pad) for a sequence of length total_len (answer included)."""
        n_pairs = total_len // self.pair_len - 1
        if n_pairs < 1:
            raise ValueError(f"total_len={total_len} is too short for one pair + query")
        n_pad = total_len - (n_pairs + 1) * self.pair_len
        return n_pairs, n_pad

    @staticmethod
    def decile_target_idx(n_pairs: int, decile: int) -> int:
        """Map a decile index in 0..10 to the corresponding pair index."""
        return int(np.floor(decile / (N_DECILES - 1) * (n_pairs - 1) + 0.5))

    def _to_letters(self, ints, length: int) -> np.ndarray:
        """Convert integers to base-26 letter token IDs of shape (len(ints), length)."""
        x = np.asarray(ints, dtype=np.int64).copy()
        digits = np.empty((len(x), length), dtype=np.int64)
        for j in range(length - 1, -1, -1):
            digits[:, j] = x % N_LETTERS
            x //= N_LETTERS
        return self.letters[digits].astype(np.int16)

    def make_sequence(self, total_len: int, target_idx: int, rng: np.random.Generator,
                      n_pairs: int | None = None, gap_pad: int = 0) -> KVExample:
        """Build one KV sequence of length total_len with optional gap padding before <q>."""
        max_pairs, _ = self.layout(total_len)
        n_pairs = max_pairs if n_pairs is None else n_pairs
        if not 1 <= n_pairs <= max_pairs:
            raise ValueError(f"n_pairs {n_pairs} outside [1, {max_pairs}]")
        spare = total_len - (n_pairs + 1) * self.pair_len
        if not 0 <= gap_pad <= spare:
            raise ValueError(f"gap_pad {gap_pad} outside [0, {spare}]")
        n_pad = spare - gap_pad
        if not 0 <= target_idx < n_pairs:
            raise ValueError(f"target_idx {target_idx} outside [0, {n_pairs})")

        kl, vl, pl = self.kl, self.vl, self.pair_len
        if N_LETTERS ** kl < n_pairs or N_LETTERS ** vl < n_pairs:
            raise ValueError("keys/values too short to be unique for this many pairs")

        keys = self._to_letters(rng.choice(N_LETTERS ** kl, size=n_pairs, replace=False), kl)
        vals = self._to_letters(rng.choice(N_LETTERS ** vl, size=n_pairs, replace=False), vl)

        pairs = np.empty((n_pairs, pl), dtype=np.int16)
        pairs[:, :kl] = keys
        pairs[:, kl] = EQ
        pairs[:, kl + 1: kl + 1 + vl] = vals
        pairs[:, kl + 1 + vl] = SEP

        query = np.concatenate([[Q], keys[target_idx], [A], vals[target_idx]]).astype(np.int16)
        tokens = np.concatenate([
            np.full(n_pad, PAD, dtype=np.int16),
            pairs.reshape(-1),
            np.full(gap_pad, PAD, dtype=np.int16),
            query,
        ])
        assert len(tokens) == total_len
        return KVExample(tokens, int(target_idx), n_pairs, n_pad, n_pad + target_idx * pl)

    def sample_train(self, batch: int, block: int, rng: np.random.Generator, random_layout: bool = True,
                     min_pairs: int = 4, max_pairs: int | None = None, p_full: float = 0.5):
        """Sample a training batch (x, y, mask) of width `block` with mask=1 only on the answer.

        With random_layout=True, pair counts and pad placement vary across examples so the
        model cannot rely on fixed pair slot indices.
        """
        total = block + 1
        full, _ = self.layout(total)
        max_pairs = full if max_pairs is None else max(1, min(max_pairs, full))
        min_pairs = max(1, min(min_pairs, max_pairs))

        rows = []
        for _ in range(batch):
            n, gap = full, 0
            if random_layout:
                n = max_pairs if rng.random() < p_full else int(rng.integers(min_pairs, max_pairs + 1))
                gap = int(rng.integers(0, total - (n + 1) * self.pair_len + 1))
            t = int(rng.integers(0, n))
            rows.append(self.make_sequence(total, t, rng, n_pairs=n, gap_pad=gap).tokens)

        arr = np.stack(rows).astype(np.int64)
        x, y = arr[:, :-1], arr[:, 1:]
        mask = np.zeros(x.shape, dtype=np.float32)
        mask[:, -self.vl:] = 1.0
        return x, y, mask

    def build_test_set(self, lengths, n_per_cell: int, seed: int):
        """Build a fixed test set across lengths and 11 deciles with independent per-cell RNGs."""
        out = {}
        for L in lengths:
            total = L + 1
            n_pairs, _ = self.layout(total)
            toks, tidx, dec, off = [], [], [], []
            for d in range(N_DECILES):
                rng = np.random.default_rng([seed, L, d])
                idx = self.decile_target_idx(n_pairs, d)
                for _ in range(n_per_cell):
                    ex = self.make_sequence(total, idx, rng)
                    toks.append(ex.tokens)
                    tidx.append(ex.target_idx)
                    dec.append(d)
                    off.append(ex.target_offset)
            out[int(L)] = {
                "tokens": np.stack(toks).astype(np.int16),
                "target_idx": np.array(tidx, dtype=np.int32),
                "decile": np.array(dec, dtype=np.int8),
                "offset": np.array(off, dtype=np.int32),
                "n_pairs": np.array(n_pairs, dtype=np.int32),
            }
        return out

    def make_control_set(self, base: dict, length: int, kind: str) -> dict:
        """Pad a base test block to `length` while keeping the number of pairs fixed.

        kind='shift' inserts <pad> before the pairs (only absolute positions grow).
        kind='gap' inserts <pad> between pairs and <q> (only query-to-context distance grows).
        """
        if kind not in ("shift", "gap"):
            raise ValueError(f"unknown control kind {kind!r}")
        tokens = base["tokens"]
        extra = length + 1 - tokens.shape[1]
        if extra < 0:
            raise ValueError(f"control length {length} is shorter than the base sequences")
        n_pairs = int(base["n_pairs"])
        n_pad = tokens.shape[1] - (n_pairs + 1) * self.pair_len
        cut = 0 if kind == "shift" else n_pad + n_pairs * self.pair_len
        pads = np.full((len(tokens), extra), PAD, dtype=tokens.dtype)
        out = dict(base)
        out["tokens"] = np.concatenate([tokens[:, :cut], pads, tokens[:, cut:]], axis=1)
        out["offset"] = base["offset"] + (extra if kind == "shift" else 0)
        return out

    def pairs_of(self, tokens: np.ndarray):
        """Extract all (keys, values) arrays from one full sequence."""
        tokens = np.asarray(tokens)
        eqs = np.nonzero(tokens == EQ)[0]
        keys = tokens[eqs[:, None] + np.arange(-self.kl, 0)]
        vals = tokens[eqs[:, None] + np.arange(1, self.vl + 1)]
        return keys, vals

    def render(self, tokens) -> str:
        """Format a sequence as a compact readable string."""
        sym = {PAD: "_", EQ: "=", SEP: ";", Q: " ?", A: ">"}
        return "".join(sym.get(int(t), self.tok.itos[int(t)]) for t in tokens)

    def chance_levels(self, n_pairs: int) -> dict:
        return {
            "per_char_uniform": 1 / N_LETTERS,
            "exact_uniform": N_LETTERS ** -self.vl,
            "exact_in_context": 1 / n_pairs,
        }


def content_hash(test_set: dict) -> str:
    h = hashlib.sha256()
    for L in sorted(test_set):
        for name in sorted(test_set[L]):
            h.update(f"{L}/{name}".encode())
            h.update(np.ascontiguousarray(test_set[L][name]).tobytes())
    return h.hexdigest()


def save_test_set(test_set: dict, path, meta: dict) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    flat = {f"L{L}__{k}": v for L, d in test_set.items() for k, v in d.items()}
    np.savez_compressed(path, **flat)
    meta = dict(meta, content_sha256=content_hash(test_set), lengths=sorted(test_set))
    path.with_suffix(".meta.json").write_text(json.dumps(meta, indent=1))
    return meta["content_sha256"]


def read_meta(path) -> dict:
    """Read metadata sidecar (.meta.json) for a saved test set."""
    return json.loads(Path(path).with_suffix(".meta.json").read_text())


def load_test_set(path) -> dict:
    path = Path(path)
    z = np.load(path)
    out: dict = {}
    for key in z.files:
        L, name = key.split("__")
        out.setdefault(int(L[1:]), {})[name] = z[key]
    expected = read_meta(path)["content_sha256"]
    if content_hash(out) != expected:
        raise RuntimeError("test set content does not match its recorded hash -- file corrupted/modified")
    return out
