"""TinyShakespeare loading, contiguous train/val/dev splits, and batch sampling."""
from __future__ import annotations

import urllib.request
from pathlib import Path

import numpy as np
import torch

from data.kv_task import KVTask
from data.vocab import CharTokenizer

DATA_URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
PKG = Path(__file__).resolve().parent
ROOT = PKG.parent
ASSETS = PKG / "assets"
VOCAB_PATH = ASSETS / "vocab.json"

TRAIN_FRAC = 0.9
TRAIN_SEED_BASE = 1234
TEST_SEED = 9999
DEV_SEED = 8888
# First 100x1024+1 val tokens are reserved for reported perplexity; the rest is used for dev.
TEST_VAL_TOKENS = 100 * 1024 + 1
EXPECTED_CHARS, EXPECTED_UNIQUE = 1_115_394, 65


def download_text(path: Path = ASSETS / "input.txt", url: str = DATA_URL) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        print(f"downloading {url}")
        tmp = path.with_suffix(".part")
        urllib.request.urlretrieve(url, tmp)
        tmp.replace(path)
    # Decode raw bytes directly to avoid OS-dependent newline translation.
    return path.read_bytes().decode("utf-8")


class Data:
    def __init__(self, text: str, tok: CharTokenizer, train_frac: float = TRAIN_FRAC,
                 key_len: int = 4, val_len: int = 4):
        self.text = text
        self.tok = tok
        ids = tok.encode(text)
        cut = int(len(ids) * train_frac)
        self.train_ids, self.val_ids = ids[:cut], ids[cut:]
        self.kv = KVTask(tok, key_len, val_len)
        n_val = len(self.val_ids)
        # Fallback for short synthetic corpora used in unit tests.
        self.dev_start = TEST_VAL_TOKENS if n_val >= TEST_VAL_TOKENS + 2000 else int(n_val * 0.8)

    @property
    def vocab_size(self) -> int:
        return self.tok.vocab_size

    @staticmethod
    def make_train_rng(model_seed: int) -> np.random.Generator:
        """Create a deterministic training RNG stream per seed for paired comparisons."""
        return np.random.default_rng([TRAIN_SEED_BASE, model_seed])

    @staticmethod
    def _to_torch(x, y, mask, is_kv, device):
        def to_tensor(arr, dtype):
            return torch.from_numpy(np.ascontiguousarray(arr)).to(device=device, dtype=dtype)

        return (
            to_tensor(x, torch.long),
            to_tensor(y, torch.long),
            to_tensor(mask, torch.float32),
            to_tensor(is_kv, torch.bool),
        )

    @staticmethod
    def _windows(ids: np.ndarray, batch: int, block: int, rng):
        starts = rng.integers(0, len(ids) - block, size=batch)
        w = ids[starts[:, None] + np.arange(block + 1)[None, :]].astype(np.int64)
        return w[:, :-1], w[:, 1:]

    def get_lm_batch(self, split: str, batch: int, block: int, rng, device="cpu"):
        """Sample random Shakespeare windows from 'train' or 'dev' ('val' aliases 'dev')."""
        dev = self.val_ids[self.dev_start:]
        ids = {"train": self.train_ids, "dev": dev, "val": dev}[split]
        x, y = self._windows(ids, batch, block, rng)
        return self._to_torch(x, y, np.ones(x.shape, np.float32), np.zeros(batch, bool), device)

    def get_mixed_train_batch(self, batch: int, block: int = 256, p_kv: float = 0.3, rng=None, device="cpu",
                              kv_random_layout: bool = True, min_pairs: int = 4, max_pairs: int | None = None):
        """Return a shuffled batch mixing Shakespeare LM windows and KV retrieval rows."""
        if rng is None:
            raise ValueError("pass rng=D.make_train_rng(model_seed), created ONCE before the training loop")
        n_kv = int(round(p_kv * batch))
        n_lm = batch - n_kv
        xs, ys, ms = [], [], []
        if n_lm:
            x, y = self._windows(self.train_ids, n_lm, block, rng)
            xs.append(x)
            ys.append(y)
            ms.append(np.ones(x.shape, np.float32))
        if n_kv:
            x, y, m = self.kv.sample_train(
                n_kv, block, rng, random_layout=kv_random_layout, min_pairs=min_pairs, max_pairs=max_pairs
            )
            xs.append(x)
            ys.append(y)
            ms.append(m)
        x = np.concatenate(xs)
        y = np.concatenate(ys)
        m = np.concatenate(ms)
        is_kv = np.array([False] * n_lm + [True] * n_kv)
        perm = rng.permutation(batch)
        return self._to_torch(x[perm], y[perm], m[perm], is_kv[perm], device)

    def _fixed_windows(self, ids, length: int, n_windows: int, device):
        if n_windows * length + 1 > len(ids):
            n_windows = (len(ids) - 1) // length
            print(f"[data] only {n_windows} non-overlapping windows of {length} fit")
        starts = np.arange(n_windows) * length
        w = ids[starts[:, None] + np.arange(length + 1)[None, :]].astype(np.int64)
        return torch.from_numpy(w[:, :-1]).to(device), torch.from_numpy(w[:, 1:]).to(device)

    def val_windows(self, length: int = 1024, n_windows: int = 100, device="cpu"):
        """Return fixed non-overlapping windows reserved for final perplexity evaluation."""
        return self._fixed_windows(self.val_ids[:self.dev_start], length, n_windows, device)

    def dev_windows(self, length: int = 256, n_windows: int = 35, device="cpu"):
        """Return fixed non-overlapping windows from the dev slice for pilot/tuning runs."""
        return self._fixed_windows(self.val_ids[self.dev_start:], length, n_windows, device)

    def describe(self) -> str:
        return (
            f"characters in corpus : {len(self.text):,}\n"
            f"unique characters    : {len(self.tok.chars)}\n"
            f"vocab size           : {self.vocab_size}  (65 chars + 5 special tokens)\n"
            f"train tokens         : {len(self.train_ids):,}\n"
            f"validation tokens    : {len(self.val_ids):,}\n"
            f"KV pair length       : {self.kv.pair_len} tokens (key {self.kv.kl}, value {self.kv.vl})"
        )


def load_data(key_len: int = 4, val_len: int = 4) -> Data:
    text = download_text()
    tok = CharTokenizer.from_text(text)
    if VOCAB_PATH.exists():
        if CharTokenizer.load(VOCAB_PATH).chars != tok.chars:
            raise RuntimeError("vocab.json differs from the vocabulary of the downloaded text")
    else:
        tok.save(VOCAB_PATH)
    if len(text) != EXPECTED_CHARS or len(tok.chars) != EXPECTED_UNIQUE:
        print(
            f"[data] WARNING: expected {EXPECTED_CHARS:,} chars / {EXPECTED_UNIQUE} unique, "
            f"got {len(text):,} / {len(tok.chars)} -- is this the same file?"
        )
    return Data(text, tok, key_len=key_len, val_len=val_len)

