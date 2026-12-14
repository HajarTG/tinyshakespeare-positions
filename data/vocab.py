"""Character-level vocabulary shared across the project.

Fixed ID layout:
  0: <pad>, 1: <eq>, 2: <sep>, 3: <q>, 4: <a>
  5..69: sorted TinyShakespeare characters (vocab_size = 70)

Multi-character special tokens ensure they cannot collide with encoded text.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

SPECIALS = ["<pad>", "<eq>", "<sep>", "<q>", "<a>"]
PAD, EQ, SEP, Q, A = range(len(SPECIALS))
N_SPECIAL = len(SPECIALS)
LETTERS = "abcdefghijklmnopqrstuvwxyz"


class CharTokenizer:
    def __init__(self, chars):
        chars = list(chars)
        if len(set(chars)) != len(chars):
            raise ValueError("duplicate characters in vocabulary")
        if any(len(c) != 1 for c in chars):
            raise ValueError("every vocabulary character must have length 1")
        self.chars = chars
        self.itos = SPECIALS + chars
        self.stoi = {s: i for i, s in enumerate(self.itos)}
        missing = [c for c in LETTERS if c not in self.stoi]
        if missing:
            raise ValueError(f"the KV task needs the letters a-z but {missing} are not in the vocabulary")
        self.letter_ids = np.array([self.stoi[c] for c in LETTERS], dtype=np.int64)

    @classmethod
    def from_text(cls, text: str) -> "CharTokenizer":
        return cls(sorted(set(text)))

    @classmethod
    def load(cls, path) -> "CharTokenizer":
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        if d["specials"] != SPECIALS:
            raise ValueError("vocab.json was built with different special tokens")
        return cls(d["chars"])

    def save(self, path) -> None:
        d = {
            "specials": SPECIALS,
            "chars": self.chars,
            "vocab_size": self.vocab_size,
            "pad_id": PAD,
            "eq_id": EQ,
            "sep_id": SEP,
            "q_id": Q,
            "a_id": A,
        }
        Path(path).write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")

    @property
    def vocab_size(self) -> int:
        return len(self.itos)

    def encode(self, text: str) -> np.ndarray:
        return np.fromiter((self.stoi[c] for c in text), dtype=np.int16, count=len(text))

    def decode(self, ids) -> str:
        return "".join(self.itos[int(i)] for i in ids)
