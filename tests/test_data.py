import numpy as np
import torch

from data import Data
from data.losses import mixed_loss
from data.vocab import CharTokenizer

rng0 = np.random.default_rng(0)
TEXT = "".join(rng0.choice(list("abcdefghijklmnopqrstuvwxyz ABC.\n"), size=30000))
TOK = CharTokenizer.from_text(TEXT)
D = Data(TEXT, TOK)


def test_split_is_contiguous_and_disjoint():
    ids = TOK.encode(TEXT)
    assert len(D.train_ids) + len(D.val_ids) == len(ids)
    assert (np.concatenate([D.train_ids, D.val_ids]) == ids).all()
    assert abs(len(D.train_ids) / len(ids) - 0.9) < 1e-3


def test_lm_batch_is_shifted_windows():
    x, y, m, is_kv = D.get_lm_batch("train", 4, 64, np.random.default_rng(0))
    assert x.shape == y.shape == m.shape == (4, 64) and not is_kv.any() and (m == 1).all()
    assert (x[:, 1:] == y[:, :-1]).all()
    assert x.dtype == torch.long


def test_mixed_batch_composition():
    x, y, m, is_kv = D.get_mixed_train_batch(20, 256, 0.3, np.random.default_rng(0))
    assert x.shape == (20, 256) and int(is_kv.sum()) == 6
    assert (m[is_kv].sum(1) == D.kv.vl).all() and (m[~is_kv] == 1).all()
    x2, *_ = D.get_mixed_train_batch(20, 256, 0.3, np.random.default_rng(0))
    assert (x == x2).all()


def test_val_windows_are_non_overlapping_and_fixed():
    x, y = D.val_windows(256, 5)
    x2, _ = D.val_windows(256, 5)
    assert (x == x2).all() and x.shape == (5, 256)
    assert (x[:, 1:] == y[:, :-1]).all()
    flat = x.reshape(-1).numpy()
    assert (flat == D.val_ids[:5 * 256]).all()


def test_mixed_loss_weights_groups_separately():
    B, T, V = 4, 6, 10
    torch.manual_seed(0)
    logits = torch.randn(B, T, V)
    y = torch.randint(0, V, (B, T))
    is_kv = torch.tensor([False, False, True, True])
    mask = torch.ones(B, T)
    mask[2:, :-2] = 0
    loss, parts = mixed_loss(logits, y, mask, is_kv, kv_weight=1.0)
    ce = torch.nn.functional.cross_entropy(logits.reshape(-1, V), y.reshape(-1), reduction="none").view(B, T)
    lm = ce[:2].mean()
    kv = ce[2:, -2:].mean()
    assert torch.allclose(parts["lm_loss"], lm) and torch.allclose(parts["kv_loss"], kv)
    assert torch.allclose(loss, lm + kv)
    only_lm, _ = mixed_loss(logits, y, torch.ones(B, T), torch.zeros(B, dtype=torch.bool))
    assert torch.isfinite(only_lm)
