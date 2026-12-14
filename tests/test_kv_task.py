import numpy as np
import pytest

from data.kv_task import (EDGE_DECILES, MIDDLE_DECILES, N_DECILES, KVTask, content_hash, load_test_set,
                     save_test_set)
from data.vocab import A, EQ, PAD, Q, SEP, SPECIALS, CharTokenizer

TEXT = "".join(chr(c) for c in range(97, 123)) + "ABC .,\n'"
TOK = CharTokenizer.from_text(TEXT)
KV = KVTask(TOK)
LETTER_SET = set(TOK.letter_ids.tolist())


def test_vocab_layout_is_fixed():
    assert TOK.itos[:5] == SPECIALS and (PAD, EQ, SEP, Q, A) == (0, 1, 2, 3, 4)
    assert TOK.decode(TOK.encode("abc ")) == "abc "


@pytest.mark.parametrize("L", [256, 384, 512, 768, 1024])
def test_length_and_structure(L):
    rng = np.random.default_rng(0)
    n_pairs, n_pad = KV.layout(L + 1)
    for t in {0, n_pairs // 2, n_pairs - 1}:
        ex = KV.make_sequence(L + 1, t, rng)
        tk = ex.tokens
        assert len(tk) == L + 1
        assert (tk[:n_pad] == PAD).all() and (tk[n_pad:] != PAD).all()
        assert (tk == Q).sum() == 1 and (tk == A).sum() == 1
        assert (tk == EQ).sum() == n_pairs and (tk == SEP).sum() == n_pairs
        assert ex.target_offset == n_pad + t * KV.pair_len
        assert set(tk[tk > 4].tolist()) <= LETTER_SET


def test_answer_matches_target_pair_and_keys_unique():
    rng = np.random.default_rng(1)
    for _ in range(50):
        L = int(rng.choice([256, 512, 1024]))
        n_pairs, _ = KV.layout(L + 1)
        t = int(rng.integers(0, n_pairs))
        ex = KV.make_sequence(L + 1, t, rng)
        keys, vals = KV.pairs_of(ex.tokens)
        assert len({tuple(k) for k in keys}) == n_pairs
        assert len({tuple(v) for v in vals}) == n_pairs
        q = int(np.nonzero(ex.tokens == Q)[0][0])
        assert (ex.tokens[q + 1:q + 1 + KV.kl] == keys[t]).all()
        assert (ex.tokens[-KV.vl:] == vals[t]).all()
        assert ex.tokens[q + 1 + KV.kl] == A


def test_same_seed_same_data_different_seed_different_data():
    a = KV.build_test_set([256], 5, 123)
    b = KV.build_test_set([256], 5, 123)
    c = KV.build_test_set([256], 5, 124)
    assert content_hash(a) == content_hash(b) != content_hash(c)


def test_cells_are_independent_of_other_lengths():
    a = KV.build_test_set([256, 512], 3, 7)
    b = KV.build_test_set([512], 3, 7)
    assert (a[512]["tokens"] == b[512]["tokens"]).all()


def test_deciles_cover_first_to_last_pair():
    ts = KV.build_test_set([256, 1024], 4, 5)
    for L, d in ts.items():
        n_pairs = int(d["n_pairs"])
        assert d["tokens"].shape[0] == N_DECILES * 4
        assert d["target_idx"][d["decile"] == 0].max() == 0
        assert d["target_idx"][d["decile"] == 10].min() == n_pairs - 1
        by_dec = [d["target_idx"][d["decile"] == k][0] for k in range(N_DECILES)]
        assert by_dec == sorted(by_dec)
    assert set(EDGE_DECILES).isdisjoint(MIDDLE_DECILES) and len(EDGE_DECILES) == 4 and len(MIDDLE_DECILES) == 3


def test_train_batch_mask_and_shift():
    x, y, m = KV.sample_train(8, 256, np.random.default_rng(0))
    assert x.shape == y.shape == m.shape == (8, 256)
    assert (m[:, -KV.vl:] == 1).all() and m[:, :-KV.vl].sum() == 0
    assert (x[:, 1:] == y[:, :-1]).all()
    assert (x[:, -KV.vl] == A).all()


def test_train_and_test_streams_do_not_collide():
    from data import TEST_SEED, TRAIN_SEED_BASE
    assert TEST_SEED != TRAIN_SEED_BASE
    test = KV.build_test_set([256], 20, TEST_SEED)[256]["tokens"]
    x, y, _ = KV.sample_train(300, 256, np.random.default_rng([TRAIN_SEED_BASE, 0]))
    train = {tuple(r) for r in x}
    assert not any(tuple(r[:-1]) in train for r in test)


def test_save_load_roundtrip(tmp_path):
    ts = KV.build_test_set([256], 3, 1)
    sha = save_test_set(ts, tmp_path / "t.npz", {"seed": 1})
    back = load_test_set(tmp_path / "t.npz")
    assert content_hash(back) == sha
