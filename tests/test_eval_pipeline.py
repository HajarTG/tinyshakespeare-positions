import numpy as np
import pytest
import torch

from data import Data
from eval import stats
from eval.dummy_model import FakeModel
from eval.evaluate import evaluate_one, middle_penalty, rope_scaling, scale_factor
from eval.failures import tag_failure
from data.vocab import CharTokenizer

rng0 = np.random.default_rng(0)
TEXT = "".join(rng0.choice(list("abcdefghijklmnopqrstuvwxyz ABC.\n"), size=120000))
D = Data(TEXT, CharTokenizer.from_text(TEXT))
TS = D.kv.build_test_set([256, 512], 6, 99)
UNI = np.bincount(D.train_ids, minlength=D.vocab_size) + 1.0


def _run(scheme, cond, tmp_path, seed=0):
    m = FakeModel(scheme, seed, D.vocab_size, 4, 4, UNI)
    return evaluate_one(m, cond, seed, D, TS, "cpu", tmp_path, ppl_lengths=(256, 512), kv_lengths=(256, 512),
                        n_val_windows=4)


def test_middle_penalty_definition():
    acc = [0.9, 0.9, 0.5, 0.5, 0.3, 0.3, 0.3, 0.5, 0.5, 0.9, 0.9]
    assert middle_penalty(acc) == pytest.approx(0.6)
    assert middle_penalty([0.5] * 11) == pytest.approx(0.0)


def test_scale_factor():
    assert scale_factor(128) == 1.0 and scale_factor(256) == 1.0
    assert scale_factor(512) == 2.0 and scale_factor(1024) == 4.0


def test_perfect_and_zero_models(tmp_path):
    r = _run("perfect", "rope", tmp_path)
    assert all(a == 1.0 for a in r["kv"]["256"]["exact_by_decile"])
    assert r["kv"]["512"]["middle_penalty_exact"] == 0.0
    r0 = _run("zero", "rope", tmp_path / "z")
    assert all(a == 0.0 for a in r0["kv"]["256"]["exact_by_decile"])


def test_scaling_is_reset_after_use():
    m = FakeModel("rope", 0, D.vocab_size)
    with rope_scaling(m, "ntk", 4.0):
        assert (m.mode, m.factor) == ("ntk", 4.0)
    assert (m.mode, m.factor) == ("none", 1.0)
    with pytest.raises(AttributeError):
        with rope_scaling(torch.nn.Linear(1, 1), "pi", 2.0):
            pass


def test_results_files_and_invariant(tmp_path):
    for cond in ("rope", "rope_pi", "rope_ntk"):
        _run("rope", cond, tmp_path)
    recs = stats.load_results(tmp_path)
    assert set(recs) == {("rope", 0), ("rope_pi", 0), ("rope_ntk", 0)}
    # Factor == 1 at L=256 must match plain RoPE.
    for o in ("rope_pi", "rope_ntk"):
        assert recs[(o, 0)]["kv"]["256"]["exact_by_decile"] == recs[("rope", 0)]["kv"]["256"]["exact_by_decile"]
        assert np.allclose(recs[(o, 0)]["ppl"]["256"]["nll_by_pos"], recs[("rope", 0)]["ppl"]["256"]["nll_by_pos"])
    assert (tmp_path / "rope_seed0_kv_preds.npz").exists()
    assert len(recs[("rope", 0)]["ppl"]["512"]["nll_by_pos"]) == 512


def test_t_interval_values():
    assert stats.t_crit(3) == pytest.approx(4.303, abs=1e-3)
    assert stats.t_crit(2) == pytest.approx(12.706, abs=1e-3)
    m, lo, hi = stats.mean_ci([0.5, 0.6, 0.7])
    assert m == pytest.approx(0.6) and (hi - m) == pytest.approx(4.303 * 0.1 / np.sqrt(3), abs=1e-3)
    assert np.isnan(stats.mean_ci([0.5])[1])


def test_bootstrap_and_paired():
    x = np.random.default_rng(0).random(200) < 0.5
    m, lo, hi = stats.bootstrap_mean_ci(x)
    assert lo < m < hi and hi - lo < 0.2
    by_dec = [np.random.default_rng(i).random(200) < (0.9 if i in (0, 1, 9, 10) else 0.4) for i in range(11)]
    p, lo, hi = stats.bootstrap_mp_ci(by_dec)
    assert lo < p < hi and p > 0.3
    d = stats.paired_diff({0: 0.9, 1: 0.8, 2: 0.85}, {0: 0.5, 1: 0.4, 2: 0.45})
    assert d["mean_diff"] == pytest.approx(0.4) and d["excludes_zero"]


def test_failure_tags():
    vals = np.array([[1, 1], [2, 2], [3, 3], [4, 4], [5, 5], [6, 6]])
    gold = vals[2]
    assert tag_failure(np.array([2, 2]), gold, vals, 2) == "neighbour_value"
    assert tag_failure(np.array([6, 6]), gold, vals, 2) == "distant_value"
    assert tag_failure(np.array([3, 9]), gold, vals, 2) == "partial_prefix"
    assert tag_failure(np.array([9, 9]), gold, vals, 2) == "not_in_context"


def test_summary_tables_run(tmp_path):
    for seed in (0, 1, 2):
        for scheme, conds in (("learned", ["learned"]), ("rope", ["rope", "rope_pi"])):
            for c in conds:
                _run(scheme, c, tmp_path, seed)
    recs = stats.load_results(tmp_path)
    tables = stats.summary_tables(recs, tmp_path / "tables", region_L=512)
    assert {"kv_exact", "middle_penalty", "ppl_regions", "paired_diffs", "kv_controls"} == set(tables)
    assert (tmp_path / "tables" / "kv_exact.csv").exists()


def test_attention_collection_finds_target_with_fake_retrieval_head():
    from eval.attention import collect
    m = FakeModel("perfect", 0, D.vocab_size, 4, 4, UNI)
    r = collect(m, TS[256], D.kv, "none", "cpu", n_per_decile=2, batch_size=2)
    assert r["pair_mass"].shape == (22, 2, 2)
    # In FakeModel, layer 1 head 0 concentrates mass on the target pair while layer 0 is uniform.
    assert r["pair_mass"][:, 1, 0].mean() > 0.7
    assert r["pair_mass"][:, 0, 0].mean() < 0.2
    assert np.allclose(r["profile"][1, 0].sum(-1), 1.0, atol=1e-4)
