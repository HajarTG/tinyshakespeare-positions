"""Smoke tests for standard evaluation and attention figures."""
import numpy as np

from data import Data
from data.vocab import CharTokenizer
from eval import stats
from eval.attention import collect, save_attention
from eval.dummy_model import FakeModel
from eval.evaluate import evaluate_one
from figures import attention_plots, plots

rng0 = np.random.default_rng(0)
TEXT = "".join(rng0.choice(list("abcdefghijklmnopqrstuvwxyz ABC.\n"), size=120000))
D = Data(TEXT, CharTokenizer.from_text(TEXT))
TS = D.kv.build_test_set([256, 512], 6, 99)
UNI = np.bincount(D.train_ids, minlength=D.vocab_size) + 1.0


def _fake_results(tmp_path):
    for seed in (0, 1, 2):
        for scheme, conds in (("learned", ["learned"]), ("rope", ["rope", "rope_pi"])):
            for c in conds:
                m = FakeModel(scheme, seed, D.vocab_size, 4, 4, UNI)
                evaluate_one(m, c, seed, D, TS, "cpu", tmp_path, ppl_lengths=(256, 512),
                             kv_lengths=(256, 512), n_val_windows=4)
    return stats.load_results(tmp_path)


def test_standard_figures(tmp_path):
    recs = _fake_results(tmp_path)
    plots.plot_kv_by_position(recs, tmp_path / "f1.png")
    plots.plot_heatmap(recs, tmp_path / "f2.png")
    plots.plot_middle_penalty(recs, tmp_path / "f3.png")
    plots.plot_ppl_by_position(recs, 512, out=tmp_path / "f4.png")
    for f in ("f1.png", "f2.png", "f3.png", "f4.png"):
        assert (tmp_path / f).stat().st_size > 5000


def test_make_all_writes_expected_files(tmp_path):
    _fake_results(tmp_path / "res")
    plots.make_all(tmp_path / "res", tmp_path / "fig")
    names = {p.name for p in (tmp_path / "fig").glob("*.png")}
    assert {"kv_by_key_position.png", "kv_heatmap.png", "middle_penalty.png", "ppl_by_position_512.png"} <= names


def test_attention_roundtrip_and_plot(tmp_path):
    m = FakeModel("perfect", 0, D.vocab_size, 4, 4, UNI)
    res = {L: collect(m, TS[L], D.kv, "none", "cpu", n_per_decile=2) for L in (256, 512)}
    save_attention(res, tmp_path / "att" / "rope_seed0.npz")
    back = attention_plots.load_attention(tmp_path / "att" / "rope_seed0.npz")
    assert set(back) == {256, 512}
    assert np.allclose(back[256]["pair_mass"], res[256]["pair_mass"])
    attention_plots.make_all(tmp_path / "att", tmp_path / "figs")
    assert (tmp_path / "figs" / "attn_rope_seed0.png").stat().st_size > 5000
