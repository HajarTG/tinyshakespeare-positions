"""Regression tests for greedy error analysis, stale caches, provenance gates, controls, and baselines."""
import json

import numpy as np
import pytest
import torch
import torch.nn as nn

from data import Data
from data.kv_task import save_test_set
from data.vocab import PAD, Q, CharTokenizer
from eval import check_results, evaluate, failures, stats
from eval.dummy_model import FakeModel

TEXT = "".join(np.random.default_rng(0).choice(list("abcdefghijklmnopqrstuvwxyz ABC.\n"), size=120000))
D = Data(TEXT, CharTokenizer.from_text(TEXT))
TS = D.kv.build_test_set([256, 384], 4, 99)
KW = dict(ppl_lengths=(256, 384), kv_lengths=(256, 384), n_val_windows=2, ppl_batch=4)


class Causal(nn.Module):
    """Minimal causal network whose logits depend only on the prefix."""

    def __init__(self, V=D.vocab_size, seed=0):
        super().__init__()
        torch.manual_seed(seed)
        self.emb, self.a, self.b = nn.Embedding(V, 16), nn.Linear(16, V), nn.Linear(16, V)

    def forward(self, idx):
        e = self.emb(idx)
        mean = e.cumsum(1) / torch.arange(1, idx.shape[1] + 1)[None, :, None]
        return self.a(e) + self.b(mean) * 3

    def set_rope_scaling(self, mode, factor):
        pass


class WrongPair(nn.Module):
    """Copies the adjacent pair's value only when continuing its own generated prefix."""

    def forward(self, idx):
        out = torch.zeros(*idx.shape, D.vocab_size)
        for b, row in enumerate(idx.numpy()):
            if not (row == Q).any():
                continue
            q = int(np.nonzero(row == Q)[0][0])
            keys, vals = D.kv.pairs_of(row)
            j = next(i for i, k in enumerate(keys) if (k == row[q + 1:q + 5]).all())
            other = vals[j + 1 if j + 1 < len(vals) else j - 1]
            a_pos = q + 5
            for i in range(idx.shape[1] - a_pos):
                if i < 4:
                    ok = i == 0 or row[a_pos + i] == other[i - 1]
                    out[b, a_pos + i, int(other[i]) if ok else PAD] = 1
        return out

    def set_rope_scaling(self, mode, factor):
        pass


def test_exact_match_is_the_same_for_greedy_and_teacher_forcing():
    m, tokens = Causal().eval(), TS[256]["tokens"][:20].astype(np.int64)
    gen = evaluate.kv_generate(m, tokens, 4, "none", "cpu", 8)
    planted = tokens.copy()
    planted[:, -4:] = gen
    assert (evaluate.kv_predict(m, planted, 4, "none", "cpu", 8) == gen).all()


def test_error_tags_use_generated_answers(tmp_path):
    evaluate.evaluate_one(WrongPair(), "rope", 0, D, TS, "cpu", tmp_path, controls=False, window=False, **KW)
    z = np.load(tmp_path / "rope_seed0_kv_preds.npz")
    _, vals = D.kv.pairs_of(TS[256]["tokens"][0])
    gold = TS[256]["tokens"][0, -4:]
    assert failures.tag_failure(z["L256_gen"][0], gold, vals, 0) == "neighbour_value"
    assert failures.tag_failure(z["L256_pred"][0], gold, vals, 0) != "neighbour_value"
    path = tmp_path / "ts.npz"
    save_test_set(TS, path, {"key_len": 4, "val_len": 4})
    failures.analyse(tmp_path, path, n_sample=4, kv=D.kv)
    rows = (tmp_path / "failures" / "tag_counts.csv").read_text().splitlines()
    head, first = rows[0].split(","), rows[1].split(",")
    assert float(first[head.index("frac_neighbour_value")]) == 1.0


def _fake(tmp_path, cond="rope", seed=0, **kw):
    scheme = evaluate.CONDITIONS[cond][0]
    args = {**KW, "fake": True, "checkpoint_sha256": "fake", **kw}
    return evaluate.evaluate_one(FakeModel(scheme, seed, D.vocab_size), cond, seed, D, TS, "cpu", tmp_path, **args)


def _complete(tmp_path, **changes):
    args = dict(
        testset_sha256=evaluate.content_hash(TS),
        checkpoint_sha256="fake",
        fake=True,
        split="test",
        n_val_windows=2,
        ppl_lengths=(256, 384),
        kv_lengths=(256, 384),
        controls=True,
        window=True,
    )
    args.update(changes)
    return evaluate.is_complete(tmp_path, "rope", 0, **args)


def test_partial_or_stale_results_are_not_reused(tmp_path):
    _fake(tmp_path, ppl_lengths=(256,), kv_lengths=(256,))
    assert not _complete(tmp_path)
    _fake(tmp_path)
    assert _complete(tmp_path)
    assert _complete(tmp_path, kv_lengths=(256,), ppl_lengths=(256,))
    assert not _complete(tmp_path, checkpoint_sha256="retrained")
    assert not _complete(tmp_path, fake=False)
    assert not _complete(tmp_path, split="dev")
    assert not _complete(tmp_path, testset_sha256="other")
    (tmp_path / "rope_seed0_kv_preds.npz").unlink()
    assert not _complete(tmp_path)


def test_fake_results_are_kept_apart(tmp_path):
    with pytest.raises(SystemExit, match="eval/results"):
        evaluate.main(["--fake", "--out", "eval/results"])
    _fake(tmp_path)
    with pytest.raises(SystemExit, match="another kind"):
        evaluate.check_output_dir(tmp_path, fake=False, split="test")
    status = check_results.run_checks(stats.load_results(tmp_path), min_acc=0.0)
    assert ("FAIL", "these are FAKE-model results") in status


def test_mixed_folders_are_refused(tmp_path):
    _fake(tmp_path)
    _fake(tmp_path, "learned", ppl_lengths=(256,), kv_lengths=(256,))
    with pytest.raises(ValueError, match="different KV lengths"):
        stats.load_results(tmp_path)


def _fails(tmp_path, **kw):
    return [m for s, m in check_results.run_checks(stats.load_results(tmp_path), allow_fake=True, **kw) if s == "FAIL"]


def test_gate_needs_real_retrieval_and_same_checkpoint(tmp_path):
    for cond in ("rope", "rope_pi"):
        _fake(tmp_path, cond)
    p = tmp_path / "rope_seed0.json"
    r = json.loads(p.read_text())
    r["kv"]["256"]["exact_by_decile"] = [0.2] * 11
    p.write_text(json.dumps(r))
    assert any("KV@256" in m for m in _fails(tmp_path))
    r["checkpoint_sha256"] = "something else"
    p.write_text(json.dumps(r))
    assert any("same checkpoint" in m for m in _fails(tmp_path))


def test_controls_baseline_and_penalty_halves_are_stored(tmp_path):
    r = _fake(tmp_path)
    assert set(r["kv_controls"]) == {"shift", "gap"} and set(r["kv_controls"]["gap"]) == {"384"}
    assert r["kv_controls"]["gap"]["384"]["n_pairs"] == 24 and r["kv"]["384"]["n_pairs"] == 37
    assert len(r["ppl_window"]["384"]["nll_by_pos"]) == 384
    c = r["kv"]["384"]
    assert c["middle_penalty_exact"] == pytest.approx((c["start_minus_middle"] + c["end_minus_middle"]) / 2)


def test_sliding_window_matches_manual_computation():
    m = Causal().eval()
    x, y = D.val_windows(64, 2)
    got = evaluate.nll_sliding_window(m, x, y, 16, "cpu", batch_size=5)
    for i in (0, 1):
        for t in (0, 7, 15, 16, 40, 63):
            window = x[i:i + 1, max(0, t - 15):t + 1]
            want = torch.nn.functional.cross_entropy(m(window)[:, -1].detach(), y[i:i + 1, t])
            assert got[i, t] == pytest.approx(float(want), abs=1e-5)


def test_dev_split_evaluation(tmp_path):
    r = evaluate.evaluate_one(
        Causal(), "rope", 0, D, TS, "cpu", tmp_path, ppl_lengths=(256,), kv_lengths=(256,), n_val_windows=2, split="dev"
    )
    assert r["split"] == "dev" and r["kv_controls"] == {} and r["ppl_window"] == {}
    pilot = check_results.run_checks(stats.load_results(tmp_path), pilot=True)
    assert any(s == "FAIL" and "KV@256" in m for s, m in pilot)


def test_old_or_uneven_results_are_refused(tmp_path):
    _fake(tmp_path)
    _fake(tmp_path, "learned", controls=False)
    with pytest.raises(ValueError, match="control sets"):
        stats.load_results(tmp_path)
    _fake(tmp_path, "learned")
    p = tmp_path / "rope_seed0.json"
    r = json.loads(p.read_text())
    del r["protocol"]
    p.write_text(json.dumps(r))
    with pytest.raises(ValueError, match="older version"):
        stats.load_results(tmp_path)


def test_interrupted_rerun_leaves_no_old_result(tmp_path):
    _fake(tmp_path)

    class Crash(nn.Module):
        def forward(self, idx):
            raise KeyboardInterrupt

        def set_rope_scaling(self, mode, factor):
            pass

    with pytest.raises(KeyboardInterrupt):
        evaluate.evaluate_one(Crash(), "rope", 0, D, TS, "cpu", tmp_path, **KW)
    assert not (tmp_path / "rope_seed0.json").exists()
