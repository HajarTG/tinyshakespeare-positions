"""Failure classification and qualitative sampling for wrong KV predictions."""
from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path

import numpy as np

from data.kv_task import content_hash, load_test_set, read_meta
from eval import stats

NEIGHBOUR_WINDOW = 2
TAGS = ["neighbour_value", "distant_value", "partial_prefix", "not_in_context"]


def tag_failure(pred, gold, ctx_values, target_idx: int, window: int = NEIGHBOUR_WINDOW) -> str:
    """Classify a wrong generated value into one of four mutually exclusive error types."""
    for j in range(len(ctx_values)):
        if j != target_idx and np.array_equal(pred, ctx_values[j]):
            return "neighbour_value" if abs(j - target_idx) <= window else "distant_value"
    if pred[0] == gold[0]:
        return "partial_prefix"
    return "not_in_context"


def analyse(results_dir, testset_path, n_sample=30, out_dir=None, kv=None, seed=0):
    meta = read_meta(testset_path)
    if kv is None:
        from data.corpus import load_data
        kv = load_data(meta["key_len"], meta["val_len"]).kv
    ts = load_test_set(testset_path)
    recs = stats.load_results(results_dir)
    if next(iter(recs.values()))["testset_sha256"] != content_hash(ts):
        raise ValueError("these results were computed on a different test set than --testset")

    out_dir = Path(out_dir or Path(results_dir) / "failures")
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    counts = Counter()
    totals = Counter()
    by_chance = Counter()
    pool = {}

    for cond, s in sorted(recs):
        z = np.load(Path(results_dir) / f"{cond}_seed{s}_kv_preds.npz")
        for L in stats.kv_lengths(recs):
            t = ts[L]
            pred, gen = z[f"L{L}_pred"], z[f"L{L}_gen"]
            gold = t["tokens"][:, -kv.vl:]
            for i in np.nonzero(~(pred == gold).all(1))[0]:
                if np.array_equal(gen[i], gold[i]):
                    continue
                _, vals = kv.pairs_of(t["tokens"][i])
                target = int(t["target_idx"][i])
                tag = tag_failure(gen[i], gold[i], vals, target)
                counts[(cond, L, tag)] += 1
                totals[(cond, L)] += 1
                near = sum(1 for j in range(len(vals)) if j != target and abs(j - target) <= NEIGHBOUR_WINDOW)
                by_chance[(cond, L)] += near / max(1, len(vals) - 1)
                pool.setdefault(cond, {}).setdefault(L, []).append(dict(
                    condition=cond,
                    seed=s,
                    length=L,
                    decile=int(t["decile"][i]),
                    target_idx=target,
                    target_offset=int(t["offset"][i]),
                    gold=kv.tok.decode(gold[i]),
                    pred=kv.tok.decode(gen[i]),
                    tag=tag,
                    sequence=kv.render(t["tokens"][i]),
                ))

    fake = "FAKE_" if stats.is_fake(recs) else ""
    with open(out_dir / f"{fake}tag_counts.csv", "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            ["condition", "length", "n_failures"]
            + TAGS
            + [f"frac_{t}" for t in TAGS]
            + ["neighbour_share_of_copies", "neighbour_if_random"]
        )
        for cond in stats.conditions_in(recs):
            for L in stats.kv_lengths(recs):
                n = totals[(cond, L)]
                c = [counts[(cond, L, t)] for t in TAGS]
                copies = c[0] + c[1]
                w.writerow(
                    [cond, L, n]
                    + c
                    + [f"{x / n:.3f}" if n else "" for x in c]
                    + [
                        f"{c[0] / copies:.3f}" if copies else "",
                        f"{by_chance[(cond, L)] / n:.3f}" if n else "",
                    ]
                )

    for cond, by_len in pool.items():
        lens = sorted(by_len)
        quota = max(1, n_sample // len(lens))
        rows = []
        for L in lens:
            pick = rng.permutation(len(by_len[L]))[:quota]
            rows += [by_len[L][i] for i in pick]
        with open(out_dir / f"{fake}sample_{cond}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(rows)

    print(f"wrote {out_dir}/{fake}tag_counts.csv and one {fake}sample_<condition>.csv per condition")


if __name__ == "__main__":
    from data.corpus import ASSETS, TEST_SEED

    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="eval/results")
    ap.add_argument("--testset", default=str(ASSETS / f"kv_test_seed{TEST_SEED}.npz"))
    ap.add_argument("--n", type=int, default=30)
    a = ap.parse_args()
    analyse(a.results, a.testset, a.n)
