"""Sanity checks to verify result provenance, invariants, and minimum accuracy gates."""
import argparse
import sys

import numpy as np

from eval import stats

MIN_ACC_256 = 0.70
MAX_SPREAD_256 = 0.15


def run_checks(recs: dict, min_acc: float = MIN_ACC_256, pilot: bool = False, allow_fake: bool = False,
               expected_testset_sha256: str | None = None) -> list:
    """Run integrity and baseline gates, returning a list of (status, message) pairs."""
    out = []

    def report(ok, msg, bad="FAIL"):
        out.append(("PASS" if ok else bad, msg))

    conds = stats.conditions_in(recs)
    any_rec = next(iter(recs.values()))
    if stats.is_fake(recs):
        report(False, "these are FAKE-model results", "WARN" if allow_fake else "FAIL")
    if not pilot:
        report(any_rec.get("split") == "test", f"results come from the test split (split={any_rec.get('split')})")
        if expected_testset_sha256:
            report(any_rec["testset_sha256"] == expected_testset_sha256, "results match the committed KV test set")

    seed_sets = {c: tuple(stats.seeds_of(recs, c)) for c in conds}
    report(len(set(seed_sets.values())) == 1, f"same seeds for every condition: {seed_sets}")
    if not pilot:
        report(set(conds) >= set(stats.ORDER), f"all five conditions present: {conds}", "WARN")
        report(all(len(v) >= 3 for v in seed_sets.values()), "at least 3 seeds per condition", "WARN")
    report(len({r["n_val_windows"] for r in recs.values()}) == 1, "same number of perplexity windows")

    for s in sorted({s for _, s in recs}):
        schemes = {recs[(c, s)]["scheme"]: recs[(c, s)]["checkpoint_sha256"] for c in conds if (c, s) in recs}
        if not stats.is_fake(recs) and len(schemes) > 1:
            report(len(set(schemes.values())) == len(schemes), f"seed {s}: every scheme has its own checkpoint")
        base = recs.get(("rope", s))
        for other in ("rope_pi", "rope_ntk"):
            o = recs.get((other, s))
            if base is None or o is None:
                continue
            report(
                o["checkpoint_sha256"] == base["checkpoint_sha256"],
                f"seed {s}: {other} was evaluated on the same checkpoint as rope",
            )
            if "256" in base["kv"]:
                same = (
                    np.allclose(base["kv"]["256"]["exact_by_decile"], o["kv"]["256"]["exact_by_decile"])
                    and np.allclose(base["ppl"]["256"]["nll_by_pos"], o["ppl"]["256"]["nll_by_pos"], atol=1e-5)
                )
                report(same, f"seed {s}: {other} == rope at length 256 (KV and perplexity)")

    means = {}
    for c in conds:
        for s in stats.seeds_of(recs, c):
            k = recs[(c, s)]["kv"].get("256")
            if k is None:
                report(False, f"{c} seed {s}: no result at length 256")
                continue
            acc = float(np.mean(k["exact_by_decile"]))
            means.setdefault(c, []).append(acc)
            report(acc >= min_acc, f"{c} seed {s}: KV@256 exact {acc:.3f} (required {min_acc:.2f})")

    if len(means) > 1:
        m = [np.mean(v) for v in means.values()]
        report(
            max(m) - min(m) <= MAX_SPREAD_256,
            f"spread of accuracy at 256 between conditions: {max(m) - min(m):.3f} (above {MAX_SPREAD_256}: "
            "report longer lengths RELATIVE to 256)",
            "WARN",
        )
    return out


def main(argv=None) -> int:
    from data.corpus import ASSETS, TEST_SEED
    from data.kv_task import read_meta

    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="eval/results")
    ap.add_argument("--min-acc", type=float, default=MIN_ACC_256)
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--allow-fake", action="store_true", help="for pipeline tests only")
    a = ap.parse_args(argv)

    sha = None if a.pilot else read_meta(ASSETS / f"kv_test_seed{TEST_SEED}.npz")["content_sha256"]
    checks = run_checks(stats.load_results(a.results), a.min_acc, a.pilot, a.allow_fake, sha)
    for status, msg in checks:
        print(f"{status}  {msg}")
    return 1 if any(s == "FAIL" for s, _ in checks) else 0


if __name__ == "__main__":
    sys.exit(main())
