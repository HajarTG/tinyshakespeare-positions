"""Result loading, confidence intervals, paired comparisons, and summary CSV tables."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sps

from data.kv_task import EDGE_DECILES, MIDDLE_DECILES

PROTOCOL = 2
ORDER = ["learned", "sinusoidal", "rope", "rope_pi", "rope_ntk"]


def t_crit(n: int, alpha: float = 0.05) -> float:
    return float(sps.t.ppf(1 - alpha / 2, df=n - 1)) if n > 1 else float("nan")


def mean_ci(values, alpha: float = 0.05):
    """Return (mean, lo, hi) across seeds using Student's t-interval."""
    v = np.asarray(values, dtype=float)
    n = len(v)
    m = float(v.mean())
    if n < 2:
        return m, float("nan"), float("nan")
    h = t_crit(n, alpha) * v.std(ddof=1) / np.sqrt(n)
    return m, m - h, m + h


def mean_ci_ppl(nll_per_seed, alpha: float = 0.05):
    """Compute perplexity mean and CI in log space (NLL) before exponentiating."""
    m, lo, hi = mean_ci(nll_per_seed, alpha)
    return float(np.exp(m)), float(np.exp(lo)), float(np.exp(hi))


def bootstrap_mean_ci(x, n_boot: int = 2000, alpha: float = 0.05, rng=None):
    x = np.asarray(x, dtype=float)
    rng = rng or np.random.default_rng(0)
    means = x[rng.integers(0, len(x), size=(n_boot, len(x)))].mean(1)
    return float(x.mean()), float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def bootstrap_mp_ci(correct_by_decile, n_boot: int = 2000, alpha: float = 0.05, rng=None):
    """Stratified bootstrap CI for middle penalty, resampling within each decile."""
    rng = rng or np.random.default_rng(0)
    boot = []
    for c in correct_by_decile:
        c = np.asarray(c, dtype=float)
        boot.append(c[rng.integers(0, len(c), size=(n_boot, len(c)))].mean(1))
    boot = np.stack(boot, 1)
    mp = boot[:, list(EDGE_DECILES)].mean(1) - boot[:, list(MIDDLE_DECILES)].mean(1)
    edge_mean = np.mean([np.mean(c) for c in (correct_by_decile[i] for i in EDGE_DECILES)])
    mid_mean = np.mean([np.mean(c) for c in (correct_by_decile[i] for i in MIDDLE_DECILES)])
    point = edge_mean - mid_mean
    return float(point), float(np.quantile(mp, alpha / 2)), float(np.quantile(mp, 1 - alpha / 2))


def paired_diff(a_by_seed: dict, b_by_seed: dict, alpha: float = 0.05) -> dict:
    """Compute mean paired difference (a - b) and t-interval over shared seeds."""
    seeds = sorted(set(a_by_seed) & set(b_by_seed))
    d = np.array([a_by_seed[s] - b_by_seed[s] for s in seeds], dtype=float)
    m, lo, hi = mean_ci(d, alpha)
    return {
        "mean_diff": m,
        "lo": lo,
        "hi": hi,
        "n_seeds": len(seeds),
        "excludes_zero": bool(len(seeds) > 1 and (lo > 0 or hi < 0)),
    }


def load_results(results_dir) -> dict:
    recs = {}
    for p in sorted(Path(results_dir).glob("*_seed*.json")):
        r = json.loads(p.read_text())
        recs[(r["condition"], r["seed"])] = r
    if not recs:
        raise FileNotFoundError(f"no *_seed*.json files in {results_dir}")

    old = [f"{c}_seed{s}" for (c, s), r in recs.items() if r.get("protocol") != PROTOCOL]
    if old:
        raise ValueError(
            f"results made by an older version of the code: {', '.join(old)}. "
            "Run eval.evaluate again with --overwrite, or remove them."
        )

    consistency_checks = (
        ("fake and real", lambda r: r.get("fake")),
        ("dev and test", lambda r: r.get("split")),
        ("different test sets", lambda r: r.get("testset_sha256")),
        ("different KV lengths", lambda r: tuple(sorted(r["kv"]))),
        ("different perplexity lengths", lambda r: tuple(sorted(r["ppl"]))),
        ("different control sets", lambda r: tuple((k, tuple(sorted(v))) for k, v in sorted(r["kv_controls"].items()))),
        ("different numbers of perplexity windows", lambda r: r["n_val_windows"]),
    )
    for what, key in consistency_checks:
        groups = {}
        for (c, s), r in recs.items():
            groups.setdefault(key(r), []).append(f"{c}_seed{s}")
        if len(groups) > 1:
            raise ValueError(
                f"{results_dir} mixes {what}: "
                + " | ".join(", ".join(g) for g in groups.values())
                + ". Run eval.evaluate again (add --overwrite) or remove the old files."
            )

    if len({tuple(sorted(r["ppl_window"])) for r in recs.values() if r["condition"] == "rope"}) > 1:
        raise ValueError(f"{results_dir}: only some rope seeds have the sliding-window baseline; run them again")
    return recs


def is_fake(recs) -> bool:
    return bool(next(iter(recs.values())).get("fake"))


def conditions_in(recs) -> list:
    present = {c for c, _ in recs}
    return [c for c in ORDER if c in present] + sorted(present - set(ORDER))


def seeds_of(recs, cond) -> list:
    return sorted(s for c, s in recs if c == cond)


def kv_matrix(recs, cond, L, metric: str = "exact") -> np.ndarray:
    """Return accuracy by decile with shape (n_seeds, 11)."""
    return np.array([recs[(cond, s)]["kv"][str(L)][f"{metric}_by_decile"] for s in seeds_of(recs, cond)])


def control_matrix(recs, cond, kind, L) -> np.ndarray:
    """Return control accuracy by decile with shape (n_seeds, 11)."""
    if L == 256:
        return kv_matrix(recs, cond, 256)
    return np.array([recs[(cond, s)]["kv_controls"][kind][str(L)]["exact_by_decile"] for s in seeds_of(recs, cond)])


def control_lengths(recs) -> list:
    r = next(iter(recs.values()))
    return sorted(int(L) for L in r.get("kv_controls", {}).get("shift", {}))


def mp_per_seed(recs, cond, L, metric: str = "exact") -> np.ndarray:
    return np.array([recs[(cond, s)]["kv"][str(L)][f"middle_penalty_{metric}"] for s in seeds_of(recs, cond)])


def nll_binned(recs, cond, L_eval, bin_size: int = 32, key: str = "ppl") -> np.ndarray:
    """Return mean NLL per position bin with shape (n_seeds, L_eval // bin_size)."""
    rows = [
        np.asarray(recs[(cond, s)][key][str(L_eval)]["nll_by_pos"]).reshape(-1, bin_size).mean(1)
        for s in seeds_of(recs, cond)
    ]
    return np.array(rows)


def kv_lengths(recs) -> list:
    r = next(iter(recs.values()))
    return sorted(int(k) for k in r["kv"])


def summary_tables(recs, out_dir=None, region_L: int | None = None) -> dict:
    conds, Ls = conditions_in(recs), kv_lengths(recs)
    region_L = region_L or max(int(k) for k in next(iter(recs.values()))["ppl"])
    rows_acc, rows_mp, rows_ppl, rows_ctl = [], [], [], []
    edges = [(a, min(b, region_L)) for a, b in ((0, 256), (256, 512), (512, region_L)) if a < min(b, region_L)]

    def ppl_rows(name, nll):
        for lo_t, hi_t in edges:
            per_seed = nll[:, lo_t // 32: hi_t // 32].mean(1)
            m, lo, hi = mean_ci_ppl(per_seed)
            rows_ppl.append(dict(condition=name, positions=f"{lo_t}-{hi_t}", ppl=m, ci_lo=lo, ci_hi=hi, n_seeds=len(per_seed)))

    for c in conds:
        for L in Ls:
            per_seed = kv_matrix(recs, c, L).mean(1)
            m, lo, hi = mean_ci(per_seed)
            rows_acc.append(dict(
                condition=c,
                length=L,
                mean=m,
                ci_lo=lo,
                ci_hi=hi,
                n_seeds=len(per_seed),
                per_seed=" ".join(f"{v:.3f}" for v in per_seed),
            ))
            mp = mp_per_seed(recs, c, L)
            m, lo, hi = mean_ci(mp)
            cells = [recs[(c, s)]["kv"][str(L)] for s in seeds_of(recs, c)]
            rows_mp.append(dict(
                condition=c,
                length=L,
                mean=m,
                ci_lo=lo,
                ci_hi=hi,
                n_seeds=len(mp),
                per_seed=" ".join(f"{v:+.3f}" for v in mp),
                start_minus_middle=float(np.mean([v["start_minus_middle"] for v in cells])),
                end_minus_middle=float(np.mean([v["end_minus_middle"] for v in cells])),
                mean_accuracy=float(per_seed.mean()),
            ))
        for kind in ("shift", "gap"):
            for L in control_lengths(recs):
                per_seed = control_matrix(recs, c, kind, L).mean(1)
                m, lo, hi = mean_ci(per_seed)
                rows_ctl.append(dict(
                    condition=c,
                    control=kind,
                    length=L,
                    mean=m,
                    ci_lo=lo,
                    ci_hi=hi,
                    change_from_256=m - float(kv_matrix(recs, c, 256).mean()),
                    n_seeds=len(per_seed),
                ))
        ppl_rows(c, nll_binned(recs, c, region_L))

    if "rope" in conds and str(region_L) in recs[("rope", seeds_of(recs, "rope")[0])].get("ppl_window", {}):
        ppl_rows("rope_window256", nll_binned(recs, "rope", region_L, key="ppl_window"))

    diffs = []
    pairs = [("rope", "learned"), ("rope", "sinusoidal"), ("rope_pi", "rope"), ("rope_ntk", "rope"), ("rope_ntk", "rope_pi")]
    for a, b in pairs:
        if a not in conds or b not in conds:
            continue
        for L in Ls:
            da = dict(zip(seeds_of(recs, a), kv_matrix(recs, a, L).mean(1)))
            db = dict(zip(seeds_of(recs, b), kv_matrix(recs, b, L).mean(1)))
            diffs.append(dict(metric="kv_exact", length=L, a=a, b=b, **paired_diff(da, db)))
            ma = dict(zip(seeds_of(recs, a), mp_per_seed(recs, a, L)))
            mb = dict(zip(seeds_of(recs, b), mp_per_seed(recs, b, L)))
            diffs.append(dict(metric="middle_penalty", length=L, a=a, b=b, **paired_diff(ma, mb)))

    tables = {
        "kv_exact": pd.DataFrame(rows_acc),
        "middle_penalty": pd.DataFrame(rows_mp),
        "ppl_regions": pd.DataFrame(rows_ppl),
        "paired_diffs": pd.DataFrame(diffs),
        "kv_controls": pd.DataFrame(rows_ctl),
    }
    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        for k, df in tables.items():
            df.to_csv(out_dir / f"{k}.csv", index=False, float_format="%.4f")
    return tables


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="eval/results")
    ap.add_argument("--out", default=None, help="default: <results>/tables")
    a = ap.parse_args()
    pd.set_option("display.width", 200, "display.max_columns", 20)
    recs = load_results(a.results)
    if is_fake(recs):
        print("WARNING: these are FAKE-model results; do not report them.")
    for name, df in summary_tables(recs, a.out or Path(a.results) / "tables").items():
        print(f"\n=== {name} ===\n{df.to_string(index=False, float_format=lambda v: f'{v:.3f}')}")
