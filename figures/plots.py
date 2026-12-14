"""Standard evaluation figures: perplexity, KV position curves, heatmaps, middle penalty, and controls."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from eval import stats

COLORS = {
    "learned": "#d62728",
    "sinusoidal": "#ff7f0e",
    "rope": "#1f77b4",
    "rope_pi": "#2ca02c",
    "rope_ntk": "#9467bd",
}
LABELS = {
    "learned": "Learned abs.",
    "sinusoidal": "Sinusoidal",
    "rope": "RoPE",
    "rope_pi": "RoPE + PI",
    "rope_ntk": "RoPE + NTK",
}


def _save(fig, path, fake: bool = False):
    if fake:
        fig.text(0.5, 0.5, "FAKE DATA", fontsize=48, color="red", alpha=0.25, rotation=25, ha="center", va="center")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print("wrote", path)


def plot_ppl_by_position(recs, L_eval=1024, bin_size=32, out="figures/output/ppl_by_position_1024.png"):
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for c in stats.conditions_in(recs):
        nll = stats.nll_binned(recs, c, L_eval, bin_size)
        x = (np.arange(nll.shape[1]) + 0.5) * bin_size
        ci = np.array([stats.mean_ci_ppl(nll[:, j]) for j in range(nll.shape[1])])
        ax.plot(x, ci[:, 0], color=COLORS.get(c), label=LABELS.get(c, c), lw=2)
        if nll.shape[0] > 1:
            ax.fill_between(x, ci[:, 1], ci[:, 2], color=COLORS.get(c), alpha=0.18)
        for s in range(nll.shape[0]):
            ax.plot(x, np.exp(nll[s]), color=COLORS.get(c), alpha=0.25, lw=0.7)

    if "rope" in stats.conditions_in(recs) and str(L_eval) in recs[("rope", stats.seeds_of(recs, "rope")[0])].get("ppl_window", {}):
        w = stats.nll_binned(recs, "rope", L_eval, bin_size, key="ppl_window")
        ax.plot((np.arange(w.shape[1]) + 0.5) * bin_size, np.exp(w.mean(0)), color="k", ls=":", lw=1.5,
                label="RoPE, last 256 tokens only")

    ax.axvline(256, ls="--", c="k", lw=1)
    ax.set_yscale("log")
    ax.text(260, ax.get_ylim()[1] * 0.9, "trained length", fontsize=8, va="top")
    ax.set_xlabel("token position")
    ax.set_ylabel(f"perplexity (per {bin_size}-token bin, char-level)")
    ax.set_title(f"Perplexity by position, evaluation length {L_eval}")
    ax.legend(fontsize=8, loc="center left", bbox_to_anchor=(1.01, 0.5))
    ax.grid(alpha=0.3, which="both")
    _save(fig, out, stats.is_fake(recs))


def plot_kv_by_position(recs, out="figures/output/kv_by_key_position.png", metric="exact"):
    Ls = stats.kv_lengths(recs)
    fig, axes = plt.subplots(1, len(Ls), figsize=(3.4 * len(Ls), 3.6), sharey=True)
    axes = np.atleast_1d(axes)
    x = np.arange(11) * 10
    for ax, L in zip(axes, Ls):
        for c in stats.conditions_in(recs):
            M = stats.kv_matrix(recs, c, L, metric)
            ci = np.array([stats.mean_ci(M[:, d]) for d in range(11)])
            ax.plot(x, ci[:, 0], color=COLORS.get(c), label=LABELS.get(c, c), marker="o", ms=3)
            if M.shape[0] > 1:
                ax.fill_between(x, np.clip(ci[:, 1], 0, 1), np.clip(ci[:, 2], 0, 1), color=COLORS.get(c), alpha=0.15)
        n_pairs = next(iter(recs.values()))["kv"][str(L)]["n_pairs"]
        ax.axhline(1 / n_pairs, color="gray", ls=":", lw=1)
        ax.set_title(f"length {L}")
        ax.set_xlabel("key position (% of context)")
        ax.grid(alpha=0.3)
        ax.set_ylim(-0.02, 1.02)

    axes[0].set_ylabel("exact-match accuracy" if metric == "exact" else "per-character accuracy")
    axes[0].legend(fontsize=7)
    fig.suptitle("KV retrieval by key position (dotted = copy a random in-context value)", y=1.02)
    _save(fig, out, stats.is_fake(recs))


def plot_heatmap(recs, out="figures/output/kv_heatmap.png"):
    conds, Ls = stats.conditions_in(recs), stats.kv_lengths(recs)
    M = np.array([[stats.kv_matrix(recs, c, L).mean() for L in Ls] for c in conds])
    fig, ax = plt.subplots(figsize=(1.2 * len(Ls) + 2.5, 0.7 * len(conds) + 1.5))
    im = ax.imshow(M, vmin=0, vmax=1, cmap="viridis", aspect="auto")
    ax.set_xticks(range(len(Ls)), Ls)
    ax.set_yticks(range(len(conds)), [LABELS.get(c, c) for c in conds])
    for i in range(len(conds)):
        for j in range(len(Ls)):
            ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", color="w" if M[i, j] < 0.6 else "k")
    ax.set_xlabel("context length")
    ax.set_title("KV exact match (mean over seeds and key positions)")
    fig.colorbar(im, ax=ax)
    _save(fig, out, stats.is_fake(recs))


def plot_middle_penalty(recs, out="figures/output/middle_penalty.png"):
    conds, Ls = stats.conditions_in(recs), stats.kv_lengths(recs)
    fig, ax = plt.subplots(figsize=(1.8 * len(Ls) + 2, 4))
    w = 0.8 / len(conds)
    for i, c in enumerate(conds):
        for j, L in enumerate(Ls):
            mp = stats.mp_per_seed(recs, c, L)
            m, lo, hi = stats.mean_ci(mp)
            xpos = j + (i - (len(conds) - 1) / 2) * w
            ax.bar(xpos, m, w * 0.9, color=COLORS.get(c), label=LABELS.get(c, c) if j == 0 else None)
            if not np.isnan(lo):
                ax.errorbar(xpos, m, yerr=[[m - lo], [hi - m]], color="k", capsize=2, lw=1)
            ax.scatter([xpos] * len(mp), mp, color="k", s=6, zorder=3)
    ax.axhline(0, c="k", lw=0.8)
    ax.set_xticks(range(len(Ls)), Ls)
    ax.set_xlabel("context length")
    ax.set_ylabel("middle penalty (edges - middle)")
    ax.set_title("Middle penalty (positive = middle worse); dots = seeds, bars = 95% CI over seeds")
    ax.legend(fontsize=7, ncol=len(conds))
    ax.grid(alpha=0.3, axis="y")
    _save(fig, out, stats.is_fake(recs))


def plot_controls(recs, out="figures/output/kv_controls.png"):
    """Plot normal vs shift vs gap controls to separate position, distance, and distractor effects."""
    Ls = [256] + stats.control_lengths(recs)
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.6), sharey=True)
    titles = {
        "normal": "normal test set\n(more pairs as length grows)",
        "shift": "control: shift\n(24 pairs, only positions grow)",
        "gap": "control: gap\n(24 pairs, only distance grows)",
    }
    for ax, kind in zip(axes, titles):
        for c in stats.conditions_in(recs):
            M = [
                stats.kv_matrix(recs, c, L) if kind == "normal" else stats.control_matrix(recs, c, kind, L)
                for L in Ls
            ]
            ci = np.array([stats.mean_ci(m.mean(1)) for m in M])
            ax.plot(Ls, ci[:, 0], color=COLORS.get(c), label=LABELS.get(c, c), marker="o", ms=3)
            if M[0].shape[0] > 1:
                ax.fill_between(Ls, np.clip(ci[:, 1], 0, 1), np.clip(ci[:, 2], 0, 1), color=COLORS.get(c), alpha=0.15)
        ax.set_title(titles[kind], fontsize=9)
        ax.set_xlabel("context length")
        ax.grid(alpha=0.3)
        ax.set_ylim(-0.02, 1.02)
    axes[0].set_ylabel("exact-match accuracy")
    axes[0].legend(fontsize=7)
    _save(fig, out, stats.is_fake(recs))


def make_all(results_dir="eval/results", fig_dir="figures/output"):
    recs = stats.load_results(results_dir)
    for L in (512, 1024):
        if str(L) in next(iter(recs.values()))["ppl"]:
            plot_ppl_by_position(recs, L, out=Path(fig_dir) / f"ppl_by_position_{L}.png")
    plot_kv_by_position(recs, Path(fig_dir) / "kv_by_key_position.png")
    plot_heatmap(recs, Path(fig_dir) / "kv_heatmap.png")
    plot_middle_penalty(recs, Path(fig_dir) / "middle_penalty.png")
    if stats.control_lengths(recs):
        plot_controls(recs, Path(fig_dir) / "kv_controls.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="eval/results")
    ap.add_argument("--out", default=None, help="default: figures/output (figures/output_fake for fake results)")
    a = ap.parse_args()
    a.out = a.out or ("figures/output_fake" if stats.is_fake(stats.load_results(a.results)) else "figures/output")
    make_all(a.results, a.out)
