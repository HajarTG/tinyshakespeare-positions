"""Attention plots for the <a> query position from eval/attention.py outputs."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

N_DECILES = 11


def load_attention(path) -> dict:
    """Load an attention .npz file into {length: {metric: array}}."""
    z = np.load(path)
    out: dict = {}
    for key in z.files:
        L, name = key.split("__")
        out.setdefault(int(L[1:]), {})[name] = z[key]
    return out


def plot_condition(res_by_L: dict, cond: str, out, n_top: int = 3):
    Ls = sorted(res_by_L)
    first = res_by_L[Ls[0]]
    mean_mass = first["first_mass"].mean(0)
    top = np.dstack(np.unravel_index(np.argsort(-mean_mass.ravel())[:n_top], mean_mass.shape))[0]
    fig, axes = plt.subplots(2, len(Ls), figsize=(3.8 * len(Ls), 6.4), squeeze=False)

    for j, L in enumerate(Ls):
        r = res_by_L[L]

        def by_decile(l, h, keep):
            return [
                r["first_mass"][(r["decile"] == d) & keep][:, l, h].mean()
                if ((r["decile"] == d) & keep).any()
                else np.nan
                for d in range(N_DECILES)
            ]

        every = np.ones(len(r["decile"]), bool)
        for l, h in top:
            axes[0, j].plot(np.arange(N_DECILES) * 10, by_decile(l, h, every), marker="o", ms=3,
                            label=f"layer {l} head {h}")
        l, h = top[0]
        for keep, style, name in ((r["correct"], "--", "best head, correct"), (~r["correct"], ":", "best head, wrong")):
            if keep.any():
                axes[0, j].plot(np.arange(N_DECILES) * 10, by_decile(l, h, keep), color="k", ls=style, lw=1, label=name)
        axes[0, j].axhline(float(r["chance_first"]), color="gray", ls=":", lw=1)
        axes[0, j].set_title(f"L={L}: mass on value letter 1")
        axes[0, j].set_ylim(0, 1)
        axes[0, j].set_xlabel("key position (%)")
        axes[0, j].grid(alpha=0.3)

        l, h = top[0]
        axes[1, j].imshow(r["profile"][l, h], aspect="auto", origin="lower", extent=[0, 1, -5, 105], cmap="magma")
        axes[1, j].plot(r["target_frac"], np.arange(N_DECILES) * 10, "w.", ms=5)
        axes[1, j].set_title(f"L={L}: layer {l} head {h} attention (rows=key decile)", fontsize=8)
        axes[1, j].set_xlabel("source position (fraction of context)")

    fig.subplots_adjust(hspace=0.5, wspace=0.25)
    axes[0, 0].set_ylabel("attention mass")
    axes[0, 0].legend(fontsize=7)
    axes[1, 0].set_ylabel("key position (%)")
    if "fake" in first:
        fig.text(0.5, 0.5, "FAKE DATA", fontsize=48, color="red", alpha=0.3, rotation=25, ha="center", va="center")
    fig.suptitle(
        f"{cond}: attention of the <a> query (white dots = target pair location). "
        "Consistent with retrieval; not proof of causality.",
        fontsize=9,
        y=1.0,
    )
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("wrote", out)


def make_all(att_dir="eval/results/attention", fig_dir="figures/output/attention"):
    files = sorted(Path(att_dir).glob("*_seed*.npz"))
    if not files:
        raise FileNotFoundError(f"no attention files in {att_dir}; run  python -m eval.attention  first")
    for p in files:
        plot_condition(load_attention(p), p.stem, Path(fig_dir) / f"attn_{p.stem}.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--attention", default="eval/results/attention")
    ap.add_argument("--out", default="figures/output/attention")
    a = ap.parse_args()
    make_all(a.attention, a.out)
