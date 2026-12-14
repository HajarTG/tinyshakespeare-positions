"""Collect attention mass and binned source profiles from the <a> query position."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from data.kv_task import N_DECILES
from eval.evaluate import CONDITIONS, TRAIN_LEN, rope_scaling, scale_factor

# Source positions are averaged into 64 bins (all default test lengths are multiples of 64).
N_BINS = 64


@torch.no_grad()
def collect(model, ts_L: dict, kv, mode: str, device, n_per_decile: int = 20, batch_size: int = 2):
    """Aggregate attention mass on the target pair/key/value and binned profiles per decile."""
    model.eval()
    sel = np.concatenate([np.nonzero(ts_L["decile"] == d)[0][:n_per_decile] for d in range(N_DECILES)])
    tokens, dec, off = ts_L["tokens"][sel], ts_L["decile"][sel], ts_L["offset"][sel]
    L = tokens.shape[1] - 1
    a_pos = L - kv.vl
    pl, kl, vl = kv.pair_len, kv.kl, kv.vl

    pair_m, key_m, val_m, first_m, correct = [], [], [], [], []
    prof = None
    cnt = np.zeros(N_DECILES)

    with rope_scaling(model, mode, scale_factor(L, TRAIN_LEN)):
        for i in range(0, len(tokens), batch_size):
            xb = torch.from_numpy(tokens[i:i + batch_size, :-1].astype(np.int64)).to(device)
            logits, attn = model(xb, return_attn=True)
            right = logits[:, a_pos].argmax(-1).cpu().numpy() == tokens[i:i + batch_size, a_pos + 1]
            rows = torch.stack([a[:, :, a_pos, :] for a in attn], 1).float().cpu().numpy()
            if prof is None:
                prof = np.zeros((rows.shape[1], rows.shape[2], N_DECILES, N_BINS))
            for b in range(rows.shape[0]):
                o, d = int(off[i + b]), int(dec[i + b])
                pair_m.append(rows[b][..., o:o + pl].sum(-1))
                key_m.append(rows[b][..., o:o + kl].sum(-1))
                val_m.append(rows[b][..., o + kl + 1:o + kl + 1 + vl].sum(-1))
                first_m.append(rows[b][..., o + kl + 1])
                correct.append(bool(right[b]))
                prof[:, :, d, :] += rows[b].reshape(rows.shape[1], rows.shape[2], N_BINS, -1).sum(-1)
                cnt[d] += 1

    return {
        "pair_mass": np.stack(pair_m),
        "key_mass": np.stack(key_m),
        "value_mass": np.stack(val_m),
        "first_mass": np.stack(first_m),
        "correct": np.array(correct),
        "chance_first": np.array(1.0 / (a_pos + 1)),
        "profile": prof / cnt[None, None, :, None],
        "decile": dec,
        "target_frac": np.array([off[dec == d].mean() / L for d in range(N_DECILES)]),
    }


def save_attention(res_by_L: dict, path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **{f"L{L}__{k}": v for L, r in res_by_L.items() for k, v in r.items()})


def main():
    from data.corpus import ASSETS, TEST_SEED, load_data
    from data.kv_task import load_test_set, read_meta

    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-dir", default="ckpt")
    ap.add_argument("--conditions", nargs="+", default=list(CONDITIONS))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lengths", type=int, nargs="+", default=[256, 512, 1024])
    ap.add_argument("--n-per-decile", type=int, default=20)
    ap.add_argument("--out", default=None, help="default: eval/results/attention (or results_fake)")
    ap.add_argument("--testset", default=str(ASSETS / f"kv_test_seed{TEST_SEED}.npz"))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--fake", action="store_true")
    a = ap.parse_args()

    out = Path(a.out or ("eval/results_fake/attention" if a.fake else "eval/results/attention"))
    meta = read_meta(a.testset)
    data = load_data(meta["key_len"], meta["val_len"])
    ts = load_test_set(a.testset)

    for cond in a.conditions:
        scheme, mode = CONDITIONS[cond]
        if a.fake:
            from eval.dummy_model import FakeModel
            model = FakeModel(scheme, a.seed, data.vocab_size, data.kv.kl, data.kv.vl)
        else:
            try:
                from model import load_model
            except ImportError as e:
                raise SystemExit(
                    "cannot import model.load_model -- Person B must provide it. "
                    "To test the pipeline without a real model add --fake."
                ) from e
            model = load_model(Path(a.ckpt_dir) / f"{scheme}_seed{a.seed}.pt", a.device)
        model = model.to(a.device)
        res = {L: collect(model, ts[L], data.kv, mode, a.device, a.n_per_decile) for L in a.lengths}
        if a.fake:
            for r in res.values():
                r["fake"] = np.array(True)
        save_attention(res, out / f"{cond}_seed{a.seed}.npz")
        print(f"wrote {out / f'{cond}_seed{a.seed}.npz'}")


if __name__ == "__main__":
    main()
