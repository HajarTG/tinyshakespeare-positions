"""Evaluation harness for perplexity by position, KV retrieval, and length controls.

Evaluates five conditions from three trained checkpoint schemes (PI and NTK reuse
the RoPE checkpoints at test time) and writes per-(condition, seed) JSON/NPZ outputs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from data.kv_task import EDGE_DECILES, MIDDLE_DECILES, N_DECILES, content_hash, load_test_set, read_meta
from eval.stats import PROTOCOL

TRAIN_LEN = 256
BIN = 32
PPL_LENGTHS = (256, 512, 1024)
KV_LENGTHS = (256, 384, 512, 768, 1024)
CONTROL_KINDS = ("shift", "gap")
N_VAL_WINDOWS = 100
CONDITIONS = {
    "learned": ("learned", "none"),
    "sinusoidal": ("sinusoidal", "none"),
    "rope": ("rope", "none"),
    "rope_pi": ("rope", "pi"),
    "rope_ntk": ("rope", "ntk"),
}


def scale_factor(length: int, train_len: int = TRAIN_LEN) -> float:
    """Return the RoPE scaling factor (1.0 up to train_len, length / train_len beyond)."""
    return max(1.0, length / train_len)


@contextmanager
def rope_scaling(model, mode: str, factor: float):
    """Temporarily apply test-time RoPE scaling and always reset it on exit."""
    setter = getattr(model, "set_rope_scaling", None)
    if setter is None:
        if mode != "none":
            raise AttributeError("model has no set_rope_scaling() but a scaling mode was requested")
        yield
        return
    setter(mode, factor)
    try:
        yield
    finally:
        setter("none", 1.0)


def _logits(model, x: torch.Tensor) -> torch.Tensor:
    out = model(x)
    return out[0] if isinstance(out, (tuple, list)) else out


def middle_penalty(acc_by_decile) -> float:
    """Mean accuracy on edge deciles (<20%, >80%) minus middle deciles (40-60%)."""
    a = np.asarray(acc_by_decile, dtype=float)
    return float(a[list(EDGE_DECILES)].mean() - a[list(MIDDLE_DECILES)].mean())


@torch.no_grad()
def nll_by_position(model, x, y, L_eval: int, mode: str, device, batch_size: int = 16) -> np.ndarray:
    """Compute per-token NLL of shape (n_windows, L_eval) at sequence length L_eval."""
    model.eval()
    xs, ys = x[:, :L_eval], y[:, :L_eval]
    out = []
    with rope_scaling(model, mode, scale_factor(L_eval)):
        for i in range(0, len(xs), batch_size):
            xb = xs[i:i + batch_size].to(device)
            yb = ys[i:i + batch_size].to(device)
            logits = _logits(model, xb).float()
            out.append(F.cross_entropy(logits.transpose(1, 2), yb, reduction="none").cpu())
    return torch.cat(out).numpy()


def bin_nll(nll_per_pos: np.ndarray, bin_size: int = BIN) -> np.ndarray:
    """Average per-position NLL (L,) into bins of size `bin_size`."""
    return nll_per_pos.reshape(-1, bin_size).mean(1)


@torch.no_grad()
def nll_sliding_window(model, x, y, block: int, device, batch_size: int = 64) -> np.ndarray:
    """Compute NLL using a sliding context window of at most `block` tokens."""
    model.eval()
    n, L = x.shape
    out = torch.empty(n, L)
    with rope_scaling(model, "none", 1.0):
        head = min(block, L)
        for i in range(0, n, batch_size):
            logits = _logits(model, x[i:i + batch_size, :head].to(device)).float()
            out[i:i + batch_size, :head] = F.cross_entropy(
                logits.transpose(1, 2),
                y[i:i + batch_size, :head].to(device),
                reduction="none",
            ).cpu()
        if L > block:
            windows = x.unfold(1, block, 1)[:, 1:].reshape(-1, block)
            targets = y[:, block:].reshape(-1)
            vals = []
            for i in range(0, len(windows), batch_size):
                logits = _logits(model, windows[i:i + batch_size].to(device))[:, -1].float()
                vals.append(F.cross_entropy(logits, targets[i:i + batch_size].to(device), reduction="none").cpu())
            out[:, block:] = torch.cat(vals).reshape(n, L - block)
    return out.numpy()


@torch.no_grad()
def kv_predict(model, tokens: np.ndarray, val_len: int, mode: str, device, batch_size: int = 32) -> np.ndarray:
    """Teacher-forced greedy argmax predictions over the full vocabulary for the answer tokens."""
    model.eval()
    L = tokens.shape[1] - 1
    preds = []
    with rope_scaling(model, mode, scale_factor(L)):
        for i in range(0, len(tokens), batch_size):
            xb = torch.from_numpy(tokens[i:i + batch_size, :-1].astype(np.int64)).to(device)
            logits = _logits(model, xb)
            preds.append(logits[:, -val_len:, :].argmax(-1).cpu().numpy())
    return np.concatenate(preds)


@torch.no_grad()
def kv_generate(model, tokens: np.ndarray, val_len: int, mode: str, device, batch_size: int = 32) -> np.ndarray:
    """Autoregressive greedy generation of the answer from the prompt up to <a>."""
    model.eval()
    L = tokens.shape[1] - 1
    out = []
    with rope_scaling(model, mode, scale_factor(L)):
        for i in range(0, len(tokens), batch_size):
            seq = torch.from_numpy(tokens[i:i + batch_size, :-val_len].astype(np.int64)).to(device)
            start = seq.shape[1]
            for _ in range(val_len):
                nxt = _logits(model, seq)[:, -1].argmax(-1, keepdim=True)
                seq = torch.cat([seq, nxt], 1)
            out.append(seq[:, start:].cpu().numpy())
    return np.concatenate(out)


def kv_cells(pred: np.ndarray, gold: np.ndarray, decile: np.ndarray) -> dict:
    exact = (pred == gold).all(1)
    char = (pred == gold).mean(1)
    return {
        "n_per_decile": [int((decile == d).sum()) for d in range(N_DECILES)],
        "exact_by_decile": [float(exact[decile == d].mean()) for d in range(N_DECILES)],
        "char_by_decile": [float(char[decile == d].mean()) for d in range(N_DECILES)],
    }


def add_penalties(cell: dict) -> dict:
    """Compute overall middle penalty plus primacy (start) and recency (end) halves."""
    cell["middle_penalty_exact"] = middle_penalty(cell["exact_by_decile"])
    cell["middle_penalty_char"] = middle_penalty(cell["char_by_decile"])
    a = np.asarray(cell["exact_by_decile"])
    mid = a[list(MIDDLE_DECILES)].mean()
    cell["start_minus_middle"] = float(a[[d for d in EDGE_DECILES if d < 5]].mean() - mid)
    cell["end_minus_middle"] = float(a[[d for d in EDGE_DECILES if d > 5]].mean() - mid)
    return cell


def evaluate_one(model, condition: str, seed: int, data, testset: dict, device, out_dir,
                 ppl_lengths=PPL_LENGTHS, kv_lengths=KV_LENGTHS, n_val_windows: int = N_VAL_WINDOWS,
                 ppl_batch: int = 16, kv_batch: int = 32, controls: bool = True, window: bool = True,
                 split: str = "test", fake: bool = False, checkpoint_sha256: str = "") -> dict:
    scheme, mode = CONDITIONS[condition]
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    stem = f"{condition}_seed{seed}"
    # Remove any prior result before starting so an interrupted run leaves no stale JSON.
    (out_dir / f"{stem}.json").unlink(missing_ok=True)

    windows_fn = data.val_windows if split == "test" else data.dev_windows
    x, y = windows_fn(max(ppl_lengths), n_val_windows)
    rec = {
        "protocol": PROTOCOL,
        "condition": condition,
        "scheme": scheme,
        "scaling": mode,
        "seed": seed,
        "fake": fake,
        "split": split,
        "checkpoint_sha256": checkpoint_sha256,
        "train_len": TRAIN_LEN,
        "bin": BIN,
        "n_val_windows": len(x),
        "n_val_windows_requested": n_val_windows,
        "testset_sha256": content_hash(testset),
        "ppl": {},
        "kv": {},
        "kv_controls": {},
        "ppl_window": {},
    }

    for L in ppl_lengths:
        nll = nll_by_position(model, x, y, L, mode, device, ppl_batch)
        rec["ppl"][str(L)] = {"nll_by_pos": nll.mean(0).tolist(), "factor": scale_factor(L)}

    longest = max(ppl_lengths)
    if window and condition == "rope" and longest > TRAIN_LEN:
        nll = nll_sliding_window(model, x, y, TRAIN_LEN, device, max(ppl_batch, 64))
        rec["ppl_window"][str(longest)] = {"nll_by_pos": nll.mean(0).tolist()}

    preds = {}
    for L in kv_lengths:
        ts = testset[L]
        pred = kv_predict(model, ts["tokens"], data.kv.vl, mode, device, kv_batch)
        gold = ts["tokens"][:, -data.kv.vl:]
        cell = add_penalties(kv_cells(pred, gold, ts["decile"]))
        n_pairs = int(ts["n_pairs"])
        cell.update(n_pairs=n_pairs, factor=scale_factor(L), chance=data.kv.chance_levels(n_pairs))
        rec["kv"][str(L)] = cell

        # Exact matches are identical under greedy generation and teacher forcing; regenerate only errors.
        gen = gold.astype(np.int64).copy()
        wrong = ~(pred == gold).all(1)
        if wrong.any():
            gen[wrong] = kv_generate(model, ts["tokens"][wrong], data.kv.vl, mode, device, kv_batch)
        preds[f"L{L}_pred"] = pred.astype(np.int16)
        preds[f"L{L}_gen"] = gen.astype(np.int16)

    if controls and TRAIN_LEN in testset:
        for kind in CONTROL_KINDS:
            for L in kv_lengths:
                if L <= TRAIN_LEN:
                    continue
                ts = data.kv.make_control_set(testset[TRAIN_LEN], L, kind)
                pred = kv_predict(model, ts["tokens"], data.kv.vl, mode, device, kv_batch)
                cell = add_penalties(kv_cells(pred, ts["tokens"][:, -data.kv.vl:], ts["decile"]))
                cell.update(n_pairs=int(ts["n_pairs"]), factor=scale_factor(L))
                rec["kv_controls"].setdefault(kind, {})[str(L)] = cell

    rec["eval_seconds"] = round(time.time() - t0, 1)
    np.savez_compressed(out_dir / f"{stem}_kv_preds.npz", **preds)
    tmp = out_dir / f"{stem}.json.part"
    tmp.write_text(json.dumps(rec))
    tmp.replace(out_dir / f"{stem}.json")
    return rec


def file_sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def is_complete(out_dir, condition: str, seed: int, *, testset_sha256: str, checkpoint_sha256: str,
                fake: bool, split: str, n_val_windows: int, ppl_lengths, kv_lengths,
                controls: bool, window: bool) -> bool:
    """Return True if stored results match the current checkpoint, test set, and settings."""
    stem = f"{condition}_seed{seed}"
    path = Path(out_dir) / f"{stem}.json"
    preds = Path(out_dir) / f"{stem}_kv_preds.npz"
    if not (path.exists() and preds.exists()):
        return False
    try:
        r = json.loads(path.read_text())
    except json.JSONDecodeError:
        return False
    same = dict(
        protocol=PROTOCOL,
        testset_sha256=testset_sha256,
        checkpoint_sha256=checkpoint_sha256,
        fake=fake,
        split=split,
        n_val_windows_requested=n_val_windows,
    )
    if any(r.get(k) != v for k, v in same.items()):
        return False
    if not {str(L) for L in ppl_lengths} <= set(r["ppl"]) or not {str(L) for L in kv_lengths} <= set(r["kv"]):
        return False
    longer = {str(L) for L in kv_lengths if L > TRAIN_LEN}
    if controls and longer and any(not longer <= set(r["kv_controls"].get(k, {})) for k in CONTROL_KINDS):
        return False
    longest = max(ppl_lengths)
    if window and condition == "rope" and longest > TRAIN_LEN and str(longest) not in r["ppl_window"]:
        return False
    return True


def check_output_dir(out_dir, fake: bool, split: str) -> None:
    """Ensure fake/real or dev/test result files are not mixed in the same directory."""
    for p in Path(out_dir).glob("*_seed*.json"):
        r = json.loads(p.read_text())
        if (r.get("fake"), r.get("split")) != (fake, split):
            raise SystemExit(
                f"{p} is a result of another kind (fake={r.get('fake')}, split={r.get('split')}).\n"
                "Use another --out folder, or delete the old files."
            )


def main(argv=None):
    from data.corpus import ASSETS, DEV_SEED, TEST_SEED, load_data

    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-dir", default="ckpt")
    ap.add_argument("--out", default=None, help="default: eval/results, _pilot or _fake")
    ap.add_argument("--testset", default=None)
    ap.add_argument("--conditions", nargs="+", default=None, choices=list(CONDITIONS))
    ap.add_argument("--seeds", type=int, nargs="+", default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--n-val-windows", type=int, default=None)
    ap.add_argument("--kv-lengths", type=int, nargs="+", default=None)
    ap.add_argument("--ppl-lengths", type=int, nargs="+", default=None)
    ap.add_argument("--kv-batch", type=int, default=32)
    ap.add_argument("--ppl-batch", type=int, default=16)
    ap.add_argument("--pilot", action="store_true", help="length 256 on development data")
    ap.add_argument("--no-controls", action="store_true")
    ap.add_argument("--no-window-baseline", action="store_true")
    ap.add_argument("--fake", action="store_true", help="use dummy_model.FakeModel for pipeline testing")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args(argv)

    split = "dev" if a.pilot else "test"
    conditions = a.conditions or (["rope"] if a.pilot else list(CONDITIONS))
    seeds = a.seeds if a.seeds is not None else ([0] if a.pilot else [0, 1, 2])
    kv_lengths = tuple(a.kv_lengths or ((TRAIN_LEN,) if a.pilot else KV_LENGTHS))
    ppl_lengths = tuple(a.ppl_lengths or ((TRAIN_LEN,) if a.pilot else PPL_LENGTHS))
    n_windows = a.n_val_windows or (35 if a.pilot else N_VAL_WINDOWS)
    testset_path = a.testset or str(
        ASSETS / (f"kv_dev_seed{DEV_SEED}.npz" if a.pilot else f"kv_test_seed{TEST_SEED}.npz")
    )
    partial = not a.pilot and (
        set(kv_lengths) != set(KV_LENGTHS)
        or set(ppl_lengths) != set(PPL_LENGTHS)
        or n_windows != N_VAL_WINDOWS
        or a.no_controls
        or a.no_window_baseline
    )
    out = a.out or (
        "eval/results_fake" if a.fake
        else "eval/results_pilot" if a.pilot
        else "eval/results_partial" if partial
        else "eval/results"
    )
    if a.fake and Path(out).resolve() == Path("eval/results").resolve():
        raise SystemExit("fake results must not be written to eval/results")
    check_output_dir(out, a.fake, split)

    meta = read_meta(testset_path)
    data = load_data(meta["key_len"], meta["val_len"])
    testset = load_test_set(testset_path)
    unigram = np.bincount(data.train_ids, minlength=data.vocab_size) + 1.0

    schemes = sorted({CONDITIONS[c][0] for c in conditions})
    ckpts = {(s, k): Path(a.ckpt_dir) / f"{s}_seed{k}.pt" for s in schemes for k in seeds}
    missing = [str(p) for p in ckpts.values() if not a.fake and not p.exists()]
    if missing:
        raise SystemExit("missing checkpoint(s):\n  " + "\n  ".join(missing))
    print(f"writing to {out}/  (split={split}{', FAKE MODELS' if a.fake else ''})")

    settings = dict(
        testset_sha256=content_hash(testset),
        fake=a.fake,
        split=split,
        n_val_windows=n_windows,
        ppl_lengths=ppl_lengths,
        kv_lengths=kv_lengths,
        controls=not a.no_controls,
        window=not a.no_window_baseline,
    )
    for (scheme, seed), ckpt in ckpts.items():
        sha = "fake" if a.fake else file_sha256(ckpt)
        todo = []
        for c in conditions:
            if CONDITIONS[c][0] != scheme:
                continue
            if not a.overwrite and is_complete(out, c, seed, checkpoint_sha256=sha, **settings):
                print(f"{c:11s} seed {seed}  re-using the stored result (same checkpoint, same test set)")
            else:
                todo.append(c)
        if not todo:
            continue
        if a.fake:
            from eval.dummy_model import FakeModel
            model = FakeModel(scheme, seed, data.vocab_size, data.kv.kl, data.kv.vl, unigram)
        else:
            try:
                from model import load_model
            except ImportError as e:
                raise SystemExit(
                    f"cannot import model.load_model ({e}) -- Person B must provide it. "
                    "To test the pipeline without a model add --fake."
                ) from e
            model = load_model(ckpt, a.device)
        model = model.to(a.device).eval()
        for c in todo:
            r = evaluate_one(
                model,
                c,
                seed,
                data,
                testset,
                a.device,
                out,
                ppl_lengths=ppl_lengths,
                kv_lengths=kv_lengths,
                n_val_windows=n_windows,
                ppl_batch=a.ppl_batch,
                kv_batch=a.kv_batch,
                controls=not a.no_controls,
                window=not a.no_window_baseline,
                split=split,
                fake=a.fake,
                checkpoint_sha256=sha,
            )
            kv = "  ".join(
                f"KV@{L} exact={np.mean(v['exact_by_decile']):.3f}"
                for L, v in r["kv"].items()
                if int(L) in (256, 1024)
            )
            print(f"{c:11s} seed {seed}  {kv}  ({r['eval_seconds']}s)")


if __name__ == "__main__":
    main()
