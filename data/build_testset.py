"""Verify or generate the fixed KV dev and test sets in data/assets/."""
import argparse
import sys
from pathlib import Path

from data.corpus import ASSETS, DEV_SEED, TEST_SEED, load_data
from data.kv_task import N_DECILES, content_hash, load_test_set, read_meta, save_test_set

LENGTHS = (256, 384, 512, 768, 1024)
TEST_PATH = ASSETS / f"kv_test_seed{TEST_SEED}.npz"
DEV_PATH = ASSETS / f"kv_dev_seed{DEV_SEED}.npz"
SPECS = {"test": (TEST_PATH, TEST_SEED, LENGTHS, 200), "dev": (DEV_PATH, DEV_SEED, (256,), 100)}


def check(path: Path) -> bool:
    """Verify file integrity and check if the current environment reproduces the same hash."""
    meta = read_meta(path)
    load_test_set(path)
    D = load_data(meta["key_len"], meta["val_len"])
    again = D.kv.build_test_set(meta["lengths"], meta["n_per_cell"], meta["seed"])
    same = content_hash(again) == meta["content_sha256"]
    print(f"OK  {path.name}: intact, key/value {meta['key_len']}/{meta['val_len']}, sha256 {meta['content_sha256']}")
    if not same:
        print("    note: this NumPy version would generate different numbers. Keep the committed file.")
    return True


def build(path: Path, seed: int, lengths, n_per_cell: int, key_len: int, val_len: int) -> str:
    D = load_data(key_len, val_len)
    ts = D.kv.build_test_set(lengths, n_per_cell, seed)
    sha = save_test_set(
        ts,
        path,
        {
            "seed": seed,
            "n_per_cell": n_per_cell,
            "key_len": D.kv.kl,
            "val_len": D.kv.vl,
            "n_deciles": N_DECILES,
            "vocab_size": D.vocab_size,
        },
    )
    assert content_hash(load_test_set(path)) == sha
    n = sum(len(v["tokens"]) for v in ts.values())
    print(f"wrote {path}\n  sequences: {n:,}   sha256: {sha}")
    for L, v in ts.items():
        print(f"  L={L:5d}  n_pairs={int(v['n_pairs']):3d}  chance(in-context)={1/int(v['n_pairs']):.3f}")
    return sha


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--build", action="store_true", help="write missing files")
    mode.add_argument("--force", action="store_true", help="overwrite existing files")
    ap.add_argument("--key-len", type=int, default=4)
    ap.add_argument("--val-len", type=int, default=4)
    a = ap.parse_args(argv)
    ok = True
    for _, (path, seed, lengths, n) in SPECS.items():
        if a.force or (a.build and not path.exists()):
            build(path, seed, lengths, n, a.key_len, a.val_len)
        elif not path.exists():
            print(f"MISSING  {path.name}: run with --build")
            ok = False
        else:
            meta = read_meta(path)
            if (a.key_len, a.val_len) != (4, 4) and (meta["key_len"], meta["val_len"]) != (a.key_len, a.val_len):
                print(f"NOT CHANGED  {path.name} has key/value {meta['key_len']}/{meta['val_len']}; use --force")
                ok = False
            check(path)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
