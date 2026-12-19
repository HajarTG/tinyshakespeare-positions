"""Save and load checkpoints so that A, B and C use the same keys.

Checkpoint file (one per run): ckpt/{scheme}_seed{k}.pt, a dict with
    "config"      : dataclasses.asdict(cfg)   (a Config object is also accepted)
    "model_state" : model.state_dict()
Extra keys (optimizer, step, losses, ...) are allowed and ignored by load_model.
"""
import dataclasses
import os

import torch

from .config import Config
from .transformer import LlamaMini

_CONFIG_KEYS = ("config", "cfg", "model_config")
_WEIGHT_KEYS = ("model_state", "model", "state_dict", "model_state_dict")


def checkpoint_path(scheme, seed, root="ckpt"):
    """ckpt/{scheme}_seed{k}.pt"""
    return os.path.join(root, f"{scheme}_seed{seed}.pt")


def save_checkpoint(model, path, **extra):
    """Used by the training loop (C). Extra keyword arguments are stored next to the model."""
    d = os.path.dirname(path)
    if d:
        os.makedirs(d, exist_ok=True)
    torch.save({"config": dataclasses.asdict(model.cfg), "model_state": model.state_dict(), **extra}, path)


def load_model(path, device="cpu"):
    """Rebuild the model from the config stored in the checkpoint, load the weights,
    move it to `device` and put it in eval mode."""
    if hasattr(torch.serialization, "add_safe_globals"):
        torch.serialization.add_safe_globals([Config])      # lets weights_only loading accept a Config object
    ckpt = torch.load(path, map_location=device, weights_only=True)

    cfg_key = next((k for k in _CONFIG_KEYS if k in ckpt), None)
    w_key = next((k for k in _WEIGHT_KEYS if k in ckpt), None)
    if cfg_key is None or w_key is None:
        raise KeyError(f"{path}: expected keys 'config' and 'model_state', found {sorted(ckpt)}")
    cfg = ckpt[cfg_key]
    cfg = cfg if isinstance(cfg, Config) else Config.from_dict(dict(cfg))

    state = {k.replace("_orig_mod.", "").removeprefix("module."): v for k, v in ckpt[w_key].items()}
    model = LlamaMini(cfg)
    model.load_state_dict(state)
    return model.to(device).eval()
