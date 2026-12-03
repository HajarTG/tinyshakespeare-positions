"""Causal multi-head attention (Vaswani 2017) with grouped-query attention (Ainslie 2023).
Supports a KV cache through `past_kv`; the generation loop itself lives in kv_cache.py (C)."""
import math
import torch
import torch.nn as nn

from .config import Config
from .positions import rope_cos_sin, apply_rope


def causal_attention(q, k, v, return_weights=False):
    """softmax(q k^T / sqrt(d) + mask) v, written by hand.

    q: (B, H, T, d)    k, v: (B, H, S, d)    with S >= T.
    Query i (among the T new tokens) sits at absolute position S-T+i and may see keys
    j <= S-T+i. With S == T this is the usual triangular mask; with a cache (T=1) the
    single query sees every key.
    """
    T, S = q.shape[-2], k.shape[-2]
    scores = q @ k.transpose(-2, -1) / math.sqrt(q.shape[-1])
    i = torch.arange(T, device=q.device)[:, None] + (S - T)
    j = torch.arange(S, device=q.device)[None, :]
    scores = scores.masked_fill(j > i, float("-inf"))
    w = torch.softmax(scores.float(), dim=-1).type_as(q)
    out = w @ v
    return (out, w) if return_weights else out


class Attention(nn.Module):
    """n_heads query heads, n_kv_heads key/value heads (n_kv_heads == n_heads is plain MHA)."""

    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.h, self.hk = cfg.n_heads, cfg.n_kv_heads
        self.d = cfg.d_model // cfg.n_heads
        self.wq = nn.Linear(cfg.d_model, self.h * self.d, bias=False)
        self.wk = nn.Linear(cfg.d_model, self.hk * self.d, bias=False)
        self.wv = nn.Linear(cfg.d_model, self.hk * self.d, bias=False)
        self.wo = nn.Linear(self.h * self.d, cfg.d_model, bias=False)
        self.save_attn = False        # True -> keep the weights in self.last_attn (for A's maps)
        self.last_attn = None

    def forward(self, x, start_pos=0, past_kv=None):
        B, T, _ = x.shape
        q = self.wq(x).view(B, T, self.h, self.d).transpose(1, 2)
        k = self.wk(x).view(B, T, self.hk, self.d).transpose(1, 2)
        v = self.wv(x).view(B, T, self.hk, self.d).transpose(1, 2)

        if self.cfg.pos_scheme.startswith("rope"):
            pos = torch.arange(start_pos, start_pos + T, device=x.device)
            cos, sin = rope_cos_sin(pos, self.d, self.cfg.rope_base,
                                    self.cfg.pos_scheme, self.cfg.rope_scale)
            q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)   # keys are cached already rotated

        if past_kv is not None:
            k = torch.cat([past_kv[0], k], dim=2)
            v = torch.cat([past_kv[1], v], dim=2)
        new_kv = (k, v)                                   # only n_kv_heads heads are stored

        rep = self.h // self.hk                           # GQA: share each KV head among `rep` query heads
        if rep > 1:
            k, v = k.repeat_interleave(rep, dim=1), v.repeat_interleave(rep, dim=1)

        if self.save_attn:
            out, self.last_attn = causal_attention(q, k, v, return_weights=True)
        else:
            out = causal_attention(q, k, v)
        out = out.transpose(1, 2).reshape(B, T, self.h * self.d)
        return self.wo(out), new_kv
