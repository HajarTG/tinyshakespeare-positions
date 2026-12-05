"""RMSNorm (Zhang & Sennrich 2019) and SwiGLU feed-forward (Shazeer 2020)."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    """x / rms(x) * weight : LayerNorm without mean subtraction and without bias."""

    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        x32 = x.float()
        out = x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + self.eps)
        return out.type_as(x) * self.weight


class SwiGLU(nn.Module):
    """w2( silu(w1 x) * w3 x ). Hidden size is 2/3 of the usual 4d so the parameter
    count stays equal to a classic two-matrix feed-forward block."""

    def __init__(self, d_model, ffn_mult=4.0):
        super().__init__()
        hidden = int(2 * ffn_mult * d_model / 3)
        hidden = 8 * ((hidden + 7) // 8)              # round up to a multiple of 8
        self.w1 = nn.Linear(d_model, hidden, bias=False)   # gate branch
        self.w3 = nn.Linear(d_model, hidden, bias=False)   # value branch
        self.w2 = nn.Linear(hidden, d_model, bias=False)   # projection back

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))
