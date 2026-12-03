"""Position schemes: learned, sinusoidal (Vaswani 2017), RoPE (Su 2021),
RoPE + position interpolation (Chen 2023), RoPE + NTK-aware scaling (bloc97 2023)."""
import math
import torch
import torch.nn as nn


class LearnedPositions(nn.Module):
    """Table of seq_len trainable vectors, added to the token embeddings.
    Beyond seq_len there is no row: we CLAMP to the last row (documented choice)."""

    def __init__(self, seq_len, d_model):
        super().__init__()
        self.seq_len = seq_len
        self.emb = nn.Embedding(seq_len, d_model)

    def forward(self, positions):
        return self.emb(positions.clamp(max=self.seq_len - 1))


def sinusoidal_table(positions, dim):
    """Fixed sin/cos embeddings, computable for any length (no parameters)."""
    pos = positions.float()[:, None]
    div = torch.exp(torch.arange(0, dim, 2, device=positions.device).float() * (-math.log(10000.0) / dim))
    pe = torch.zeros(len(positions), dim, device=positions.device)
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)
    return pe


def rope_cos_sin(positions, head_dim, base=10000.0, scheme="rope", scale=1.0):
    """cos/sin tables of shape (len(positions), head_dim/2) for absolute `positions`.

    "rope"     : angle = m * theta_i, theta_i = base^(-2i/d)
    "rope_pi"  : positions divided by `scale` (position interpolation)
    "rope_ntk" : base enlarged to base * scale^(d/(d-2)), positions unchanged
    `scale` = test_length / training_length.
    """
    pos = positions.float()
    if scheme == "rope_pi":
        pos = pos / scale
    elif scheme == "rope_ntk":
        base = base * scale ** (head_dim / (head_dim - 2))
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, device=positions.device).float() / head_dim))
    angles = pos[:, None] * inv_freq[None, :]
    return angles.cos(), angles.sin()


def apply_rope(x, cos, sin):
    """Rotate the pairs (x_i, x_{i+d/2}) by the angle of their position.
    x: (B, H, T, head_dim); cos, sin: (T, head_dim/2)."""
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    cos, sin = cos.to(x.dtype), sin.to(x.dtype)
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
