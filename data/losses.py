"""Loss helper for mixed language-modeling and KV retrieval batches.

LM rows score ~256 tokens while KV rows score only 4 answer tokens, so we compute
group means separately before combining: loss = lm_loss + kv_weight * kv_loss.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def mixed_loss(logits: torch.Tensor, y: torch.Tensor, mask: torch.Tensor, is_kv: torch.Tensor,
               kv_weight: float = 1.0):
    """Compute weighted LM + KV cross-entropy loss and detached component metrics."""
    B, T, V = logits.shape
    ce = F.cross_entropy(logits.reshape(-1, V).float(), y.reshape(-1), reduction="none").view(B, T)
    zero = ce.new_zeros(())

    def group_mean(rows: torch.Tensor):
        if not bool(rows.any()):
            return zero
        m = mask[rows]
        return (ce[rows] * m).sum() / m.sum().clamp(min=1.0)

    lm = group_mean(~is_kv)
    kv = group_mean(is_kv)
    return lm + kv_weight * kv, {"lm_loss": lm.detach(), "kv_loss": kv.detach()}
