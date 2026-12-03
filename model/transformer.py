"""Pre-norm decoder block (GPT-2 style) and the full Llama-style model.

Interface agreed with A and C:
    logits = model(input_ids)                                 # (B, T, vocab_size)
    logits, kv = model(input_ids, use_cache=True)             # prefill, returns the cache
    logits, kv = model(next_ids, past_kv=kv)                  # one more step with the cache
"""
import torch
import torch.nn as nn

from .config import Config
from .layers import RMSNorm, SwiGLU
from .attention import Attention
from .positions import LearnedPositions, sinusoidal_table


class Block(nn.Module):
    """x + Attn(Norm(x)), then x + FFN(Norm(x))."""

    def __init__(self, cfg: Config):
        super().__init__()
        self.attn_norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.attn = Attention(cfg)
        self.ffn_norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.ffn = SwiGLU(cfg.d_model, cfg.ffn_mult)

    def forward(self, x, start_pos=0, past_kv=None):
        a, new_kv = self.attn(self.attn_norm(x), start_pos, past_kv)
        x = x + a
        return x + self.ffn(self.ffn_norm(x)), new_kv


class LlamaMini(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos_emb = LearnedPositions(cfg.seq_len, cfg.d_model) if cfg.pos_scheme == "learned" else None
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layers))
        self.norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        if cfg.tie_weights:
            self.lm_head.weight = self.tok_emb.weight
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def forward(self, input_ids, past_kv=None, use_cache=False):
        B, T = input_ids.shape
        start = 0 if past_kv is None else past_kv[0][0].shape[2]
        x = self.tok_emb(input_ids)
        pos = torch.arange(start, start + T, device=input_ids.device)
        if self.cfg.pos_scheme == "learned":
            x = x + self.pos_emb(pos)
        elif self.cfg.pos_scheme == "sinusoidal":
            x = x + sinusoidal_table(pos, self.cfg.d_model).to(x.dtype)
        # rope variants: nothing is added here, the rotation happens inside attention

        new_kv = []
        for i, blk in enumerate(self.blocks):
            x, kv = blk(x, start, None if past_kv is None else past_kv[i])
            new_kv.append(kv)
        logits = self.lm_head(self.norm(x))
        if use_cache or past_kv is not None:
            return logits, new_kv
        return logits

    def set_position_scaling(self, scheme, scale=1.0):
        """Test-time switch between rope / rope_pi / rope_ntk, no retraining.
        scale = test_length / seq_len (for example 1024 / 256 = 4)."""
        assert scheme.startswith("rope") and self.cfg.pos_scheme.startswith("rope"), \
            "only RoPE models can be rescaled"
        self.cfg.pos_scheme, self.cfg.rope_scale = scheme, scale

    def num_params(self):
        return sum(p.numel() for p in self.parameters())


Transformer = LlamaMini     # alias, in case the others import `Transformer`
