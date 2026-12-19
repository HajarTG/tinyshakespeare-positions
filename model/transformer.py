"""Pre-norm decoder block (GPT-2 style) and the full Llama-style model.

Interface agreed with A and C:
    logits = model(input_ids)                                 # (B, T, vocab_size)
    logits, kv = model(input_ids, use_cache=True)             # prefill, returns the cache
    logits, kv = model(next_ids, past_kv=kv)                  # one more step with the cache
    logits, attn = model(input_ids, return_attn=True)         # attn: list (one per layer) of (B, H, T, T)
"""
import copy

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
        cfg = copy.copy(cfg)      # each model owns its Config: rescaling one model never changes another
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

    def forward(self, input_ids, past_kv=None, use_cache=False, return_attn=False):
        """Returns logits; or (logits, new_kv) with use_cache / past_kv;
        or (logits, attn) with return_attn=True (analysis only, not combined with the cache).
        attn is a list with one detached tensor (B, n_heads, T, T) per layer."""
        if return_attn and (use_cache or past_kv is not None):
            raise ValueError("return_attn cannot be combined with the KV cache")
        B, T = input_ids.shape
        start = 0 if past_kv is None else past_kv[0][0].shape[2]
        x = self.tok_emb(input_ids)
        pos = torch.arange(start, start + T, device=input_ids.device)
        if self.cfg.pos_scheme == "learned":
            x = x + self.pos_emb(pos)
        elif self.cfg.pos_scheme == "sinusoidal":
            x = x + sinusoidal_table(pos, self.cfg.d_model).to(x.dtype)
        # rope variants: nothing is added here, the rotation happens inside attention

        if return_attn:
            for blk in self.blocks:
                blk.attn.save_attn = True
        new_kv, attn = [], None
        try:
            for i, blk in enumerate(self.blocks):
                x, kv = blk(x, start, None if past_kv is None else past_kv[i])
                new_kv.append(kv)
            if return_attn:
                attn = [blk.attn.last_attn.detach() for blk in self.blocks]
        finally:                                    # always restore the flags, even if forward fails
            if return_attn:
                for blk in self.blocks:
                    blk.attn.save_attn = False
                    blk.attn.last_attn = None
        logits = self.lm_head(self.norm(x))
        if return_attn:
            return logits, attn
        if use_cache or past_kv is not None:
            return logits, new_kv
        return logits

    def set_position_scaling(self, scheme, scale=1.0):
        """Test-time switch between rope / rope_pi / rope_ntk, no retraining.
        scale = test_length / seq_len (for example 1024 / 256 = 4)."""
        assert scheme.startswith("rope") and self.cfg.pos_scheme.startswith("rope"), \
            "only RoPE models can be rescaled"
        self.cfg.pos_scheme, self.cfg.rope_scale = scheme, scale

    def set_rope_scaling(self, mode, factor=1.0):
        """Test-time position scaling with a simple vocabulary: mode in {"none", "pi", "ntk"}.
        factor = test_length / seq_len (for example 1024 / 256 = 4).

        RoPE models : "none" restores plain RoPE (factor ignored); "pi" -> rope_pi; "ntk" -> rope_ntk.
                      factor == 1.0 is the same as "none" (plain RoPE).
        learned / sinusoidal : "none" (or factor == 1.0) is a no-op; "pi" / "ntk" with factor != 1
                      raise ValueError, because those schemes cannot be rescaled.
        """
        if mode not in ("none", "pi", "ntk"):
            raise ValueError(f"mode must be 'none', 'pi' or 'ntk', got {mode!r}")
        if factor <= 0:
            raise ValueError("factor must be > 0")
        plain = mode == "none" or factor == 1.0
        if not self.cfg.pos_scheme.startswith("rope"):
            if plain:
                return                                      # no-op on learned / sinusoidal
            raise ValueError(f"{self.cfg.pos_scheme!r} positions cannot be rescaled with {mode!r}; use a RoPE model")
        if plain:
            self.set_position_scaling("rope", 1.0)
        else:
            self.set_position_scaling("rope_" + mode, float(factor))

    def num_params(self):
        return sum(p.numel() for p in self.parameters())


Transformer = LlamaMini     # alias, in case the others import `Transformer`
