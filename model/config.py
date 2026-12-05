"""Model configuration shared by A, B and C.

Keys agreed in the README: pos_scheme, n_layers, d_model, n_heads, n_kv_heads, seq_len, seeds.
`seeds` is a training concern (C), so it is not stored here; unknown keys are ignored
by Config.from_dict so the whole configs/default.yaml can be passed in.
"""
from dataclasses import dataclass, fields

POS_SCHEMES = ("learned", "sinusoidal", "rope", "rope_pi", "rope_ntk")


@dataclass
class Config:
    # --- size (6 layers, d=384 -> about 10.6M parameters with a character vocabulary) ---
    vocab_size: int = 65          # must match the tokenizer (A)
    n_layers: int = 6
    d_model: int = 384
    n_heads: int = 6              # head_dim = d_model / n_heads = 64
    n_kv_heads: int = 6           # == n_heads -> plain MHA ; < n_heads -> GQA
    ffn_mult: float = 4.0         # SwiGLU hidden size = 2/3 * ffn_mult * d_model
    # --- positions ---
    seq_len: int = 256            # TRAINING length (learned table size, reference for PI / NTK)
    pos_scheme: str = "rope"      # one of POS_SCHEMES
    rope_base: float = 10000.0
    rope_scale: float = 1.0       # = test_length / seq_len, used by rope_pi and rope_ntk
    # --- misc ---
    norm_eps: float = 1e-5
    tie_weights: bool = True

    def __post_init__(self):
        assert self.pos_scheme in POS_SCHEMES, f"pos_scheme must be one of {POS_SCHEMES}"
        assert self.d_model % self.n_heads == 0, "d_model must be divisible by n_heads"
        assert self.n_heads % self.n_kv_heads == 0, "n_heads must be divisible by n_kv_heads"
        assert (self.d_model // self.n_heads) % 2 == 0, "RoPE needs an even head size"

    @classmethod
    def from_dict(cls, d):
        """Build a Config from a dict (for example the parsed configs/default.yaml).
        Looks inside d["model"] if that key exists, and ignores keys it does not know."""
        d = d.get("model", d)
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in names})
