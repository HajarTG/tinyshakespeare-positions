"""B: our attention matches PyTorch; GQA; cache support in attention; basic building blocks."""
import pytest
import torch
import torch.nn.functional as F

from model import Config, LlamaMini, RMSNorm, SwiGLU, causal_attention, POS_SCHEMES

torch.manual_seed(0)


def tiny(**kw):
    base = dict(vocab_size=50, n_layers=2, d_model=64, n_heads=4, n_kv_heads=4, seq_len=32)
    base.update(kw)
    return Config(**base)


def test_attention_matches_pytorch():
    q, k, v = (torch.randn(2, 4, 10, 16) for _ in range(3))
    ref = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    assert torch.allclose(causal_attention(q, k, v), ref, atol=1e-5)


def test_gqa_shapes_and_cache_size():
    m = LlamaMini(tiny(n_heads=4, n_kv_heads=2))
    _, kv = m(torch.randint(0, 50, (2, 12)), use_cache=True)
    assert kv[0][0].shape == (2, 2, 12, 16)              # only 2 KV heads are stored


def test_gqa_equals_mha_when_kv_heads_are_copies():
    g = LlamaMini(tiny(n_heads=4, n_kv_heads=2)).eval()
    f = LlamaMini(tiny(n_heads=4, n_kv_heads=4)).eval()
    sd = g.state_dict()
    for name, p in f.state_dict().items():
        if name.endswith(("wk.weight", "wv.weight")):
            p.copy_(sd[name].view(2, 16, 64).repeat_interleave(2, dim=0).reshape(64, 64))
        else:
            p.copy_(sd[name])
    x = torch.randint(0, 50, (1, 15))
    with torch.no_grad():
        assert torch.allclose(g(x), f(x), atol=1e-5)


@pytest.mark.parametrize("scheme", POS_SCHEMES)
@pytest.mark.parametrize("hk", [4, 2])
def test_past_kv_gives_same_logits(scheme, hk):
    """Attention-level support for the cache (C's test_kv_cache.py tests generation)."""
    m = LlamaMini(tiny(pos_scheme=scheme, n_kv_heads=hk)).eval()
    x = torch.randint(0, 50, (2, 24))
    with torch.no_grad():
        full = m(x)
        out, kv = m(x[:, :10], use_cache=True)
        outs = [out]
        for t in range(10, 24):
            o, kv = m(x[:, t:t + 1], past_kv=kv)
            outs.append(o)
    assert torch.allclose(full, torch.cat(outs, 1), atol=1e-4)


def test_forward_returns_logits_only_by_default():
    m = LlamaMini(tiny()).eval()
    out = m(torch.randint(0, 50, (1, 8)))
    assert torch.is_tensor(out) and out.shape == (1, 8, 50)


def test_rmsnorm_unit_rms():
    y = RMSNorm(8)(torch.randn(3, 5, 8) * 7)
    assert torch.allclose(y.pow(2).mean(-1), torch.ones(3, 5), atol=1e-3)


def test_swiglu_shape_and_hidden_size():
    f = SwiGLU(384, 4.0)
    assert f.w1.out_features == 1024 and f(torch.randn(2, 5, 384)).shape == (2, 5, 384)


def test_config_from_dict_ignores_unknown_keys():
    c = Config.from_dict({"model": {"n_layers": 3, "pos_scheme": "rope", "steps": 5000, "seeds": [0, 1]}})
    assert c.n_layers == 3 and c.pos_scheme == "rope"
