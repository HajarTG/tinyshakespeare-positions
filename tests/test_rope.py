"""B: RoPE relative-position property, PI, NTK, test-time scaling, position schemes."""
import pytest
import torch
from model import Config, LlamaMini, rope_cos_sin, apply_rope, POS_SCHEMES

torch.manual_seed(0)


def tiny(**kw):
    base = dict(vocab_size=50, n_layers=2, d_model=64, n_heads=4, n_kv_heads=4, seq_len=32)
    base.update(kw)
    return Config(**base)


def test_rope_is_relative():
    d = 16
    q, k = torch.randn(1, 1, 1, d), torch.randn(1, 1, 1, d)

    def score(m, n):
        cm, sm = rope_cos_sin(torch.tensor([m]), d)
        cn, sn = rope_cos_sin(torch.tensor([n]), d)
        return (apply_rope(q, cm, sm) * apply_rope(k, cn, sn)).sum()

    base = score(5, 2)                                    # offset 3
    for shift in (1, 17, 300):
        assert torch.allclose(score(5 + shift, 2 + shift), base, atol=1e-4)
    assert not torch.allclose(score(6, 2), base, atol=1e-4)


def test_rope_preserves_norm():
    x = torch.randn(2, 3, 7, 16)
    c, s = rope_cos_sin(torch.arange(7), 16)
    assert torch.allclose(apply_rope(x, c, s).norm(dim=-1), x.norm(dim=-1), atol=1e-5)


def test_scale_one_is_plain_rope():
    pos = torch.arange(20)
    for scheme in ("rope_pi", "rope_ntk"):
        a = rope_cos_sin(pos, 16, scheme="rope")
        b = rope_cos_sin(pos, 16, scheme=scheme, scale=1.0)
        assert torch.allclose(a[0], b[0]) and torch.allclose(a[1], b[1])


def test_pi_maps_long_positions_into_training_range():
    c1, s1 = rope_cos_sin(torch.tensor([100.0]), 16, scheme="rope_pi", scale=4.0)
    c2, s2 = rope_cos_sin(torch.tensor([25.0]), 16, scheme="rope")
    assert torch.allclose(c1, c2, atol=1e-6) and torch.allclose(s1, s2, atol=1e-6)


def test_ntk_keeps_fastest_frequency_slows_slowest():
    p = torch.tensor([5000.0])
    cs, _ = rope_cos_sin(p, 16, scheme="rope")
    cn, _ = rope_cos_sin(p, 16, scheme="rope_ntk", scale=4.0)
    assert torch.allclose(cs[:, 0], cn[:, 0], atol=1e-6)
    assert not torch.allclose(cs[:, -1], cn[:, -1], atol=1e-3)


def test_set_position_scaling_without_retraining():
    m = LlamaMini(tiny(pos_scheme="rope")).eval()
    x = torch.randint(0, 50, (1, 64))
    with torch.no_grad():
        base = m(x)
        m.set_position_scaling("rope_pi", 2.0); pi = m(x)
        m.set_position_scaling("rope_ntk", 2.0); ntk = m(x)
    assert not torch.allclose(base, pi, atol=1e-4) and not torch.allclose(base, ntk, atol=1e-4)


@pytest.mark.parametrize("scheme", POS_SCHEMES)
def test_runs_beyond_training_length(scheme):
    m = LlamaMini(tiny(pos_scheme=scheme)).eval()
    with torch.no_grad():
        out = m(torch.randint(0, 50, (1, 96)))            # 3x the training length
    assert out.shape == (1, 96, 50) and torch.isfinite(out).all()


def test_sinusoidal_has_no_parameters_learned_has_a_table():
    a = LlamaMini(tiny(pos_scheme="sinusoidal")); b = LlamaMini(tiny(pos_scheme="learned"))
    assert b.num_params() - a.num_params() == 32 * 64     # seq_len * d_model
