"""B: API used by A and C: load_model, set_rope_scaling, return_attn, config default."""
import pytest
import torch

from model import Config, LlamaMini, load_model, save_checkpoint, checkpoint_path

torch.manual_seed(0)


def tiny(**kw):
    base = dict(vocab_size=50, n_layers=2, d_model=64, n_heads=4, n_kv_heads=2, seq_len=32)
    base.update(kw)
    return Config(**base)


def test_vocab_size_default_matches_shared_tokenizer():
    assert Config().vocab_size == 70                      # 65 characters + 5 special tokens


# ------------------------------------------------------------------ load_model
def test_checkpoint_path():
    assert checkpoint_path("rope", 2, root="ckpt").replace("\\", "/") == "ckpt/rope_seed2.pt"


@pytest.mark.parametrize("scheme", ["learned", "rope"])
def test_load_model_roundtrip(tmp_path, scheme):
    m = LlamaMini(tiny(pos_scheme=scheme)).eval()
    path = str(tmp_path / f"{scheme}_seed0.pt")
    save_checkpoint(m, path, step=123)                     # extra keys are allowed
    m2 = load_model(path, "cpu")
    x = torch.randint(0, 50, (2, 20))
    assert not m2.training                                  # eval mode
    assert m2.cfg.pos_scheme == scheme and m2.cfg.n_kv_heads == 2 and m2.cfg.vocab_size == 50
    with torch.no_grad():
        assert torch.allclose(m(x), m2(x))


def test_load_model_accepts_other_key_names_and_compile_prefix(tmp_path):
    m = LlamaMini(tiny()).eval()
    import dataclasses
    state = {"_orig_mod." + k: v for k, v in m.state_dict().items()}
    path = str(tmp_path / "x.pt")
    torch.save({"cfg": dataclasses.asdict(m.cfg), "state_dict": state}, path)
    m2 = load_model(path)
    x = torch.randint(0, 50, (1, 10))
    with torch.no_grad():
        assert torch.allclose(m(x), m2(x))


def test_load_model_accepts_config_object(tmp_path):
    m = LlamaMini(tiny()).eval()
    path = str(tmp_path / "x.pt")
    torch.save({"config": m.cfg, "model_state": m.state_dict()}, path)
    assert load_model(path).cfg.n_layers == 2


def test_load_model_bad_keys(tmp_path):
    path = str(tmp_path / "bad.pt")
    torch.save({"weights": {}}, path)
    with pytest.raises(KeyError):
        load_model(path)


# ------------------------------------------------------------ set_rope_scaling
def test_rope_scaling_none_restores_plain_rope():
    m = LlamaMini(tiny(pos_scheme="rope")).eval()
    x = torch.randint(0, 50, (1, 64))
    with torch.no_grad():
        base = m(x)
        m.set_rope_scaling("ntk", 4.0); scaled = m(x)
        m.set_rope_scaling("none", 1.0); back = m(x)
    assert not torch.allclose(base, scaled, atol=1e-4)
    assert torch.allclose(base, back) and m.cfg.pos_scheme == "rope" and m.cfg.rope_scale == 1.0


def test_factor_one_matches_none():
    m = LlamaMini(tiny(pos_scheme="rope")).eval()
    x = torch.randint(0, 50, (1, 40))
    with torch.no_grad():
        m.set_rope_scaling("none", 1.0); none = m(x)
        for mode in ("pi", "ntk"):
            m.set_rope_scaling(mode, 1.0)
            assert m.cfg.pos_scheme == "rope" and torch.allclose(m(x), none)


@pytest.mark.parametrize("mode", ["pi", "ntk"])
def test_set_rope_scaling_matches_scheme_names(mode):
    m = LlamaMini(tiny(pos_scheme="rope"))
    m.set_rope_scaling(mode, 4.0)
    assert m.cfg.pos_scheme == "rope_" + mode and m.cfg.rope_scale == 4.0


@pytest.mark.parametrize("scheme", ["learned", "sinusoidal"])
def test_scaling_none_is_noop_on_absolute_positions(scheme):
    m = LlamaMini(tiny(pos_scheme=scheme)).eval()
    x = torch.randint(0, 50, (1, 20))
    with torch.no_grad():
        before = m(x)
        m.set_rope_scaling("none", 1.0)
        m.set_rope_scaling("pi", 1.0)                      # factor 1.0 == none
        assert torch.allclose(before, m(x)) and m.cfg.pos_scheme == scheme
    with pytest.raises(ValueError):
        m.set_rope_scaling("ntk", 4.0)


def test_set_rope_scaling_rejects_bad_arguments():
    m = LlamaMini(tiny(pos_scheme="rope"))
    with pytest.raises(ValueError):
        m.set_rope_scaling("linear", 2.0)
    with pytest.raises(ValueError):
        m.set_rope_scaling("pi", 0)


def test_models_do_not_share_scaling_state():
    cfg = tiny(pos_scheme="rope")
    a, b = LlamaMini(cfg), LlamaMini(cfg)
    a.set_rope_scaling("pi", 4.0)
    assert b.cfg.pos_scheme == "rope" and cfg.pos_scheme == "rope"


# ----------------------------------------------------------------- return_attn
@pytest.mark.parametrize("scheme", ["learned", "rope", "rope_ntk"])
def test_return_attn(scheme):
    m = LlamaMini(tiny(pos_scheme=scheme)).eval()           # GQA: 4 heads, 2 kv heads
    x = torch.randint(0, 50, (3, 12))
    with torch.no_grad():
        plain = m(x)
        logits, attn = m(x, return_attn=True)
    assert torch.allclose(plain, logits)
    assert len(attn) == 2 and all(a.shape == (3, 4, 12, 12) for a in attn)   # (B, n_heads, T, T)
    for a in attn:
        assert torch.allclose(a.sum(-1), torch.ones(3, 4, 12), atol=1e-5)    # rows are distributions
        assert torch.all(a.triu(1) == 0)                                     # causal: nothing on the future
    for blk in m.blocks:                                    # flags reset
        assert blk.attn.save_attn is False and blk.attn.last_attn is None


def test_return_attn_not_with_cache():
    m = LlamaMini(tiny()).eval()
    with pytest.raises(ValueError):
        m(torch.randint(0, 50, (1, 5)), return_attn=True, use_cache=True)
