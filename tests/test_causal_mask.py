"""B: future tokens never change earlier outputs (all five position schemes)."""
import pytest
import torch
from model import Config, LlamaMini, POS_SCHEMES


@pytest.mark.parametrize("scheme", POS_SCHEMES)
def test_future_does_not_change_past(scheme):
    torch.manual_seed(0)
    m = LlamaMini(Config(vocab_size=50, n_layers=2, d_model=64, n_heads=4, n_kv_heads=4,
                         seq_len=32, pos_scheme=scheme)).eval()
    a = torch.randint(0, 50, (1, 20))
    b = a.clone()
    b[:, 10:] = torch.randint(0, 50, (1, 10))            # change only tokens 10..19
    with torch.no_grad():
        la, lb = m(a), m(b)
    assert torch.allclose(la[:, :10], lb[:, :10], atol=1e-5)
    assert not torch.allclose(la[:, 10:], lb[:, 10:], atol=1e-5)
