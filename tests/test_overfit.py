"""B: a tiny batch can be memorised -> the whole model can learn (gradients flow everywhere)."""
import pytest
import torch
import torch.nn.functional as F
from model import Config, LlamaMini


@pytest.mark.parametrize("scheme,hk", [("rope", 4), ("learned", 2)])
def test_overfit_tiny_batch(scheme, hk):
    torch.manual_seed(0)
    m = LlamaMini(Config(vocab_size=50, n_layers=2, d_model=64, n_heads=4, n_kv_heads=hk,
                         seq_len=32, pos_scheme=scheme))
    x = torch.randint(0, 50, (4, 16))
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
    for _ in range(200):
        loss = F.cross_entropy(m(x[:, :-1]).reshape(-1, 50), x[:, 1:].reshape(-1))
        opt.zero_grad(); loss.backward(); opt.step()
    assert loss.item() < 0.1, loss.item()
