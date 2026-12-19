"""Prints the numbers quoted in report/sections/B_model.tex.  Run: python tests/report_numbers.py"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch, torch.nn.functional as F
from model import Config, LlamaMini, causal_attention, POS_SCHEMES

torch.manual_seed(0)
q, k, v = (torch.randn(2, 4, 10, 16) for _ in range(3))
print("attn max|diff| vs PyTorch:", (causal_attention(q, k, v) - F.scaled_dot_product_attention(q, k, v, is_causal=True)).abs().max().item())
m = LlamaMini(Config(vocab_size=50, n_layers=2, d_model=64, n_heads=4, n_kv_heads=2, seq_len=32)).eval()
x = torch.randint(0, 50, (2, 24))
with torch.no_grad():
    full = m(x); o, kv = m(x[:, :10], use_cache=True); outs = [o]
    for t in range(10, 24):
        o, kv = m(x[:, t:t + 1], past_kv=kv); outs.append(o)
print("KV cache max|diff|:", (full - torch.cat(outs, 1)).abs().max().item())
for hk in (6, 3, 2, 1):
    mm = LlamaMini(Config(n_kv_heads=hk))
    _, kv = mm(torch.randint(0, Config().vocab_size, (1, 256)), use_cache=True)
    mb = sum(a.numel() + b.numel() for a, b in kv) * 4 / 1e6
    print(f"n_kv_heads={hk}: params={mm.num_params()/1e6:.2f}M  cache(256 tok, fp32)={mb:.1f} MB")
for s in POS_SCHEMES:
    print(s, "params", round(LlamaMini(Config(pos_scheme=s)).num_params() / 1e6, 3), "M")
