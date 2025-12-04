import torch
from python.attention import (
    naive_attention_single,
    tiled_attention_single,
)

def test_single_head_correctness():
    torch.manual_seed(0)
    T, D, Dv = 64, 32, 32
    Q = torch.randn(T, D)
    K = torch.randn(T, D)
    V = torch.randn(T, Dv)

    out_naive = naive_attention_single(Q, K, V, causal=True)
    out_tiled = tiled_attention_single(Q, K, V, tile_size=16, causal=True)

    diff = (out_naive - out_tiled).abs().max().item()
    print("Difference:", diff)
    assert diff < 1e-4
