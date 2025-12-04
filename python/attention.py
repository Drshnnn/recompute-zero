import math
import torch

def naive_attention_single(Q, K, V, causal=True):
    T, D = Q.shape
    scores = Q @ K.T / math.sqrt(D)
    if causal:
        mask = torch.triu(torch.ones_like(scores), 1)
        scores = scores.masked_fill(mask.bool(), float('-inf'))
    probs = torch.softmax(scores, dim=-1)
    return probs @ V


def streaming_attention_single_query(q, K, V, q_index, tile_size=128, causal=True):
    T, D = K.shape
    Dv = V.shape[1]

    m_i = torch.tensor(float('-inf'), device=q.device, dtype=q.dtype)
    l_i = torch.tensor(0.0, device=q.device, dtype=q.dtype)
    acc_i = torch.zeros(Dv, device=q.device, dtype=q.dtype)

    for block_start in range(0, T, tile_size):
        block_end = min(T, block_start+tile_size)
        K_block = K[block_start:block_end]
        V_block = V[block_start:block_end]

        scores_block = (K_block @ q) / math.sqrt(D)

        if causal:
            positions = torch.arange(block_start, block_end, device=q.device)
            invalid = positions > q_index
            scores_block = scores_block.masked_fill(invalid, float('-inf'))

        if torch.all(torch.isinf(scores_block)):
            continue

        m_block = torch.max(scores_block)
        m_new = torch.maximum(m_i, m_block)

        if torch.isinf(m_i) and m_i < 0: 
            exp_block = torch.exp(scores_block - m_new)
            l_i = exp_block.sum()
            acc_i = (exp_block.unsqueeze(1)*V_block).sum(0)
        else:
            l_i = l_i * torch.exp(m_i - m_new)
            acc_i = acc_i * torch.exp(m_i - m_new)

            exp_block = torch.exp(scores_block - m_new)
            l_i = l_i + exp_block.sum()
            acc_i = acc_i + (exp_block.unsqueeze(1)*V_block).sum(0)

        m_i = m_new

    return acc_i / l_i


def tiled_attention_single(Q, K, V, tile_size=128, causal=True):
    T, D = Q.shape
    Dv = V.shape[1]
    out = torch.empty(T, Dv, device=Q.device, dtype=Q.dtype)
    for i in range(T):
        out[i] = streaming_attention_single_query(Q[i], K, V, i, tile_size, causal)
    return out
