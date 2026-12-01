import math

import torch


def rotate(x, positions):
    # 每个头只有一个二维平面，RoPE 的频率取 1。
    c, s = positions.cos(), positions.sin()
    u, v = x.unbind(dim=-1)
    return torch.stack((c * u - s * v, s * u + c * v), dim=-1)


def project(x, w, heads):
    batch, tokens, _ = x.shape
    return (x @ w).reshape(batch, tokens, heads, 2).transpose(1, 2)


def attention(q, k, v, causal=False):
    # 只在计算时展开共享的 K/V。缓存中仍然保留两个头。
    copies = q.shape[1] // k.shape[1]
    k = k.repeat_interleave(copies, dim=1)
    v = v.repeat_interleave(copies, dim=1)
    score = q @ k.transpose(-1, -2) / math.sqrt(q.shape[-1])
    if causal:
        future = torch.ones(score.shape[-2:], dtype=torch.bool).triu(1)
        score = score.masked_fill(future, -torch.inf)
    return score.softmax(dim=-1) @ v


torch.manual_seed(7)
q0, k0 = torch.randn(2), torch.randn(2)
m, n = torch.tensor(2.0), torch.tensor(5.0)
torch.testing.assert_close(rotate(q0, m) @ rotate(k0, n), q0 @ rotate(k0, n - m))

x = torch.randn(1, 5, 8)
positions = torch.arange(x.shape[1], dtype=x.dtype)
wq, wk, wv = (torch.randn(8, width) / math.sqrt(8) for width in (8, 4, 4))


def qkv(tokens, token_positions):
    q = rotate(project(tokens, wq, heads=4), token_positions)
    k = rotate(project(tokens, wk, heads=2), token_positions)
    v = project(tokens, wv, heads=2)
    return q, k, v


# 整段计算作为对照。维度为 [batch, heads, tokens, head_dim]。
whole = attention(*qkv(x, positions), causal=True)
prefix = 3
prefix_q, cache_k, cache_v = qkv(x[:, :prefix], positions[:prefix])
torch.testing.assert_close(attention(prefix_q, cache_k, cache_v, causal=True), whole[:, :, :prefix])

steps = []
for i in range(prefix, x.shape[1]):
    # 只投影新词元，位置沿此前序列递增。
    q, k, v = qkv(x[:, i:i + 1], positions[i:i + 1])
    cache_k = torch.cat((cache_k, k), dim=-2)
    cache_v = torch.cat((cache_v, v), dim=-2)
    steps.append(attention(q, cache_k, cache_v))

torch.testing.assert_close(torch.cat(steps, dim=-2), whole[:, :, prefix:])
assert cache_k.shape == cache_v.shape == (1, 2, 5, 2)
print("RoPE 相对位置等式成立")
print("Prefill 加逐词元 Decode 与整段因果注意力一致")
print("GQA 输出形状:", tuple(whole.shape), "KV 缓存形状:", tuple(cache_k.shape))
