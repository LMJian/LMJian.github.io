import torch
from torch.nn import functional as F

torch.manual_seed(31)
x = torch.randn(1, 6, 4)
wq, wk, wv = (torch.randn(4, 4) for _ in range(3))


def project(h):
    return tuple((h @ weight).unsqueeze(1) for weight in (wq, wk, wv))


whole = F.scaled_dot_product_attention(*project(x), is_causal=True)
q, keys, values = project(x[:, :3])
prefix = F.scaled_dot_product_attention(q, keys, values, is_causal=True)
steps = [prefix]
for i in range(3, x.shape[1]):
    q, new_k, new_v = project(x[:, i:i + 1])
    keys = torch.cat((keys, new_k), dim=-2)
    values = torch.cat((values, new_v), dim=-2)
    # 当前查询只有一条，缓存只包含当前及更早的位置。
    steps.append(F.scaled_dot_product_attention(q, keys, values))

torch.testing.assert_close(torch.cat(steps, dim=-2), whole)
assert keys.shape == values.shape == (1, 1, 6, 4)
print("缓存解码和整段因果注意力一致，KV 形状：", tuple(keys.shape))

# 非方阵 SDPA 的默认因果遮罩左上对齐，最后一个词元会只看到首个 Key。
misaligned = F.scaled_dot_product_attention(q, keys, values, is_causal=True)
error = (misaligned - whole[:, :, -1:]).abs().max().item()
assert not torch.allclose(misaligned, whole[:, :, -1:])
print(f"误用左上对齐遮罩时，最后一个词元的最大绝对误差：{error:.6f}")

# 一次送入最后两个 Query 时，用它们在原序列中的位置决定可见范围。
length = x.size(1)
chunk_q, _, _ = project(x[:, -2:])
visible = torch.arange(length)[None, :] <= torch.arange(length - 2, length)[:, None]
chunk = F.scaled_dot_product_attention(chunk_q, keys, values, attn_mask=visible)
torch.testing.assert_close(chunk, whole[:, :, -2:])
print("两个 Query 按原序列位置构造遮罩后，输出也与整段计算一致")
