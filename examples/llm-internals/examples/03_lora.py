import torch
from torch import nn
from torch.nn import functional as F


class LoRALinear(nn.Module):
    def __init__(self, base, rank=2, alpha=4):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.a = nn.Parameter(torch.empty(rank, base.in_features))
        self.b = nn.Parameter(torch.zeros(base.out_features, rank))
        nn.init.normal_(self.a, std=0.1)
        self.scale = alpha / rank

    def forward(self, x):
        return self.base(x) + self.scale * F.linear(F.linear(x, self.a), self.b)

    def merged_weight(self):
        return self.base.weight + self.scale * (self.b @ self.a)


torch.manual_seed(7)
base = nn.Linear(8, 6)
layer = LoRALinear(base)
x = torch.randn(4, 8)
original = base.weight.detach().clone()
torch.testing.assert_close(layer(x), base(x))
optimizer = torch.optim.SGD([layer.a, layer.b], lr=0.1)
loss = F.mse_loss(layer(x), torch.zeros(4, 6))
loss.backward()
assert base.weight.grad is None and layer.b.grad.norm().item() > 0
optimizer.step()
torch.testing.assert_close(base.weight, original)
torch.testing.assert_close(layer(x), F.linear(x, layer.merged_weight(), base.bias))
assert not torch.equal(layer(x), base(x))
print(f"基座权重: {base.weight.numel()}，LoRA 可训练参数: {layer.a.numel() + layer.b.numel()}")
print("初始输出一致，更新后基座不变，适配器与合并权重的输出一致")
