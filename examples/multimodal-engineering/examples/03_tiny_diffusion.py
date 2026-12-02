import torch
from torch import nn
from torch.nn import functional as F

torch.manual_seed(17)
torch.set_num_threads(1)
steps = 60
betas = torch.linspace(0.002, 0.12, steps)
alpha = 1 - betas
abar = alpha.cumprod(0)
abar_prev = torch.cat((torch.ones(1), abar[:-1]))
variance = betas * (1 - abar_prev) / (1 - abar)
model = nn.Sequential(nn.Linear(5, 48), nn.SiLU(), nn.Linear(48, 48), nn.SiLU(), nn.Linear(48, 2))
optimizer = torch.optim.Adam(model.parameters(), lr=0.004)


def predict(x, t, condition):
    # 条件用 -1/+1 表示两组，0 表示无条件分支。
    phase = (t.float() + 1) / steps
    features = torch.column_stack((x, phase, phase.square(), condition))
    return model(features)


for _ in range(850):
    cond = (torch.randint(0, 2, (96,)) * 2 - 1).float()
    clean = torch.stack((cond * 1.3, cond * 0.4), dim=1) + torch.randn(96, 2) * 0.23
    t = torch.randint(0, steps, (96,))
    eps = torch.randn_like(clean)
    noisy = abar[t, None].sqrt() * clean + (1 - abar[t, None]).sqrt() * eps
    shown = cond.masked_fill(torch.rand(96) < 0.15, 0)
    loss = F.mse_loss(predict(noisy, t, shown), eps)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()


@torch.no_grad()
def sample(label, guidance=1.8):
    # 每次调用重放同一套初始噪声和反向噪声，便于只比较条件的影响。
    rng = torch.Generator().manual_seed(29)
    x = torch.randn(160, 2, generator=rng)
    condition = torch.full((160,), float(label))
    for i in reversed(range(steps)):
        t = torch.full((160,), i, dtype=torch.long)
        uncond = predict(x, t, torch.zeros_like(condition))
        cond = predict(x, t, condition)
        guided = uncond + guidance * (cond - uncond)
        mean = (x - betas[i] / (1 - abar[i]).sqrt() * guided) / alpha[i].sqrt()
        x = mean if i == 0 else mean + variance[i].sqrt() * torch.randn(x.shape, generator=rng)
    return x


negative, positive = sample(-1), sample(1)
left, right = negative[:, 0].mean().item(), positive[:, 0].mean().item()
assert left < -0.45 and right > 0.45
print(f"两组采样点的第一维均值：{left:.2f}, {right:.2f}")

unconditional = sample(-1, guidance=0.0)
torch.testing.assert_close(unconditional, sample(1, guidance=0.0), rtol=0, atol=0)
print("关闭条件指引时，两种标签的采样点逐点一致")
