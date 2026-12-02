import torch
from torch.nn import functional as F

# 只学习两个候选回答的概率。参考策略来自同一个初始模型。
logits = torch.zeros(2, requires_grad=True)
ref = logits.detach().clone().log_softmax(dim=0)
chosen, rejected = 0, 1
policy_logp = logits.log_softmax(dim=0)
margin = (policy_logp[chosen] - policy_logp[rejected]) - (ref[chosen] - ref[rejected])
dpo_loss = -F.logsigmoid(0.2 * margin)
dpo_loss.backward()
with torch.no_grad():
    logits -= 2 * logits.grad
assert logits.softmax(0)[chosen] > 0.5
print("DPO：偏好候选的概率", round(logits.softmax(0)[chosen].item(), 4))

# GRPO 的一组样本共享同一个 prompt。奖励来自独立规则。
rewards = torch.tensor([1.0, 0.0, 1.0, -1.0])
advantages = (rewards - rewards.mean()) / (rewards.std(unbiased=False) + 1e-8)
torch.testing.assert_close(advantages.mean(), torch.tensor(0.0), atol=1e-6, rtol=0)
equal = torch.ones_like(rewards)
assert ((equal - equal.mean()) / (equal.std(unbiased=False) + 1e-8)).count_nonzero() == 0
ratios = torch.tensor([1.4, 0.7, 1.0, 1.3])
objective = torch.minimum(ratios * advantages, ratios.clamp(0.8, 1.2) * advantages)
assert objective[0] < ratios[0] * advantages[0]
assert objective[1] < ratios[1] * advantages[1]
print("GRPO：组内优势", [round(x, 3) for x in advantages.tolist()])

# 让四个候选共享一组可训练的 logits，在固定样本组上演示局部更新。
group_logits = torch.zeros(4, requires_grad=True)
old_logp = group_logits.detach().log_softmax(dim=0)
optimizer = torch.optim.SGD([group_logits], lr=0.4)
for _ in range(3):
    new_logp = group_logits.log_softmax(dim=0)
    ratio = (new_logp - old_logp).exp()
    loss = -torch.minimum(ratio * advantages, ratio.clamp(0.8, 1.2) * advantages).mean()
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

probabilities = group_logits.detach().softmax(dim=0)
assert probabilities[0] > 0.25 and probabilities[3] < 0.25
print(f"GRPO 局部更新：高奖候选 {probabilities[0]:.4f}，低奖候选 {probabilities[3]:.4f}")
