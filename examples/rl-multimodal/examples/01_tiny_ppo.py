import math

import torch
from torch import nn
from torch.distributions import Categorical

torch.manual_seed(7)
torch.set_num_threads(1)
gamma, lam = 0.95, 0.95
clip = 0.2
actor = nn.Parameter(torch.zeros(2, 2))
critic = nn.Parameter(torch.zeros(2))
optimizer = torch.optim.Adam([actor, critic], lr=0.075)


def step(state, action):
    if state == 0 and action == 1:  # 请求补充证据，再处理
        return 1, -0.05, False
    if state == 0:
        return 0, 0.2, True         # 只给通用答复
    return 1, (1.0 if action == 0 else -0.6), True


def gae_step(reward, value, next_value, next_advantage, *, terminated, truncated=False):
    bootstrap = 0.0 if terminated else next_value
    carry = 0.0 if terminated or truncated else next_advantage
    return reward + gamma * bootstrap - value + gamma * lam * carry


@torch.no_grad()
def collect(episodes):
    states, actions, old_logp, advantages, targets = [], [], [], [], []
    for _ in range(episodes):
        path = []
        state = 0
        done = False
        while not done:
            policy = Categorical(logits=actor[state])
            action = policy.sample()
            following, reward, done = step(state, action.item())
            path.append((state, action, policy.log_prob(action), reward, following, done))
            state = following
        gae = 0.0
        for state, action, logp, reward, following, terminal in reversed(path):
            gae = gae_step(reward, critic[state], critic[following], gae, terminated=terminal)
            states.append(state)
            actions.append(action)
            old_logp.append(logp)
            advantages.append(gae)
            targets.append(gae + critic[state])
    return torch.tensor(states), torch.stack(actions), torch.stack(old_logp), torch.stack(advantages), torch.stack(targets)


def expected_return():
    p_ask = actor[0].softmax(0)[1]
    p_route = actor[1].softmax(0)[0]
    return ((1 - p_ask) * 0.2 + p_ask * (-0.05 + gamma * (p_route - 0.6 * (1 - p_route)))).item()


before = expected_return()
for _ in range(50):
    states, actions, old_logp, advantages, targets = collect(64)
    for _ in range(3):
        new_logp = Categorical(logits=actor[states]).log_prob(actions)
        ratio = (new_logp - old_logp).exp()
        clipped = ratio.clamp(1 - clip, 1 + clip)
        policy_loss = -torch.minimum(ratio * advantages, clipped * advantages).mean()
        value_loss = (critic[states] - targets).square().mean()
        optimizer.zero_grad()
        (policy_loss + 0.5 * value_loss).backward()
        optimizer.step()

after = expected_return()
assert abs((-0.05 + gamma) - 0.90) < 1e-6
assert after > 0.8 and after > before
print(f"折扣期望收益：{before:.3f} -> {after:.3f}，理论最优为 0.900")

# 模拟一次边界。如果是截断，next_value 取自 reset 前的最后一个观测。
terminated = gae_step(0.2, 0.4, 0.8, 9.0, terminated=True)
truncated = gae_step(0.2, 0.4, 0.8, 9.0, terminated=False, truncated=True)
continued = gae_step(0.2, 0.4, 0.8, 9.0, terminated=False)
assert math.isclose(terminated, -0.2)
assert math.isclose(truncated, 0.56)
assert math.isclose(continued, 8.6825)
print(f"边界处的优势：终止 {terminated:.2f}，截断 {truncated:.2f}")
