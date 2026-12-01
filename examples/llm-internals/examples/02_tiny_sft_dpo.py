from copy import deepcopy

import torch
from torch.nn import functional as F
from transformers import Qwen3Config, Qwen3ForCausalLM

torch.manual_seed(7)
torch.set_num_threads(1)
model = Qwen3ForCausalLM(Qwen3Config(
    vocab_size=32, hidden_size=32, intermediate_size=64,
    num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2,
    head_dim=8, max_position_embeddings=64,
    pad_token_id=0, bos_token_id=1, eos_token_id=2,
))
optim = torch.optim.AdamW(model.parameters(), lr=0.003)
prompt = [1, 3, 4]
chosen = [6, 7, 2]
rejected = [8, 2]


def completion(ids, padding=0):
    tokens = torch.tensor([prompt + ids + [0] * padding])
    mask = tokens.ne(0)
    labels = tokens.clone()
    labels[:, :len(prompt)] = -100
    labels[~mask] = -100
    if not labels[:, 1:].ne(-100).any():
        raise ValueError("回答必须至少有一个受监督的词元")
    return tokens, mask, labels


x, mask, labels = completion(chosen, padding=2)
out = model(input_ids=x, attention_mask=mask, labels=labels)
manual = F.cross_entropy(
    out.logits[:, :-1].reshape(-1, 32), labels[:, 1:].reshape(-1), ignore_index=-100,
)
torch.testing.assert_close(out.loss, manual)
out.loss.backward()
optim.step()
print(f"SFT loss: {out.loss.item():.4f}")

reference = deepcopy(model).eval().requires_grad_(False)
optim = torch.optim.AdamW(model.parameters(), lr=0.003)
optim.zero_grad()


def answer_logprob(lm, answer):
    x, mask, labels = completion(answer)
    logp = lm(input_ids=x, attention_mask=mask).logits[:, :-1].log_softmax(-1)
    valid = labels[:, 1:].ne(-100)
    targets = labels[:, 1:].masked_fill(~valid, 0)
    selected = logp.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    return selected[valid].sum()


def gap(lm):
    return answer_logprob(lm, chosen) - answer_logprob(lm, rejected)


with torch.no_grad():
    fixed_gap = gap(reference)
delta = gap(model) - fixed_gap
torch.testing.assert_close(delta, torch.tensor(0.0))
loss = -F.logsigmoid(0.1 * delta)
loss.backward()
optim.step()
with torch.no_grad():
    updated = (gap(model) - fixed_gap).item()
assert updated > 0
print(f"DPO loss: {loss.item():.4f}; 相对参考的偏好间距: 0 -> {updated:.4f}")
