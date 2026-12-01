"""用字符二元统计模型演示采样循环。仅依赖 Python 标准库。"""
from collections import Counter, defaultdict
from random import Random

EOS = "<EOS>"
counts = defaultdict(Counter)
for text in ("订单已发货", "订单已发货", "订单已签收", "订单已取消"):
    for current, following in zip(text, [*text[1:], EOS]):
        counts[current][following] += 1


def generate(prefix, max_new_tokens=10):
    rng = Random(0)
    for _ in range(max_new_tokens):
        options = counts.get(prefix[-1])
        if not options:
            break
        token = rng.choices(list(options), weights=list(options.values()))[0]
        if token == EOS:
            break
        prefix += token
    return prefix


if __name__ == "__main__":
    total = counts["已"].total()
    print({token: n / total for token, n in counts["已"].items()})
    print(generate("订单已"))
