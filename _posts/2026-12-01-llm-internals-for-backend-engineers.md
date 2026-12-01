---
title: "LLM 工程入门：读懂 Qwen3 的架构，把模型微调、部署和评估串起来"
description: "以售后工单为例，从 Qwen3、RoPE 和 KV 缓存讲到 SFT、DPO、LoRA、vLLM 和 EvalScope。附 10 张配图及 4 个可运行示例。"
date: 2026-12-01 21:58:00 +0800
categories: [人工智能, AI工程]
tags: [LLM, Transformer, Qwen3, LoRA, vLLM, python]
math: true
toc: true
media_subpath: /assets/img/posts/llm-internals
---

假设你维护一个售后系统。用户写「包裹三天没到，帮我看看」，服务已经能查出物流状态，也能查到最新售后政策。但要根据这两份信息写出一封准确、简短的回复，纯规则很快就会堆满分支。大语言模型可以接过这部分工作：读取你提供的证据，按照约定的格式起草回复。订单状态、补偿资格和发券动作仍由业务服务负责。

**大语言模型（LLM）是用大量文本训练出来的模型。** 对本文关心的生成式模型来说，一次调用的基本动作是根据当前上下文给下一个词元打分。它反复执行这个动作，最后生成一段回答。理解这条路径之后，许多工程选项就有了位置：模型架构决定怎么计算，微调改变模型在相似输入下倾向怎样回答，推理框架负责多请求并发，评估负责回答“它真的更好了吗”。

下面用售后工单贯穿全文。前半部分用 Qwen3 把抽象概念落到配置和计算上，后半部分动手验证训练目标，再把模型当作一个可部署、可观测的后端依赖。

<!-- download-package:start -->
<a id="download"></a>

[下载完整学习包（ZIP）]({{ '/assets/downloads/llm-internals-demo.zip' | relative_url }})。包内含离线 Markdown、10 张配图、4 个可运行示例和知识点核对。正文的示例文件链接也会跳到这个下载入口。
<!-- download-package:end -->

## 1. 从补全文本到遵循指令

**词元（Token）** 是分词器产生的计算单位。一个汉字可能对应一个或多个词元，几个字符也可能合成一个词元。模型输出的 **logits** 是词表中每个候选词元的分数。Softmax 可以把这组分数变成概率。生成程序可以取最高分，也可以在概率分布中采样。选中一个词元后，把它追加到上下文，再开始下一轮，直到生成结束词元（EOS）、命中停止条件或达到长度上限。

一个只做过**预训练**的模型，通常称为 **Base**。它从大量上下文学习续写规律。经过指令数据训练和偏好调整的版本常称为 **Instruct** 或聊天模型。两者能使用相近的架构，实际行为还取决于训练数据、后训练方法、聊天模板和生成配置。

| 演进阶段 | 带来的变化 | 对应用开发的启发 |
| --- | --- | --- |
| GPT-1（2018） | 先做自回归预训练，再对下游任务有监督微调。原始模型约 117M 参数 | 可以复用预训练模型，有标注数据时再适配任务 |
| GPT-2（2019） | 扩大规模和训练语料，最大版约 1.5B。展示了零样本任务能力 | 把任务描述写进输入，就能先验证能力 |
| GPT-3（2020） | 最大版 175B。用自然语言提示和少量示例展示少样本能力 | 可以先用提示词建立基线。请求里的示例通常不改模型权重 |
| InstructGPT（2022） | 用示范做 SFT，用排序数据训奖励模型，再通过 PPO 等步骤优化策略 | “会生成流畅文字”和“更愿意按要求回答”可以用不同目标训练 |
| ChatGPT（2022） | 早期版本基于 GPT-3.5 系列，增加对话场景的数据和反馈 | 模型、后训练、对话接口和产品体验要分开看 |

**SFT** 指监督微调。**RLHF** 指基于人类反馈的强化学习。InstructGPT 的经典流程是先让模型模仿示范，再让奖励模型为不同回答打分，最后用强化学习提高偏好得分，同时约束策略偏离。后文的 DPO 也使用偏好数据，但直接优化回答之间的相对差距。 [GPT-1](https://openai.com/index/language-unsupervised/) · [GPT-2](https://openai.com/index/better-language-models/) · [GPT-3](https://arxiv.org/abs/2005.14165) · [InstructGPT](https://arxiv.org/abs/2203.02155) · [ChatGPT 发布说明](https://openai.com/index/chatgpt/)

选型时，可以先从 GPT、Gemini、Claude、Grok、DeepSeek、Qwen、Kimi、GLM、MiniMax 这些体系筛候选，再逐个确认版本。API 模型要核对版本固定方式、区域、数据条款、限流和费用。能下载权重的模型要核对许可证、运行硬件与维护成本。例如 Qwen3-0.6B 和 Kimi K2 Instruct 均有发布方提供的权重与模型卡。开放程度要查到具体版本。Arena（原 LMSYS Chatbot Arena／LMArena）的对战能帮助初筛对话模型，OpenCompass（司南）可帮助查看标准基准及评测设置。最终仍用自己的工单测试集判定。 [Qwen3 模型卡](https://huggingface.co/Qwen/Qwen3-0.6B) · [Kimi K2 模型卡](https://huggingface.co/moonshotai/Kimi-K2-Instruct) · [Arena](https://arena.ai/leaderboard) · [OpenCompass 榜单规则](https://opencompass.org.cn/rules/)

## 2. Decoder-only 架构到底做了什么

![首轮先分词和嵌入，进入多层 Transformer，输出头给词元打分，随后把选出的词元送进下一轮](decoder-loop.png){: width="880" height="475" }

常见生成式 LLM 用 **Decoder-only Transformer**。输入是一串词元 ID。嵌入层把每个 ID 映射为向量。向量经过多层 Transformer Block，最后由语言模型输出头映射到词表。训练时，每个有效位置都可以预测它后面的词元。生成时，通常关注最后一个位置的分数。常见调用路径是 `tokenizer → model → logits → generate`，其中 `generate` 封装了停止条件、采样和缓存等运行逻辑。 [Transformer 论文](https://arxiv.org/abs/1706.03762) · [Qwen3 技术报告](https://arxiv.org/html/2505.09388v1)

### 因果注意力与 Q、K、V

想象生成「您好，包裹目前在……」时，模型需要从前面的输入找物流证据。Query（Q）表示当前位置想匹配什么，Key（K）表示每个位置可被匹配的特征，Value（V）是匹配成功后要取得的内容。每个注意力头都计算一套加权和。若这个头的维度是 $$d_h$$，计算可以写成：

$$
\operatorname{Attention}(Q,K,V)
= \operatorname{softmax}\!\left(\frac{QK^{\mathsf T}}{\sqrt{d_h}}+M\right)V
$$

**因果遮罩** $$M$$ 屏蔽未来位置。训练时，即使完整序列已经放在张量里，每个位置仍只能依赖当前位置及之前的位置，否则模型可能直接看到要预测的目标。实际批处理还需屏蔽 padding。两者约束的对象不同。

### 位置编码与 RoPE

注意力需要知道「已退款」和「退款未通过」中词元的顺序。常见办法有三种。

| 方法 | 位置如何参与计算 | 工程影响 |
| --- | --- | --- |
| 正余弦绝对位置编码 | 按位置与维度计算交替的正弦、余弦，再加到嵌入向量 | 无需训练位置表，可以为更远位置计算数值，但长序列质量仍需验证 |
| 可学习绝对位置编码 | 查一张训练得到的位置向量表，再加到嵌入 | 已学位置容易使用，超过训练表长要扩表或改变方案 |
| RoPE（旋转位置编码） | 在注意力里按照位置旋转 Q 和 K 的通道对 | Q、K 点积中的旋转项带出相对距离，通常无需旋转 V |

例如一个二维平面使用频率 $$\omega$$。位置 $$m$$ 的 Q 旋转 $$m\omega$$，位置 $$n$$ 的 K 旋转 $$n\omega$$。它们的点积可以改写为未旋转的 Q 与旋转了 $$(n-m)\omega$$ 的 K 的点积。附录把这个等式拆成旋转矩阵来推导。多维情况下，每对通道使用各自的频率。能构造更长的位置旋转，不等于模型在更长上下文中仍保持同样的质量。 [RoFormer 论文](https://arxiv.org/abs/2104.09864)

![Q 和 K 各按所在位置旋转，点积里的旋转项只取决于相对位置 n 减 m](rope-relative.png){: width="880" height="391" }

### MHA、GQA、MQA 与 KV 缓存

**Prefill（预填充）** 处理整段提示词，为各层建立历史 K/V 缓存，并用最后一个输入位置的分数选择第一个输出词元。随后的 **Decode（逐步解码）** 把这个词元作为新输入。模型计算它的 Q/K/V，将新的 K/V 追加到缓存，再用当前 Q 读取缓存。缓存的词元都早于或等于当前词元，所以这一步仍然满足因果约束。使用 RoPE 时，位置编号也随序列递增，确保新 Q 与历史 K 使用一致的位置坐标。[Transformers 缓存说明](https://huggingface.co/docs/transformers/v4.57.1/en/cache_explanation)

![Prefill 处理位置 0 到 2 并预测位置 3，Decode 接收位置 3 的词元、追加它的 K/V 并预测位置 4](prefill-decode.png){: width="880" height="435" }

| 形式 | 8 个 Q 头怎样读取 K/V | 对 KV 缓存的影响 |
| --- | --- | --- |
| MHA | 每个 Q 头有独立的 K/V 头，共 8 组 | 此例 8 组 |
| GQA | 把 8 个 Q 头分成两组，每组共享一组 K/V | 此例 2 组 |
| MQA | 所有 Q 头共享一组 K/V | 此例 1 组 |

![8 个 Q 头分别在 MHA、GQA 和 MQA 中读取 8、2 或 1 组 K/V](attention-heads.png){: width="880" height="560" }

粗估一条请求的普通 KV 缓存大小，可以用 $$2LT H_{kv}d_h b$$ 字节。$$2$$ 表示 K 和 V，$$L$$ 是层数，$$T$$ 是已缓存词元数，$$H_{kv}$$ 是 K/V 头数，$$b$$ 是每个缓存元素的字节数。以 28 层、4096 个词元、8 个 KV 头、头维 128、BF16 为例，约为 **448 MiB**。这是未计块对齐、缓存共享、并行切分等因素的单请求估算。减少 K/V 头可降低缓存容量和读取带宽。各个 Q 头仍计算自己的注意力结果。 [MQA 论文](https://arxiv.org/abs/1911.02150) · [GQA 论文](https://arxiv.org/abs/2305.13245)

### FFN、MoE、残差与归一化

注意力把位置之间的信息汇合。**前馈网络（FFN）** 在每个位置独立变换向量。ReLU 把负值截为零，GELU 通过高斯累积分布平滑地调节输入，SiLU 是 $$x\sigma(x)$$，可视作 Swish 在参数取 1 时的形式。GLU 在一支变换结果上乘一个门。Qwen3 的 **SwiGLU** 用 SiLU 形成门，再和另一支逐元素相乘，最后投影回模型维度。

**MoE（混合专家）** 把部分 FFN 换成多份专家网络。路由器为每个词元选择少量专家，并按权重合并结果。同一模型可以拥有较多总参数，每个词元只激活一部分。例如 `Qwen3-30B-A3B` 的命名同时给出约 30B 总参数和约 3B 激活参数。路由负载不均与跨卡全交换会影响速度。部署时仍要为各专家权重找到放置位置。业务选型时要分别问总参数、激活参数、并行方式和显存预算。 [SwiGLU 论文](https://arxiv.org/abs/2002.05202) · [Qwen3 技术报告](https://arxiv.org/html/2505.09388v1)

**残差**把原输入加回子层的结果，给信息和梯度提供较直接的路径。**归一化**用来稳定激活。LayerNorm 会把通道值减去均值，再按标准差缩放。RMSNorm 则用 $$\sqrt{\operatorname{mean}(x^2)+\epsilon}$$ 缩放通道，并乘可学习权重。Post-Norm 在残差相加后做归一化，Pre-Norm 在交给子层前做归一化。Qwen3 Dense 的两个子层都采用「先归一化、再计算、最后加残差」的顺序。注意力内部还对投影后的 Q 和 K 分别做归一化，再应用 RoPE。[RMSNorm 论文](https://arxiv.org/abs/1910.07467) · [Qwen3 技术报告](https://arxiv.org/html/2505.09388v1)

### 读一份真实配置

以发布者的 `Qwen3-0.6B` 配置为例，`hidden_size=1024` 是残差主干的宽度，`num_hidden_layers=28` 是 Transformer Block 数，`num_attention_heads=16` 和 `num_key_value_heads=8` 决定 GQA 的分组。`head_dim=128` 时，Q 的投影宽度是 $$16\times128=2048$$，K 和 V 各是 $$8\times128=1024$$。不要用「隐藏维度除以 Q 头数」覆盖显式给出的 `head_dim`。在 Transformers 的实现里，可以沿着 `embed_tokens → layers → norm → lm_head` 阅读 `Qwen3Model` 和 `Qwen3ForCausalLM`。模型算分阶段的逻辑张量可以理解为 `[批次, 位置, 词表大小]`，生成框架可以只保留所需位置的 logits。 [Qwen3-0.6B 配置](https://huggingface.co/Qwen/Qwen3-0.6B/blob/main/config.json) · [Qwen3 模型实现](https://github.com/huggingface/transformers/blob/v4.57.1/src/transformers/models/qwen3/modeling_qwen3.py)

### 实验 1：用张量验证 RoPE、GQA 和缓存

解压学习包后，在 `llm-internals-demo/` 下用 Python 3.12 安装示例依赖。第一次安装需要下载 Python 包，所有实验执行时可离线。前三个脚本用 CPU，无需下载模型权重。HTTP 冒烟脚本只用 Python 标准库。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r examples/requirements.txt
python examples/01_attention_cache.py
```

[01_attention_cache.py](#download)

```python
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
```

实验用整段因果注意力作为对照。增量路径先投影前三个词元，再分别投影两个新词元。两条路径在各位置的输出一致。示例只在计算时临时展开 K/V，缓存仍只保存两个头。实际推理引擎可以在算子内直接共享缓存的读取。

## 3. 什么时候值得微调

售后助手的第一版通常可以用 Instruct 模型、清楚的提示词和实时业务证据做出来。先在一份固定测试集上看错误。如果主要错误是政策过时或订单查错，先修接口、检索和授权。若模型已经拿到正确证据，却仍反复偏离公司话术、输出结构或处理规范，再用高质量训练数据微调。

从选模型开始闭环。用业务评测比较一到两个能满足预算的候选，小模型能达到目标就先用小模型。选择 Base 通常意味着需要自行建立指令跟随能力。已有合适的 Instruct 模型时，可以从其行为基线出发做任务适配。报告要记录基座版本、聊天模板、训练数据版本和生成参数，避免把模板变化当成微调收益。

从 Hugging Face Hub 或 ModelScope 可以找到公开数据。内部历史工单要先确认使用权限，尽量脱敏，再去重、统一字段、标注和抽检。训练集、验证集和最终测试集按工单或用户等业务实体隔离，必要时按时间切分。这样同一工单的相似回复不容易同时进入训练和测试。自动生成数据可以协助补量，训练前仍需要抽样核对事实和标签。做入门练习时，可用 Qwen3-0.6B-Base 和 UltraChat 200k 了解聊天 SFT 的数据结构，再用 UltraFeedback Binarized 了解偏好对。业务模型要用贴合任务的验收集。 [Qwen3-0.6B-Base](https://huggingface.co/Qwen/Qwen3-0.6B-Base) · [UltraChat](https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k) · [UltraFeedback Binarized](https://huggingface.co/datasets/HuggingFaceH4/ultrafeedback_binarized)

### SFT：把标准回答变成词元级监督

把一条售后对话拆成「上下文 $$x$$」和「标准回复 $$y$$」。训练时，将真实的前缀词元交给模型，使其预测后继词元，这叫 **teacher forcing**。针对回答部分做监督时，输入仍保留用户问题、系统指令和先前消息，损失只统计选中的回答词元。

**聊天模板（chat template）** 把 `system`、`user`、`assistant` 消息序列化为模型识别的格式，包括角色标记和终止标记。微调和部署应使用与基座匹配的模板。清楚区分两种遮罩：

- **Attention mask** 控制模型可见哪些输入，例如屏蔽补齐用的 padding。
- **Loss mask** 控制哪些目标参与优化，例如把用户消息和 padding 对应的标签写成 `-100`，在交叉熵中忽略。对于多轮对话，先决定监督所有 assistant 回复还是只监督最后一轮。截断后要过滤只剩提示词的样本。整个批次没有有效标签时，按有效词元求平均可能产生 NaN。如果模型用同一个 ID 表示 PAD 和 EOS，应以批处理产生的 padding 位置遮罩为准，保留真实的 EOS。[PyTorch 交叉熵定义](https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html)

![一次回答监督中，输入保留 prompt 和答案，attention mask 只屏蔽 padding，标签用 -100 排除 prompt 与 padding](sft-label-mask.png){: width="880" height="395" }

模型在位置 $$t$$ 的 logits 用来预测位置 $$t+1$$ 的词元。因此手算交叉熵时用 `logits[:, :-1]` 对齐 `labels[:, 1:]`。使用 Hugging Face 的因果语言模型 `labels=` 接口时，模型会完成这个位移，传入与 `input_ids` 对齐的标签即可。回答词元的负对数概率取平均就是常见的 SFT 损失。训练损失下降只能说明模型更能拟合样本，还需用未见工单检查格式合格率、事实错误和对旧任务的回归。 [TRL SFT 文档](https://huggingface.co/docs/trl/main/en/sft_trainer)

### DPO：用一对回复表达偏好

同一个工单输入，可以有一条优答「物流显示包裹仍在运输，我们会继续协助查询」，也可以有一条差答「今天一定送到」。后者没有证据支撑。**直接偏好优化（DPO）** 使用 `prompt`、`chosen`、`rejected` 组成的样本，把这个顺序作为监督。常见做法是从 SFT 或 Instruct 检查点初始化可训练模型及冻结的参考模型。

![SFT 用标准回答做交叉熵，DPO 让优答和差答的相对间距超过冻结参考模型](training-objectives.png){: width="880" height="432" }

记可训练模型为 $$\pi_\theta$$、参考模型为 $$\pi_{\rm ref}$$，两份回答分别为 $$y^+$$ 和 $$y^-$$。先计算各模型在同一个输入 $$x$$ 下、对两个回答的对数概率差。再用可训练模型的差值减去参考模型的差值，得到 $$\Delta$$：

$$
\Delta =
\big[\log \pi_\theta(y^+\mid x)-\log \pi_\theta(y^-\mid x)\big]
-
\big[\log \pi_{\rm ref}(y^+\mid x)-\log \pi_{\rm ref}(y^-\mid x)\big]
$$

原始 DPO 对单对回答的损失是 $$-\log\sigma(\beta\Delta)$$，其中 $$\sigma$$ 是 Sigmoid，$$\beta$$ 控制参考约束相关的尺度。回答对数概率是有效回答词元的对数概率之和，包括按模板定义要监督的终止标记。用同一前缀和模板编码两个回答，屏蔽 prompt 与 padding。DPO 直接优化离线偏好对，无需单独训练显式奖励模型或在训练循环中用 PPO 采样。比较结果仍受样本质量、长度偏好、参考模型和超参数影响。 [DPO 论文](https://arxiv.org/abs/2305.18290) · [TRL DPO 文档](https://huggingface.co/docs/trl/main/en/dpo_trainer)

### 实验 2：用一个小 Qwen3 验证两种损失

下面在 CPU 上初始化一个随机的小型 Qwen3。手写的词元 ID 只用于验证张量和损失。运行一步 SFT 后复制出冻结的参考模型，再验证一次 DPO 更新使相对偏好间距增加。

[02_tiny_sft_dpo.py](#download)

```python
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
```

```bash
python examples/02_tiny_sft_dpo.py
```

初始可训练模型与参考模型相同，所以 $$\Delta=0$$，DPO 损失接近 $$\ln 2$$。这个实验验证优化方向。真实项目还要用 tokenizer、批处理、验证集和保存的检查点运行独立推理，检验实际回答。比如依次保存原基座、SFT、SFT→DPO 三个快照，用相同模板、固定推理设置和相同测试集比较。

把手写词元 ID 换成对话数据时，可以用 `tokenizer.apply_chat_template(...)` 编码训练对话。模板支持 assistant 掩码时，直接使用掩码构造标签。先抽一批解码检查标签范围，再让训练循环完成前向、反向和参数更新。用 `save_pretrained()` 保存可推理制品，续训则保留包含优化器和步数的训练检查点。训练后的推理只提供对话前缀，按模型模板添加 assistant 起始标记，在 `torch.inference_mode()` 中生成并检查新词元。[聊天模板文档](https://huggingface.co/docs/transformers/v4.57.1/en/chat_templating)

## 4. 训练资源怎么估，LoRA 和 QLoRA 为什么省

显存吃紧时，先问占用来自**权重、梯度、优化器状态、激活值还是临时缓冲**。模型权重占用由参数量和存储精度决定。全参微调还要为可训练参数保存梯度。AdamW 通常维护梯度的一阶矩和二阶矩，用偏差修正后的估计进行更新，并对权重应用解耦的衰减。优化器状态、主权重及梯度的实际精度取决于实现。以 8B 参数、BF16 权重与梯度、两份 FP32 优化器状态为例，这三部分约需 $$8\times 10^9\times(2+2+8)=96$$ GB，尚未计入 FP32 主权重、激活和运行时。这个数用于拆账，峰值以正式训练的实测为准。 [AdamW 论文](https://arxiv.org/abs/1711.05101)

![训练显存由模型权重、梯度、优化器状态、激活值和其他开销组成，各框大小不代表比例](training-memory.png){: width="880" height="448" }

**激活值**是前向运算留下的中间结果。它随微批大小、序列长度、层数和隐藏维度增长，注意力内核与保存策略也会改变峰值。梯度累积可将一个更新拆成几个微批次。单卡每个微批 4 条、累积 3 次，就相当于按 12 条样本做一次更新。在相同的数据并行为每个副本供数时，还要乘以副本数。样本长度不等时，平均损失需要按有效词元正确加权。

| 单卡方法 | 主要节省什么 | 代价或限制 |
| --- | --- | --- |
| 梯度累积 | 降低每次前向、反向的激活峰值 | 每次优化器步需要多个微批次 |
| 激活检查点（常称梯度检查点） | 前向少保存部分中间结果 | 反向时重新计算一部分前向 |
| CPU 卸载 | 把部分训练状态放到主内存 | 依赖 CPU 内存与数据搬运速度 |
| 混合精度 | 部分算子用 BF16 或 FP16，节省内存和带宽 | BF16 需要硬件支持。FP16 常配合损失缩放处理梯度下溢 |
| 长度分桶、动态 padding、packing | 减少 padding 浪费 | packing 要检查样本间的注意力边界和损失掩码 |

算子融合也能降低访存和中间张量开销。例如 FlashAttention 针对注意力，Liger Kernel 提供适用于若干训练算子的融合实现。应在同一模型、精度和序列长度下比较训练速度、峰值显存和数值误差。[Liger Kernel](https://github.com/linkedin/Liger-Kernel)

显存问题还可能来自优化器状态或分布式通信。数据并行在各卡复制模型，分开处理输入数据，再同步梯度。张量并行在层内拆分大矩阵运算。流水线并行把连续的层放到不同设备，通过微批减小等待空档。专家并行把不同 MoE 专家分到不同设备，词元按路由结果跨设备传递。**ZeRO** 对数据并行中的模型状态去冗余。ZeRO-1 分片优化器状态，ZeRO-2 再分片梯度，ZeRO-3 再分片权重。分片能降低单卡存储，通常也带来不同程度的通信和调度开销。 [ZeRO 论文](https://arxiv.org/abs/1910.02054) · [DeepSpeed ZeRO 文档](https://deepspeed.readthedocs.io/en/latest/zero3.html)

### LoRA：冻结基座，只学习低秩更新

如果原权重 $$W$$ 的形状是 $$d_{out}\times d_{in}$$，LoRA 用低秩乘积表示训练更新 $$\Delta W=(\alpha/r)BA$$。其中 $$A$$ 是 $$r\times d_{in}$$，$$B$$ 是 $$d_{out}\times r$$。需训练的权重从 $$d_{out}d_{in}$$ 个变为 $$r(d_{in}+d_{out})$$ 个。举例，4096×4096 的线性层在 $$r=8$$ 时有 65,536 个 LoRA 参数，约为原矩阵参数量的 **0.39%**。这只算当前线性层的直接参数。

![冻结基座计算 Wx，低秩分支依次计算 A 和 B 的投影，再将两路输出相加](lora-adapter.png){: width="880" height="478" }

常见做法是随机初始化 $$A$$，将 $$B$$ 初始化为零，使适配器初始不改模型输出。训练时可按目标模块选注意力投影如 `q_proj`、`v_proj`，也可覆盖更多线性层。选择要以基座模块名和验证集为准。LoRA 会减少可训练参数及其梯度和优化器状态，仍需保留基座并计算经过网络的激活。推理时可以单独加载适配器，也可以在兼容的权重与精度上合并。导出后要用真实推理复查加载配置和输出。 [LoRA 论文](https://arxiv.org/abs/2106.09685) · [PEFT LoRA 文档](https://huggingface.co/docs/peft/main/en/conceptual_guides/lora)

### QLoRA：把冻结基座压到 4 bit

QLoRA 在冻结的量化基座上训练 LoRA 适配器。原论文使用 **NF4** 表示权重，用 **双重量化** 缩小量化常数的开销，并使用 **分页优化器** 缓解峰值。计算时，量化权重按内核需要转换到计算精度。适配器仍以适合训练的精度更新。基座用 4 bit 存储不等于全部算子和中间数据都用 4 bit。使用 bitsandbytes 时，要确认支持的硬件、计算 dtype 及对应内核。部署可以选择基座加适配器，也可以按工具支持先用合适精度合并，再做部署量化和回归。 [QLoRA 论文](https://arxiv.org/abs/2305.14314) · [bitsandbytes 量化文档](https://huggingface.co/docs/transformers/main/en/quantization/bitsandbytes)

### 实验 3：验证 LoRA 更新和合并

[03_lora.py](#download)

```python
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
```

```bash
python examples/03_lora.py
```

脚本依次验证三件事：零初始化的适配器与基座输出相同，训练一步后基座保持冻结，合并更新后的权重与适配器形式计算结果一致。这里使用普通浮点线性层，方便观察低秩更新。

### 把实验换成实际训练工具

小实验把损失和权重拆开写。真实训练通常直接组合工具，避免从头实现数据整理、设备调度和检查点。

| 工具 | 放在流程的哪一段 | 接入时核对 |
| --- | --- | --- |
| TRL | `SFTTrainer` 训练监督样本，`DPOTrainer` 训练成对偏好 | SFT 可用 `messages` 或 prompt/completion。DPO 用 prompt/chosen/rejected。assistant-only 监督需要模板提供正确掩码 |
| PEFT | 用 `LoraConfig` 声明秩、缩放和目标层，用 `get_peft_model` 加适配器 | 检查可训练参数，区分适配器与完整模型。在支持的基座上用 `merge_and_unload()` 合并后再验收 |
| bitsandbytes | 加载 4-bit 权重并与 PEFT 组合成 QLoRA | 核对 NF4、双重量化、计算 dtype 和硬件兼容性 |
| Unsloth | 在其支持的模型和硬件上加速 LoRA／QLoRA | 确认输入模板和最大序列长度，独立复核导出结果 |
| Accelerate | 配置单机或多机的分布式训练，常用 `accelerate config` 与 `accelerate launch` | 核对进程和设备拓扑、混合精度与 DeepSpeed 配置 |
| LLaMA-Factory | 用 CLI 或 WebUI 管理 SFT、LoRA 和导出 | 在数据配置里注册并映射字段，设置基座、模板、样本上限、训练轮数与输出目录，再导出适配器或合并权重 |

一条可落地的路线是先拿少量脱敏工单，用 TRL 跑一轮 LoRA SFT。检查模板和训练掩码后再扩大数据。把基座标识、适配器、tokenizer、模板、生成策略与离线评测结果一起归档。训练框架版本变化时，先在小样本回归保存、加载和推理。 [TRL](https://huggingface.co/docs/trl/main/en/sft_trainer) · [PEFT](https://huggingface.co/docs/peft/main/en/conceptual_guides/lora) · [Unsloth](https://unsloth.ai/docs/) · [Accelerate](https://huggingface.co/docs/accelerate/main/en/basic_tutorials/launch) · [LLaMA-Factory](https://llamafactory.readthedocs.io/en/latest/)

## 5. 怎样把模型放进后端服务

在本地跑 `generate()` 可以验证模型会回答。线上同时收到许多不同长度的请求，服务还要排队、分配 KV 缓存、调度 GPU 并控制尾延迟。vLLM 这类推理引擎把这些工作放在模型和 HTTP 应用之间。

### PagedAttention：按块分配 KV 缓存

如果每个请求都提前占一整块连续显存来容纳最大长度，大部分请求会占住暂时用不到的空间。**PagedAttention** 将 KV 缓存分块，通过请求的块表找到实际存放的位置。序列增长时按需分配物理块。请求结束后可回收物理块。块内可能仍有空位，框架也有管理开销。

![请求 A 和 B 的逻辑块映射到共享池内不同的物理块，结束后可回收](paged-kv.png){: width="880" height="454" }

前缀缓存可以在符合配置和隔离条件时复用相同词元前缀的计算，例如相同的系统指令。它缓存的是已有前缀的计算结果，生成仍取决于每次输入的后续部分。评测时记录缓存冷暖和命中率。 [PagedAttention 论文](https://arxiv.org/abs/2309.06180) · [vLLM 运行能力](https://docs.vllm.ai/en/latest/)

### 连续批处理：每轮决定谁参与

静态批处理把一组请求一起执行，短请求提前结束后难以及时腾出位置。**连续批处理**每轮重新调度。已结束的请求退出，满足本轮预算的等待请求可以进入。新请求的 prefill 和旧请求的 decode 可以由同一个调度器安排。长输入可能冲击正在生成请求的速度，分块 prefill 允许把长输入拆成片段逐轮处理。

![两条请求一起生成，A 结束后第三轮容纳新到达的 C](continuous-batching.png){: width="880" height="407" }

其他优化各有职责。**FlashAttention** 分块执行精确注意力，减少在 GPU 高带宽显存与片上存储之间搬运。**张量并行**拆分权重矩阵和计算，效果受卡间通信约束。**CUDA Graph** 捕获并重放一组 GPU 操作，减少 CPU 逐次发起内核的开销，通常需要可复用的形状或捕获策略。先看瓶颈，再决定优化方向。 [FlashAttention 论文](https://arxiv.org/abs/2205.14135) · [vLLM 文档](https://docs.vllm.ai/en/latest/)

### 实验 4：先把 HTTP 调用跑通

下面的脚本默认启动一个仅监听回环地址的假模型服务，再向它发真实 HTTP 请求。它验证请求格式、返回文本和端到端计时。准备好真实的 OpenAI 兼容服务后，可以用 `--url` 和 `--model` 指向它。

[04_serve_smoke.py](#download)

```python
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from threading import Thread
from time import perf_counter
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


def chat(url, model, api_key=None):
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": "物流显示还在运输，写一句简短客服回复。"}],
        "temperature": 0,
        "max_tokens": 64,
        "stream": False,
    }
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    request = Request(url, json.dumps(payload).encode(), headers=headers)
    start = perf_counter()
    with urlopen(request, timeout=30) as response:
        result = json.load(response)
    elapsed = perf_counter() - start
    try:
        choice = result["choices"][0]
        content = choice["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise ValueError("响应缺少 choices[0].message.content") from exc
    if not isinstance(content, str) or not content.strip():
        raise ValueError("服务没有返回可展示的文本")
    if choice.get("finish_reason") != "stop":
        raise ValueError(f"回复未正常结束，finish_reason={choice.get('finish_reason')!r}")
    return content, elapsed


class MockChat(BaseHTTPRequestHandler):
    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path != "/v1/chat/completions" or req["model"] != "support-demo":
            self.send_error(404)
            return
        body = json.dumps({"choices": [{
            "finish_reason": "stop",
            "message": {"content": "包裹仍在运输中，我们会继续协助查询。"},
        }]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *_args):
        pass


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", help="OpenAI 兼容的 Chat Completions 完整 URL")
    parser.add_argument("--model", default="support-demo")
    args = parser.parse_args()
    try:
        if args.url:
            reply, elapsed = chat(args.url, args.model, os.environ.get("MODEL_API_KEY"))
        else:
            with ThreadingHTTPServer(("127.0.0.1", 0), MockChat) as server:
                thread = Thread(target=server.serve_forever, daemon=True)
                thread.start()
                try:
                    endpoint = f"http://127.0.0.1:{server.server_port}/v1/chat/completions"
                    reply, elapsed = chat(endpoint, args.model)
                finally:
                    server.shutdown()
                    thread.join()
    except HTTPError as exc:
        parser.exit(1, f"模型服务返回 HTTP {exc.code}，请核对接口、模型名或访问权限。\n")
    except (URLError, TimeoutError) as exc:
        parser.exit(1, f"连接模型服务失败：{exc}\n")
    except ValueError as exc:
        parser.exit(1, f"模型响应未通过检查：{exc}\n")

    print(reply)
    print(f"整次请求耗时: {elapsed * 1000:.1f} ms")
```

```bash
python examples/04_serve_smoke.py
python examples/04_serve_smoke.py --model wrong-model
```

第一条命令打印售后回复和整次请求耗时。第二条会收到 HTTP 404，并以非零状态退出。 真实服务即使返回 HTTP 200，也可能只生成半条回复。这个文本冒烟要求回复有正文且 `finish_reason=stop`。触及长度上限时，脚本会以非零状态退出。请求关闭了流式输出，计时范围覆盖整次 HTTP 调用。连接实际 vLLM 时，也可以用 OpenAI Python 客户端的 `base_url` 或 LangChain 的 `ChatOpenAI` 对接相同的服务。

### 在有 GPU 的环境中部署一个小模型

下面用 vLLM 文档里的小型指令模型验证服务路径。部署使用独立的虚拟环境，按对应平台安装指南选择版本和后端。这组命令以满足安装条件的 Linux／NVIDIA GPU 环境为例，首次执行会下载模型与运行依赖。训练自有模型后，把模型 ID 换成已导出的本地模型目录。 [vLLM 快速入门](https://docs.vllm.ai/en/stable/getting_started/quickstart/) · [GPU 安装说明](https://docs.vllm.ai/en/stable/getting_started/installation/gpu/) · [兼容服务接口](https://docs.vllm.ai/en/latest/serving/online_serving/openai_compatible_server/)

```bash
uv venv --python 3.12 .venv-vllm
source .venv-vllm/bin/activate
uv pip install vllm --torch-backend=auto

vllm serve Qwen/Qwen2.5-1.5B-Instruct \
  --served-model-name support-demo --max-model-len 4096 \
  --host 127.0.0.1 --port 8000
```

另开终端，在学习包目录运行。服务名要与 `--served-model-name` 完全一致，可以用 `GET /v1/models` 查对。如果服务启用了鉴权，通过环境变量 `MODEL_API_KEY` 给脚本提供密钥。`--max-model-len 4096` 约束模型的上下文窗口。业务输入、聊天模板附加词元和预留的生成长度要一起计入预算。

```bash
python examples/04_serve_smoke.py \
  --url http://127.0.0.1:8000/v1/chat/completions --model support-demo
```

这个小模型只需从单卡部署开始。更大模型单卡放不下时，可以评估 `--tensor-parallel-size 2` 等设置，核对模型头数、硬件和通信拓扑。流水线并行和 MoE 专家并行适合不同的模型与设备分布。生产中通过服务管理器或容器编排管理生命周期，记录健康检查、鉴权、限流和模型版本。

## 6. 评估分两条线：回答对不对，服务扛不扛得住

先冻结同一份离线工单集，让基座和微调版本使用相同的证据、模板和生成设置。用机器可判定的指标检查输出格式、意图标签和证据引用。人工抽查错误承诺、政策误用和遗漏。还要在常用场景做回归，例如没有物流证据时，期望模型请求补充信息。公开基准适合补充能力画像。AIME-2024 可以查看数学推理表现，售后文本的验收仍要靠相应业务数据。

固定测试集里的每条工单都应有可核验的预期。下面三条可以作为起点。

| 服务已经查到的证据 | 期望回复行为 | 如何判定 |
| --- | --- | --- |
| 包裹在运输中，未提供预计送达时间 | 报告在途状态，说明会继续查询 | 引用物流记录，无具体送达日承诺 |
| 物流标记签收，用户反馈未收到 | 确认反馈，转人工核实 | 进入人工队列，回复保留用户对签收的异议 |
| 查询超时，暂无物流详情 | 说明暂时无法确认，并给出下一步 | 无虚构状态、日期或补偿承诺 |

**质量评测**关心模型输出。**性能压测**关心请求成本。EvalScope 的 `eval` 和 `perf` 分别对应这两类任务。用上一步的本地兼容服务即可练习。压测前先暖机并单独记录冷启动。安装依赖和运行评测可用另一套虚拟环境。

```bash
python -m pip install 'evalscope[perf]'

evalscope perf --api openai \
  --url http://127.0.0.1:8000/v1/chat/completions \
  --model support-demo --dataset openqa --parallel 4 --number 40 --stream

evalscope eval --eval-type openai_api --model support-demo \
  --api-url http://127.0.0.1:8000/v1 \
  --api-key EMPTY --datasets aime24 --dataset-hub huggingface --limit 3
```

注意两个命令的地址不同。压测用完整的 Chat Completions 路径，质量评测给客户端基地址 `/v1`。这里假定回环服务未启用鉴权。启用后要向工具提供环境对应的令牌。`--parallel 4` 表示闭环并发目标，`--number 40` 是总请求数，请求一完成即可补入后续请求。`--limit 3` 仅用于质量评测冒烟。正式比较时，固定数据集、长度、限额和采样配置，并增加样本数。本文在本地执行了 HTTP 冒烟和 CPU 实验，vLLM／EvalScope 命令按官方指南给出。 [EvalScope 安装](https://evalscope.readthedocs.io/en/latest/get_started/installation.html) · [压测指南](https://evalscope.readthedocs.io/en/latest/user_guides/stress_test/quick_start.html) · [质量评测快速入门](https://evalscope.readthedocs.io/en/latest/get_started/basic_usage.html)

| 指标 | 怎样理解 |
| --- | --- |
| 请求成功率、吞吐量 | 对照总请求数、成功数、错误数和每秒请求数。记录超时、拒绝与格式错误 |
| 输出词元吞吐量 | 每秒生成词元数。总词元吞吐量还包含输入词元，两种口径要写清 |
| 端到端延迟 | 发送到响应结束的总耗时。均值之外至少看 p95，并保留成功率 |
| TTFT（首词元延迟） | 从请求到首个有效输出词元，包含排队、prefill 等开销。流开始标记或空块通常不算首词元 |
| TPOT（每输出词元耗时） | 首词元之后的生成速度。按请求估算时，可用首个到最后一个词元的耗时除以剩余生成词元数。只有 1 个输出词元的请求单独处理 |
| 流分块与长度分布 | 输入／输出词元长度、SSE 块间隔和每个块含有多少词元能帮助解释尾延迟。流块和词元不保证一一对应 |

一个实用的排查顺序是先看失败与排队。TTFT 很高时，再看输入长度、并发、缓存命中和 prefill。首词元很快但生成慢时，查看 decode 的 KV 带宽、并发调度和输出长度。以售后为例，还应比较高峰请求下的格式合格率、拒绝与超时，让性能优化贴合真实服务体验。 [EvalScope 压测参数](https://evalscope.readthedocs.io/en/latest/user_guides/stress_test/parameters.html)

## 7. 常见误区与下一步

- **微调可以更新实时政策。** 参数会拟合训练样本，但政策和订单经常变。事实由实时接口或检索提供，把微调用于稳定的话术、格式和行为。
- **训练损失下降就可以上线。** 损失衡量训练目标。上线前要看独立业务集，比较事实、结构、指令跟随和旧任务回归，检查训练和测试是否有重复。
- **权重 4 bit，训练和服务显存就都变成四分之一。** 权重只是其中一项，还要算激活、优化器、临时缓冲、KV 缓存与量化元数据。
- **更大的模型或更高的榜单排名一定更合适。** 在同一质量门槛下，端到端成本、延迟、隐私和部署规模都影响选择。
- **单请求很快就能承受并发。** 要在真实长短请求混合、缓存冷热以及目标并发下验证尾延迟和错误率。

可以按三个阶段继续学习。先跑 CPU 实验，改动 Q/K 头数、遮罩与 LoRA 的秩，核对形状和损失。再用小模型和脱敏工单复现一轮 SFT，对照基座和微调结果。最后把推理服务接到只读工单入口，用固定流量做回归。每次只变一个关键变量，把模型版本、数据、硬件和指标记录在同一份实验报告里。

## 附录：两个推导怎么读

### RoPE 为什么在点积里出现相对位置

二维旋转角 $$a$$ 的矩阵如下：

$$
R(a)=\begin{pmatrix}\cos a&-\sin a\\\sin a&\cos a\end{pmatrix}
$$

旋转可叠加，$$R(a)R(b)=R(a+b)$$。转置等于反向旋转，$$R(a)^{\mathsf T}=R(-a)$$。因此 $$R(m\omega)^{\mathsf T}R(n\omega)=R((n-m)\omega)$$，把它代入 $$(R(m\omega)q)^{\mathsf T}(R(n\omega)k)$$ 就得到正文的相对位置结论。多维 RoPE 把向量分成多个二维平面。一个常见频率形式为 $$\omega_i=\mathrm{base}^{-2i/d}$$，$$d$$ 为参与旋转的维数。绝对正余弦位置编码也用类似的频率序列，但它把每个位置生成的正余弦向量加到输入上。

### LoRA 的“低秩”来自哪里

矩阵的秩是它包含的独立行或列方向的数量。若 $$B$$ 有 $$r$$ 列，$$A$$ 有 $$r$$ 行，则 $$BA$$ 的列向量只能由 $$B$$ 的这 $$r$$ 列组合出来，所以 $$\operatorname{rank}(BA)\leq r$$。从低秩分解角度看，一个矩阵可以用截断奇异值分解近似，只保留重要的若干方向。LoRA 训练的是更新矩阵的两个因子 $$B$$ 与 $$A$$，基座 $$W$$ 保持固定。秩太小可能欠拟合。秩太大增加可训练参数和成本，应通过验证集选择。
