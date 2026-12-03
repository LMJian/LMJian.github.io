---
title: "Hermes Agent 入门：从第一次工具调用到可追溯的多 Agent 研究"
description: "面向业务后端工程师，理解 Hermes 的工具循环、会话与记忆、Skills、MCP、Gateway、Cron 和 Kanban，用完整研究案例串起工程实践。"
date: 2026-12-03 15:00:00 +0800
categories: [人工智能, AI工程]
tags: [Hermes, Agent, MCP, Skills, 后端开发]
toc: true
media_subpath: /assets/img/posts/hermes-agent
---

假设你要评估一个消息队列方案。需要查官方文档、比较运维成本、整理团队约束，最后写一份能追溯来源的选型报告。第一次问 AI，它给了一份看起来不错的提纲。继续追问，你开始遇到更实际的问题。

它能自己查文档吗？能读本地文件吗？上次说过的项目约束，下次还记得吗？研究中途关掉终端，进度保存在哪里？任务交给多个助手后，谁负责验收？

**Hermes Agent 把这些能力组织到一个可持续运行的智能体系统中。** 你可以从终端和它对话，让它使用工具、保存经验、加载工作流程，再通过消息网关和定时任务长期运行。本文从一个后端工程师熟悉的“查日志、写报告”任务出发，逐步走到多角色协作。

第一次阅读可以先看前六节，跑通最小任务。准备扩展能力时再读工具、技能和接入部分。最后的深度研究案例把全文概念串成一条完整流程。

文中的命令和配置按 2026 年 12 月 3 日读取的官方文档核对。Hermes 更新较快，涉及版本差异的地方会单独说明。后面的 shell 命令以 macOS、Linux 和 WSL2 为例，原生 Windows 需要使用对应的 PowerShell 写法。

<!-- download-package:start -->
<a id="download"></a>

[下载完整学习包（ZIP）]({{ '/assets/downloads/hermes-agent-guide.zip' | relative_url }})。包含独立 Markdown 正文、10 张配图、3 个可运行的 Python 示例、配图源程序，以及知识点覆盖核对。Python 示例使用标准库，可离线运行，解压后进入 `examples/`，按文中命令运行相应脚本。
<!-- download-package:end -->

## 一、先理解 Hermes 在解决什么问题

### 从“生成答案”到“推进任务”

大语言模型，简称 **LLM（Large Language Model）**，根据输入上下文生成后续内容。它可以理解需求、解释代码、生成结构化参数。外部数据和操作能力需要由运行环境提供。

例如，你问“今天订单服务的超时是否变多了”。要回答这个问题，需要读取日志、统计超时、比较时间区间，再解释结果。这里至少有三个参与者。

| 参与者 | 负责什么 | 后端开发中的直觉对应 |
| --- | --- | --- |
| 模型 | 理解目标，决定下一步，解释结果 | 根据已知信息提出行动方案 |
| 工具 | 读取文件、调用接口、执行程序 | 有明确参数和返回值的函数或服务 |
| Agent 运行时 | 调用模型，执行工具，回填结果，维护状态 | 带状态的任务执行器 |

**Agent（智能体）**允许模型在给定目标和权限内选择下一步行动。Hermes 是 Nous Research 开发的开源 Agent 系统，提供交互入口、工具执行、会话存储、记忆、技能和任务协作能力。模型提供商负责模型推理服务，可以配置为远程服务，也可以连接兼容的本地模型服务。[Hermes 官方概览](https://hermes-agent.nousresearch.com/docs)

### 为什么后端工程师值得了解它

业务系统的接口通常要求输入明确、执行路径可预测。排障、调研、文档整理则经常需要根据中间结果调整步骤。日志里出现一个陌生异常后，你可能要继续查版本变更，发现配置差异后又需要读部署说明。

Hermes 适合承接这类有探索性的工作。模型决定查什么，工具负责实际访问，运行时保存过程。已有的确定性程序也能继续作为工具使用，例如用 SQL 计算指标，用 Python 统计日志，再让模型解释结果。

实际应用可以从三类任务开始。

- **研发辅助**。读取代码和测试输出，整理问题定位过程，生成修改建议。
- **资料研究**。查询官方文档，保存证据，比较方案，生成带来源的报告。
- **周期性整理**。汇总新增工单、发布说明或告警，投递到指定渠道。

## 二、Agent 的核心原理是一轮轮工具循环

模型收到的任务说明通常称为 **提示词（Prompt）**。系统提示词规定 Agent 的身份和执行规则，用户消息提供本次目标，工具消息携带实际执行结果。**上下文**是模型本轮可见的这些输入的集合。

一次复杂任务通常会经历下面的过程。

1. 用户给出目标，运行时准备系统指令、项目上下文、工具描述和历史消息。
2. 模型返回最终答案，或者返回一次工具调用。
3. 运行时校验工具与参数，在相应执行环境中调用工具。
4. 工具结果作为新消息交回模型。
5. 模型结合结果继续判断，直到完成、达到预算、被中断或遇到阻塞。

![Hermes 将用户目标与上下文送入模型，执行模型选择的工具，再把结果送回模型，循环直到输出](01-agent-loop.png){: width="1200" height="720" }

**工具调用（Tool Calling）**可以先理解为模型输出一个函数名和一组参数。比如模型提出 `read_file(path="./app.log")`，真正读文件的是运行时。工具是否存在、路径是否可访问、调用是否需要批准，都由执行层处理。

模型通常还会收到工具的 **Schema（结构说明）**，其中包含名称、用途和参数类型。描述越准确，模型越容易选对工具。把一个工具命名为 `handle_everything`，却没有说明输入和副作用，会让模型的判断缺少依据。

### 用 30 行 Python 看清执行结构

下面用固定规则模拟模型决策，只保留“决策 → 工具 → 结果 → 再决策”的结构。它读取内置示例日志，整个程序无需模型、网络或第三方库。

将代码保存为 `agent_loop.py`，执行 `python3 agent_loop.py`。

```python
import json


def count_timeouts(service):
    logs = {"order-service": ["OK", "TIMEOUT", "OK", "TIMEOUT"]}
    return {"service": service, "timeouts": logs[service].count("TIMEOUT")}


def decide(messages):
    # 用固定规则替代模型，方便观察运行时的数据流。
    if messages[-1]["role"] == "user":
        return {"tool": "count_timeouts", "args": {"service": "order-service"}}
    result = json.loads(messages[-1]["content"])
    return {"answer": f"样例日志中有 {result['timeouts']} 次超时。"}


messages = [{"role": "user", "content": "统计订单服务的超时次数"}]
tools = {"count_timeouts": count_timeouts}

for _ in range(3):
    decision = decide(messages)
    if "answer" in decision:
        print(decision["answer"])
        break
    messages.append({"role": "assistant", "content": json.dumps(decision)})
    result = tools[decision["tool"]](**decision["args"])
    messages.append({"role": "tool", "content": json.dumps(result)})
else:
    raise RuntimeError("达到执行轮数上限")
```

预期输出为 `样例日志中有 2 次超时。`。真实 Hermes 会处理模型协议、工具调用 ID、审批、异常、上下文限制等细节。这个例子帮助你识别运行时的职责，接下来再用 Hermes 完成同一类任务。

## 三、第一次运行，先完成一个小而明确的任务

### 安装与选择模型

Linux、macOS 和 WSL2 可以使用官方安装脚本。下面是供读者执行的安装命令，安装会下载程序与依赖并写入本地目录。

```bash
curl -fsSL https://hermes-agent.nousresearch.com/install.sh -o install-hermes.sh
less install-hermes.sh
bash install-hermes.sh
```

原生 Windows 可在 PowerShell 中使用官方安装入口。

```powershell
iex (irm https://hermes-agent.nousresearch.com/install.ps1)
```

安装器会准备 Python 环境、源码、依赖、命令入口和初始配置。浏览器、Node.js 等组件按安装方式和版本处理。默认数据目录在类 Unix 系统上是 `~/.hermes`，Windows 使用 `%LOCALAPPDATA%\hermes`。已有文件的保留与迁移以相应安装器为准。[安装与平台说明](https://hermes-agent.nousresearch.com/docs/getting-started/installation)

完成后选择一个可用的模型提供商与模型，再检查环境。

```bash
hermes model
hermes doctor
hermes chat -q "用三句话解释 HTTP 连接池"
```

`hermes setup` 提供完整配置向导。提供商可能需要 API Key 或 OAuth 登录。API Key 是调用模型服务的凭证，OAuth 则通过授权流程取得访问资格。具体能否使用某个模型、工具调用是否兼容，取决于所选服务。

第一次成功的标准很具体。`hermes` 命令可以找到，`doctor` 检查没有阻断项，单次对话返回模型回复。若失败，先按命令不存在、凭证错误、模型不可用、网络失败四类定位。

### 做一次真实的工具任务

在你用于学习的目录里创建日志，再启动会话。

```bash
mkdir -p hermes-lab
cd hermes-lab
printf 'INFO request ok\nERROR timeout order=1001\nERROR timeout order=1002\n' > app.log
hermes
```

向 Hermes 输入下面这段话。

```text
读取当前目录的 app.log，统计 ERROR 行数。
把统计口径、数量和原始证据行写入 report.md。
完成后读回 report.md，检查统计与原文一致。
```

这个任务同时练习读取、统计、写入和验证。验收时应看到两条 `ERROR` 记录，并且 `report.md` 保留对应原始行。观察工具记录，可以知道它是否真的读过文件。

交互入口包括经典终端 `hermes`、终端界面 `hermes --tui`，以及单次执行 `hermes chat -q "任务"`。浏览器管理界面可用 `hermes dashboard` 启动，通常监听本地 `9119` 端口，适合查看会话、配置、日志和任务。[CLI 使用说明](https://hermes-agent.nousresearch.com/docs/user-guide/cli)

## 四、配置与 Profile，先分清“程序”和“状态”

### 配置放在哪里

安装后的代码负责运行程序，Hermes home 目录保存用户状态。理解后者的内容，才能知道备份什么、排查哪里。

```text
~/.hermes/
├── config.yaml       # 模型、工具、压缩、网关等配置
├── .env              # API Key 等环境变量
├── auth.json         # OAuth 等认证状态
├── SOUL.md           # 长期身份与表达风格
├── state.db          # 会话与消息的 SQLite 数据库
├── memories/         # MEMORY.md、USER.md
├── skills/           # 工作流程与参考资料
├── skill-bundles/    # 多个技能的组合入口
├── cron/             # 调度定义和运行输出
├── sessions/         # 会话相关文件
└── logs/             # 诊断与运行日志
```

常见操作如下。命令中的路径均属于当前 Profile。

```bash
hermes config
hermes config edit
hermes config set compression.enabled true
```

修改配置后，要检查它由哪一个进程读取。有些设置可动态刷新，有些需要新建会话或重启 Gateway。排查“配置没生效”时，确认当前 Profile、配置文件路径、环境变量覆盖和运行中的进程。[配置参考](https://hermes-agent.nousresearch.com/docs/user-guide/configuration)

### Profile 为什么有用

**Profile**为不同用途提供独立的配置与状态目录。可以给研发助手和资料研究助手分别设置模型、工具、会话、技能、记忆与定时任务。

```bash
hermes profile create research-demo
hermes -p research-demo setup
hermes -p research-demo chat
```

创建后先检查新 Profile 的模型与认证状态。当前版本可以继承创建来源的模型和部分凭证，`setup` 用于补充或调整配置。生成的同名命令别名可简化调用，例如 `research-demo chat`。别名将 `HERMES_HOME` 指向 `~/.hermes/profiles/research-demo`，程序从该目录读取状态。

克隆范围有版本差异。当前官方文档说明，`--clone` 会复制配置、技能、身份文件和精简记忆，`--clone-all` 还复制插件等更多状态，但排除会话历史、`state.db` 等历史数据。OAuth 登录还可能共享默认 Profile 的认证，尤其要核对单次使用的刷新令牌。导出归档可能包含敏感配置，应先检查导出范围。常用管理入口有 `profile list/show/describe/rename/export/import/delete`，`profile use` 可设置默认 Profile。[Profile 说明](https://hermes-agent.nousresearch.com/docs/user-guide/profiles)

Profile 解决应用状态的组织问题。进程仍可能使用同一个操作系统账户，文件访问边界需要靠文件权限、容器和服务授权建立。多个 Profile 同时运行 HTTP 服务时，还需要分配不同端口。

![两个 Profile 分别保存配置、会话和记忆，任务目录与外部账号权限需要另外配置](08-profile-boundaries.png){: width="1200" height="720" }

## 五、会话、压缩、记忆与技能分别保存什么

这是初学者最容易混淆的一组概念。可以先问自己，“我希望保存的是哪一种信息”。

| 信息 | 合适的位置 | 日志分析任务中的例子 |
| --- | --- | --- |
| 当前正在讨论的内容 | 当前会话上下文 | 刚读到的异常栈和本轮目标 |
| 过去发生过什么 | 会话历史与搜索 | 上个月如何处理过一次超时 |
| 跨任务仍重要的事实 | 持久记忆 | 项目使用 PostgreSQL，团队偏好中文报告 |
| 项目规则与架构 | 项目上下文文件 | 测试命令、目录职责、数据口径 |
| 可复用的操作方法 | Skill | 排查连接池耗尽的步骤和验收清单 |
| 长任务的状态与交接 | Kanban | 哪章已通过校验，哪项需要补证 |

![当前上下文、SQLite 会话档案、持久记忆、项目规则和技能各自承担不同的信息保存职责](02-state-and-memory.png){: width="1200" height="720" }

### 会话历史保存了什么

Hermes 使用 SQLite 数据库 `state.db` 保存会话元数据和完整消息历史。元数据记录会话 ID、来源、模型等信息，消息记录用户、助手和工具的交互。

**FTS5**是 SQLite 的全文检索扩展，让系统可以通过关键词定位历史消息。英文等文本可走常规全文索引，中文等 CJK 文本可借助 trigram 等索引策略改善子串搜索。Trigram 将连续三个字符作为索引单元。这里的历史检索首先是文本检索，查询结果再交给模型理解。

SQLite 的 **WAL（Write-Ahead Logging，预写日志）**模式有利于读写并存，同时仍需要协调写入。实际日志模式、索引和数据库表结构应以安装版本为准。[会话管理](https://hermes-agent.nousresearch.com/docs/user-guide/sessions)

```bash
hermes sessions list
hermes sessions browse
hermes --continue
hermes --resume "日志分析"
```

会话内可用 `/title 日志分析` 命名，`/history` 查看历史，`/new` 开始新会话，`/branch` 探索另一条对话路径。`/undo` 处理消息历史，文件系统变更需要检查点或版本管理恢复。`--checkpoints` 与 `/rollback` 提供文件检查点相关能力，使用前确认适用的文件范围。

恢复会话后，模型可以接着读取已有消息。外部命令、数据库写入和文件修改可能已经发生，继续执行前应先检查实际状态。Kanban 的重新执行也依赖已保存的任务和产物，不能从任意一行程序指令恢复。

运行中的补充信息也有不同投递方式。`/queue` 等待后续处理，`/steer` 在执行中补充方向，`/background` 启动独立后台会话，`/stop` 管理相关后台工作。`/goal` 和 `/subgoal` 可表达持续目标及完成条件，自动继续仍需要清晰验收和执行预算。

### 上下文压缩为什么必要

模型一次能处理的输入有上限，通常用 **Token**计量。Token 是模型分词后的基本单位，和字符、汉字、单词都没有固定换算比例。系统指令、工具描述、历史消息、工具结果和图片载荷都会占用上下文。

当对话变长，Hermes 可以用摘要压缩旧内容，同时保留近期消息。一个显式配置示例如下。

```yaml
compression:
  enabled: true
  threshold: 0.50
  target_ratio: 0.20
  protect_last_n: 20
```

这里的 `threshold` 控制触发阈值，`target_ratio` 参与计算近期尾部的保留预算，`protect_last_n` 保护最近若干消息。例如上下文窗口为 32,000 Token，按上述阈值计算的触发预算为 16,000 Token，近期尾部的比例预算约为 3,200 Token。实际保留量还受最近消息保护和工具消息边界影响，最终输入也包含头部与摘要。

理解压缩算法时，可以抓住六个步骤。

1. 清理体积大的旧工具输出，降低冗余。
2. 保留必要的头部与近期消息，边界对齐工具调用和返回结果。
3. 由 `auxiliary.compression` 指定的辅助模型生成结构化摘要，记录目标、约束、进展、决策、文件与下一步。
4. 将头部、摘要和尾部重新组合，处理孤立工具消息与历史图片载荷。
5. 再次压缩时更新已有摘要，继承仍然有效的信息。
6. 摘要失败时，按版本和配置决定回退或终止策略。

![压缩保留必要头部和近期消息，将中间历史整理为结构化摘要，工具调用及其结果保持配对](07-context-compression.png){: width="1200" height="720" }

摘要长度预算、旧输出清理阈值属于实现细节。压缩模型需要能容纳待摘要输入，窗口过小会损失中间内容。关键业务约束与中间产物适合另外保存到文件，后续通过路径读回。手动压缩可以使用 `/compress`。[上下文压缩配置](https://hermes-agent.nousresearch.com/docs/user-guide/configuration#context-compression)

### 如何找回过去的讨论

内置 `session_search` 支持三种用途。给出 `query` 和 `limit` 时查找相关会话，给出 `session_id`、`around_message_id`、`window` 时阅读命中位置附近的消息，缺少查询参数时浏览近期会话。

检索结果可能包括命中摘录、会话开头和结尾、锚点消息 ID 以及前后剩余消息数量。实际使用中，先找到候选会话，再展开命中附近的内容，可以少占上下文。关键词可能遗漏同义表达，因此任务名、错误码、文件名通常是较好的入口。

## 六、持久记忆保存关键事实，Skill 保存做事方法

### 内置记忆如何生效

Hermes 内置两份精简记忆，`MEMORY.md` 保存环境事实、项目约定和经验，`USER.md` 保存用户偏好与沟通习惯。官方文档给出的默认容量分别是 2200 与 1375 个字符，可以通过配置调整。

```yaml
memory:
  memory_enabled: true
  user_profile_enabled: true
  memory_char_limit: 2200
  user_char_limit: 1375
```

两份文件在会话开始时作为快照注入系统提示词。获准的写入会持久化，当前会话的系统提示词快照保持稳定，新快照在后续新会话加载。这有利于复用 **Prefix Cache（前缀缓存）**，即模型服务对相同输入前缀的计算缓存。当前工具响应仍可展示最新写入状态。若启用 `memory.write_approval`，先检查写入是否仍待审批，只有提交成功的内容才进入记忆文件。[持久记忆](https://hermes-agent.nousresearch.com/docs/user-guide/features/memory)

当前文档中的 `memory` 工具使用 `add`、`patch` 和 `remove`，也支持顶层 `operations` 批量操作。每次调用明确指定 `target` 为 `memory` 或 `user`，同一批操作使用同一个目标。`patch` 用唯一的 `old_text` 定位并修改条目中的一个片段，保留其余内容。较早接口中的 `replace` 会覆盖整个匹配条目，当前文档已改用 `patch`，调用时应核对实际 Schema。

内置记忆已注入系统提示词，工具无需另外提供 `read` 动作。超出容量时，需要先合并或删除旧条目。完全重复条目会被去重，写入还会经过安全扫描。

适合长期保存的是“项目使用 PostgreSQL 16”或“报告要附原始证据”。一次性的完整日志和大段代码适合留在文件或会话档案中。文件和事实发生变化后，记忆也要更新。

所谓“学习循环”，在这里主要体现为保存经验、检索历史和更新技能。模型权重是否发生变化，属于另外的训练流程。写入一份 `MEMORY.md` 就能改变后续输入，从而影响行为。

### 外部记忆提供商解决更大的知识量

需要大量跨会话信息、语义召回或用户建模时，可以接入外部 Memory Provider。**语义检索**按内容含义寻找相关信息，常与文本检索组合。它带来更丰富的召回方式，也增加存储、索引、同步与访问控制的工作。

| 提供商 | 可以重点了解的能力 |
| --- | --- |
| Honcho | 跨会话用户建模与上下文推理 |
| Mem0 | 事实提取、语义搜索和记忆去重 |
| OpenViking | 文件系统式知识层级与分层检索 |
| ByteRover | 开发流程中的持久知识组织 |
| Hindsight | 实体关系、多策略检索与综合 |
| Holographic | 本地事实存储与检索 |
| RetainDB | 结构化记忆与混合搜索 |
| Supermemory | 长期语义记忆与用户信息召回 |

上表覆盖常见选择，具体插件是否随安装包提供、是否需要从插件目录安装，以当前版本为准。价格与服务条款应在选型时单独确认。

```bash
hermes memory setup
hermes memory status
hermes memory off
```

外部 Provider 可参与上下文注入、预取、对话同步和记忆提取，具体生命周期由插件实现。它通常与内置记忆叠加，当前配置选择一个活动 Provider。多 Profile 场景还要核对外部服务的 workspace、用户标识和访问控制。[外部记忆提供商](https://hermes-agent.nousresearch.com/docs/user-guide/features/memory-providers)

## 七、工具、MCP、Skills、Hooks 和 Plugins 各管一层

如果你想给 Agent 增加能力，可以先判断自己缺的是哪一部分。

| 扩展方式 | 主要作用 | 示例 |
| --- | --- | --- |
| Tool / Toolset | 提供可执行函数，并按组管理 | 读文件、执行命令、搜索网页 |
| MCP | 通过统一协议接入外部工具服务 | 连接公司内部知识库 |
| Skill | 说明何时、按什么步骤使用能力 | 连接池排障流程 |
| Hook | 在生命周期节点执行处理 | 调用前检查、调用后记指标 |
| Plugin | 分发并注册可执行扩展 | 打包工具、Hook、命令或 Provider |

![模型按技能中的步骤选择工具，MCP 接入外部服务，Hook 在调用边界处理事件，Plugin 负责分发扩展](03-extension-layers.png){: width="1200" height="720" }

### Toolsets 与终端执行环境

**Toolset**是一组相关工具的集合。按任务启用工具，能缩小可选范围，也能让权限与依赖更容易检查。

| 工具类别 | 典型用途 |
| --- | --- |
| Web 与 X 搜索 | 搜索网页、提取正文、查询帖子，需要相应后端或凭证 |
| 文件与终端 | 读取、修改文件，执行程序，管理进程 |
| 浏览器 | 与网页交互，读取页面和视觉信息 |
| 媒体 | 图像理解与生成、视频处理、语音合成 |
| Agent 编排 | 计划、澄清、代码执行与委派 |
| 记忆与历史 | 维护记忆，搜索过去会话 |
| 自动化与投递 | 定时执行，发送消息 |
| 集成 | MCP、Home Assistant 及其他服务 |

```bash
hermes tools list
hermes tools
hermes chat --toolsets terminal,file -q "读取当前目录的 app.log，统计 ERROR 行数"
```

工具的具体名称、默认启用状态和依赖可能变化，例如媒体能力往往需要额外启用工具集和配置服务。会话内可以用 `/tools` 和 `/toolsets` 检查。[工具与工具集](https://hermes-agent.nousresearch.com/docs/user-guide/features/tools)

终端后端决定命令在哪里运行。`local` 使用本机，`docker` 使用容器，`ssh` 在远程主机执行，Daytona、Modal 等可提供云端工作环境。Singularity 一类环境可能通过插件接入。

下面采用官方配置示例中的 Docker 镜像。运行前需要可用的 Docker 环境，镜像中的依赖要覆盖任务需要。

```yaml
terminal:
  backend: docker
  docker_image: "nousresearch/hermes-sandbox:desktop"
```

SSH 后端的主配置为 `terminal.backend: ssh`，主机、用户与私钥路径通过 `TERMINAL_SSH_HOST`、`TERMINAL_SSH_USER`、`TERMINAL_SSH_KEY` 等环境变量配置。容器挂载、网络访问和远程账户权限决定实际执行范围。读写本地项目时，要确认宿主机路径与沙箱路径的对应关系。[终端后端配置](https://hermes-agent.nousresearch.com/docs/user-guide/configuration#terminal-backend-configuration)

## 八、MCP，把已有服务接成模型可调用的工具

**MCP（Model Context Protocol，模型上下文协议）**定义宿主与外部工具服务之间的交互方式。Hermes 作为客户端连接 MCP Server，发现其提供的工具，并将可用工具描述交给模型。

对于后端工程师，可以把一个 MCP Server 理解为面向模型宿主的服务适配层。例如已有工单服务提供 HTTP API，MCP Server 可以把它包装成 `search_tickets`、`get_ticket` 等语义明确的工具。

### 两种常见连接方式

- **stdio**。Hermes 启动本地子进程，通过标准输入和标准输出交换协议消息。适合本地文件与开发工具。
- **HTTP**。Hermes 连接远程服务端点。适合共享的企业服务，需要考虑认证、超时和网络可达性。

下面是一个文件系统 MCP 示例。先准备练习目录，将路径替换为本机真实的绝对路径。运行它需要 Node.js、`npx` 和网络访问能力。

```yaml
mcp_servers:
  project_fs:
    command: "npx"
    args:
      - "-y"
      - "@modelcontextprotocol/server-filesystem"
      - "/absolute/path/to/hermes-lab"
    tools:
      include: [read_file, list_directory]
      resources: false
      prompts: false
```

```bash
hermes mcp list
hermes mcp test project_fs
```

连接成功后，尝试让 Agent 列出练习目录并读取 `app.log`。`tools.include` 控制加载哪些工具，工具名应以服务实际返回的列表为准。文件系统 Server 的授权目录与底层权限控制文件访问范围。正式复用时可固定已验证的包版本。[Hermes MCP 集成](https://hermes-agent.nousresearch.com/docs/user-guide/features/mcp)

HTTP Server 的典型配置包含 `url` 和 `headers`，例如通过 `Authorization` 传递凭证。`timeout` 约束工具调用，`connect_timeout` 约束连接建立，`enabled` 控制是否连接。支持的服务可通过 OAuth 认证。**PKCE（Proof Key for Code Exchange）**使用一次性的校验值保护授权码交换。

几个配置细节值得单独记住。

- 同时配置 `include` 和 `exclude` 时，Hermes 的筛选规则以 `include` 为优先。避免用一份含糊的混合列表表达权限意图。
- `resources` 和 `prompts` 分别控制资源、提示模板等附加协议能力。
- `supports_parallel_tool_calls` 表达服务器工具的并发能力，实际并发还受传输方式与其他协议功能影响。
- `hermes mcp configure` 管理工具开关，`mcp remove` 移除配置。会话中的重载入口随版本可能表现为 `/reload-mcp` 或统一的 `/reload mcp`，可先查看 `/help`。

服务提供方仍应校验身份、对象权限和参数。例如只给机器人一个只读工单账号，才能让“只读查单”的访问边界在服务端落实。

## 九、写一个 Skill，把经验变成可复用流程

**Skill**通常由一份 `SKILL.md` 和可选的脚本、模板、资料组成。它让 Agent 知道何时采用某种方法、按什么顺序执行，以及怎样验收。

例如你希望日志报告每次都包含统计口径、原始证据和未知项。可以将下面内容保存为 `~/.hermes/skills/log-review/SKILL.md`。

```markdown
---
name: log-review
description: 分析本地日志，输出包含统计口径和原始证据的报告。
---

# 日志复核

## 适用场景
用户要求分析日志、统计错误或定位超时时使用。

## 执行步骤
1. 确认文件路径、时间范围和错误判定规则。
2. 读取日志，使用确定性程序统计。
3. 保存数量、原始证据行和仍需确认的信息。
4. 读回报告，对照日志核验。

## 验收
计数可复算，每个判断都能指向原始日志。
```

在模型与文件工具已配置的前提下，可以这样使用。

```bash
hermes skills list
hermes chat --skills log-review -q "分析当前目录的 app.log，写入 report.md"
```

安装的技能也可作为斜杠命令调用，例如 `/log-review`。技能不会凭空增加执行工具，使用日志读取流程仍需要相应文件工具。[Skills 说明](https://hermes-agent.nousresearch.com/docs/user-guide/features/skills)

### 渐进加载让技能可以容纳更多资料

一个较完整的技能可以这样组织。

```text
log-review/
├── SKILL.md
├── references/       # 错误分类、平台差异
├── templates/        # 报告模板
├── scripts/          # 可复算的统计程序
└── assets/           # 示例数据与图片
```

核心说明要短，详细资料在需要时读取。文件开头由 `---` 包围的 YAML 元数据称为 **Front matter**，可以声明 `version`、`platforms` 和 `metadata.hermes`。其中 `tags`、`category` 用于组织，`requires_tools` / `requires_toolsets` 声明技能可见时需要的能力，`fallback_for_tools` / `fallback_for_toolsets` 让备用技能在指定能力不可用时显示。

`metadata.hermes.config` 可以声明普通配置，值从 `skills.config` 解析。`required_environment_variables` 声明需要的环境变量，配置完成后可传给对应脚本环境。这样可以将通用操作步骤、运行参数和凭证分开放置。

Hermes 支持通过 `skills.external_dirs` 扫描共享技能目录。本地同名技能优先，缺失外部目录会被跳过。可写的外部目录也可能被技能管理工具修改，共享技能的维护规则需要和文件权限一起设计。

### Bundle 适合经常一起使用的技能

如果日志复核和报告写作总是一起使用，可以通过 `hermes bundles create` 建立技能组合。Bundle 用 YAML 列出 `name`、`description`、`skills` 与可选 `instruction`，调用时加载这些技能并形成一条用户消息。

例如两个技能已安装时，可以将下面内容保存为当前 Profile 下的 `skill-bundles/log-report.yaml`，再用 `/log-report` 调用。

```yaml
name: log-report
description: 统计日志并按统一模板生成报告
skills: [log-review, report-writing]
instruction: 先复核原始日志，再生成包含证据行的报告。
```

Bundle 的技能要提前安装。缺失条目会提示并跳过，同名命令冲突时 Bundle 优先。CLI、TUI、Dashboard 与 Gateway 可使用这一入口，管理命令包括 `bundles list/show/create/delete/reload`。

### 媒体结果如何传回聊天平台

Skill 生成图表后，Gateway 可以识别回复中的媒体绝对路径，并按平台能力发送附件。`[[as_document]]` 用于作为文档附件投递，`[[audio_as_voice]]` 可将音频按语音消息处理。要先确认文件位于 Gateway 可访问的执行环境中，再验证目标平台的实际投递结果。

## 十、Agent 如何维护技能，Curator 又做什么

### 从一次成功任务中提炼经验

`skill_manage` 允许 Agent 创建和修改技能，支持 `create`、`patch`、`edit`、`delete`、`write_file`、`remove_file` 等操作。合适的沉淀对象包括复杂问题的排查路径、经过验证的环境修复步骤、用户纠正后确认有效的工作方法。

维护时优先修补已经使用的技能，其次扩展已有通用技能。长资料放进支持文件，确实没有合适技能时再创建新项。系统提示、工具说明与后台 review 都可能推动这一过程。启用 `skills.write_approval` 后，`skill_manage` 的变更先进入待审批区，可通过 `/skills pending` 和 `/skills diff` 查看。把每一个简单问答都变成新技能，会增加重复项和检索负担。

### Curator 维护技能库的生命周期

**Curator**负责检查技能的使用情况，标记陈旧项、归档长期闲置项，并可调用辅助模型审查重叠内容。它由启动或后台维护时的空闲检查触发，自动运行会考虑启用状态、暂停状态、距上次运行的时间和空闲时长。

确定性状态迁移与模型合并审查是两条独立路径。前者推动技能从 `active` 进入 `stale`，再进入 `archived`。后者由 `consolidate` 控制，并有额外推理成本。下面是显式选择的一组保守维护参数，30 天标记陈旧、90 天归档。

```yaml
curator:
  enabled: true
  interval_hours: 168
  min_idle_hours: 2
  stale_after_days: 30
  archive_after_days: 90
  consolidate: false
```

不同版本的默认值有变化，当前官方文档给出的陈旧与归档默认值为 14 和 30 天。把希望采用的数值写进配置，可以让维护策略更明确。首次没有运行基准时，会先记录时间，再等待一个间隔。`auxiliary.curator` 可以单独指定维护模型。[Curator 说明](https://hermes-agent.nousresearch.com/docs/user-guide/features/curator)

```bash
hermes curator status
hermes curator run --dry-run
hermes curator pin log-review
```

`pin` 防止技能被自动归档或删除，内容仍可修补。需要完整禁止修改时，应查看当前版本的锁定能力或使用文件权限。管理入口还包括 `run --background`、`pause/resume`、`unpin`、`restore`、`backup` 和 `rollback`。

维护范围需要特别检查。内置技能和 Hub 技能有来源清单，手写、Agent 创建和外部目录中的技能可能进入维护范围。新版本还可能提供额外豁免和开关。使用记录通常保存在 `.usage.json`，其中包含使用次数、查看次数、修补次数、最近使用时间、生命周期状态和固定状态。运行报告位于 `logs/curator/`，可分别读取 `run.json` 和 `REPORT.md`。

当前文档说明，模型合并审查前会对技能树建立快照，通常保存在 `skills/.curator_backups/`。手动变更前也可以执行 `hermes curator backup --reason before-edit`。恢复时先用 `hermes curator rollback --list` 确认备份，再选择目标恢复。自动归档、合并审查和快照恢复的范围需要分别核对。[Curator 备份与回滚](https://hermes-agent.nousresearch.com/docs/user-guide/features/curator#backups-and-rollback)

## 十一、项目上下文与 SOUL，让 Agent 进入正确的工作环境

Agent 刚进入仓库时，通常不知道测试命令、模块边界和团队规范。把稳定规则写进项目上下文文件，可以减少每次重复交代的内容。

Hermes 支持 `.hermes.md` / `HERMES.md`、`AGENTS.override.md`、`AGENTS.md`、`CLAUDE.md`、`.cursorrules` 和 `.cursor/rules/*.mdc` 等文件。启动时按优先级选择项目上下文类型，通常从 Hermes 专用文件开始，再检查 AGENTS 系列、CLAUDE 和 Cursor 规则。同目录有 `AGENTS.override.md` 时，个人覆盖文件取代该目录的 `AGENTS.md`。

选择 AGENTS 系列上下文时，当前版本可沿 Git 根目录到启动目录合并规则，更深目录的约束出现在后面。执行过程中，Hermes 还会根据工具参数中的路径发现子目录规则，并将新内容附到工具结果中。把规则放在对应目录，可以让通用约定和局部约定各有归属。

一个用于练习的 `AGENTS.md` 可以很短。

```markdown
# 项目约定

- 当前目录中的 app.log 是本次练习数据。
- 错误统计按包含 ERROR 的完整行计数。
- 报告保留原始证据行，并注明统计范围。
- 修改 report.md 后读回核对。
```

加载过程包括读取、安全扫描、长度限制与拼接。启动时的长度限制可用 `context_file_max_chars` 配置，渐进加载有独立的预览上限。较长文件可能截断，深层目录的规则也可能在访问对应路径后才出现。遇到截断提示时，再用文件工具读取所需段落。[上下文文件](https://hermes-agent.nousresearch.com/docs/user-guide/features/context-files)

安全扫描会检查常见的提示词覆盖、凭证外传、隐藏 HTML 内容和不可见字符。命中风险模式的项目规则可能被阻止加载，需要检查告警和实际加载结果。**提示词注入**是外部内容试图改变 Agent 的指令或执行目标，例如网页中的一段话要求它上传凭证。扫描有助于发现模式，调用服务时仍需要执行层校验权限。

`SOUL.md` 保存长期身份、语气与表达方式，位于当前 `HERMES_HOME`，独立于项目规则加载。项目目录、测试流程和架构约定放在项目上下文里更容易维护。缺失文件时可以生成初始内容，当前文档说明空文件不会额外注入 SOUL 文本。`/personality` 提供会话级风格调整，例如 `concise`、`technical`、`teacher`。

## 十二、Hooks 与 Plugins，让工程约束进入执行过程

### Hook 是生命周期上的处理函数

后端服务常用拦截器记录耗时、检查参数、注入上下文。**Hook**具有相似用途，它在 Agent 生命周期中的指定位置运行处理逻辑。

| 类型 | 声明方式 | 适合处理的内容 |
| --- | --- | --- |
| Shell Hook | `config.yaml` 的 `hooks` | 单文件脚本、轻量审计、通知 |
| Plugin Hook | 插件中 `ctx.register_hook()` | Python 工具策略、指标、上下文处理 |
| Gateway Hook | `hooks/<name>/HOOK.yaml` 与 `handler.py` | 网关启动、平台会话、命令事件 |

工具调用前的 `pre_tool_call` 可返回阻止等指令，`post_tool_call` 适合记录结果。`pre_llm_call` 可补充上下文，`post_llm_call` 可观察调用完成。会话类事件、`subagent_stop` 和审批前后事件可用于资源清理和状态通知。结果变换类 Hook，例如 `transform_tool_result`、`transform_terminal_output`、`transform_llm_output`，用于相应输出阶段。

不同事件允许的返回值与失败策略有差异，要按事件契约实现。例如观察型回调的返回值通常会被忽略，而工具调用前的策略回调可以影响执行。[Hooks 契约](https://hermes-agent.nousresearch.com/docs/user-guide/features/hooks)

### 一个可独立测试的审计脚本

Shell Hook 通过标准输入接收 JSON，标准输出用于返回协议结果。下面只记录事件、会话 ID 和工具名称，日志写向标准错误。

保存为 `audit_hook.py`。

```python
import json
import sys

payload = json.load(sys.stdin)
record = {
    "event": payload.get("hook_event_name"),
    "session_id": payload.get("session_id"),
    "tool": payload.get("tool_name"),
}
print(json.dumps(record, ensure_ascii=False), file=sys.stderr)
print("{}")
```

先独立运行，检查输入输出协议。

```bash
printf '%s' '{"hook_event_name":"post_tool_call","session_id":"demo","tool_name":"read_file"}' | python3 audit_hook.py
```

再将脚本放到固定位置，在当前 Profile 的配置中注册。把下面两个绝对路径分别改成 Python 解释器和脚本的实际路径。

```yaml
hooks:
  post_tool_call:
    - command: "/absolute/path/to/python3 /absolute/path/to/audit_hook.py"
      timeout: 10
```

Shell Hook 首次使用会按事件和命令组合请求信任。插件回调通过插件启用机制加载，Gateway Hook 则采用目录放置信任规则。`HOOK.yaml` 可以订阅 `gateway:startup`、`session:*`、`agent:*`、`command:*` 等事件。

同一机制也能接通知脚本。等待危险操作审批时可监听 `pre_approval_request`，澄清工具返回时可监听匹配 `clarify` 的 `post_tool_call`，回合结束时可根据 `on_session_end` 的结果字段决定是否通知。事件名中的 session 和实际会话销毁时机存在版本差异，应按载荷中的完成、失败或中断信息判断。日志中也应限制参数和输出的记录范围。

### Plugin 适合打包可执行扩展

**Plugin**可以注册工具、Hook、斜杠命令、CLI 命令，也能附带技能和模板。Provider 插件可以扩展模型、记忆、上下文引擎与媒体后端，平台插件可以接入新的 Gateway 渠道。

用户插件通常具有下面的结构。

```text
~/.hermes/plugins/my-plugin/
├── plugin.yaml
└── __init__.py       # 定义 register(ctx)
```

插件来源包括内置目录、用户目录和 Python 包声明的注册入口（entry points）等。当前网关架构在进程启动时发现插件，用户插件应安装到 Profile 的插件目录并显式启用。较早版本支持通过 `HERMES_ENABLE_PROJECT_PLUGINS` 信任项目插件目录，当前官方文档说明该开关已不能让网关加载项目插件。普通插件的“被发现”和“已启用”是两步，同名覆盖与禁用优先级也会影响最终加载结果。

```bash
hermes plugins list
hermes plugins enable my-plugin
```

使用前应先安装或准备真实的插件文件。`plugins install/update/remove/disable` 负责生命周期管理，`plugins.enabled` 与 `plugins.disabled` 控制加载。需要一套能跨项目安装的工具和流程时，再将它们封装成 Plugin。[插件系统](https://hermes-agent.nousresearch.com/docs/user-guide/features/plugins)

## 十三、Gateway，把终端里的助手接到外部入口

**Gateway（网关）**负责连接消息平台、接收消息、定位会话、调用 Agent，再把回复送回去。它还承载定时调度等后台能力。Telegram、Discord、Slack、飞书、微信等渠道的可用性，取决于平台适配器与插件安装状态。

```bash
hermes gateway setup
hermes gateway
```

前台验证成功后，可以使用 `gateway install`、`start`、`status`、`stop` 管理相应服务。Linux 和 macOS 的服务实现不同，安装结果需要通过 `status` 和平台上的一次真实对话验证。[消息网关](https://hermes-agent.nousresearch.com/docs/user-guide/messaging)

### 允许连接的人与允许执行的命令

网关接入需要先建立用户访问边界。可以配置平台允许用户，例如 `TELEGRAM_ALLOWED_USERS`，或通用的 `GATEWAY_ALLOWED_USERS`。支持私信配对的平台还可先生成配对码，由管理员在本机执行 `hermes pairing approve`，之后通过 `pairing list/revoke` 管理。

已允许用户还可以区分管理员和普通用户。平台配置中的 `allow_admin_from`、`user_allowed_commands` 及群组对应字段决定斜杠命令权限，`/whoami` 可以帮助核对实际身份和命令范围。某个作用域未配置管理员分层时，已允许用户可能获得完整命令权限，应检查该平台的具体规则。

会话通常按平台和聊天来源路由。较早版本提供 `session_reset`，包括 `none`、`idle`、`daily`、`both` 等模式，以及按聊天类型、平台覆盖的重置策略。当前官方文档说明核心已忽略这些旧重置设置，平台聊天默认保持连续会话，需要显式建立新会话或重置。部署时应确认安装版本的行为，明确会话边界和记忆快照刷新的时机。[Gateway 会话说明](https://hermes-agent.nousresearch.com/docs/user-guide/sessions)

### 通过兼容 API 接入已有前端

Hermes 的 API Server 可以提供兼容 OpenAI 格式的 HTTP 入口。下面先在当前 shell 中设置凭证，再将网关放到后台，以便继续执行客户端命令。

```bash
export API_SERVER_ENABLED=true
export API_SERVER_HOST=127.0.0.1
export API_SERVER_PORT=8642
export API_SERVER_KEY="$(python3 -c 'import secrets; print(secrets.token_urlsafe(32))')"
hermes gateway &
gateway_pid=$!
```

这个示例将网关放到后台，在同一个终端继续执行客户端命令，使二者使用同一个 Key。确认日志显示端口已监听后再进行验证。已有 Gateway 时，先核对进程和端口，选择一个可用实例。需要长期保留配置时，可将相应变量配置到当前 Profile 的 `.env`。

健康检查与模型列表是最窄的连通性验证。

```bash
curl -fsS http://127.0.0.1:8642/health
curl -fsS -H "Authorization: Bearer $API_SERVER_KEY" \
  http://127.0.0.1:8642/v1/models
```

健康检查验证进程可达，模型列表验证认证和模型发现。接下来再发一次聊天请求，观察 Agent 是否返回结果。默认 Profile 的模型 ID 通常是 `hermes-agent`，若列表返回其他 ID，修改请求中的 `model`。

```bash
curl -fsS http://127.0.0.1:8642/v1/chat/completions \
  -H "Authorization: Bearer $API_SERVER_KEY" \
  -H "Content-Type: application/json" \
  -d '{"model":"hermes-agent","messages":[{"role":"user","content":"用一句话解释连接池"}]}'
```

练习完成后，使用 `kill "$gateway_pid"` 结束本例启动的后台进程。

模型 ID 应使用 `/v1/models` 实际返回值。接 Open WebUI 等前端时，配置 API 基地址、Key 和模型即可继续验证。Docker 容器中的 `localhost` 指向容器自身，访问宿主机需要使用可达的宿主机地址，例如 Docker Desktop 的 `host.docker.internal`，并相应配置监听与网络访问。前端运行位置决定访问路径。[API Server](https://hermes-agent.nousresearch.com/docs/user-guide/features/api-server) · [Open WebUI 接入](https://hermes-agent.nousresearch.com/docs/user-guide/messaging/open-webui)

## 十四、Cron，让一个任务按时运行

**Cron**负责在指定时间启动工作。对熟悉定时任务的后端工程师而言，需要新增理解的是每次执行如何创建 Agent 会话、注入技能、读取上游输出和投递结果。

下面创建一个每天在北京时间 9 点生成摘要的任务，结果只保存在本地。前提是已经配置模型和搜索工具。

```bash
hermes cron create "0 9 * * *" \
  "查阅指定项目的官方发布说明，汇总新变化，附来源和抓取时间" \
  --timezone Asia/Shanghai \
  --deliver local \
  --name release-brief
hermes cron list
hermes cron status
```

Gateway 需要保持运行。默认调度循环约每 60 秒检查一次到期任务，因此需要按分钟级调度理解执行时点。每次 Agent 作业会建立独立会话，可以附加一个或多个技能。任务定义和输出通常分别保存在 `cron/jobs.json` 与 `cron/output/<job_id>/`。[Cron 说明](https://hermes-agent.nousresearch.com/docs/user-guide/features/cron)

![定时调度器启动独立任务会话，保存输出后投递，context_from 将上游最近完成结果交给下游](04-cron-flow.png){: width="1200" height="720" }

### 调度、执行、投递要分别检查

| 层面 | 常见配置与观察点 |
| --- | --- |
| 调度 | 一次性延迟、循环间隔、Cron 表达式、ISO 时间、时区 |
| 执行 | prompt、`--skill`、`--workdir`、工具集、脚本、执行预算 |
| 投递 | `local`、`origin`、平台 home channel、指定聊天或多个目标 |

`30m` 表示延迟后执行一次，`every 30m` 表示周期执行，`0 9 * * 1-5` 表示周一到周五 9 点执行。该表达式按星期筛选，法定节假日和调休需要额外的业务日历判断。

管理入口有 `cron list/edit/pause/resume/run/remove`，`cron tick` 可触发一次到期检查。`--repeat` 控制重复次数，技能支持增加、移除和清空。`run` 的实际触发方式和 Gateway 状态需要一起观察。

`deliver` 可以选择 `local`、`origin`、某个平台、`platform:chat_id` 或多个目标。成功执行与成功投递应分别记录。本地输出有助于判断模型是否完成，投递日志有助于判断消息是否送达。部分版本支持 `[SILENT]` 前缀、响应包装开关等静默投递机制，失败通知另行处理。

Agent 可以通过统一 Cron 管理工具创建任务。较早接口称 `cronjob`，当前官方文档使用 `cronjob_manage`，具体工具 Schema 应以当前安装为准。默认的 Cron 运行环境会限制递归创建任务，避免无界调度。

### 一个完全跳过模型的定时脚本

如果只是固定心跳检查，可以直接运行脚本。把下面内容保存到当前 Profile 的 `scripts/heartbeat.py`，先创建该目录。

```python
from datetime import datetime, timezone

print(f"heartbeat {datetime.now(timezone.utc).isoformat()}")
```

```bash
hermes cron create "every 5m" \
  --no-agent \
  --script heartbeat.py \
  --deliver local \
  --name heartbeat-demo
```

`--no-agent` 直接运行脚本并处理标准输出。脚本路径、执行解释器和超时受 Cron 规则限制，`cron.script_timeout_seconds` 可配置超时。正式心跳检测可在这个脚本中加入 HTTP 状态码检查，先验证成功、超时和非零退出码三种结果。[纯脚本定时任务](https://hermes-agent.nousresearch.com/docs/guides/cron-script-only)

### context_from 怎样串联上下游

`context_from` 可以把一个或多个上游任务最近完成的输出追加到当前任务输入。它适合“收集材料 → 分类 → 生成简报”，多个输出按指定顺序拼接，并受注入长度限制。

可以先创建收集任务并取得任务 ID，再要求 Agent 通过 Cron 管理工具将该 ID 写入分类任务的 `context_from`。任务 ID 建立了输出关联，是否读到本轮数据还需要检查批次和完成时间。

需要留意数据批次。下游可能读到上游上一轮已完成结果，特别是本轮上游还没结束时。要求同一批次严格顺序完成，可以把步骤放进同一脚本或同一 Agent 任务，或者使用带依赖状态的 Kanban。数据中保留生成时间、批次 ID 和来源，可以帮助下游验证输入是否符合要求。

## 十五、Delegation，把边界清晰的子问题交出去

**Delegation（委派）**适合把一个目标拆成少量可独立判断的子问题。例如评估消息队列时，分别调查存储机制、运维要求和客户端生态，再由父 Agent 综合结果。

下面展示 Agent 工具调用的参数形状。它需要在 Hermes 的工具调用环境中使用。

```text
delegate_task(
    goal="整理项目 A 官方文档中的消息保留机制",
    context="目标是选型比较。仅查官方资料，记录 URL、版本和未知项。",
    toolsets=["web"]
)
```

`tasks` 数组可以批量提交多个子任务。顶层委派可后台执行并在结束后回传结果，结果顺序和回传方式受当前版本及运行界面影响。并发上限可通过 `delegation.max_concurrent_children` 显式设置，例如先设为 `3` 控制开销，具体默认值随版本变化。[子 Agent 委派](https://hermes-agent.nousresearch.com/docs/user-guide/features/delegation)

### 子 Agent 需要一份完整的任务说明

子 Agent 使用全新的对话。它依靠父 Agent 传入的 `goal` 和 `context` 获得本任务背景，父会话中的约束应明确转交。

一份好的委派包含目标、输入位置、允许来源、操作范围、输出位置、验收标准和未知项处理。让子 Agent “继续刚才的工作”，容易缺少关键前提。

工具集可限制为 `web`，或 `terminal,file` 等组合。叶子 Agent 在澄清、长期记忆、消息发送和再次委派等方面有额外限制，具体可用工具以运行时暴露的 Schema 为准。父 Agent 应保留用户沟通和最终验收职责。

默认可以采用一层委派。确有需要时，通过 `max_spawn_depth` 和 `orchestrator_enabled` 配合 `role="orchestrator"` 开启嵌套。深度、并发、每个子任务迭代预算需要一起限制。

上下文分开后，共享文件仍可能被多个进程访问。给不同子任务分配不同输出文件，汇总任务统一收口，可以减少覆盖冲突。多 Agent 的收益来自可并行的独立工作量，最终仍需要用正确率、成本和耗时验证收益。

## 十六、Kanban，把协作过程保存成可恢复的工作队列

任务跨越较长时间、需要人工介入或中途恢复时，往往需要持久的任务状态与交接记录。**Kanban**提供共享看板，把依赖、评论、认领、心跳和结果保存在数据库中，由多个 Profile 执行工作。

![用户通过控制入口管理看板，调度器原子认领就绪任务并启动 Worker，Worker 将结果和交接写回数据库](05-kanban-runtime.png){: width="1200" height="720" }

### 九个概念对应一套任务系统

| 概念 | 含义 |
| --- | --- |
| Board | 一组任务及其数据库、工作空间、日志 |
| Task | 有目标、负责人、状态和输出约定的工作单元 |
| Link | 上游任务到下游任务的依赖 |
| Comment | 人或 Agent 留下的持久交接与反馈 |
| Event | 创建、认领、完成、阻塞和运行异常等审计记录 |
| Workspace | Worker 的工作目录，可以是 scratch、指定目录或 worktree |
| Dispatcher | 推进就绪任务，认领并启动 Worker 的调度器 |
| Worker | 按任务指定的 Profile 和 Workspace 运行的受管执行单元 |
| Tenant | 为客户、项目或账号标记业务上下文的字段 |

Board 可使用独立 SQLite 数据库，默认看板与命名看板的路径不同。Worker 启动时会获得所属 Board 与任务环境信息，工作输入和交接经由看板及文件传递。

Workspace 的生命周期影响产物交接。当前文档说明，`scratch` 目录在任务完成后会清理，需保留的文件应通过 `artifacts` 等交付字段登记，系统会复制到持久附件存储。长研究项目适合显式绑定 `dir:<绝对路径>`，让所有 Worker 在固定项目目录中读写各自负责的文件。下游只读取已保存并通过验收的产物。[Workspace 与产物保存](https://hermes-agent.nousresearch.com/docs/user-guide/features/kanban#core-concepts)

### 从任务状态理解执行过程

主路径可以理解为 `todo → ready → running → done`。依赖满足后进入 `ready`，调度器认领后进入 `running`，产物保存和验收完成后提交 `done`。

其他常见状态包括待澄清或拆解的 `triage`、待处理的 `blocked`、等待验证的 `review` 和归档的 `archived`。当前文档将延后执行表示为 `scheduled_at` 时间字段，旧资料中的 `scheduled` 状态应按安装版本核对。研究流程以“上游校验通过且任务完成”作为下游放行条件，保留明确的验收记录。

调度器通过 **CAS（Compare-And-Swap，比较并交换）**等原子认领机制，避免多个调度者同时正常认领同一任务。Worker 定期上报心跳，调度器可识别崩溃、超时和失效认领。数据库认领解决调度竞争，实际业务操作仍要处理重复执行，例如用业务唯一键避免重复创建工单。

Worker 的典型生命周期如下。

1. 调用 `kanban_show()` 读取任务、上游交接、历史运行记录与完整评论。
2. 进入绑定的 Workspace，按输入、输出与权限约束执行。
3. 通过 `kanban_heartbeat()` 上报状态。
4. 保存产物后调用 `kanban_complete()`，缺输入或遇到问题时调用 `kanban_block()` 并留下具体反馈。

Tenant 会保存在任务与进程环境中，并可由子任务继承。数据访问还需要独立 Workspace、服务端权限和相应 Profile 策略支持，尤其要检查共享记忆中的租户信息。[Kanban 机制](https://hermes-agent.nousresearch.com/docs/user-guide/features/kanban)

### 能组织成哪些协作模式

- **扇出**。多个研究任务并行调查不同问题。
- **流水线**。检索、分析、写作和校验顺序推进。
- **扇入**。综合任务等待全部前置章节完成。
- **人工介入**。Worker 留下问题并阻塞，用户评论后解除阻塞。
- **长期日志**。同一个 Profile 周期性处理同类任务，用看板保存审计时间线。
- **批量对象作业**。一个 Profile 处理多个客户或服务，每个对象绑定相应 Workspace。

### 拆任务与调度任务是两种职责

Dispatcher 负责依赖和执行状态。**Decomposer（分解器）**读取 `triage` 目标与 Profile 描述，形成子任务图。**Orchestrator（编排者）**在汇总阶段判断整体目标是否达成，处理追加工作和阻塞。

自动拆解可由 `kanban.auto_decompose` 控制，也能通过 `hermes kanban decompose <id>` 手动触发。拆解后，原任务可以成为等待子任务完成的汇总任务，由 `kanban.orchestrator_profile` 指定的 Profile 验收。辅助模型可分别承担分解与 Profile 描述生成。

学习时可先用 `hermes kanban init` 初始化，配置 Worker 后运行 Gateway，再通过 CLI 或 Dashboard 创建少量指定目录的任务。`kanban` 工具集需要在负责创建、查看任务的入口启用，API Server 等平台还可能有独立的工具集配置。

## 十七、完整案例，用六个角色完成一份可追溯的研究报告

现在把前面的能力组合起来。假设团队要研究“订单事件在数据库与消息队列之间怎样保证交付”，输出一份带来源、可校验、可版本化的技术报告。

这个案例使用 Profile、Skills 和 Kanban 组织流程。下面的角色、JSON 字段和任务约束属于应用层设计，可以按自己的团队需要实现。它们需要配套技能、任务创建逻辑和报告渲染程序。

### 1. 先确认问题，再创建整张任务图

研究开始前，负责人需要确认数据库类型、可靠性目标、数据规模、已有基础设施和交付范围。对这个例子，可以约定只研究公开文档，比较事务发件箱、CDC 和消息投递确认机制。事务发件箱将业务数据和待发送事件保存在同一个数据库事务中，CDC（变更数据捕获）从数据库变更记录中提取事件。报告需要交付结论、对比表、适用条件和未知项。

将确认后的方案保存为 `scheme.json`，项目状态保存在 `project.json`。方案通过后，为每个章节创建“检索 → 写作 → 章节校验”，再创建综合、结果校验和报告渲染任务，建立全部依赖。

![两个章节分别经过搜索、写作与校验后汇合，随后进行综合、结果校验与渲染，最终由负责人交付](06-research-dag.png){: width="1200" height="720" }

这里的 **DAG（Directed Acyclic Graph，有向无环图）**用于表达前置依赖。章节 A 与 B 可以并行，综合任务要等待两章都通过。返工可以创建新任务并调整依赖，让新的执行尝试留下记录。

### 2. 每个角色有明确的读写范围

| Profile | 主要职责 | 核心输入与输出 |
| --- | --- | --- |
| `research-lead` | 边界确认、方案、建图、巡检、处理阻塞、交付 | 更新项目、方案、任务约束和依赖 |
| `searcher` | 检索、来源评估、事实与冲突整理 | 方案 → `research.json` |
| `writer` | 把章节证据组织成正文、表格和图表说明 | 证据 → `section.json` |
| `reviewer` | 检查章节与最终结果，给出定位明确的反馈 | 证据与正文 → `validation.json` |
| `synthesizer` | 跨章节综合、保留引用、组装最终结果 | 已通过章节 → `research_result.json` |
| `renderer` | 从已验证结果确定性生成 HTML 和版本记录 | 最终结果 → HTML 与版本索引 |

可以为六个 Profile 分别编写专用 Skill。搜索角色可配置 `web`、`browser`、文件和必要的 MCP，写作、校验、综合角色主要使用文件工具，负责人需要 Kanban 与文件管理能力。工具集应按任务入口实际配置。

负责人负责让问题到达正确的 Worker，并维护项目状态。业务产物由相应角色修改，这样一次返工由谁完成、根据哪份输入完成，都有清晰记录。

搜索工具可选择已有可用的后端，例如 Tavily、Firecrawl 或其他支持的搜索服务，先验证搜索和正文提取。需要交互网页时再配置浏览器，内部资料可通过 MCP 接入。某个检索渠道失败，应在研究记录中留下未覆盖范围。

### 3. 用文件保存可交接的中间产物

项目目录可以放在 `~/.hermes/workspaces/deepresearch/<project_id>/`，项目编号采用时间与主题组合，例如 `dr-20261203-150000-event-delivery`。在多 Profile 场景中，将这个真实的绝对路径显式传给每个任务。

```text
<project_id>/
├── project.json
├── scheme.json
├── sections/
│   ├── s001/
│   │   ├── research.json
│   │   ├── section.json
│   │   └── validation.json
│   └── s002/
├── synthesis/synthesis.json
├── result/
│   ├── research_result.json
│   └── validation.json
└── reports/
    ├── index.json
    ├── current.html
    └── v001.html
```

`project.json` 记录 `project_id`、`workspace_path`、`stage`、`current_report_version` 和 `monitoring`。阶段可以覆盖 preparing、dispatching、searching、writing、reviewing、synthesizing、validating、rendering、delivering、completed。巡检字段保留已通过章节编号与上次任务状态摘要。

`scheme.json` 记录研究目标、关键问题、范围、假设、方法、检索策略、已知来源、章节大纲、交付物、验收条件和风险边界。每章包含 `section_id`、目标、关键问题与证据要求，下游通过章节编号读取相同的任务口径。

### 4. 子任务也需要接口契约

后端接口会定义请求、响应与错误。Agent 任务同样适合明确这些内容。

| 字段组 | 建议字段 |
| --- | --- |
| 身份 | `project_id`、`section_id`、`task_type` |
| 执行 | `assignee`、`skills`、`workspace_path` |
| 数据 | `inputs`、`outputs`、`dependencies` |
| 目标 | `objective`、`constraints`、`acceptance_criteria` |
| 尝试记录 | `attempt`、可选 `retry_of_task_id` |

`task_type` 可以使用 `search`、`section_write`、`section_review`、`synthesis`、`result_review`、`report_render`。角色与专属 Skill 建立固定映射，并在创建任务时写入技能列表。Workspace 内部文件采用相对路径，项目根使用显式绝对路径。

### 5. 来源、事实、判断之间建立引用

检索结果要逐步转成可复核证据。

```text
候选来源 → 来源评估 → 可引用来源 → 事实 → 证据链 → 章节判断
```

候选来源记录检索渠道、原始标题、URL 或文档编号、片段定位、摘录与检索时间。可引用来源分配 `src-s001-001` 这类章节内唯一编号，保留发布时间和来源类型。

来源评估要考虑可信度、相关性、时效性和偏差风险。官方文件、一手数据和论文适合支持核心技术判断，转载与社交内容需要结合原始材料核对。内部资料用 `document_id` 和 `locator` 定位，并明确标识来源类型。

`research.json` 中可以使用以下集合。

| 集合 | 主要字段与作用 |
| --- | --- |
| `search_plan` | 查询词、目标来源类型、检索约束 |
| `candidate_sources` | 候选编号、渠道、标题、地址或定位、片段、检索时间 |
| `sources` | 来源编号、标题、地址或定位、发布时间、类型、摘要 |
| `source_evaluations` | 四项评估、可用事实编号 |
| `facts` | 事实编号、事实文本、来源与证据链编号 |
| `evidence_chains` | 关键判断、支持它的事实编号与来源编号 |
| `conflicts`、`risks`、`gaps` | 冲突、适用风险、缺失证据及补证要求 |

Writer 的 `section.json` 记录章节目标、关键发现、正文块、表格、图表、证据链与风险。关键发现和正文块分别保留证据引用，表格与图表也保留自己的来源。这样可以检查某个结论具体来自哪里。

![来源支撑事实，事实形成证据链，章节判断通过编号关联证据链，结构校验和原文复核分别检查不同问题](09-evidence-lineage.png){: width="1200" height="720" }

### 6. 一个最小的引用校验程序

下面程序检查必要集合非空、编号唯一、引用存在，以及证据链包含事实的来源。保存为 `evidence_check.py`，运行 `python3 evidence_check.py`。数据是本地教学样例，来源链接用于演示引用结构。

```python
import sys


def validate(report):
    indexes = {}
    for collection, id_field in [
        ("sources", "source_id"),
        ("facts", "fact_id"),
        ("evidence_chains", "evidence_chain_id"),
    ]:
        items = report[collection]
        index = {item[id_field]: item for item in items}
        if not items or len(index) != len(items) or any(not key for key in index):
            raise ValueError(f"集合为空或编号无效 {collection}")
        indexes[collection] = index
    if not report["key_findings"]:
        raise ValueError("关键发现不能为空")
    groups = [
        (report["facts"], "source_ids", indexes["sources"]),
        (report["evidence_chains"], "fact_ids", indexes["facts"]),
        (report["evidence_chains"], "source_ids", indexes["sources"]),
        (report["key_findings"], "evidence_chain_ids", indexes["evidence_chains"]),
    ]
    for items, field, known in groups:
        for item in items:
            refs = set(item[field])
            if not refs or not refs.issubset(known):
                raise ValueError(f"引用无效 {field} = {sorted(refs)}")
    for chain in report["evidence_chains"]:
        for fact_id in chain["fact_ids"]:
            fact_sources = set(indexes["facts"][fact_id]["source_ids"])
            if not fact_sources.issubset(chain["source_ids"]):
                raise ValueError("证据链遗漏了事实来源")


report = {
    "sources": [{"source_id": "src-1", "url": "https://sqlite.org/wal.html"}],
    "facts": [{"fact_id": "fact-1", "source_ids": ["src-1"]}],
    "evidence_chains": [{
        "evidence_chain_id": "ev-1",
        "fact_ids": ["fact-1"],
        "source_ids": ["src-1"],
    }],
    "key_findings": [{"evidence_chain_ids": ["ev-1"]}],
}
if "--broken" in sys.argv:
    report["evidence_chains"][0]["fact_ids"] = ["missing-fact"]
validate(report)
print("引用完整")
```

执行 `python3 evidence_check.py --broken` 会因缺少事实而以非零状态结束。空报告、重复编号和不完整引用也会触发错误。生产校验还需要完整的 Schema 检查，并检查章节覆盖、正文非空、公开来源 URL、内部定位、数据口径和占位内容。

引用完整只能证明结构能连起来。某篇文档是否真的支持这句话，仍要逐项核对原文、版本、时间和适用条件。将结构检查交给代码，Reviewer 再复核证据含义，两种检查可以互补。

### 7. 区分校验失败与任务阻塞

章节 `validation.json` 可以使用 `passed`、`failed`、`blocked`。缺文件、引用断裂、正文未完成等问题记为 `failed`，需要用户判断或外部授权时记为 `blocked`。结果还记录 `checks`、`issues`、`missing_items` 和统一 `feedback`，问题项包含严重级别、路径和说明。

在这个工作流中，两类未通过的校验都会让对应 Kanban 任务暂停推进。这里存在两层状态，校验文件记录内容质量，Kanban 记录执行是否可继续。

统一反馈可以包含下面这些字段。

```json
{
  "reason": "章节比较使用了不同版本的配置口径",
  "help_needed": "统一版本后补充官方证据",
  "affected_section_ids": ["s002"],
  "question_to_answer": "比较是否统一采用当前稳定版？",
  "suggested_action": "补充方案约束后重新执行 s002 的检索",
  "required_user_input": true
}
```

Worker 先保存当前成立的产物和校验结果，再将反馈写入评论并阻塞。负责人补充约束后，能继续原任务就解除阻塞。问题来自已完成上游产物时，为受影响范围创建返工任务，用 `retry_of_task_id` 连接原任务，并将下游依赖指向新的结果。

![校验不通过后保存问题并阻塞任务，负责人补充输入或创建上游返工，重新校验通过后才放行下游](10-research-rework.png){: width="1200" height="720" }

例如章节 `s002` 引用了错误版本的资料，负责人先暂停依赖该章节的综合任务，再创建该章的检索与写作返工。新的章节校验通过后，综合任务改读新产物。已经通过的 `s001` 可以复用，报告版本记录本轮修改范围。`attempt` 和 `retry_of_task_id` 是应用契约字段，实际执行时要将这些信息写入任务正文或受支持的元数据。

负责人可以按固定间隔巡检，例如每 180 秒读取一次任务状态。这个间隔属于应用工作流设计，与 Gateway 的调度 tick 分开。状态没变化时等待，发生变化时重点读相关评论和产物，直到交付完成或用户明确暂停。

### 8. 综合、结果校验与报告渲染

Synthesizer 只接收已经通过章节校验的材料，生成执行摘要、核心结论、跨章节洞察、带适用条件和风险的建议、冲突及全局风险。

`synthesis.json` 保存这些综合结果，`research_result.json` 保存项目编号、确认方案快照、按大纲顺序排列的章节、综合结果、事实、来源、证据链、风险和交付物。合并来源时保留章节来源编号，维持已有引用的稳定性，综合出的新判断也需要绑定已有章节证据链。

Reviewer 再检查全部章节是否通过、全局引用是否完整、结论是否与证据一致、是否存在未完成内容，并保存 `result/validation.json`。

Renderer 在结果通过后，以确定性的模板生成 HTML，引用现有正文、表格、图表与来源。`reports/index.json` 记录当前版本及每版的文件、格式、来源编号、生成时间和版本说明，首次生成 `v001`，并维护 `current.html`。

最终交付应检查校验已通过、HTML 与版本索引都存在，再将 `project.json.stage` 更新为 `completed`。接入 Open WebUI 时，还要确认负责人 Profile 的 API 端口、模型、Key 和 API 平台上的 `kanban` 工具集，让前端请求进入预期的任务环境。

## 十八、常见误区与系统局限

### “回复里说完成，就可以结束任务”

任务完成条件应能观察。例如日志任务需要读回报告核对计数，研究任务需要检查产物、引用和校验状态。可以把这些条件写进 Skill 和任务验收字段。

### “模型记住了，就能一直保持正确”

模型输入中的记忆和摘要会影响后续回答，也可能包含过期事实。变更频繁的信息要记录时间与来源，关键问题重新查询，重要业务状态保存在系统或文件中。

### “工具接得越多，能力越稳定”

工具越多，模型需要区分的选择、依赖与错误也越多。相近描述容易造成误选。先围绕一个明确任务选择工具，再逐步增加能力，便于观察新增工具的实际收益。

### “多 Agent 自然能提升质量”

多个角色可能共享相同误解，复杂交接也会丢失条件。任务拆分、证据质量和独立校验决定协作效果，并发本身还会增加调用成本与服务限流压力。

### “压缩后，所有重要信息都会完整保留”

摘要存在信息损失，长工具结果、图片细节和早期约束容易遗漏。稳定规则保存为上下文文件，中间数据保存为结构化文件，在后续阶段明确读取输入。

### “任务重跑只影响运行状态”

Worker 重启或工具重试可能重复产生业务副作用。写数据库、创建工单和发送通知需要结合业务唯一键、幂等接口或状态检查。涉及审批的操作，还要保存批准对象和执行结果，便于后续追溯。

Hermes 最终效果还受模型能力、工具调用兼容性、搜索覆盖、上下文窗口、第三方服务可用性和访问权限约束。调研输出存在事实性错误的可能，生产任务需要用真实样本度量正确率、耗时、成本和人工返工量。

## 十九、按四个阶段继续学习

**第一阶段，熟悉一次完整执行。** 用练习日志完成读取、统计、写报告和读回，理解工具调用与消息流。手动制造路径错误，观察它如何处理。

**第二阶段，练习状态与复用。** 命名和恢复会话，执行压缩，查一次历史。编写 `log-review`，核对项目规则、记忆和技能分别解决什么问题。

**第三阶段，连接服务并建立周期执行。** 接入一个只读 MCP 服务，测试搜索或查单。再用 Cron 生成本地摘要，检查任务触发、实际输出和结果投递三个环节。

**第四阶段，练习可恢复协作。** 先做两个章节的研究任务图，再人为制造证据缺失。验证阻塞、评论补充、返工、依赖更新和重新交付，观察每一步是否有可读的输入与产物。

后续可以继续研究工具调用协议、MCP、检索增强生成（RAG）、结构化输出与评估。**RAG**指先从外部资料检索相关内容，再把资料与问题一起交给模型生成答案。用同一组真实任务反复评估不同设计，更容易理解每一项能力实际解决了什么问题。

## 附录 A，日常操作速查

| 类别 | 常用入口与用途 |
| --- | --- |
| 启动 | `hermes`、`hermes --tui`、`hermes chat -q "任务"` |
| 快捷键 | `Ctrl+C` 中断，`Ctrl+D` 退出，`Alt+V` 粘贴图片，平台支持时用 `Alt+Enter` / `Ctrl+J` / `Shift+Enter` 换行 |
| 暂停终端 | 类 Unix 终端可用 `Ctrl+Z` 挂起、`fg` 恢复，实际行为受终端和界面影响 |
| 配置 | `hermes config`、`config edit`、`config set`，会话内 `/config` |
| 模型与交互 | `/model`、`/reasoning`、`/voice`、`/personality`、`/busy` |
| 审批模式 | `/yolo` 会改变危险操作的审批行为，采用前先明确执行环境与授权范围 |
| 会话 | `sessions list/browse/rename/delete/prune`，`--continue`、`--resume` |
| 历史与控制 | `/new`、`/clear`、`/history`、`/undo`、`/title`、`/compress`、`/branch` |
| 长任务 | `/queue`、`/steer`、`/goal`、`/subgoal`、`/background`、`/stop` |
| 检查点 | `--checkpoints`、`/rollback`，先确认覆盖范围 |
| 工具 | `hermes tools`、`tools list/enable/disable`，平台可有独立工具配置 |
| MCP | `mcp list/test/configure/remove`，会话内按当前帮助重载 |
| 技能 | `skills list/browse/search/install/uninstall/config`，`--skills`、`/skills` |
| 组合与维护 | `bundles list/show/create/delete/reload`，`curator status/run/pause/resume/pin/restore/rollback` |
| 插件与记忆 | `plugins list/install/update/remove/enable/disable`，`memory setup/status/off` |
| Gateway | `gateway setup/install/start/stop/status`，配对用 `pairing approve/list/revoke` |
| 定时任务 | `cron create/list/edit/pause/resume/run/remove/status/tick`，会话内 `/cron` |
| Profile | `profile create/list/show/describe/use/rename/export/import/delete`，`hermes -p <name>` |
| 看板 | `kanban init`、`kanban decompose <id>`，完整子命令看 `hermes kanban --help` |
| Dashboard | `hermes dashboard`，`--port`、`--status`、`--stop` |
| 维护 | `hermes update` 更新，`hermes uninstall` 卸载，删除数据前核对备份范围 |

`--worktree` 和 Kanban 的 worktree Workspace 会涉及 Git 工作树与开发分支创建。使用这些能力前，确认仓库、目标分支及授权。命令参数与斜杠入口随版本演进，执行环境中的 `--help`、`/help` 和日志是核对入口。[CLI 命令参考](https://hermes-agent.nousresearch.com/docs/reference/cli-commands)

## 附录 B，示例的验证范围

学习包中的 `agent_loop.py`、`audit_hook.py` 和 `evidence_check.py` 是可离线运行的最小示例，分别用于观察工具循环、检查 Hook 的 JSON 协议和验证证据引用。

10 张配图以 PNG 提供，配图源程序为 `sources/render_figures.py`。重新生成需要 Pillow 和可用的中文字体，源程序通过 `--output` 指定输出目录，通过 `--font` 指定字体文件。运行示例与配图生成使用不同的依赖范围。

Hermes 安装、在线模型、MCP 服务、消息平台、Cron 常驻进程、Kanban 多 Profile 与 Open WebUI 接入依赖读者自己的环境和凭证。文中的配置与命令依据官方文档核对，在线集成按相应章节的验收步骤验证。深度研究案例提供完整的应用层设计，落地时需补齐专属技能、任务建图与报告渲染实现。
