---
title: "LangGraph 入门：从并行查单到可恢复的人工审批"
description: "从客服工单入门 LangGraph，动手练习并行取证、SQLite 审批恢复、流式输出和可控循环。附 6 张配图与 6 个 Python 示例。"
date: 2026-12-01 20:57:00 +0800
categories: [人工智能, AI工程]
tags: [LangGraph, Agent, RAG, python, 后端开发]
toc: true
media_subpath: /assets/img/posts/langgraph
---

客服系统接到一句“我的订单三天没到了”，通常要查订单、查售后规则，再给出回复。如果用户进一步要求补偿，系统还要把建议交给客服主管审核。查单和查规则可以并行，回复要等两份证据都到齐，而审批可能要等几个小时。任何一步遇到超时，也不该让用户把整件事重来一遍。

**LangGraph 是一个用图来编排有状态任务的 Python 框架和运行时。** 它让代码明确描述每一步需要哪些数据、执行完去哪里、哪些工作可以并行，以及中断后从哪一步继续。节点可以调用大语言模型（LLM），也可以只是一个查库函数、一段业务规则或一个审核入口。对后端工程师而言，可以先把它理解成一台会保存执行进度、能并行推进的状态机。

如果服务只有“接收文本 → 调一次模型 → 返回结果”，一个普通函数往往就够了。如果只想快速给模型配几项工具，可以先用 LangChain 的 `create_agent`。这个高层接口本身基于 LangGraph 运行。需要自己决定并行、汇合、审核、回退和恢复时，再直接编写图。**工作流**通常由业务代码规定路径。**智能体（Agent）**允许模型在边界内决定下一步，例如选择先查订单还是先查物流。两种方式可以在同一张图里组合。[LangGraph 概览](https://docs.langchain.com/oss/python/langgraph/overview) · [工作流与智能体](https://docs.langchain.com/oss/python/langgraph/workflows-agents)

<!-- download-package:start -->
<a id="download"></a>

[下载完整学习包（ZIP）]({{ '/assets/downloads/langgraph-demo.zip' | relative_url }})。包内有离线 Markdown、6 张配图、6 个可运行示例和知识点核对。文中的示例文件链接可返回此下载入口。
<!-- download-package:end -->

## 先跑起来：两条查询并行，等齐再生成回复

最小的图由三个概念组成。

| 概念 | 在工单中的含义 |
| --- | --- |
| **State（状态）** | 一张工单的工作数据，例如工单号、查到的证据、回复草稿 |
| **Node（节点）** | 一个工作单元，例如查订单，执行后返回它修改的字段 |
| **Edge（边）** | 执行规则，例如等订单和政策都查完，再生成草稿 |

`START` 用于接收输入并安排入口节点，`END` 表示路径到此结束。这两个是框架提供的特殊标记。下面代码依次定义状态和节点、添加边、`compile()` 生成可执行图、`invoke()` 执行。这是后面几个示例反复使用的形状。

![工单从 START 分流到查订单与查规则，合并两条证据后生成回复，END 只输出 reply](ticket-flow.png){: width="840" height="570" }

示例以 Python 3.12 和以下依赖版本验证。每个脚本都可以单独运行。建议先跑并行取证，再练习人工审批和故障恢复。所有练习都使用本地模拟数据，无需 API Key。解压学习包后，在 `langgraph-demo/` 目录内运行命令。如果直接复制代码，把脚本按对应文件名保存在 `examples/` 下。Windows 可用 `.venv\Scripts\Activate.ps1` 激活 PowerShell 环境。[LangGraph 1.2.24](https://pypi.org/project/langgraph/1.2.24/) · [SQLite 检查点包](https://pypi.org/project/langgraph-checkpoint-sqlite/3.1.3/)

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install langgraph==1.2.24 langgraph-checkpoint-sqlite==3.1.3 langchain-core==1.8.5
python examples/01_ticket_flow.py
```

[01_ticket_flow.py](#download)

```python
from operator import add
from typing import Annotated, TypedDict

from langgraph.graph import END, START, StateGraph


class TicketInput(TypedDict):
    ticket_id: str


class TicketOutput(TypedDict):
    reply: str


class TicketState(TicketInput, TicketOutput, total=False):
    evidence: Annotated[list[str], add]


def order(state: TicketState) -> dict:
    return {"evidence": [f"订单 {state['ticket_id']}：物流延迟"]}


def policy(_state: TicketState) -> dict:
    return {"evidence": ["售后规则：延迟未超过 48 小时，先查询最新轨迹"]}


def draft(state: TicketState) -> dict:
    return {"reply": "；".join(sorted(state["evidence"]))}


def build_graph():
    builder = StateGraph(
        TicketState, input_schema=TicketInput, output_schema=TicketOutput
    )
    builder.add_node("order", order)
    builder.add_node("policy", policy)
    builder.add_node("draft", draft)
    builder.add_edge(START, "order")
    builder.add_edge(START, "policy")
    builder.add_edge(["order", "policy"], "draft")
    builder.add_edge("draft", END)
    return builder.compile()


if __name__ == "__main__":
    graph = build_graph()
    print(graph.invoke({"ticket_id": "T-100"}))
```

用 `T-100` 运行，结果里只有一个 `reply` 字段，内容同时包含物流延迟和售后规则。这里的查单与政策检索是模拟查询。实际的 **RAG（检索增强生成）** 可以用相同结构：将政策节点换成知识库检索，必要时增加获准的外部搜索分支，再把证据交给模型起草带出处的答复。查询订单时应走有权限检查的业务 API，知识库负责提供业务文档。

### 把状态当作字段契约

`StateGraph(TicketState, input_schema=TicketInput, output_schema=TicketOutput)` 声明了三个字段范围。调用方传入 `ticket_id`。节点把 `evidence` 和 `reply` 写入图内状态。调用结束时，`output_schema` 只投影出 `reply`。默认的输入和输出 schema 沿用主状态 schema。

![输入携带工单号，图内状态保留证据和回复，输出只包含回复。节点之间也可定义私有通道](state-schemas.png){: width="840" height="373" }

定义状态时，`TypedDict` 提供字典的类型提示，`dataclass` 便于定义默认值，Pydantic `BaseModel` 提供运行时校验。面向 HTTP 的请求和响应仍应按接口契约校验。节点可以通过参数类型声明自己要读的字段。例如，检索节点写入中间结果，下游解析节点的输入类型声明这条私有通道。节点可以写入其他已经注册的通道。输出投影只影响对外字段，检查点和流仍可能包含图内状态。[Graph API 状态与 schema](https://docs.langchain.com/oss/python/langgraph/graph-api)

### Reducer 决定两份更新怎么合在一起

节点返回的是字段增量。`order()` 和 `policy()` 都返回 `evidence`，但各自只有一条证据。字段上的 `Annotated[list[str], add]` 注册了 **reducer（归并函数）**。它接收当前值和本次增量，返回新值。这里用列表拼接，让两条证据都保留下来。

- 普通字段默认覆盖，例如先写 `status="draft"`，后续超步写 `status="done"`。同一个超步中两个节点写入同一普通字段会触发 `InvalidUpdateError`。
- 要累加金额、按来源合并证据或去重，可以自定义 reducer。并行结果需要稳定顺序时，应按业务键显式排序。示例对证据排序只是为了让演示输出固定。
- 会话消息可用 `Annotated[list[AnyMessage], add_messages]`，或者直接采用 `MessagesState`。它按消息 ID 合并：新 ID 追加，已有 ID 更新。单纯的列表拼接不会按 ID 更新。
- 只返回本节点改变的字段。把旧 `state` 原样一起返回，容易重新追加上一轮的列表、覆盖别人的字段，或在并行时造成写冲突。

代码中的 `add_edge(["order", "policy"], "draft")` 明确写出了汇合条件。这个写法在两条分支执行时间或路径长度不同时尤其重要。想检查自己建出来的图，可以把 `graph.get_graph().draw_mermaid()` 输出成文本，再交给支持 Mermaid 的工具预览。[Graph API 的 reducer 和边](https://docs.langchain.com/oss/python/langgraph/graph-api)

## 并行时发生了什么：Pregel 超步

如果你习惯了逐行调用函数，可能会以为先查完订单的节点能立刻把证据给另一条并行分支。LangGraph 的 Pregel 运行时按 **超步（superstep）** 推进。同一步内，各节点读取的是上一步已提交的状态。新写入到这一超步结束时才应用，然后才确定要调度哪些节点。

![Pregel 超步按计划、执行、更新三阶段推进，应用写入后再进入下一轮](pregel-superstep.png){: width="840" height="365" }

可以把节点看作订阅数据变化的 **Actor（执行单元）**，把 **Channel（通道）** 看作带更新规则的状态槽或内部触发信号。编译后，运行时使用这些通道来承接输入、节点更新和后续调度。以刚才的图为例，入口把订单节点和规则节点都置为可运行，两者在同一超步写入证据。运行时合并两份增量后，下一超步才执行 `draft`。如果没有可运行的节点，图自然结束。如果一直有节点被触发，步数限制会终止运行。[Pregel 运行时](https://docs.langchain.com/oss/python/langgraph/pregel)

如果规则分支要先检索、再过滤，而订单查询一步就完成，两条独立出边会在不同超步触发同一个草稿节点。草稿节点可能先用订单证据执行一次，等规则到了再执行一次。需要等齐时，从订单节点和规则过滤节点一起建边，如 `add_edge(["order", "filter_policy"], "draft")`。这样草稿节点会等两个上游都完成。

## 持久化与恢复：同一条工单可以分两次处理

工单等待几小时的审核时，可以把当前进度写入存储，让原请求和进程先退出。**Checkpoint（检查点）** 是运行时保存的一份状态快照。**Checkpointer** 是负责保存和读取它的组件。编译时传入 `checkpointer`，执行时通过 `config["configurable"]["thread_id"]` 定位状态历史。这个 ID 类似一条工作流实例的业务键，和操作系统线程无关。

- **同一个 `thread_id`** 可以延续同一会话或工作流。在会话图里，新消息通常照常传入，由消息 reducer 合入历史。
- **不同的 `thread_id`** 指向不同状态。生产服务应在后端将流程 ID 与租户、工单和权限绑定，避免把客户端给的 ID 直接当作授权。
- **`InMemorySaver`** 适合单进程实验。**`SqliteSaver`** 可用数据库文件做本地跨进程恢复。多实例生产环境应选共享且支持预期并发的持久化后端，例如 Postgres，并配置保留期。检查点可能包含业务数据，恢复服务只应读取受控存储。
- **跨会话记忆** 可以通过另外配置的 `Store` 按业务 namespace 存取，例如保存用户长期偏好。检查点保存的是一条流程的执行状态，历史增长也要独立管理。[检查点与 Store](https://docs.langchain.com/oss/python/langgraph/persistence)

### 人工审批：interrupt 与 Command

核对补偿建议时，`interrupt(payload)` 暂停图，并把工单号和拟发金额交给审批方。审核人可以按原金额批准、改金额后批准，或拒绝。服务用同一个 `thread_id` 和 `Command(resume=...)` 继续执行。本文固定版本使用默认的 `v1` 返回格式。首次 `invoke()` 的 `__interrupt__` 包含中断对象，其中的 `value` 是待审核数据。

![进程 A 暂停时将审批状态写入 SQLite，进程 B 用相同 thread_id 提供决定并恢复审核节点](checkpoint-resume.png){: width="840" height="542" }

[02_review_and_resume.py](#download)

```python
import argparse
from typing import TypedDict

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

COUPON_VALUES = (10, 20, 30)


class Ticket(TypedDict, total=False):
    ticket_id: str
    coupon_value: int
    status: str


def draft_reply(_state: Ticket) -> dict:
    return {"coupon_value": 20}


def review(state: Ticket) -> dict:
    answer = interrupt({
        "ticket_id": state["ticket_id"],
        "proposed_coupon_value": state["coupon_value"],
    })
    if not isinstance(answer, dict) or answer.get("approved") is not True:
        return {"status": "rejected"}

    value = answer.get("coupon_value", state["coupon_value"])
    if type(value) is not int or value not in COUPON_VALUES:
        raise ValueError("优惠券金额超出支持范围")
    return {"status": "approved", "coupon_value": value}


def build_graph(saver):
    builder = StateGraph(Ticket)
    builder.add_node("draft_reply", draft_reply)
    builder.add_node("review", review)
    builder.add_edge(START, "draft_reply")
    builder.add_edge("draft_reply", "review")
    builder.add_edge("review", END)
    return builder.compile(checkpointer=saver)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("database")
    parser.add_argument("ticket_id")
    parser.add_argument("action", choices=("submit", "status", "approve", "reject"))
    parser.add_argument("--coupon-value", type=int, choices=COUPON_VALUES)
    args = parser.parse_args()
    if args.coupon_value is not None and args.action != "approve":
        parser.error("--coupon-value 只能用于批准")
    config = {"configurable": {"thread_id": args.ticket_id}}
    with SqliteSaver.from_conn_string(args.database) as saver:
        graph = build_graph(saver)
        snapshot = graph.get_state(config)
        if args.action == "status":
            if not snapshot.values:
                parser.error("工单不存在，请先提交")
            print("next:", snapshot.next, "state:", snapshot.values)
            print("history:", [s.next for s in graph.get_state_history(config)])
        elif args.action == "submit":
            if snapshot.values:
                parser.error("该工单已存在，请查询状态")
            result = graph.invoke({"ticket_id": args.ticket_id}, config)
            print("待审批:", result["__interrupt__"][0].value)
        else:
            if not snapshot.interrupts:
                parser.error("该工单没有待处理审批")
            decision: dict[str, bool | int] = {"approved": args.action == "approve"}
            if args.coupon_value is not None:
                decision["coupon_value"] = args.coupon_value
            result = graph.invoke(Command(resume=decision), config)
            print(result["status"])


if __name__ == "__main__":
    main()
```

下面的命令每次都启动一个新 Python 进程，使用同一个 SQLite 文件。重复练习时换一个工单号。

```bash
python examples/02_review_and_resume.py tickets.sqlite T-200 submit
python examples/02_review_and_resume.py tickets.sqlite T-200 status
python examples/02_review_and_resume.py tickets.sqlite T-200 approve --coupon-value 10
python examples/02_review_and_resume.py tickets.sqlite T-200 status
```

提交时建议金额是 20 元。第一次查询会看到 `next: ('review',)`。改为 10 元后批准，再次查询会看到 `next: ()`、`status='approved'` 和 `coupon_value=10`。查询从未提交的工单时，脚本会提示工单不存在并以非零状态退出。省略 `--coupon-value` 会按原金额批准。可以另交一条 `T-201`，用 `reject` 观察拒绝。

示例仅在收到明确批准时应用修改，并把金额限定为 10、20 或 30 元。生产审批接口应先确认审核人权限，再把校验后的决定交给图。真正发券时，由审核之后的独立节点读取已批准金额并调用业务 API。

恢复时，`review()` 从函数开头重新执行，原来的 `interrupt()` 调用这次返回批准值。把具有副作用的操作放在暂停之前，很容易重复发券或发送消息。审批数据应可序列化。避免吞掉 `interrupt()` 用于暂停的内部异常，也不要在两个调用之间改变同一节点里多个中断的顺序。[Interrupts](https://docs.langchain.com/oss/python/langgraph/interrupts)

### 节点报错：用检查点重新调度

节点失败后，先排除故障，再用原 `thread_id` 调用 `graph.invoke(None, config)`。这个调用从已有检查点继续。使用内存检查点时，续跑要在同一进程中完成。若要跨进程续跑，两个进程需要访问同一持久化后端，并运行兼容的图版本。

[03_failure_resume.py](#download)

```python
from typing import TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph


class Ticket(TypedDict, total=False):
    ticket_id: str
    order_id: str
    status: str


def run_demo():
    calls = {"prepare": 0, "lookup": 0}

    def prepare(state: Ticket) -> dict:
        calls["prepare"] += 1
        return {"order_id": f"order-{state['ticket_id']}"}

    def lookup(state: Ticket) -> dict:
        calls["lookup"] += 1
        if calls["lookup"] == 1:
            raise TimeoutError("模拟订单服务暂时不可用")
        return {"status": f"{state['order_id']} 物流延迟"}

    builder = StateGraph(Ticket)
    builder.add_node("prepare", prepare)
    builder.add_node("lookup", lookup)
    builder.add_edge(START, "prepare")
    builder.add_edge("prepare", "lookup")
    builder.add_edge("lookup", END)
    graph = builder.compile(checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "T-300"}}

    try:
        graph.invoke({"ticket_id": "T-300"}, config)
    except TimeoutError:
        print("待续跑节点:", graph.get_state(config).next)
        result = graph.invoke(None, config)
    else:
        raise AssertionError("演示应先触发一次查询超时")
    print(result["status"], calls)
    return result, calls


if __name__ == "__main__":
    run_demo()
```

```bash
python examples/03_failure_resume.py
```

输出中，`prepare` 执行一次，`lookup` 执行两次。上游已提交的状态得以保留。如果同一个并行超步中只有一条查询失败，检查点机制还会记录成功分支的**待提交写入**。续跑时，运行时可复用已保存的写入，只重跑失败分支。[检查点与故障恢复](https://docs.langchain.com/oss/python/langgraph/persistence)

![并行查询中订单已成功、政策查询失败。续跑复用订单写入，重跑政策查询，等齐后生成草稿](parallel-recovery.png){: width="840" height="496" }

外部副作用能否避免重复，取决于业务存储或外部 API 是否支持幂等。例如发券已成功，但进程在记录结果之前崩溃。恢复时，发券节点可能再次发出请求。给同一次发券意图使用同一个幂等键，可以让业务 API 识别重复请求。[节点容错与幂等](https://docs.langchain.com/oss/python/langgraph/fault-tolerance)

排障时，`get_state(config)` 返回最近快照，`get_state_history(config)` 以从新到旧的顺序返回快照迭代器。常用字段有 `values`（当前数据）、`next`（待执行节点）、`interrupts`（待处理审核）、`config`（当前快照的定位信息）、`parent_config`、`metadata` 和 `tasks`。看日志时，把 `thread_id`、节点名和请求 ID 放在一起，可以快速定位卡在查单还是审批。

## 节点接入真实服务：运行上下文、缓存、重试和流式输出

节点可以是同步或异步函数。三类输入适合携带不同信息。

| 参数 | 适合放什么 |
| --- | --- |
| `state` | 会影响后续业务决策、需要随流程推进的数据，例如证据和审批结果 |
| `config: RunnableConfig` | 框架执行配置，例如 `thread_id`、`recursion_limit`，以及配置映射中的少量调用属性 |
| `runtime: Runtime[Context]` | 本次执行用的上下文，例如请求 ID 或客户端引用。还能访问已配置的 `store` 和 `stream_writer` |

通过 `context_schema=Context` 声明上下文类型，调用时传 `context=...`，框架会把对应参数注入节点。恢复调用也要按需重新提供运行时上下文，因为这类对象不属于检查点状态。节点输出仍然只是字段增量。

下面给一个纯格式化节点加缓存，给模拟订单查询加一次受限重试，再将节点进度传给调用方。

[04_cache_retry_stream.py](#download)

```python
from dataclasses import dataclass
from typing import TypedDict

from langchain_core.runnables import RunnableConfig
from langgraph.cache.memory import InMemoryCache
from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from langgraph.types import CachePolicy, RetryPolicy


class Ticket(TypedDict, total=False):
    ticket_id: str
    normalized: str
    status: str


@dataclass
class Context:
    request_id: str


def run_demo():
    calls = {"normalize": 0, "lookup": 0}

    def normalize(state: Ticket) -> dict:
        calls["normalize"] += 1
        return {"normalized": state["ticket_id"].strip().upper()}

    def lookup(state: Ticket, config: RunnableConfig, runtime: Runtime[Context]) -> dict:
        calls["lookup"] += 1
        if calls["lookup"] == 1:
            raise TimeoutError("模拟查询超时")
        runtime.stream_writer({
            "request_id": runtime.context.request_id,
            "flow": config["configurable"]["flow"],
            "stage": "lookup_done",
        })
        return {"status": f"{state['normalized']} 已处理"}

    builder = StateGraph(Ticket, context_schema=Context)
    builder.add_node("normalize", normalize, cache_policy=CachePolicy(ttl=60))
    builder.add_node("lookup", lookup, retry_policy=RetryPolicy(
        max_attempts=2, retry_on=TimeoutError, initial_interval=0.01, jitter=False,
    ))
    builder.add_edge(START, "normalize")
    builder.add_edge("normalize", "lookup")
    builder.add_edge("lookup", END)
    graph = builder.compile(cache=InMemoryCache())
    config = {"configurable": {"flow": "support"}}
    for request_id in ("r1", "r2"):
        for mode, data in graph.stream(
            {"ticket_id": " t-100 "}, config, context=Context(request_id),
            stream_mode=["updates", "custom"],
        ):
            print(mode, data)
    return calls


if __name__ == "__main__":
    print("calls:", run_demo())
```

```bash
python examples/04_cache_retry_stream.py
```

运行两次输入相同的图后，最后一行是 `calls: {'normalize': 1, 'lookup': 3}`。第一次查单在超时后再次尝试，第二次调用直接复用格式化结果，查单仍正常执行一遍。两次流事件使用各自的请求 ID。

**缓存看的是节点输入。** 编译时提供 `cache`，节点上用 `CachePolicy(ttl=...)` 控制有效时间，`key_func` 可自定义缓存键。省略 TTL 表示策略不设置过期时间，实际存活也受缓存后端影响。演示用内存缓存，跨实例共享要选择相应后端。涉及租户、政策版本或模型配置时，计算结果所依赖的维度要进入缓存输入或键。批准状态、余额和库存需要实时判断时，应按具体业务语义决定是否缓存。

**重试次数包括第一次。** `RetryPolicy(max_attempts=2, retry_on=TimeoutError)` 允许总计两次尝试，只重试指定异常。`initial_interval` 设置首次重试的基准等待时间，`backoff_factor` 控制后续等待的增长，`jitter` 用于打散集中重试。生产中应结合外部 API 超时、SDK 内建重试和整体时限计算最坏耗时。节点如果已经发出了写请求，超时代表结果未知。业务层应能按幂等键查询或重放同一意图。[节点配置与缓存](https://docs.langchain.com/oss/python/langgraph/graph-api) · [重试与超时](https://docs.langchain.com/oss/python/langgraph/fault-tolerance)

**流式输出让客户端随执行收到数据。** `invoke` 适合拿执行结果。`stream` 和 `astream` 适合逐条读取事件，例如用 SSE 给网页推送“正在查单”。同步与异步调用分别搭配普通循环与 `async for`。

| 模式 | 可拿到的数据 |
| --- | --- |
| `values` | 每个超步的完整状态 |
| `updates` | 节点产出的状态增量，同一超步可能发多条 |
| `custom` | 节点经 `runtime.stream_writer(...)` 发出的业务事件 |
| `messages` | 支持该集成的模型产生的消息增量和元数据，可按节点过滤 |
| `debug` | 更细的运行调试事件，适合开发排查 |
| 模式列表 | 在示例使用的 `v1` 格式中，每条事件是 `(mode, data)` |

下面用本地模拟聊天模型演示 `messages`。图在两次调用中复用同一个 `thread_id`。每次只提交一条新用户消息，`MessagesState` 的 reducer 会合并它和模型回复。

[04b_messages_stream.py](#download)

```python
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph


def build_graph():
    model = FakeListChatModel(responses=["包裹仍在运输。", "请明天再查一次。"])

    def draft(state: MessagesState) -> dict:
        return {"messages": [model.invoke(state["messages"])]}

    builder = StateGraph(MessagesState)
    builder.add_node("draft", draft)
    builder.add_edge(START, "draft")
    builder.add_edge("draft", END)
    return builder.compile(checkpointer=InMemorySaver())


if __name__ == "__main__":
    graph = build_graph()
    config = {"configurable": {"thread_id": "T-100-chat"}}
    for question in ("包裹到哪儿了？", "下次什么时候查？"):
        parts = []
        for chunk, meta in graph.stream(
            {"messages": [("user", question)]}, config, stream_mode="messages",
        ):
            if meta["langgraph_node"] == "draft" and isinstance(chunk.content, str):
                parts.append(chunk.content)
                print(chunk.content, end="", flush=True)
        print()
        assert parts
    print("消息条数:", len(graph.get_state(config).values["messages"]))
```

```bash
python examples/04b_messages_stream.py
```

终端会收到两轮流式回复。最后显示四条消息，包括两条用户消息和两条模型回复。每个 `chunk` 是一段增量，`meta["langgraph_node"]` 标明来源节点。这个示例的模拟模型返回固定文案，历史消息合并在图中完成。接入真实模型后，消息增量的格式和粒度由模型集成决定。

生产服务可以将内部流事件映射成客户端需要的字段。全量状态和调试流可能含有订单信息。浏览器重连时，应根据工单状态恢复展示。异步 Web 服务可以用 `astream` 配合异步节点和相应存储。[Streaming](https://docs.langchain.com/oss/python/langgraph/streaming)

## 条件边与循环：让智能体知道什么时候停

普通边固定指向下一站。**条件边**调用路由函数读取当前状态，再选择一个或多个后续节点，也可以直接结束。常见的 **ReAct** 模式让模型在受控工具集合中选择动作、读取工具返回结果，再判断要继续调用工具还是给出结论。这里的“工具”可以是一个 Python 函数或业务 API，例如查物流。下面先用确定性规则模拟这个决策回路，方便观察流程。

![路由节点在未命中且预算未用完时查询物流，每次查询后重新判断，找到结果或达到预算时结束](bounded-loop.png){: width="840" height="390" }

[05_bounded_loop.py](#download)

```python
import argparse
from typing import Literal, TypedDict

from langgraph.graph import END, START, StateGraph


class Ticket(TypedDict, total=False):
    calls: int
    found: bool
    has_tracking: bool
    reply: str


def decide(state: Ticket) -> Literal["query", "finish"]:
    if state["found"] or state["calls"] >= 2:
        return "finish"
    return "query"


def query(state: Ticket) -> dict:
    # 模拟第一次查订单摘要未命中，第二次查原始物流轨迹。
    calls = state["calls"] + 1
    return {"calls": calls, "found": calls == 2 and state["has_tracking"]}


def finish(state: Ticket) -> dict:
    result = "找到物流轨迹" if state["found"] else "转人工补查"
    return {"reply": result}


def build_graph():
    builder = StateGraph(Ticket)
    builder.add_node("query", query)
    builder.add_node("finish", finish)
    destinations = {"query": "query", "finish": "finish"}
    builder.add_conditional_edges(START, decide, destinations)
    builder.add_conditional_edges("query", decide, destinations)
    builder.add_edge("finish", END)
    return builder.compile()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-tracking", action="store_true")
    args = parser.parse_args()
    graph = build_graph()
    result = graph.invoke(
        {"calls": 0, "found": False, "has_tracking": not args.no_tracking},
        {"recursion_limit": 8},
    )
    print({"calls": result["calls"], "reply": result["reply"]})
```

```bash
python examples/05_bounded_loop.py
python examples/05_bounded_loop.py --no-tracking
```

两个命令都从零开始，最多查两次。有物流轨迹时得到“找到物流轨迹”。带 `--no-tracking` 时，两次查询都未命中，最终得到“转人工补查”。

在真实智能体中，模型可以提出调用哪一个工具。业务代码负责校验工具权限、参数和调用次数。示例的两次查询是业务预算。`recursion_limit` 是图级超步上限。一次业务循环可能跨多个超步。图超过上限时会抛出 `GraphRecursionError`，因此还需要给模型和工具调用设置自己的超时。

同一个节点同时配置固定出边和条件出边时，两种调度都可能生效。需要动态派发多个任务时，可以用 `Send` 给每个任务传独立输入。需要节点同时更新状态并决定下一站时，可以用 `Command(update=..., goto=...)`。[条件边、Send 与 Command](https://docs.langchain.com/oss/python/langgraph/graph-api) · [工具调用工作流](https://docs.langchain.com/oss/python/langgraph/workflows-agents)

## 实际项目怎么落地

可以从客服辅助开始，先做成“查证据、给出处、等人批准”的流程。已有的订单和审批系统继续负责权威业务状态，LangGraph 负责串起这些能力并保存流程进展。这样可以先上线只读草稿，积累样本后再开放范围明确的写操作。一个常见分工如下。

| 阶段 | 代码职责 | 验收重点 |
| --- | --- | --- |
| 并行取证 | 节点查订单、物流与知识库，汇合后形成证据列表 | 缺数据时提示补查，避免编造订单状态 |
| 生成草稿 | 模型用证据起草，业务代码校验结构、来源和政策 | 分开评估检索命中率和回答正确率 |
| 等待审核 | 持久化待审核项，对审核人和工单做鉴权 | 审核拒绝、重复回调和跨实例恢复 |
| 执行业务 | 独立节点按已批准的动作调用业务 API | 幂等键、失败读回、审计记录 |

同样的结构可以用于告警研判。先并行查变更记录和指标，再生成带证据的诊断。涉及回滚时，先转人工。文档问答也可以先检查证据是否相关。证据不足时，重写查询后再检索一次。如果仍未找到可靠资料，就向用户追问或说明证据不足。

### 上线前容易误判的四件事

1. **“有检查点就只会发一次券。”** 检查点记录流程状态，写请求的幂等由业务服务保证。还要考虑两个审核回调同时到达时的竞态，用业务记录的状态约束或乐观锁拒绝冲突。
2. **“加了模型，条件边就能自由决定任何动作。”** 模型给的是建议。白名单、工具参数校验、租户权限、风险规则和预算仍由服务端执行。用历史样本评估错误分流和过度调用。
3. **“流里有进度，就等于业务动作已完成。”** 进度事件可以早于持久化或下游确认，最终状态以流程快照和权威业务记录为准。客户端需明确待审核、已执行和结果未知等状态。
4. **“小项目用了框架，就能获得生产部署能力。”** 本地运行和可视化有助于开发。实际部署仍要落地共享存储、访问控制、超时、限额、流程版本兼容和可观测性。跨版本恢复前，拿旧检查点试跑待执行节点，避免重命名节点或修改 schema 后旧流程卡住。[LangGraph 概览与部署入口](https://docs.langchain.com/oss/python/langgraph/overview)

## 后续练习

先在并行示例里去掉列表 reducer，观察同一超步写同一字段时报出的异常，再加回 reducer 看两条证据如何合并。接着把 SQLite 示例的审批拒绝接到“通知客服复核”分支，验证拒绝路径触发不了业务写节点。最后把一个模拟只读查询换成真实内部服务，先加超时和结构校验，再接模型与流式界面。等这些边界都能复现，再尝试跨会话 Store、子图和生产部署。[Graph API](https://docs.langchain.com/oss/python/langgraph/graph-api) · [故障处理](https://docs.langchain.com/oss/python/langgraph/fault-tolerance)
