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
