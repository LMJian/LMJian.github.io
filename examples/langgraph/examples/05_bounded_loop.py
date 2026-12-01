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
