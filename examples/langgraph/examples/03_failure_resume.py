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
