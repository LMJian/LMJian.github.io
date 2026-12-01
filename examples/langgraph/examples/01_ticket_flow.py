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
