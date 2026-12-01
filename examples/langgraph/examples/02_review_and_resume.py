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
