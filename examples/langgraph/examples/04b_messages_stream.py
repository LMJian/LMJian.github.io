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
