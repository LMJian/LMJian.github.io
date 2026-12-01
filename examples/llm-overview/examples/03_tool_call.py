"""两次模型响应由本地固定数据模拟，真实执行的工具是字典查询。"""
import json

ORDERS = {"A102": {"status": "已发货"}}
TOOLS = [{
    "type": "function",
    "function": {
        "name": "get_order_status",
        "description": "只读查询当前用户可访问的订单状态",
        "parameters": {
            "type": "object",
            "properties": {"order_id": {"type": "string"}},
            "required": ["order_id"],
            "additionalProperties": False,
        },
    },
}]


def execute(call, allowed_ids):
    function = call["function"]
    if function["name"] != "get_order_status":
        return {"error": "未知工具"}
    try:
        args = json.loads(function["arguments"])
    except (TypeError, ValueError):
        return {"error": "参数格式错误"}
    if (
        not isinstance(args, dict)
        or args.keys() != {"order_id"}
        or not isinstance(args["order_id"], str)
    ):
        return {"error": "参数格式错误"}
    order_id = args["order_id"]
    if order_id not in allowed_ids:
        return {"error": "无权查询"}
    return ORDERS.get(order_id, {"error": "订单不存在"})


def mock_model(messages, tools):
    if messages[-1]["role"] == "tool":
        result = json.loads(messages[-1]["content"])
        answer = result.get("error") or f"订单 A102 当前{result['status']}。"
        return {"role": "assistant", "content": answer}
    return {
        "role": "assistant",
        "content": None,
        "tool_calls": [{
            "id": "demo_call_1",
            "type": "function",
            "function": {
                "name": tools[0]["function"]["name"],
                "arguments": '{"order_id":"A102"}',
            },
        }],
    }


def main():
    messages = [{"role": "user", "content": "订单 A102 发货了吗？"}]
    proposed = mock_model(messages, TOOLS)
    messages.append(proposed)

    for call in proposed["tool_calls"]:
        result = execute(call, allowed_ids={"A102"})
        messages.append({
            "role": "tool",
            "tool_call_id": call["id"],
            "content": json.dumps(result, ensure_ascii=False),
        })

    print(mock_model(messages, TOOLS)["content"])


if __name__ == "__main__":
    main()
