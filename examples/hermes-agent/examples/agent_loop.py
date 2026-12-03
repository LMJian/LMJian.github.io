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
