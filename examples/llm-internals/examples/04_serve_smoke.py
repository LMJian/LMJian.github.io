import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from threading import Thread
from time import perf_counter
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


def chat(url, model, api_key=None):
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": "物流显示还在运输，写一句简短客服回复。"}],
        "temperature": 0,
        "max_tokens": 64,
        "stream": False,
    }
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    request = Request(url, json.dumps(payload).encode(), headers=headers)
    start = perf_counter()
    with urlopen(request, timeout=30) as response:
        result = json.load(response)
    elapsed = perf_counter() - start
    try:
        choice = result["choices"][0]
        content = choice["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise ValueError("响应缺少 choices[0].message.content") from exc
    if not isinstance(content, str) or not content.strip():
        raise ValueError("服务没有返回可展示的文本")
    if choice.get("finish_reason") != "stop":
        raise ValueError(f"回复未正常结束，finish_reason={choice.get('finish_reason')!r}")
    return content, elapsed


class MockChat(BaseHTTPRequestHandler):
    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path != "/v1/chat/completions" or req["model"] != "support-demo":
            self.send_error(404)
            return
        body = json.dumps({"choices": [{
            "finish_reason": "stop",
            "message": {"content": "包裹仍在运输中，我们会继续协助查询。"},
        }]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *_args):
        pass


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", help="OpenAI 兼容的 Chat Completions 完整 URL")
    parser.add_argument("--model", default="support-demo")
    args = parser.parse_args()
    try:
        if args.url:
            reply, elapsed = chat(args.url, args.model, os.environ.get("MODEL_API_KEY"))
        else:
            with ThreadingHTTPServer(("127.0.0.1", 0), MockChat) as server:
                thread = Thread(target=server.serve_forever, daemon=True)
                thread.start()
                try:
                    endpoint = f"http://127.0.0.1:{server.server_port}/v1/chat/completions"
                    reply, elapsed = chat(endpoint, args.model)
                finally:
                    server.shutdown()
                    thread.join()
    except HTTPError as exc:
        parser.exit(1, f"模型服务返回 HTTP {exc.code}，请核对接口、模型名或访问权限。\n")
    except (URLError, TimeoutError) as exc:
        parser.exit(1, f"连接模型服务失败：{exc}\n")
    except ValueError as exc:
        parser.exit(1, f"模型响应未通过检查：{exc}\n")

    print(reply)
    print(f"整次请求耗时: {elapsed * 1000:.1f} ms")
