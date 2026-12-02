"""Test model HTTP contracts against a local stub, with no model weights."""
import json
import math
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread
from urllib.error import HTTPError
from urllib.request import Request, urlopen


def post(base, path, body):
    request = Request(
        base + path,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urlopen(request, timeout=3) as response:
        return json.load(response)


def finite_number(value):
    return type(value) in (int, float) and math.isfinite(value)


def completed_answer(response):
    choice = response["choices"][0]
    text = choice["message"]["content"]
    if choice["finish_reason"] != "stop" or not isinstance(text, str) or not text.strip():
        raise ValueError("文本应答未正常完成")
    return text


def hybrid_vectors(response, count, dimension):
    dense = response.get("dense")
    sparse = response.get("sparse")
    if not isinstance(dense, list) or not isinstance(sparse, list):
        raise ValueError("缺少 dense 或 sparse")
    if len(dense) != count or len(sparse) != count:
        raise ValueError("向量数目与输入不一致")
    for vector in dense:
        if not isinstance(vector, list) or len(vector) != dimension:
            raise ValueError("稠密向量维度错误")
        if not all(finite_number(x) for x in vector):
            raise ValueError("稠密向量包含非法数值")
    sparse_int_keys = []
    for vector in sparse:
        if not isinstance(vector, dict) or not all(
            key.isascii() and key.isdecimal() and str(int(key)) == key
            and finite_number(weight)
            for key, weight in vector.items()
        ):
            raise ValueError("稀疏向量键或权重错误")
        sparse_int_keys.append({int(key): weight for key, weight in vector.items()})
    return dense, sparse_int_keys


def paired_scores(response, count):
    scores = response.get("scores")
    if not isinstance(scores, list) or len(scores) != count:
        raise ValueError("rerank 分数未与输入一一对应")
    if not all(finite_number(score) for score in scores):
        raise ValueError("rerank 含非有限数值")
    return scores


class Stub(BaseHTTPRequestHandler):
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/v1/chat/completions":
            if body.get("model") != "kb-chat":
                self.send_error(404, "unknown model")
                return
            truncated = body["messages"][-1]["content"] == "模拟截断"
            result = {"choices": [{
                "message": {"content": "已" if truncated else "收到"},
                "finish_reason": "length" if truncated else "stop",
            }]}
        elif self.path == "/internal/hybrid-embeddings":
            documents = body["embedding_documents"]
            result = {"dense": [[1.0, 0.0, 0.0] for _ in documents]}
            if documents != ["dense-only"]:
                result["sparse"] = [{"42": 0.8} for _ in documents]
        elif self.path == "/internal/rerank":
            pairs = body["sentence_pairs"]
            result = {"scores": [0.9 if "14 天" in doc else 0.1 for _, doc in pairs]}
        else:
            self.send_error(404)
            return

        data = json.dumps(result, ensure_ascii=False).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *_args):
        pass


def smoke(base):
    chat = {"model": "kb-chat", "messages": [{"role": "user", "content": "你好"}]}
    chat_path = "/v1/chat/completions"
    assert completed_answer(post(base, chat_path, chat)) == "收到"

    truncated = post(base, chat_path, {
        **chat, "messages": [{"role": "user", "content": "模拟截断"}],
    })
    try:
        completed_answer(truncated)
    except ValueError as err:
        assert str(err) == "文本应答未正常完成"
    else:
        raise AssertionError("把长度截断误当成完整回答")

    embed = "/internal/hybrid-embeddings"
    result = post(base, embed, {"embedding_documents": ["PX-42", "订单号"]})
    dense, sparse = hybrid_vectors(result, count=2, dimension=3)
    assert dense[0] == [1.0, 0.0, 0.0] and sparse == [{42: 0.8}, {42: 0.8}]

    pairs = [["期限", "物流规则"], ["期限", "14 天内申请"]]
    rerank = "/internal/rerank"
    assert paired_scores(post(base, rerank, {"sentence_pairs": pairs}), 2) == [0.1, 0.9]
    assert paired_scores(post(base, rerank, {"sentence_pairs": pairs[::-1]}), 2) == [0.9, 0.1]

    legacy = post(base, embed, {"embedding_documents": ["dense-only"]})
    try:
        hybrid_vectors(legacy, count=1, dimension=3)
    except ValueError as err:
        assert str(err) == "缺少 dense 或 sparse"
    else:
        raise AssertionError("把普通 dense 接口误当成混合向量接口")

    try:
        post(base, chat_path, {**chat, "model": "unknown"})
    except HTTPError as err:
        assert err.code == 404
    else:
        raise AssertionError("服务应拒绝未知模型名")
    print("通过断言：chat 正常完成与 200 截断、dense+sparse、重排顺序、缺失字段及未知模型。")


if __name__ == "__main__":
    with ThreadingHTTPServer(("127.0.0.1", 0), Stub) as server:
        worker = Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            smoke(f"http://127.0.0.1:{server.server_port}")
        finally:
            server.shutdown()
            worker.join()
