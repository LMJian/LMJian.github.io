#!/usr/bin/env python3
"""Follow the published LLM post to its ZIP and test the extracted examples."""
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Thread
from urllib.parse import urljoin
from urllib.request import ProxyHandler, build_opener
from zipfile import ZipFile

from check_site import Page
from check_site_http import serve

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = "/assets/downloads/llm-internals-demo.zip"


class TruncatedReply(BaseHTTPRequestHandler):
    def do_POST(self):
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path != "/v1/chat/completions" or request["model"] != "support-demo":
            self.send_error(404)
            return
        body = json.dumps({"choices": [{
            "finish_reason": "length",
            "message": {"content": "包裹现在"},
        }]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *_args):
        pass


def check_examples(examples, cpu_python):
    def run(python, script, *args, code=0):
        result = subprocess.run(
            [python, str(examples / script), *args],
            cwd=examples, capture_output=True, encoding="utf-8", timeout=45,
        )
        assert result.returncode == code, (script, args, result.stdout, result.stderr)
        return result

    smoke = "04_serve_smoke.py"
    assert "包裹仍在运输中" in run(sys.executable, smoke).stdout
    assert "HTTP 404" in run(sys.executable, smoke, "--model", "wrong-model", code=1).stderr
    with ThreadingHTTPServer(("127.0.0.1", 0), TruncatedReply) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            endpoint = f"http://127.0.0.1:{server.server_port}/v1/chat/completions"
            incomplete = run(sys.executable, smoke, "--url", endpoint, code=1)
            assert "finish_reason='length'" in incomplete.stderr and not incomplete.stdout
        finally:
            server.shutdown()
            thread.join()
    print("PASS HTTP example: complete text, unknown model and truncated HTTP 200")

    if cpu_python:
        demos = {
            "01_attention_cache.py": "Prefill 加逐词元 Decode 与整段因果注意力一致",
            "02_tiny_sft_dpo.py": "相对参考的偏好间距: 0 ->",
            "03_lora.py": "适配器与合并权重的输出一致",
        }
        for script, expected in demos.items():
            assert expected in run(cpu_python, script).stdout, script
        print("PASS three downloaded CPU examples: KV cache, SFT/DPO and LoRA")


def check(site, baseurl, cpu_python):
    opener = build_opener(ProxyHandler({}))
    with serve(site, baseurl) as origin:
        article_url = origin + baseurl + "/posts/llm-internals-for-backend-engineers/"
        with opener.open(article_url, timeout=8) as response:
            assert response.status == 200
            article = Page(response.read().decode("utf-8"))
        expected = origin + baseurl + PACKAGE
        links = [urljoin(article_url, ref) for ref in article.main_refs]
        assert links.count(expected) == 1, "LLM article must link to its own ZIP"
        with opener.open(expected, timeout=8) as response:
            assert response.status == 200
            payload = response.read()
    assert payload == (ROOT / PACKAGE.lstrip("/")).read_bytes(), "Downloaded ZIP differs from the repo artifact"
    with TemporaryDirectory(prefix="llm-internals-download-") as temp, ZipFile(BytesIO(payload)) as archive:
        assert archive.testzip() is None
        archive.extractall(temp)
        print(f"PASS HTTP {baseurl or '/'}: article links to the expected ZIP", flush=True)
        check_examples(Path(temp) / "llm-internals-demo" / "examples", cpu_python)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("site", type=Path)
    parser.add_argument("baseurl", nargs="?", default="")
    parser.add_argument("--cpu-python", type=Path, help="Python with the archive's CPU dependencies")
    args = parser.parse_args()
    baseurl = args.baseurl.rstrip("/")
    if baseurl and (not baseurl.startswith("/") or any(
        component in ("", ".", "..") for component in baseurl[1:].split("/")
    )):
        parser.error("baseurl must be an absolute path prefix")
    # Keep a virtualenv's executable path without following its symlink.
    cpu_python = args.cpu_python.absolute() if args.cpu_python else None
    check(args.site.resolve(), baseurl, cpu_python)
