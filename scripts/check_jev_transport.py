"""Exercise the shipped Bash script and Python consumer through local HTTP."""
from contextlib import contextmanager
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import shutil
import subprocess
import sys
import tempfile
from threading import Thread

SUCCESS = {"answers": {"team": {
    "choice": "technical",
    "probabilities": {"billing": 0.02, "technical": 0.95, "other": 0.03},
}}}


@contextmanager
def service(expected):
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            assert self.path == "/v1/systemone"
            payload = self.rfile.read(int(self.headers["Content-Length"]))
            assert json.loads(payload) == expected
            body = json.dumps(SUCCESS if self.server.reply == 200 else {"error": "limited"}).encode()
            self.send_response(self.server.reply)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        def log_message(self, *_args):
            pass
    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield server
        finally:
            server.shutdown()
            thread.join(timeout=5)


def main():
    examples = (Path(sys.argv[1]) if len(sys.argv) > 1 else
                Path(__file__).resolve().parents[1] / "examples/jev/examples")
    with tempfile.TemporaryDirectory(prefix="jev-transport-") as name:
        root = Path(name)
        for file in ("request.json", "call_jev.sh", "decision_demo.py"):
            shutil.copy2(examples / file, root)
        with service(json.loads((root / "request.json").read_text())) as server:
            curl = shutil.which("curl")
            assert curl
            env = dict(os.environ, TYPESAFE_API_KEY="fixture",
                       JEV_CURL=curl, JEV_TEST_URL=f"http://127.0.0.1:{server.server_port}/v1/systemone",
                       PATH=f"{root}{os.pathsep}{os.environ['PATH']}")
            fake = root / "curl"
            fake.write_text('''#!/usr/bin/env bash
set -eu
args=()
for arg in "$@"; do
  if [[ "$arg" == "https://api.typesafe.ai/v1/systemone" ]]; then
    arg="$JEV_TEST_URL"
  fi
  args+=("$arg")
done
exec "$JEV_CURL" --noproxy 127.0.0.1 "${args[@]}"
''')
            fake.chmod(0o755)
            def run():
                return subprocess.run(["bash", str(root / "call_jev.sh")], cwd=root,
                                      env=env, capture_output=True, timeout=20)
            saved = root / "response.json"
            server.reply = 429
            assert run().returncode != 0
            assert not saved.exists(), "A failed first request left an apparent saved response"
            server.reply = 200
            assert run().returncode == 0
            first = saved.read_bytes()
            assert json.loads(first) == SUCCESS
            def consume():
                return subprocess.check_output(
                    [sys.executable, "decision_demo.py", "--response", "response.json"],
                    cwd=root, text=True, timeout=10,
                )
            assert "technical_queue" in consume()
            server.reply = 429
            assert run().returncode != 0
            assert saved.read_bytes() == first, "HTTP 429 overwrote the last usable response"
            for invalid in (True, float("nan"), 1.1, None):
                response = json.loads(first)
                response["answers"]["team"]["probabilities"]["technical"] = invalid
                saved.write_text(json.dumps(response))
                assert "human_review" in consume()
            assert {p.name for p in root.iterdir()} == {
                "request.json", "call_jev.sh", "decision_demo.py", "curl", "response.json",
            }
    print("PASS: real curl over local HTTP, response parsing, 429 with and without a saved response")


if __name__ == "__main__":
    main()
