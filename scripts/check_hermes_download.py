#!/usr/bin/env python3
"""Verify the Hermes article, its images, and the downloaded learning package."""
import argparse
from contextlib import nullcontext
from io import BytesIO
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
from urllib.parse import urljoin
from urllib.request import ProxyHandler, build_opener
from zipfile import ZipFile

from check_site import Page
from check_site_http import serve
from package_hermes_agent_guide import FIGURES, SCRIPTS

ROOT = Path(__file__).resolve().parents[1]
WORKLOAD = {"article_count": 1, "figure_count": 10, "example_count": 3}


def check(site, baseurl, origin=None):
    opener = build_opener(ProxyHandler({}))
    requests = 0
    context = nullcontext(origin.rstrip("/")) if origin else serve(site, baseurl)
    with context as address:
        def get(path):
            nonlocal requests
            requests += 1
            with opener.open(address + path, timeout=30) as response:
                assert response.status == 200, path
                return response.read()

        article_path = baseurl + "/posts/hermes-agent-for-backend-engineers/"
        assert article_path in get(baseurl + "/").decode("utf-8"), "Article missing from homepage"
        assert article_path in get(baseurl + "/archives/").decode("utf-8"), "Article missing from archives"
        search = json.loads(get(baseurl + "/assets/js/data/search.json"))
        matches = [item for item in search if item["url"] == article_path]
        assert len(matches) == 1 and "Hermes" in matches[0]["title"], "Article missing from search"
        html = get(article_path).decode("utf-8")
        article = Page(html)
        assert len(re.findall(r"<h1(?:\s|>)", html)) == 1, "Article must have one H1"
        images = [
            urljoin(article_path, ref) for ref in article.image_refs
            if "/assets/img/posts/hermes-agent/" in ref
        ]
        expected_images = {
            f"{baseurl}/assets/img/posts/hermes-agent/{name}" for name in FIGURES
        }
        assert len(images) == 10 and set(images) == expected_images, "Figure manifest differs"
        for path in images:
            source = ROOT / path.removeprefix(baseurl).lstrip("/")
            assert get(path) == source.read_bytes(), path
        download = baseurl + "/assets/downloads/hermes-agent-guide.zip"
        links = [urljoin(article_path, ref) for ref in article.main_refs]
        assert links.count(download) == 1, "Article must link to its learning package"
        payload = get(download)
        assert payload == (ROOT / "assets/downloads/hermes-agent-guide.zip").read_bytes()
        markdown_path = baseurl + "/assets/downloads/hermes-agent-guide.md"
        standalone = get(markdown_path)
        assert standalone == (ROOT / "assets/downloads/hermes-agent-guide.md").read_bytes()
        standalone_images = re.findall(r"!\[[^\]]*\]\(([^)]+)\)", standalone.decode("utf-8"))
        assert len(standalone_images) == 10
        assert {urljoin(markdown_path, ref) for ref in standalone_images} == expected_images

    with TemporaryDirectory(prefix="hermes-download-") as temp, ZipFile(BytesIO(payload)) as archive:
        assert archive.testzip() is None
        entries = archive.namelist()
        expected_files = {
            "Hermes-Agent入门.md", "知识点覆盖核对.md", "sources/render_figures.py",
            *(f"examples/{name}" for name in SCRIPTS),
            *(f"assets/{name}" for name in FIGURES),
        }
        assert len(entries) == len(expected_files) and set(entries) == {
            "hermes-agent-guide/" + name for name in expected_files
        }, "Unexpected ZIP entries"
        archive.extractall(temp)
        package = Path(temp) / "hermes-agent-guide"
        for name in SCRIPTS:
            assert (package / "examples" / name).read_bytes() == (
                ROOT / "examples/hermes-agent/examples" / name
            ).read_bytes()
        body = (package / "Hermes-Agent入门.md").read_text(encoding="utf-8")
        figures = re.findall(r"!\[[^\]]*\]\(([^)]+)\)", body)
        assert len(figures) == 10 and all((package / ref).is_file() for ref in figures)

        def run(name, *args, stdin=None, expected_code=0):
            result = subprocess.run(
                [sys.executable, str(package / "examples" / name), *args],
                input=stdin, capture_output=True, encoding="utf-8", timeout=20,
                cwd=package,
            )
            assert result.returncode == expected_code, (name, result.stdout, result.stderr)
            return result

        assert run("agent_loop.py").stdout.strip() == "样例日志中有 2 次超时。"
        assert run("evidence_check.py").stdout.strip() == "引用完整"
        broken = run("evidence_check.py", "--broken", expected_code=1)
        assert "missing-fact" in broken.stderr
        audit = run("audit_hook.py", stdin=json.dumps({
            "hook_event_name": "post_tool_call", "session_id": "demo",
            "tool_name": "read_file", "tool_input": {"secret": "do-not-log"},
        }))
        assert json.loads(audit.stdout) == {}
        assert json.loads(audit.stderr) == {
            "event": "post_tool_call", "session_id": "demo", "tool": "read_file",
        }
        assert "do-not-log" not in audit.stdout + audit.stderr

    metrics = {
        "workload": WORKLOAD,
        "measurements": {
            "http.requests": {"value": requests, "unit": "requests"},
            "package.entries": {"value": len(entries), "unit": "entries"},
            "package.bytes": {"value": len(payload), "unit": "bytes"},
        },
    }
    if os.environ.get("HARNESS_METRICS_FILE"):
        Path(os.environ["HARNESS_METRICS_FILE"]).write_text(json.dumps(metrics), encoding="utf-8")
    print(f"PASS Hermes {address}{baseurl}: discovery, 10 figures, both downloads, "
          f"{len(expected_files)} ZIP entries and downloaded examples; {requests} HTTP requests")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("site", type=Path)
    parser.add_argument("baseurl", nargs="?", default="")
    parser.add_argument("--origin", help="Verify an already deployed HTTP(S) origin")
    args = parser.parse_args()
    check(args.site.resolve(), args.baseurl.rstrip("/"), args.origin)
