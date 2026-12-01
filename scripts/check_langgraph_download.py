#!/usr/bin/env python3
"""Follow the built LangGraph article to its ZIP and run the downloaded examples."""
import argparse
from io import BytesIO
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from urllib.parse import urljoin
from urllib.request import ProxyHandler, build_opener
from zipfile import ZipFile

from check_site import Page
from check_site_http import serve

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = "/assets/downloads/langgraph-demo.zip"


def check_examples(examples, interpreter):
    def run(script, *args, code=0):
        result = subprocess.run(
            [interpreter, str(examples / script), *args],
            cwd=examples, capture_output=True, encoding="utf-8", timeout=20,
        )
        assert result.returncode == code, (script, args, result.stdout, result.stderr)
        return result

    approval = "02_review_and_resume.py"
    db = str(examples.parent / "tickets.sqlite")
    ticket = "T-WEB"
    missing = run(approval, db, ticket, "status", code=2)
    assert "工单不存在" in missing.stderr and not missing.stdout
    assert "待审批" in run(approval, db, ticket, "submit").stdout
    pending = run(approval, db, ticket, "status").stdout
    assert "next: ('review',)" in pending and "'coupon_value': 20" in pending
    assert "approved" == run(approval, db, ticket, "approve", "--coupon-value", "10").stdout.strip()
    approved = run(approval, db, ticket, "status").stdout
    assert "next: ()" in approved and "'status': 'approved'" in approved and "'coupon_value': 10" in approved
    assert "没有待处理审批" in run(approval, db, ticket, "approve", code=2).stderr
    assert "待审批" in run(approval, db, "T-REJECT", "submit").stdout
    assert "rejected" == run(approval, db, "T-REJECT", "reject").stdout.strip()
    print("PASS: downloaded SQLite example distinguishes unknown, pending, approved and rejected tickets")

    draft = run("01_ticket_flow.py").stdout
    assert "物流延迟" in draft and "售后规则" in draft
    resume = run("03_failure_resume.py").stdout
    assert "('lookup',)" in resume and "'prepare': 1, 'lookup': 2" in resume
    events = run("04_cache_retry_stream.py").stdout
    assert "'normalize': 1, 'lookup': 3" in events and "'cached': True" in events
    assert "'request_id': 'r1'" in events and "'request_id': 'r2'" in events
    chat = run("04b_messages_stream.py").stdout
    assert chat.splitlines() == ["包裹仍在运输。", "请明天再查一次。", "消息条数: 4"]
    assert "'calls': 2, 'reply': '找到物流轨迹'" in run("05_bounded_loop.py").stdout
    assert "'calls': 2, 'reply': '转人工补查'" in run("05_bounded_loop.py", "--no-tracking").stdout
    print("PASS: all six downloaded Python examples")


def check(site, baseurl, interpreter):
    opener = build_opener(ProxyHandler({}))
    with serve(site, baseurl) as origin:
        article_url = origin + baseurl + "/posts/langgraph-for-backend-engineers/"
        with opener.open(article_url, timeout=8) as response:
            assert response.status == 200
            article = Page(response.read().decode("utf-8"))
        expected = origin + baseurl + PACKAGE
        links = [urljoin(article_url, ref) for ref in article.main_refs]
        assert links.count(expected) == 1, "LangGraph article must link to its own ZIP"
        with opener.open(expected, timeout=8) as response:
            assert response.status == 200
            payload = response.read()
    assert payload == (ROOT / PACKAGE.lstrip("/")).read_bytes(), "Downloaded ZIP differs from the repo artifact"
    with TemporaryDirectory(prefix="langgraph-download-") as temp, ZipFile(BytesIO(payload)) as archive:
        assert archive.testzip() is None
        archive.extractall(temp)
        print(f"PASS HTTP {baseurl or '/'}: followed article download and unpacked the ZIP", flush=True)
        check_examples(Path(temp) / "langgraph-demo" / "examples", interpreter)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("site", type=Path)
    parser.add_argument("baseurl", nargs="?", default="")
    args = parser.parse_args()
    baseurl = args.baseurl.rstrip("/")
    if baseurl and (not baseurl.startswith("/") or any(
        component in ("", ".", "..") for component in baseurl[1:].split("/")
    )):
        parser.error("baseurl must be an absolute path prefix")
    check(args.site.resolve(), baseurl, os.environ.get("LANGGRAPH_PYTHON", sys.executable))
