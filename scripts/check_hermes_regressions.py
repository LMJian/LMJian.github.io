#!/usr/bin/env python3
"""Check invalid evidence, stale packages, and unsuccessful website responses."""
from contextlib import redirect_stdout
import copy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory
from threading import Thread
from unittest.mock import patch
from urllib.error import HTTPError

import check_hermes_download as e2e
import package_hermes_agent_guide as packaging

ROOT = Path(__file__).resolve().parents[1]


def stale_packages():
    with TemporaryDirectory(prefix="hermes-stale-") as temp:
        with patch.object(packaging, "DOWNLOADS", Path(temp)):
            outputs = packaging.build_outputs()
            for path, data in outputs.items():
                path.write_bytes(data)
            with patch.object(sys, "argv", ["package", "--check"]), redirect_stdout(io.StringIO()):
                packaging.main()
                for path, data in outputs.items():
                    path.write_bytes(data + b"stale")
                    try:
                        packaging.main()
                    except SystemExit as error:
                        assert "Stale " + path.name in str(error)
                    else:
                        raise AssertionError(f"Accepted stale {path.name}")
                    for other, expected in outputs.items():
                        if other != path:
                            assert other.read_bytes() == expected
                    path.write_bytes(data)
    print("PASS stale Markdown/ZIP rejection preserves the usable sibling")


def invalid_evidence():
    with redirect_stdout(io.StringIO()):
        module = runpy.run_path(str(ROOT / "examples/hermes-agent/examples/evidence_check.py"))
    base = module["report"]
    cases = []
    for collection in ("sources", "facts", "evidence_chains", "key_findings"):
        report = copy.deepcopy(base)
        report[collection] = []
        cases.append(report)
    for collection, field in [
        ("sources", "source_id"), ("facts", "fact_id"),
        ("evidence_chains", "evidence_chain_id"),
    ]:
        duplicate = copy.deepcopy(base)
        duplicate[collection].append(copy.deepcopy(duplicate[collection][0]))
        cases.append(duplicate)
        empty_id = copy.deepcopy(base)
        empty_id[collection][0][field] = ""
        cases.append(empty_id)
    for collection, field in [
        ("facts", "source_ids"), ("evidence_chains", "fact_ids"),
        ("evidence_chains", "source_ids"), ("key_findings", "evidence_chain_ids"),
    ]:
        for value in ([], ["missing"]):
            report = copy.deepcopy(base)
            report[collection][0][field] = value
            cases.append(report)
    report = copy.deepcopy(base)
    report["sources"].append({"source_id": "src-2"})
    report["evidence_chains"][0]["source_ids"] = ["src-2"]
    cases.append(report)
    for report in cases:
        try:
            module["validate"](report)
        except ValueError:
            continue
        raise AssertionError("Accepted invalid references")
    print(f"PASS {len(cases)} invalid evidence cases")


class ErrorResponse(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_error(self.server.reply)

    def log_message(self, *_args):
        pass


def failed_sites():
    site = ROOT / "_site"
    for body in (b"", b"<html><body>Unavailable</body></html>"):
        with TemporaryDirectory(prefix="hermes-site-fault-") as temp:
            fixture = Path(temp)
            for child in site.iterdir():
                if child.name != "index.html":
                    (fixture / child.name).symlink_to(child, target_is_directory=child.is_dir())
            (fixture / "index.html").write_bytes(body)
            try:
                e2e.check(fixture, "")
            except AssertionError as error:
                assert "homepage" in str(error)
            else:
                raise AssertionError("Accepted empty or incomplete HTTP 200 response")
    with ThreadingHTTPServer(("127.0.0.1", 0), ErrorResponse) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            for code in (404, 503):
                server.reply = code
                try:
                    e2e.check(site, "", f"http://127.0.0.1:{server.server_port}")
                except HTTPError as error:
                    assert error.code == code
                else:
                    raise AssertionError(f"Accepted HTTP {code}")
        finally:
            server.shutdown()
            thread.join(timeout=5)
    print("PASS empty/incomplete HTTP 200, HTTP 404 and HTTP 503 are rejected")


if __name__ == "__main__":
    stale_packages()
    invalid_evidence()
    failed_sites()
