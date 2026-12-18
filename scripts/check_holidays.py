#!/usr/bin/env python3
"""Validate the published holiday contract and the official date oracles."""
import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path
from urllib.parse import urlparse
from urllib.request import urlopen
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread

ROOT = Path(__file__).resolve().parents[1]

# Independent oracle transcribed from the State Council notices for each edition.
OFFICIAL_DATES = {
    (2026, 1): (
        [("01-01", "01-03"), ("02-15", "02-23"), ("04-04", "04-06"), ("05-01", "05-05"),
         ("06-19", "06-21"), ("09-25", "09-27"), ("10-01", "10-07")],
        ["01-04", "02-14", "02-28", "05-09", "09-20", "10-10"],
    ),
    (2027, 1): (
        [("01-01", "01-03"), ("02-05", "02-13"), ("04-03", "04-05"), ("05-01", "05-05"),
         ("06-09", "06-09"), ("09-15", "09-15"), ("10-01", "10-07")],
        ["01-31", "02-14", "05-08", "09-26", "10-09"],
    ),
}


def validate(root):
    folder = root / "assets/holidays/cn"
    index_bytes = (folder / "index.json").read_bytes()
    assert len(index_bytes) <= 64 * 1024
    index = json.loads(index_bytes)
    assert type(index["schemaVersion"]) is int and index["schemaVersion"] == 1
    assert index["region"] == "CN"
    assert 1 <= len(index["years"]) <= 16
    years = set()
    for entry in index["years"]:
        year, revision = entry["year"], entry["revision"]
        assert type(year) is int and 2020 <= year <= 2100 and year not in years
        assert type(revision) is int and 1 <= revision <= 1_000_000
        assert (year, revision) in OFFICIAL_DATES, f"Missing official dates for {year} revision {revision}"
        years.add(year)
        assert entry["file"] == f"{year}.v{revision}.json"
        raw = (folder / entry["file"]).read_bytes()
        assert len(raw) <= 128 * 1024
        assert hashlib.sha256(raw).hexdigest() == entry["sha256"]
        data = json.loads(raw)
        assert all(type(data[key]) is int for key in ("schemaVersion", "year", "revision"))
        assert (data["schemaVersion"], data["region"], data["year"], data["revision"]) == (1, "CN", year, revision)
        assert data["timeZone"] == "Asia/Shanghai"
        source = urlparse(data["source"]["url"])
        assert source.scheme == "https" and source.hostname and (source.hostname == "gov.cn" or source.hostname.endswith(".gov.cn"))
        title, published = data["source"]["title"], data["source"]["publishedAt"]
        assert isinstance(title, str) and 1 <= len(title) <= 200
        assert dt.date.fromisoformat(published).isoformat() == published
        seen = {}
        for item in data["overrides"]:
            date = dt.date.fromisoformat(item["date"])
            assert date.isoformat() == item["date"] and date.year == year
            assert item["date"] not in seen and item["kind"] in ("rest", "work")
            assert isinstance(item["name"], str) and 1 <= len(item["name"]) <= 40
            seen[item["date"]] = item["kind"]
        ranges, makeup = OFFICIAL_DATES[year, revision]
        rest = set()
        for start, end in ranges:
            first = dt.date.fromisoformat(f"{year}-{start}")
            last = dt.date.fromisoformat(f"{year}-{end}")
            rest.update((first + dt.timedelta(days=offset)).isoformat() for offset in range((last - first).days + 1))
        work = {f"{year}-{day}" for day in makeup}
        assert {k for k, v in seen.items() if v == "rest"} == rest
        assert {k for k, v in seen.items() if v == "work"} == work
        print(f"PASS: {year} revision {revision}, {len(seen)} explicit date overrides, digest verified")
    assert {year for year, _ in OFFICIAL_DATES} <= years, "missing a required annual dataset"
    # Verify HTTP paths without publishing or contacting an external service.
    # This does not replace live GitHub Pages readback.
    class QuietHandler(SimpleHTTPRequestHandler):
        def log_message(self, *_args):
            pass
    server = ThreadingHTTPServer(("127.0.0.1", 0), partial(QuietHandler, directory=str(root)))
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        for filename in ["index.json", *(item["file"] for item in index["years"])]:
            with urlopen(f"http://127.0.0.1:{server.server_port}/assets/holidays/cn/{filename}", timeout=5) as response:
                assert response.status == 200
                assert response.headers.get_content_type() == "application/json"
                assert response.read() == (folder / filename).read_bytes()
        print("PASS: local HTTP download paths and exact bytes")
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--site", type=Path, default=ROOT, help="Source or generated Jekyll root")
    args = parser.parse_args()
    validate(args.site)
