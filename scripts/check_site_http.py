#!/usr/bin/env python3
"""Follow published browser entry points through a real HTTP server."""
from contextlib import contextmanager
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from urllib.error import HTTPError
from urllib.parse import quote, unquote, urljoin, urlsplit
from urllib.request import ProxyHandler, build_opener
from zipfile import ZipFile
import argparse
import hashlib
import json

from check_site import Page


class QuietHandler(SimpleHTTPRequestHandler):
    def log_message(self, *_args):
        pass


@contextmanager
def serve(root, baseurl):
    with TemporaryDirectory(prefix="jekyll-http-") as temp:
        directory = root
        if baseurl:
            mount = Path(temp) / baseurl.lstrip("/")
            mount.parent.mkdir(parents=True, exist_ok=True)
            mount.symlink_to(root, target_is_directory=True)
            directory = Path(temp)
        handler = partial(QuietHandler, directory=directory)
        with ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
            thread = Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                yield f"http://127.0.0.1:{server.server_port}"
            finally:
                server.shutdown()
                thread.join(timeout=5)


def check(root, baseurl):
    opener = build_opener(ProxyHandler({}))
    with serve(root, baseurl) as origin:
        def get(path, media=None):
            parts = urlsplit(path)
            assert not parts.scheme and not parts.netloc, path
            url = quote(path.split("#", 1)[0], safe="/%?=&:;+")
            with opener.open(origin + url, timeout=8) as response:
                assert response.status == 200, (path, response.status)
                if media:
                    assert response.headers.get_content_type().startswith(media), path
                return response.read()

        def page(path):
            return Page(get(path, "text/html").decode("utf-8"))

        def owned_paths(path, refs):
            out = set()
            for ref in refs:
                resolved = urlsplit(urljoin(origin + path, ref))
                if resolved.netloc == urlsplit(origin).netloc:
                    out.add(unquote(resolved.path))
            return out

        home = page(baseurl + "/")
        archives_path = baseurl + "/archives/"
        assert archives_path in owned_paths(baseurl + "/", home.refs)
        archives = page(archives_path)
        search = json.loads(get(baseurl + "/assets/js/data/search.json", "application/json"))
        posts = {unquote(entry["url"]) for entry in search}
        expect = {
            baseurl + "/" + p.parent.relative_to(root).as_posix() + "/"
            for p in (root / "posts").glob("*/index.html")
        }
        assert posts and len(search) == len(posts) and posts == expect
        assert posts <= owned_paths(archives_path, archives.main_refs)
        assert posts & owned_paths(baseurl + "/", home.main_refs)
        for section in ("categories", "tags"):
            section_path = f"{baseurl}/{section}/"
            links = owned_paths(section_path, page(section_path).main_refs)
            details = {link for link in links if link.startswith(section_path) and link != section_path}
            expected = {unquote(entry["url"]) for entry in search if entry[section]}
            assert not expected or details
            indexed = set()
            for detail in details:
                indexed |= owned_paths(detail, page(detail).main_refs) & posts
            assert indexed == expected, section

        figures, downloads = set(), set()
        for post in posts:
            article = page(post)
            refs = owned_paths(post, article.main_refs)
            images = owned_paths(post, article.image_refs)
            figures |= {r for r in images if r.startswith(baseurl + "/assets/img/posts/")}
            downloads |= {r for r in refs if r.startswith(baseurl + "/assets/downloads/")}
        assert figures and downloads
        for path in sorted(figures):
            relative = path.removeprefix(baseurl).lstrip("/")
            assert get(path, "image/") == (root / relative).read_bytes(), path
        assert downloads == {
            baseurl + "/" + p.relative_to(root).as_posix()
            for p in (root / "assets/downloads").glob("*.zip")
        }
        for path in sorted(downloads):
            payload = get(path, "application/zip")
            relative = path.removeprefix(baseurl).lstrip("/")
            assert payload == (root / relative).read_bytes(), path
            with ZipFile(BytesIO(payload)) as archive:
                assert archive.namelist() and archive.testzip() is None, path

        app = baseurl + "/apps/scrollstitch/"
        landing = page(app)
        assert any(urlsplit(ref).hostname == "apps.apple.com"
                   and urlsplit(ref).path.endswith("/id6837656155")
                   for ref in landing.main_refs), "Missing Pidan App Store link"
        get(app + "site.css", "text/css")
        for name in ("support.html", "privacy.html"):
            link = app + name
            assert link in owned_paths(app, landing.refs)
            assert app in owned_paths(link, page(link).refs)

        folder = baseurl + "/assets/holidays/cn/"
        index = json.loads(get(folder + "index.json", "application/json"))
        assert index["region"] == "CN" and index["years"]
        for entry in index["years"]:
            data = get(folder + entry["file"], "application/json")
            assert hashlib.sha256(data).hexdigest() == entry["sha256"]
            assert json.loads(data)["year"] == entry["year"]

        for private in ("examples/", "_docs/", ".harness/"):
            path = baseurl + "/" + private
            try:
                get(path)
            except HTTPError as exc:
                assert exc.code == 404, path
            else:
                raise AssertionError(f"Repository-only directory is served: {path}")

    print(f"PASS HTTP {baseurl or '/'}: {len(posts)} posts, {len(figures)} images, "
          f"{len(downloads)} ZIPs, categories, tags, ScrollStitch and holiday downloads")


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
    check(args.site.resolve(), baseurl)
