#!/usr/bin/env python3
"""Package the LLM overview post, its figures, and runnable examples."""
import argparse
from io import BytesIO
import json
from pathlib import Path
import re
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
POST = ROOT / "_posts/2026-12-01-llm-overview-for-backend-engineers.md"
DEMO = ROOT / "examples/llm-overview"
IMAGES = ROOT / "assets/img/posts/llm-overview"
TARGET = ROOT / "assets/downloads/llm-overview-demo.zip"
ARTICLE = "大模型入门.md"
COVERAGE = "知识点覆盖核对.md"
SCRIPTS = (
    "01_next_token.py",
    "02_ticket_assistant.py",
    "03_tool_call.py",
    "04_mcp_stdio.py",
)
FIGURES = (
    "01-decoding.png",
    "02-training.png",
    "03-inference.png",
    "04-rag.png",
    "05-tool-loop.png",
    "06-messages.png",
    "07-mcp-boundary.png",
)


def offline_article():
    header, separator, body = POST.read_text(encoding="utf-8").partition("\n---\n")
    if not separator:
        raise ValueError("文章缺少 YAML front matter")
    title = json.loads(re.search(r"^title: (.+)$", header, re.M)[1])
    body, removed = re.subn(
        r"<!-- download-package:start -->.*?<!-- download-package:end -->\s*",
        "", body, flags=re.S,
    )
    if removed != 1:
        raise ValueError("文章必须包含一个下载包说明块")
    image_pattern = r"!\[([^\]]+)\]\(([^)]+\.png)\)\{:[^}]+\}"
    if sorted(name for _, name in re.findall(image_pattern, body)) != sorted(FIGURES):
        raise ValueError("正文图片与固定打包清单不一致")
    body = re.sub(image_pattern, r"![\1](assets/\2)", body)
    for name in SCRIPTS:
        key = "demo-" + Path(name).stem.replace("_", "-")
        definition = f"[{key}]: #download\n"
        if body.count(definition) != 1 or body.count(f"][{key}]") != 1:
            raise ValueError(f"缺失或重复的示例链接：{name}")
        body = body.replace(definition, "").replace(f"][{key}]", f"](examples/{name})")
    if "{{" in body or "{%" in body:
        raise ValueError("离线正文中仍有未处理的 Liquid 模板")
    # Kramdown uses double dollars for inline math. Preserve display math blocks.
    body = re.sub(r"\$\$([^$\n]+)\$\$", r"$\1$", body)
    return (f"# {title}\n\n" + body.strip() + "\n").encode("utf-8")


def package():
    coverage = (DEMO / "coverage.md").read_text(encoding="utf-8")
    coverage = coverage.replace(f"../../_posts/{POST.name}", ARTICLE)
    files = [(ARTICLE, offline_article()), (COVERAGE, coverage.encode("utf-8"))]
    files += [(f"examples/{name}", (DEMO / "examples" / name).read_bytes()) for name in SCRIPTS]
    files += [(f"assets/{name}", (IMAGES / name).read_bytes()) for name in FIGURES]
    buffer = BytesIO()
    with ZipFile(buffer, "w") as archive:
        for name, data in files:
            info = ZipInfo(f"llm-overview-demo/{name}", (2026, 12, 1, 0, 0, 0))
            info.create_system = 3
            info.compress_type = ZIP_DEFLATED
            info.external_attr = 0o100644 << 16
            archive.writestr(info, data)
    return buffer.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = package()
    if args.check:
        if not TARGET.is_file() or TARGET.read_bytes() != data:
            raise SystemExit("下载包与源文件不一致，请运行 python3 scripts/package_llm_overview_demo.py")
        print(f"PASS: 大模型入门下载包与 {2 + len(SCRIPTS) + len(FIGURES)} 个源文件一致")
    else:
        TARGET.write_bytes(data)
        print(f"写入 {TARGET.relative_to(ROOT)} ({len(data)} bytes)")


if __name__ == "__main__":
    main()
