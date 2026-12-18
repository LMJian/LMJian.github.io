#!/usr/bin/env python3
"""Build the Codex context article, figures and offline demo from a fixed manifest."""
from article_bundle import bundle, replace_example

ARTICLE = "codex-context-memory.md"
SOURCE_FILES = ("README.md", "coverage-check.md", "examples/context_demo.py")
IMAGE_FILES = (
    "01-context-workbench.png",
    "02-cache-vs-compaction.png",
    "03-compaction-paths.png",
)
WEB_EXAMPLE = (
    "完整文件为 `examples/context_demo.py`，包含在[完整学习包](#download)中。"
    "解压后进入 `codex-context-memory/`，使用 Python 3 执行："
)
OFFLINE_EXAMPLE = (
    "完整文件：[context_demo.py](examples/context_demo.py)。"
    "使用 Python 3，在本文所在目录执行："
)


def convert(body):
    return replace_example(body, WEB_EXAMPLE, OFFLINE_EXAMPLE)


if __name__ == "__main__":
    bundle(
        __doc__, name="codex-context-memory",
        post="2026-10-22-codex-context-memory.md",
        target="codex-context-memory.zip", article=ARTICLE,
        sources=SOURCE_FILES, images=IMAGE_FILES, convert=convert,
    )
