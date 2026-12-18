#!/usr/bin/env python3
"""Build the Jev article, figures and minimal examples from a fixed manifest."""
from article_bundle import bundle, replace_example

ARTICLE = "jev-for-backend-engineers.md"
SOURCE_FILES = (
    ".gitignore", "README.md", "review.md",
    "examples/decision_demo.py", "examples/request.json", "examples/call_jev.sh",
)
IMAGE_FILES = (
    "01-decision-path.png", "02-calibration.png", "03-agent-architecture.png",
)
WEB_EXAMPLE = "均收在[完整学习包](#download)中"
OFFLINE_EXAMPLE = "与本文一同提供"


def convert(body):
    return replace_example(body, WEB_EXAMPLE, OFFLINE_EXAMPLE)


if __name__ == "__main__":
    bundle(
        __doc__, name="jev",
        post="2026-10-23-jev-for-backend-engineers.md",
        target="jev-demo.zip", article=ARTICLE,
        sources=SOURCE_FILES, images=IMAGE_FILES, convert=convert,
    )
