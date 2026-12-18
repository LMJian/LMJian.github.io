#!/usr/bin/env python3
"""Build and check the prompt-engineering article, figures and minimal example."""
from article_bundle import bundle, replace_example

ARTICLE = "prompt-engineering-for-backend-engineers.md"
SOURCE_FILES = (
    "README.md", "review.md", "requirements.txt",
    "examples/validate_triage.py", "examples/triage.schema.json",
)
IMAGE_FILES = (
    "01-task-contract.png", "02-validation-layers.png", "03-instruction-boundary.png",
)
WEB_EXAMPLE = "可运行的[最小示例](#download)和[JSON Schema](#download)均收在完整学习包中，Schema 由同一个数据模型生成。"
OFFLINE_EXAMPLE = "同目录的[最小示例](examples/validate_triage.py)可以直接运行，[JSON Schema](examples/triage.schema.json)由同一个数据模型生成。"


def convert(body):
    body = replace_example(body, WEB_EXAMPLE, OFFLINE_EXAMPLE)
    return body.replace("下载学习包并解压后，在离线 Markdown 所在目录执行：", "在本文所在目录执行：")


if __name__ == "__main__":
    bundle(
        __doc__, name="prompt-engineering",
        post="2026-10-23-prompt-engineering-for-backend-engineers.md",
        target="prompt-engineering-demo.zip", article=ARTICLE,
        sources=SOURCE_FILES, images=IMAGE_FILES, convert=convert,
    )
