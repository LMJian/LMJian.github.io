#!/usr/bin/env python3
"""Build and check the article learning packages defined below."""
import argparse
from io import BytesIO
import json
from pathlib import Path
import re
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
LANGGRAPH_EXAMPLES = (
    "01_ticket_flow.py",
    "02_review_and_resume.py",
    "03_failure_resume.py",
    "04_cache_retry_stream.py",
    "04b_messages_stream.py",
    "05_bounded_loop.py",
)
LLM_INTERNALS_EXAMPLES = (
    "01_attention_cache.py",
    "02_tiny_sft_dpo.py",
    "03_lora.py",
    "04_serve_smoke.py",
)
RL_MULTIMODAL_EXAMPLES = (
    "01_tiny_ppo.py",
    "02_alignment_losses.py",
    "05_kv_cache.py",
)
RAG_EVALUATION_EXAMPLES = (
    "01_eval_retrieval.py",
    "02_model_contract.py",
    "03_eval_report.py",
)
MULTIMODAL_EXAMPLES = (
    "01_vit_clip.py",
    "02_caption_prefix.py",
    "03_tiny_diffusion.py",
)
PACKAGES = {
    "personal-agent": {
        "article": "personal-agent-for-backend-engineers.md",
        "images": ("agent-work-loop.png", "deployment-dimensions.png", "agent-permission-boundary.png"),
        "files": (".gitignore", "README.md", "review.md", "examples/task_state.py"),
        "links": {"task_state.py": "examples/task_state.py"},
    },
    "rea": {
        "article": "rea-for-backend-engineers.md",
        "images": ("rea-toolchain.png", "evidence-chain.png", "integration-checks.png"),
        "files": (
            ".gitignore", "README.md", "review.md", "examples/check-demo.mjs",
            "examples/owned-app/app.js", "examples/owned-app/package.json",
            "examples/codex-rea.toml", "examples/deepseek-rea.patch.yml",
        ),
        "links": {"app.js": "examples/owned-app/app.js", "check-demo.mjs": "examples/check-demo.mjs"},
    },
    "langgraph": {
        "article": "langgraph-for-backend-engineers.md",
        "date": (2026, 12, 1),
        "images": (
            "ticket-flow.png", "state-schemas.png", "pregel-superstep.png",
            "checkpoint-resume.png", "parallel-recovery.png", "bounded-loop.png",
        ),
        "files": (
            "coverage.md", "examples/requirements.txt",
            *(f"examples/{name}" for name in LANGGRAPH_EXAMPLES),
        ),
        "links": {name: f"examples/{name}" for name in LANGGRAPH_EXAMPLES},
        "inline_examples": LANGGRAPH_EXAMPLES,
    },
    "llm-internals": {
        "article": "llm-internals-for-backend-engineers.md",
        "date": (2026, 12, 1),
        "images": (
            "decoder-loop.png", "rope-relative.png", "prefill-decode.png",
            "attention-heads.png", "sft-label-mask.png", "training-objectives.png",
            "training-memory.png", "lora-adapter.png", "paged-kv.png",
            "continuous-batching.png",
        ),
        "files": (
            "coverage.md", "examples/requirements.txt",
            *(f"examples/{name}" for name in LLM_INTERNALS_EXAMPLES),
        ),
        "links": {name: f"examples/{name}" for name in LLM_INTERNALS_EXAMPLES},
        "inline_examples": LLM_INTERNALS_EXAMPLES,
        "inline_math": True,
    },
    "rl-multimodal": {
        "article": "rl-multimodal-for-backend-engineers.md",
        "date": (2026, 12, 2),
        "images": (
            "rl-trajectory.png", "ppo-clipping.png", "ppo-rollout.png",
            "alignment-paths.png",
        ),
        "files": (
            "coverage.md", "examples/requirements.txt",
            *(f"examples/{name}" for name in RL_MULTIMODAL_EXAMPLES),
        ),
        "links": {f"完整脚本 {name}": f"examples/{name}" for name in RL_MULTIMODAL_EXAMPLES},
        "online_links": {
            "{{ '/posts/multimodal-for-backend-engineers/' | relative_url }}":
                "https://lmjian.github.io/posts/multimodal-for-backend-engineers/",
        },
        "inline_math": True,
    },
    "rag-evaluation-and-deployment": {
        "article": "rag-evaluation-and-deployment-for-backend-engineers.md",
        "date": (2026, 12, 2),
        "images": (
            "rag-pipeline.png", "context-precision-rank.png", "bad-case-trace.png",
            "graph-evidence.png", "spec-workflow.png", "deployment-topology.png",
        ),
        "files": (
            "coverage.md", "examples/golden.csv", "examples/query-traces.csv",
            *(f"examples/{name}" for name in RAG_EVALUATION_EXAMPLES),
        ),
        "links": {name: f"examples/{name}" for name in RAG_EVALUATION_EXAMPLES},
    },
    "multimodal-engineering": {
        "article": "multimodal-for-backend-engineers.md",
        "date": (2026, 12, 2),
        "images": (
            "multimodal-tasks.png", "vit-patches.png", "clip-matrix.png",
            "clipcap-prefix.png", "vlm-data-flow.png", "diffusion-process.png",
            "ddpm-train-sample.png", "unet-denoiser.png", "diffusion-guidance-result.png",
            "image-generation-paths.png",
        ),
        "files": (
            "coverage.md", "examples/requirements.txt",
            *(f"examples/{name}" for name in MULTIMODAL_EXAMPLES),
        ),
        "links": {name: f"examples/{name}" for name in MULTIMODAL_EXAMPLES},
        "inline_math": True,
    },
}


def article_date(config):
    return config.get("date", (2026, 10, 23))


def post_path(config):
    year, month, day = article_date(config)
    return ROOT / "_posts" / f"{year:04d}-{month:02d}-{day:02d}-{config['article']}"


def offline_article(name, config):
    header, separator, body = post_path(config).read_text(encoding="utf-8").partition("\n---\n")
    if not separator:
        raise ValueError("Missing article front matter")
    title = json.loads(re.search(r"^title: (.+)$", header, re.M)[1])
    body, count = re.subn(
        r"<!-- download-package:start -->.*?<!-- download-package:end -->\s*",
        "", body, flags=re.S,
    )
    if count != 1:
        raise ValueError("Expected exactly one download block")
    pattern = r"!\[([^\]]*)\]\(([^)]+\.png)\)\{:[^}]+\}"
    if sorted(match[1] for match in re.findall(pattern, body)) != sorted(config["images"]):
        raise ValueError("Article images do not match the fixed manifest")
    body = re.sub(pattern, r"![\1](assets/\2)", body)
    for label, path in config["links"].items():
        source = f"[{label}](#download)"
        if body.count(source) != 1:
            raise ValueError(f"Expected one source-file link: {label}")
        body = body.replace(source, f"[{label}]({path})")
    for source, url in config.get("online_links", {}).items():
        body = body.replace(source, url)
    body = body.replace(
        "下载学习包并解压后，在离线 Markdown 所在目录运行完整文件：",
        "在文章目录下运行完整文件：",
    )
    if "{{" in body or "{%" in body:
        raise ValueError("Unconverted Liquid markup in offline article")
    if config.get("inline_math"):
        # Kramdown uses double dollars for inline math. Keep display block delimiters.
        body = re.sub(r"\$\$([^$\n]+)\$\$", r"$\1$", body)
    if "inline_examples" in config:
        blocks = re.findall(r"^```python\n(.*?)^```[ \t]*$", body, re.M | re.S)
        scripts = [
            (ROOT / "examples" / name / "examples" / filename).read_text(encoding="utf-8")
            for filename in config["inline_examples"]
        ]
        if blocks != scripts:
            raise ValueError(f"{name} article code does not match the runnable examples")
    return ("# " + title + "\n\n" + body.lstrip()).encode("utf-8")


def package(name, config):
    source = ROOT / "examples" / name
    files = [(config["article"], offline_article(name, config))]
    for filename in config["files"]:
        payload = (source / filename).read_bytes()
        if filename.endswith(".md"):
            text = payload.decode("utf-8")
            text = text.replace("../../_posts/" + post_path(config).name, config["article"])
            text = text.replace(f"../../assets/img/posts/{name}/", "assets/")
            payload = text.encode("utf-8")
        files.append((filename, payload))
    files.extend(("assets/" + filename, (ROOT / "assets/img/posts" / name / filename).read_bytes())
                 for filename in config["images"])
    buffer = BytesIO()
    with ZipFile(buffer, "w") as archive:
        for filename, payload in files:
            info = ZipInfo(f"{name}-demo/{filename}", (*article_date(config), 0, 0, 0))
            info.create_system = 3
            info.compress_type = ZIP_DEFLATED
            info.external_attr = 0o100644 << 16
            archive.writestr(info, payload)
    return buffer.getvalue(), len(files)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    for name, config in PACKAGES.items():
        payload, count = package(name, config)
        target = ROOT / f"assets/downloads/{name}-demo.zip"
        if args.check:
            if not target.is_file() or target.read_bytes() != payload:
                raise SystemExit(
                    f"Stale {name} package; run python3 scripts/package_agent_learning_demos.py"
                )
            print(f"PASS: {name} ZIP matches {count} article/example/image files")
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(payload)
            print(f"Wrote {target.relative_to(ROOT)} ({len(payload)} bytes)")


if __name__ == "__main__":
    main()
