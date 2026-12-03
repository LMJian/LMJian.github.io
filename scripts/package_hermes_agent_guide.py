#!/usr/bin/env python3
"""Build and check the Hermes Markdown download and learning package."""
import argparse
from io import BytesIO
from pathlib import Path
import re
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from package_agent_learning_demos import offline_article

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "examples/hermes-agent"
IMAGES = ROOT / "assets/img/posts/hermes-agent"
DOWNLOADS = ROOT / "assets/downloads"
SCRIPTS = ("agent_loop.py", "audit_hook.py", "evidence_check.py")
FIGURES = (
    "01-agent-loop.png",
    "02-state-and-memory.png",
    "03-extension-layers.png",
    "04-cron-flow.png",
    "05-kanban-runtime.png",
    "06-research-dag.png",
    "07-context-compression.png",
    "08-profile-boundaries.png",
    "09-evidence-lineage.png",
    "10-research-rework.png",
)
CONFIG = {
    "article": "hermes-agent-for-backend-engineers.md",
    "date": (2026, 12, 3),
    "images": FIGURES,
    "links": {},
}


def build_outputs():
    article = offline_article("hermes-agent", CONFIG)
    text = article.decode("utf-8")
    for name in SCRIPTS:
        code = (DEMO / "examples" / name).read_text(encoding="utf-8")
        if text.count(f"```python\n{code}```") != 1:
            raise ValueError(f"Article code differs from {name}")
    standalone = re.sub(
        r"(!\[[^\]]*\]\()assets/",
        r"\1../img/posts/hermes-agent/",
        text,
    ).encode("utf-8")
    files = [
        ("Hermes-Agent入门.md", article),
        ("知识点覆盖核对.md", (DEMO / "coverage.md").read_bytes()),
        *((f"examples/{name}", (DEMO / "examples" / name).read_bytes()) for name in SCRIPTS),
        *((f"assets/{name}", (IMAGES / name).read_bytes()) for name in FIGURES),
        ("sources/render_figures.py", (DEMO / "render_figures.py").read_bytes()),
    ]
    buffer = BytesIO()
    with ZipFile(buffer, "w") as archive:
        for name, data in files:
            info = ZipInfo(f"hermes-agent-guide/{name}", (2026, 12, 3, 0, 0, 0))
            info.create_system = 3
            info.compress_type = ZIP_DEFLATED
            info.external_attr = 0o100644 << 16
            archive.writestr(info, data)
    return {
        DOWNLOADS / "hermes-agent-guide.md": standalone,
        DOWNLOADS / "hermes-agent-guide.zip": buffer.getvalue(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    outputs = build_outputs()
    for path, data in outputs.items():
        if args.check:
            if not path.is_file() or path.read_bytes() != data:
                raise SystemExit(
                    f"Stale {path.name}; run python3 scripts/package_hermes_agent_guide.py"
                )
            print(f"PASS: {path.name} matches the article, examples and figures")
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
            print(f"Wrote {path.relative_to(ROOT)} ({len(data)} bytes)")


if __name__ == "__main__":
    main()
