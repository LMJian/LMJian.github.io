"""Build reproducible offline Markdown bundles with a fixed file manifest."""
import argparse
import datetime as dt
from io import BytesIO
import json
from pathlib import Path
import re
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]


def replace_example(body, original, replacement):
    if body.count(original) != 1:
        raise ValueError("示例下载说明已变化，请同步离线转换规则")
    return body.replace(original, replacement)


def offline_article(post, image_files, convert):
    header, separator, body = post.read_text(encoding="utf-8").partition("\n---\n")
    if not separator:
        raise ValueError("文章缺少 YAML front matter")
    title = json.loads(re.search(r"^title: (.+)$", header, re.M)[1])
    body, count = re.subn(
        r"<!-- download-package:start -->.*?<!-- download-package:end -->\s*",
        "", body, flags=re.S,
    )
    if count != 1:
        raise ValueError("文章必须包含一个下载包说明块")
    pattern = r"!\[([^\]]*)\]\(([^)]+\.png)\)\{:[^}]+\}"
    if sorted(match[1] for match in re.findall(pattern, body)) != sorted(image_files):
        raise ValueError("正文图片与固定打包清单不一致")
    body = re.sub(pattern, r"![\1](assets/\2)", body)
    body = convert(body)
    if "{{" in body or "{%" in body:
        raise ValueError("离线正文中仍有未处理的 Liquid 模板")
    return ("# " + title + "\n\n" + body.lstrip()).encode("utf-8")


def bundle(description, *, name, post, target, article, sources, images, convert):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    source = ROOT / "examples" / name
    post = ROOT / "_posts" / post
    target = ROOT / "assets/downloads" / target
    files = [(article, offline_article(post, images, convert))]
    for filename in sources:
        path = source / filename
        if path.suffix == ".md":
            text = path.read_text(encoding="utf-8")
            text = text.replace("../../_posts/" + post.name, article)
            text = text.replace(f"../../assets/img/posts/{name}/", "assets/")
            files.append((filename, text.encode("utf-8")))
        else:
            files.append((filename, path.read_bytes()))
    files.extend(("assets/" + filename, (ROOT / "assets/img/posts" / name / filename).read_bytes())
                 for filename in images)

    # Preserve the article date and Unix permissions across machines.
    date = dt.date.fromisoformat(post.name[:10])
    buffer = BytesIO()
    with ZipFile(buffer, "w") as archive:
        for filename, payload in files:
            info = ZipInfo(f"{target.stem}/{filename}", (date.year, date.month, date.day, 0, 0, 0))
            info.create_system = 3
            info.compress_type = ZIP_DEFLATED
            info.external_attr = 0o100644 << 16
            archive.writestr(info, payload)
    data = buffer.getvalue()
    if args.check:
        if not target.is_file() or target.read_bytes() != data:
            raise SystemExit(f"{target.name} 与源文件不一致，请运行 python3 scripts/{Path(parser.prog).name}")
        print(f"PASS: {target.name} 与 {len(files)} 个源文件一致")
    else:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        print(f"写入 {target.relative_to(ROOT)} ({len(data)} bytes)")
