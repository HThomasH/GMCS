"""Build the static web site: one page, its assets and one file per match.

File names contain a hash of their content, so browsers can keep them forever.
"""

import argparse
import json
import shutil
from hashlib import sha256
from html import escape
from pathlib import Path

from render import HERE, fill, pack


def store(content: bytes, folder: Path, name: str) -> str:
    """Write a file under a name that changes with its content. Return its address."""
    stem, extension = name.rsplit(".", 1)
    path = folder / f"{stem}.{sha256(content).hexdigest()[:10]}.{extension}"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return "/" + path.relative_to(folder.parent).as_posix()


def build(matches: list[Path], output: Path, preview: Path | None, url: str | None) -> None:
    sources = sorted((HERE / "assets").glob("*/*"))
    if not sources:
        raise FileNotFoundError("Build the assets first, as explained in README.md")
    static = output / "static"
    if static.exists():
        shutil.rmtree(static)
    entries, first = [], None
    for path in matches:
        match = json.loads(path.read_text(encoding="utf-8"))
        first = first or match
        content = json.dumps(pack(match), separators=(",", ":"), ensure_ascii=False)
        size = len(match["replay"]["frames"][0]["units"]) // 2
        entries.append({"id": path.stem, "name": f"{' / '.join(match['names'])} ({size}×{size})",
                        "file": store(content.encode(), static, f"{path.stem}.json")})
    site = {"matches": entries,
            "assets": [store(path.read_bytes(), static, path.name) for path in sources]}
    code = store((HERE / "dist/viewer.js").read_bytes(), static, "viewer.js")
    title, intro = escape(first["title"]), escape(first["intro"])
    head = [f'<meta name="description" content="{intro}">',
            f'<meta property="og:title" content="{title}">',
            f'<meta property="og:description" content="{intro}">',
            '<meta property="og:type" content="website">']
    if preview and url:
        image = url.rstrip("/") + store(preview.read_bytes(), static, "preview.jpg")
        head += [f'<meta property="og:image" content="{image}">',
                 '<meta name="twitter:card" content="summary_large_image">']
    listing = json.dumps(site).replace("<", "\\u003c")
    page = fill({
        "__TITLE__": title, "__INTRO__": intro, "__HEAD__": "\n".join(head), "__ASSETS__": "",
        "__DATA__": f'<script id="site" type="application/json">{listing}</script>',
        "__CODE__": f'<script type="module" src="{code}"></script>'})
    (output / "index.html").write_text(
        page.replace('<html lang="en">', f'<html lang="{first["lang"]}">'), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("matches", type=Path, nargs="+", help="JSON from record.py, main one first")
    parser.add_argument("--preview", type=Path, help="JPEG shown when the link is shared")
    parser.add_argument("--url", help="public address of the site, needed by the preview")
    a = parser.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    build(a.matches, a.output, a.preview, a.url)
    files = [path for path in a.output.rglob("*") if path.is_file()]
    print(len(files), "files", sum(path.stat().st_size for path in files), "bytes")
