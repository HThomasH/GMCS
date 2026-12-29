"""Join a recorded match and the built viewer into one offline HTML file."""

import argparse
import json
from base64 import b64decode, b64encode
from html import escape
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def pack(match: dict) -> dict:
    """Store each field of view as bits, eight times smaller than the replay format."""
    replay = match["replay"]
    frames = [{
        "units": frame["units"], "scores": frame["scores"], "outcome": frame["outcome"],
        "observers": {unit: {
            "vision": b64encode(np.packbits(
                np.frombuffer(b64decode(report["vision"]), np.uint8) > 0, bitorder="little",
            ).tobytes()).decode("ascii"),
            "current": report["current"],
        } for unit, report in frame["observers"].items()},
    } for frame in replay["frames"]]
    return {**match, "replay": {
        key: replay[key] for key in ("size", "terrain", "teams")} | {"frames": frames}}


def render(match: dict) -> str:
    code = (HERE / "dist/viewer.js").read_text(encoding="utf-8").replace("</script", "<\\/script")
    data = json.dumps(pack(match), separators=(",", ":"), ensure_ascii=False)
    data = data.replace("<", "\\u003c")
    files = sorted((HERE / "assets").glob("*/*"))
    if not files:
        raise FileNotFoundError("Build the assets first, as explained in README.md")
    assets = "\n".join(
        f'<script id="asset-{path.name}" type="text/plain">'
        f'{b64encode(path.read_bytes()).decode("ascii")}</script>' for path in files)
    return fill({
        "__TITLE__": escape(match["title"]), "__INTRO__": escape(match["intro"]), "__HEAD__": "",
        "__ASSETS__": assets, "__CODE__": f'<script type="module">{code}</script>',
        "__DATA__": f'<script id="match-data" type="application/json">{data}</script>'})


def fill(parts: dict) -> str:
    """Complete the page shell. The title appears twice, every other part once."""
    page = (HERE / "shell.html").read_text(encoding="utf-8")
    for mark, value in parts.items():
        if page.count(mark) != (2 if mark == "__TITLE__" else 1):
            raise ValueError(f"Unexpected number of {mark} in the page")
        page = page.replace(mark, value)
    return page


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("match", type=Path, help="JSON written by record.py")
    parser.add_argument("output", type=Path)
    arguments = parser.parse_args()
    arguments.output.write_text(
        render(json.loads(arguments.match.read_text(encoding="utf-8"))), encoding="utf-8")
    print(arguments.output, arguments.output.stat().st_size)
