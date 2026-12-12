"""Render previously recorded display snapshots as a standalone HTML player."""

import json
from importlib.resources import files

from gmcs.replay import parse_replay


def render_replay(recording: str) -> str:
    """Build an offline replay viewer from the recorder's JSON format."""
    data = parse_replay(recording)
    # Prevent a literal closing script tag in the embedded JSON.
    safe_data = json.dumps(data, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    template = files("gmcs").joinpath("replay_viewer.html").read_text(encoding="utf-8")
    return template.replace('"__GMCS_REPLAY_DATA__"', safe_data, 1)
