"""Publish the folder built by website.py on Vercel, as a public production deployment.

VERCEL_TOKEN holds the access token. In a Claude cloud session the proxy adds it instead.
"""

import argparse
import json
import os
import time
from hashlib import sha1
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

API = "https://api.vercel.com"


def call(method: str, address: str, body: bytes | None = None, **headers: str) -> dict:
    token = os.environ.get("VERCEL_TOKEN", "added-by-the-proxy")
    request = Request(API + address, body, method=method, headers={
        "Authorization": f"Bearer {token}", "Content-Type": "application/json", **headers})
    try:
        with urlopen(request, timeout=60) as response:
            return json.load(response)
    except HTTPError as error:
        details = error.read().decode(errors="replace")[:500]
        raise SystemExit(f"{method} {address}: {error.code} {details}") from None


def deploy(folder: Path, project: str, team: str | None) -> dict:
    scope = {"teamId": team} if team else {}
    files = []
    for path in sorted(path for path in folder.rglob("*") if path.is_file()):
        content = path.read_bytes()
        digest = sha1(content).hexdigest()
        call("POST", f"/v2/files?{urlencode(scope)}", content, **{
            "Content-Type": "application/octet-stream", "x-vercel-digest": digest})
        files.append({"file": path.relative_to(folder).as_posix(), "sha": digest,
                      "size": len(content)})
    query = urlencode({**scope, "skipAutoDetectionConfirmation": 1})
    result = call("POST", f"/v13/deployments?{query}", json.dumps({
        "name": project, "target": "production", "files": files,
        "projectSettings": {"framework": None}}).encode())
    while result["readyState"] not in ("READY", "ERROR", "CANCELED"):
        time.sleep(2)
        result = call("GET", f"/v13/deployments/{result['id']}?{urlencode(scope)}")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--project", default="gmcs-replay")
    parser.add_argument("--team", help="Vercel team identifier, if the token needs one")
    a = parser.parse_args()
    if not (a.folder / "index.html").is_file():
        raise SystemExit("Build the site with website.py first")
    outcome = deploy(a.folder, a.project, a.team)
    print(outcome["readyState"], *(f"https://{name}" for name in outcome.get("alias", [])))
