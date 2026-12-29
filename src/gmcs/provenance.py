"""Source and runtime records shared by experiment runners."""

import hashlib
import platform
import subprocess
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo


def archive_source(output: Path) -> dict:
    package = Path(__file__).resolve().parent
    project = package.parent.parent
    paths = {
        f"src/gmcs/{file.relative_to(package).as_posix()}": file
        for file in package.rglob("*")
        if file.is_file() and file.suffix in {".py", ".html", ".c"}
    }
    if (project / "pyproject.toml").is_file() and package.parent.name == "src":
        paths.update({
            name: project / name
            for name in ("pyproject.toml", "MANIFEST.in", "README.md")
            if (project / name).is_file()
        })
    revision = None
    if (project / ".git").exists():
        try:
            revision = subprocess.check_output(
                ["git", "-C", str(project), "rev-parse", "HEAD"], text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
        except (OSError, subprocess.CalledProcessError):
            pass
    archive = output / "source.zip"
    with ZipFile(archive, "w") as stream:
        for name, file in sorted(paths.items()):
            stream.writestr(ZipInfo(name), file.read_bytes(), compress_type=ZIP_DEFLATED)
    return {
        "archive": archive.name,
        "sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
        "git_revision": revision,
    }


def environment(*extras: str) -> dict:
    packages = {}
    for package in ("gmcs", "numpy", "PyYAML", *extras):
        try:
            packages[package] = version(package)
        except PackageNotFoundError:
            packages[package] = None
    return {
        "python": platform.python_version(),
        "implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "packages": packages,
    }
