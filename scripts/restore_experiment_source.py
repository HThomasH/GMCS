"""Rebuild the source and input byte layout for an archived experiment."""

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import yaml


def verify(data: bytes, digest: str, label: str) -> None:
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"{label} failed its recorded checksum")


def is_yaml_filename(value: object) -> bool:
    return (
        isinstance(value, str) and value.endswith(".yaml")
        and not any(separator in value for separator in ("/", "\\", ":"))
    )


def restore(run: Path, output: Path, profile: str) -> Path:
    if output.exists():
        raise ValueError(f"Output already exists: {output}")
    if not is_yaml_filename(profile):
        raise ValueError("The profile must be a YAML filename")
    manifest_path = run / "imitation.json"
    if not manifest_path.is_file():
        manifest_path = run / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    source = manifest["source"]
    archive_path = run / "source.zip"
    verify(archive_path.read_bytes(), source["sha256"], "Source ZIP")
    protocol = manifest["protocol"]
    metadata = protocol.get("experiment", protocol)
    config = (run / "config.yaml").read_bytes()
    paths = yaml.safe_load(config)
    stored = {"config.yaml": profile}
    for archived, key in (
        ("game.yaml", "game_config"), ("units.yaml", "unit_config"),
        ("training_map.yaml", "training_map"),
    ):
        if key in paths:
            stored[archived] = paths[key]

    inputs = {}
    for archived, actual in stored.items():
        if not is_yaml_filename(actual):
            raise ValueError(f"Expected a relative configuration filename for {archived}")
        data = (run / archived).read_bytes()
        verify(data, metadata["inputs_sha256"][archived], archived)
        inputs[actual] = data

    with ZipFile(archive_path) as archive:
        for member in archive.infolist():
            path = PurePosixPath(member.filename)
            if (
                path.is_absolute() or ".." in path.parts or "\\" in member.filename
                or ":" in member.filename
            ):
                raise ValueError(f"Unsafe source ZIP path: {member.filename}")
        output.mkdir(parents=True, exist_ok=False)
        archive.extractall(output)
    config_dir = output / "configs"
    config_dir.mkdir(exist_ok=True)
    for name, data in inputs.items():
        (config_dir / name).write_bytes(data)
    return config_dir / profile


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--profile", required=True)
    args = parser.parse_args()
    try:
        print(restore(args.run, args.output, args.profile))
    except (OSError, KeyError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
