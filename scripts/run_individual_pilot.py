"""Run one approved pilot seed using self-contained, checked input snapshots."""

import argparse
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gmcs.yaml_io import load_yaml  # noqa: E402


def input_bytes(seed):
    """Derive deterministic local input files from the versioned pilot inputs."""
    source = ROOT / "configs"
    config = load_yaml(source / "individual_pilot.yaml")
    game = load_yaml(source / config["game_config"])
    original_seed = game["experiment"]["seed"]
    if type(original_seed) is not int or not 0 <= original_seed < 2**64:
        raise ValueError("Game seed must be an unsigned 64-bit integer")
    game["experiment"]["seed"] = seed
    result = {
        "units.yaml": (source / config["unit_config"]).read_bytes(),
        "training_map.yaml": (source / config["training_map"]).read_bytes(),
    }
    config.update(game_config="game.yaml", unit_config="units.yaml",
                  training_map="training_map.yaml")
    result["config.yaml"] = yaml.safe_dump(config, sort_keys=False).encode("utf-8")
    result["game.yaml"] = yaml.safe_dump(game, sort_keys=False).encode("utf-8")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("runs/erl-pilot"))
    parser.add_argument("--seed", type=int, choices=(42, 43, 44), default=42)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--until", type=int)
    args = parser.parse_args()
    if args.until is not None and not 1 <= args.until <= 5:
        parser.error("--until must be between 1 and 5")
    directory = args.output.resolve() / f"seed-{args.seed}"
    inputs = directory / "inputs"
    try:
        expected = input_bytes(args.seed)
    except ValueError as exc:
        parser.error(str(exc))
    if args.resume:
        if not inputs.is_dir() or not (directory / "run").is_dir():
            parser.error("Resume requires an existing seed input snapshot and run directory")
        if {path.name for path in inputs.iterdir()} != set(expected):
            parser.error("Resume input file set differs from the pilot inputs")
        for name, content in expected.items():
            path = inputs / name
            if not path.is_file() or path.read_bytes() != content:
                parser.error(f"Resume input differs from current pilot input {name}")
    else:
        try:
            directory.mkdir(parents=True, exist_ok=False)
        except FileExistsError:
            parser.error("Seed directory already exists. Use --resume or a new output directory")
        inputs.mkdir()
        for name, content in expected.items():
            with (inputs / name).open("xb") as handle:
                handle.write(content)

    import torch

    from gmcs.individual.experiment import run

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    run(inputs / "config.yaml", directory / "run", resume=args.resume, until=args.until)


if __name__ == "__main__":
    main()
