"""Train individual GMCS policies using the integrated ERL loop."""

import argparse
import json
from pathlib import Path

from gmcs.individual.experiment import run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--until", type=int)
    parser.add_argument("--device", choices=("cpu", "cuda"))
    args = parser.parse_args()
    try:
        state = run(**vars(args))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    path = args.output / f"generation-{state.generation}.json"
    report = json.loads(path.read_text(encoding="utf-8"))
    print(json.dumps({key: report[key] for key in (
        "generation", "champion", "validation", "test", "elapsed",
    ) if key in report}, indent=2))
    print(path)


if __name__ == "__main__":
    main()
