"""Print the trial plan for a YAML experiment as newline-delimited JSON."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from gmcs.config import load_config
from gmcs.experiments import plan_trials


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path, help="path to a GMCS experiment YAML file")
    args = parser.parse_args()
    try:
        config = load_config(args.config)
    except (OSError, ValueError) as error:
        parser.exit(2, f"gmcs: {error}\n")

    for trial in plan_trials(config):
        print(json.dumps(asdict(trial)))


if __name__ == "__main__":
    main()
