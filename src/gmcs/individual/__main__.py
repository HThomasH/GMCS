"""Train individual GMCS policies using the integrated ERL loop."""

import argparse
import json
from pathlib import Path

from gmcs.individual.experiment import evaluate_only, run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--until", type=int)
    parser.add_argument("--device", choices=("cpu", "cuda"))
    parser.add_argument("--seed", type=int)
    parser.add_argument("--start", type=Path, metavar="CHECKPOINT",
                        help="Continue from the champion of another run, of any team size")
    parser.add_argument("--evaluate-only", action="store_true",
                        help="Play validation using an untouched initial roster")
    args = parser.parse_args()
    try:
        if args.evaluate_only:
            if args.resume or args.until is not None or args.start is not None:
                parser.error("--evaluate-only cannot be combined with --resume, --until or --start")
            report = evaluate_only(args.config, args.output, device=args.device, seed=args.seed)
            print(json.dumps({key: report["metrics"][key]
                              for key in ("episodes", "mean", "by_opponent")}, indent=2))
            print(args.output / "evaluation.json")
            return
        state = run(args.config, args.output, resume=args.resume, until=args.until,
                    device=args.device, seed=args.seed, start=args.start)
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
