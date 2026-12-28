"""Compare a trained doctrine with the scripted tactical policy on new paired fixtures.

This script reads the last generation of a run and never trains or selects.
"""

import argparse
import json
from hashlib import sha256
from math import sqrt
from pathlib import Path
from statistics import fmean, stdev

from gmcs.doctrine_training import (
    EVALUATION,
    SCRIPTED,
    derive,
    fixture_scores,
    load,
    protocol,
    read_history,
    roster_data,
    roster_from_data,
)


def summarize(scores):
    """Average both seats of each fixture before measuring uncertainty."""
    pairs = [fmean(scores[i:i + 2]) for i in range(0, len(scores), 2)]
    return {
        "mean": fmean(pairs),
        "standard_error": stdev(pairs) / sqrt(len(pairs)) if len(pairs) > 1 else None,
        "by_seat": [fmean(scores[side::2]) for side in (0, 1)],
        "wins_draws_losses_by_seat": [
            [sum(s > 0 for s in part), sum(s == 0 for s in part), sum(s < 0 for s in part)]
            for part in (scores[0::2], scores[1::2])
        ],
        "scores": scores,
    }


def evaluate(config, run, output, *, tactical, pursuit, fixture_set=1):
    if output.exists():
        raise FileExistsError(output)
    if min(tactical, fixture_set) < 1 or pursuit < 0:
        raise ValueError("Fixture sets and tactical fixtures are numbered from one")
    experiment = load(config)
    expected = json.loads((run / "manifest.json").read_text(encoding="utf-8"))["protocol"]
    root = expected["seed"]
    if expected != protocol(experiment, root):
        raise ValueError("The run was produced by different source or configuration")
    history = read_history(run)
    if history[-1]["generation"] != experiment.settings.generations:
        raise ValueError("The run is not complete")
    trained = roster_from_data(history[-1]["roster"])
    seeds = [derive(root, EVALUATION, fixture_set, i) for i in range(tactical + pursuit)]
    against_pursuit = [(seed, None) for seed in seeds[tactical:]]
    result = {
        "version": 1, "seed": root, "fixture_set": fixture_set, "fixture_seeds": seeds,
        "roster": roster_data(trained),
        "trained_vs_tactical": summarize(fixture_scores(
            experiment, trained, [(seed, SCRIPTED) for seed in seeds[:tactical]])),
        "script_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    if pursuit:
        for name, roster in (("trained", trained), ("tactical", SCRIPTED)):
            result[f"{name}_vs_pursuit"] = summarize(
                fixture_scores(experiment, roster, against_pursuit))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tactical", type=int, default=48, help="Paired tactical fixtures")
    parser.add_argument("--pursuit", type=int, default=16, help="Paired pursuit fixtures")
    parser.add_argument("--fixture-set", type=int, default=1,
                        help="Use a new number for each new evaluation")
    args = parser.parse_args()
    result = evaluate(args.config, args.run, args.output, tactical=args.tactical,
                      pursuit=args.pursuit, fixture_set=args.fixture_set)
    print(json.dumps({key: {k: v for k, v in value.items() if k != "scores"}
                      for key, value in result.items() if "_vs_" in key}, indent=2))


if __name__ == "__main__":
    main()
