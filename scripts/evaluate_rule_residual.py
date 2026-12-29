"""Compare one trained champion with its untrained rule-initialized roster.

Read a completed run, play new paired fixtures and write one JSON file. This
script never trains, selects a policy or opens the run's test scores.
"""

import argparse
import json
from dataclasses import asdict, replace
from functools import partial
from hashlib import sha256
from math import sqrt
from pathlib import Path
from statistics import fmean, stdev

import torch

from gmcs.erl.checkpoint import load_state
from gmcs.erl.collection import Trial
from gmcs.erl.opponents import Stream, derive
from gmcs.erl.population import Candidate
from gmcs.individual.experiment import _metadata, empty_roster, load, opponents, trained_opponent
from gmcs.individual.maneuvers import MANEUVERS
from gmcs.individual.matches import collect
from gmcs.individual.training import summarize
from gmcs.provenance import environment


def fixtures(seed, counts, fixture_set=1):
    """Derive one numbered set. Set zero belongs to imitation demonstrations."""
    if type(fixture_set) is not int or fixture_set < 1:
        raise ValueError("Fixture sets are numbered from one")
    names = [f"fixed/{name}" for name, count in counts.items() for _ in range(count)]
    return tuple(Trial(derive(seed, Stream.DEMONSTRATION, fixture_set, i + 1), name)
                 for i, name in enumerate(names))


def paired_difference(trained, untrained, trials):
    """Average both seats of each fixture before measuring uncertainty."""
    result = {}
    for name in sorted({trial.opponent for trial in trials}):
        values = [
            fmean(trained[2 * i + side] - untrained[2 * i + side] for side in (0, 1))
            for i, trial in enumerate(trials) if trial.opponent == name
        ]
        seats = [
            fmean(trained[2 * i + side] - untrained[2 * i + side]
                  for i, trial in enumerate(trials) if trial.opponent == name)
            for side in (0, 1)
        ]
        result[name] = {
            "by_seat": seats,
            "fixtures": len(values), "mean": fmean(values),
            "standard_error": stdev(values) / sqrt(len(values)) if len(values) > 1 else None,
        }
    return result


def by_seat(scores, trials):
    """Give each roster's mean score from each seat, for every opponent."""
    return {
        name: [fmean(scores[2 * i + side] for i, trial in enumerate(trials)
                     if trial.opponent == name) for side in (0, 1)]
        for name in sorted({trial.opponent for trial in trials})
    }


def pure_tactic(experiment):
    """Build a roster that always follows the unchanged tactical policy."""
    roster = empty_roster(experiment, 0)
    with torch.no_grad():
        for model in roster.types.values():
            model.execution.actor.bias[MANEUVERS.index("follow")] = 1000.0
    return Candidate("tactic", roster)


def evaluate(config, run, output, *, counts, fixture_set=1, checkpoints=(), unseen=None,
             tactic=False):
    if output.exists():
        raise FileExistsError(output)
    protocol = json.loads((run / "manifest.json").read_text(encoding="utf-8"))["protocol"]
    experiment = load(config)
    if not experiment.architecture.starts_from_rule:
        raise ValueError("Expected a run that starts from a scripted policy")
    settings = replace(experiment.settings, seed=protocol["settings"]["seed"],
                       device=protocol["settings"]["device"])
    current = json.loads(json.dumps(_metadata(experiment)))
    if (protocol["settings"] != asdict(settings)
            or any(protocol.get(key) != value for key, value in current.items())):
        raise ValueError("The run was produced by different source or configuration")

    def restore(generation):
        path = run / f"generation-{generation}.pt"
        state = load_state(path, protocol, settings,
                           partial(empty_roster, experiment, settings.seed))
        return state.population[0], sha256(path.read_bytes()).hexdigest()

    untrained, first_hash = restore(0)
    champion, last_hash = restore(settings.generations)
    trials = fixtures(settings.seed, counts, fixture_set)
    pool = opponents(experiment)
    unseen = {f"fixed/{name}": Path(path) for name, path in (unseen or {}).items()}
    known = {sha256(path.read_bytes()).hexdigest() for path in experiment.inputs.values()}
    unseen_hashes = {name: sha256(path.read_bytes()).hexdigest() for name, path in unseen.items()}
    if unseen.keys() & pool.keys() or known & set(unseen_hashes.values()):
        raise ValueError("An unseen opponent was already used in training")
    pool = {**pool, **{name: trained_opponent(experiment, path) for name, path in unseen.items()}}
    if unknown := {trial.opponent for trial in trials} - pool.keys():
        raise ValueError(f"Unknown opponents: {sorted(unknown)}")

    if any(not 0 < generation < settings.generations for generation in checkpoints):
        raise ValueError("Checkpoints must lie strictly between the first and last generation")

    def score(candidate):
        before = candidate.model.fingerprint()
        with torch.no_grad():
            result = summarize(collect(
                experiment.scenario, candidate, "validation", trials, pool, 1,
            ))
        if candidate.model.fingerprint() != before:
            raise RuntimeError("Evaluation changed policy weights")
        return {"version": candidate.version, "fingerprint": before, **result,
                "by_seat": by_seat(result["scores"], trials)}

    baseline = score(untrained)
    # Every init-* roster has the same zero correction, hence the same games.
    changed = not champion.version.startswith("init-")
    trained = score(champion) if changed else {**baseline, "version": champion.version}
    middle = {}
    for generation in checkpoints:
        candidate, digest = restore(generation)
        middle[str(generation)] = {**score(candidate), "checkpoint_sha256": digest}
    if tactic and experiment.architecture.execution_mode != "tactical_maneuvers":
        raise ValueError("The tactic reference requires a tactical profile")
    reference = score(pure_tactic(experiment)) if tactic else None
    report = {
        "version": 1, "seed": settings.seed, "generations": settings.generations,
        "champion_changed": changed, "fixture_set": fixture_set,
        "unseen_opponents_sha256": unseen_hashes,
        "trials": [asdict(trial) for trial in trials],
        "untrained": baseline, "champion": trained,
        "champion_minus_untrained": paired_difference(
            trained["scores"], baseline["scores"], trials),
        "tactic": reference,
        "champion_minus_tactic": paired_difference(
            trained["scores"], reference["scores"], trials) if tactic else None,
        "checkpoints": middle,
        "champion_minus_checkpoints": {
            generation: paired_difference(trained["scores"], result["scores"], trials)
            for generation, result in middle.items()
        },
        "checkpoints_sha256": {"untrained": first_hash, "champion": last_hash},
        "script_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        "environment": environment("torch"),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path, help="Configuration used for the run")
    parser.add_argument("run", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fixtures", nargs="+", required=True, metavar="OPPONENT=COUNT",
                        help="Paired fixtures per opponent, such as tactical=48 pursuit=8")
    parser.add_argument("--fixture-set", type=int, default=1,
                        help="Use a new number for each new experiment")
    parser.add_argument("--checkpoints", nargs="*", type=int, default=[], metavar="GENERATION",
                        help="Also score these earlier generations on the same fixtures")
    parser.add_argument("--unseen", nargs="*", default=[], metavar="NAME=CHECKPOINT",
                        help="Frozen networks never used in training, to list in --fixtures")
    parser.add_argument("--tactic", action="store_true",
                        help="Also play the unchanged tactical policy on the same fixtures")
    args = parser.parse_args()
    counts = {name: int(count) for name, count in (item.split("=") for item in args.fixtures)}
    torch.set_num_threads(1)
    report = evaluate(args.config, args.run, args.output, counts=counts,
                      fixture_set=args.fixture_set, checkpoints=args.checkpoints,
                      unseen=dict(item.split("=", 1) for item in args.unseen), tactic=args.tactic)
    print(json.dumps({key: report[key] for key in (
        "seed", "champion_changed", "champion_minus_untrained")}, indent=2))


if __name__ == "__main__":
    main()
