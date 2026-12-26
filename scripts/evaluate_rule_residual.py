"""Compare one trained champion with its untrained rule-initialized roster.

Read a completed run, play new paired fixtures and write one JSON file. This
script never trains, selects a policy or opens the run's test scores.
"""

import argparse
import json
from dataclasses import asdict, replace
from hashlib import sha256
from math import sqrt
from pathlib import Path
from statistics import fmean, stdev

import torch

from gmcs.erl.checkpoint import load_state
from gmcs.erl.collection import Trial
from gmcs.erl.opponents import Stream, derive, fixed_pool
from gmcs.individual.experiment import _metadata, load
from gmcs.individual.matches import collect, references
from gmcs.individual.policy import Roster
from gmcs.individual.training import summarize
from gmcs.provenance import environment


def fixtures(seed, pursuit, random_attack, fixture_set=1):
    """Derive one numbered set. Set zero belongs to imitation demonstrations."""
    if type(fixture_set) is not int or fixture_set < 1:
        raise ValueError("Fixture sets are numbered from one")
    names = ("fixed/pursuit",) * pursuit + ("fixed/random_attack",) * random_attack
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
        result[name] = {
            "fixtures": len(values), "mean": fmean(values),
            "standard_error": stdev(values) / sqrt(len(values)) if len(values) > 1 else None,
        }
    return result


def evaluate(config, run, output, *, pursuit=24, random_attack=8, fixture_set=1):
    if output.exists():
        raise FileExistsError(output)
    protocol = json.loads((run / "manifest.json").read_text(encoding="utf-8"))["protocol"]
    experiment = load(config)
    if experiment.architecture.execution_mode != "rule_residual":
        raise ValueError("Expected a rule_residual run")
    settings = replace(experiment.settings, seed=protocol["settings"]["seed"],
                       device=protocol["settings"]["device"])
    current = json.loads(json.dumps(_metadata(experiment)))
    if (protocol["settings"] != asdict(settings)
            or any(protocol.get(key) != value for key, value in current.items())):
        raise ValueError("The run was produced by different source or configuration")

    def restore(generation):
        path = run / f"generation-{generation}.pt"
        state = load_state(path, protocol, settings,
                           lambda: Roster(experiment.architecture, 0, settings.seed))
        return state.population[0], sha256(path.read_bytes()).hexdigest()

    untrained, first_hash = restore(0)
    champion, last_hash = restore(settings.generations)
    trials = fixtures(settings.seed, pursuit, random_attack, fixture_set)
    pool = fixed_pool(references(experiment.scenario.rules_revision))

    def score(candidate):
        before = candidate.model.fingerprint()
        with torch.no_grad():
            result = summarize(collect(
                experiment.scenario, candidate, "validation", trials, pool, 1,
            ))
        if candidate.model.fingerprint() != before:
            raise RuntimeError("Evaluation changed policy weights")
        return {"version": candidate.version, "fingerprint": before, **result}

    baseline = score(untrained)
    # Every init-* roster has the same zero correction, hence the same games.
    changed = not champion.version.startswith("init-")
    trained = score(champion) if changed else {**baseline, "version": champion.version}
    report = {
        "version": 1, "seed": settings.seed, "generations": settings.generations,
        "champion_changed": changed, "fixture_set": fixture_set,
        "trials": [asdict(trial) for trial in trials],
        "untrained": baseline, "champion": trained,
        "champion_minus_untrained": paired_difference(
            trained["scores"], baseline["scores"], trials),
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
    parser.add_argument("--pursuit", type=int, default=24, help="Paired pursuit fixtures")
    parser.add_argument("--random-attack", type=int, default=8,
                        help="Paired random attack fixtures")
    parser.add_argument("--fixture-set", type=int, default=1,
                        help="Use a new number for each new experiment")
    args = parser.parse_args()
    torch.set_num_threads(1)
    report = evaluate(args.config, args.run, args.output, pursuit=args.pursuit,
                      random_attack=args.random_attack, fixture_set=args.fixture_set)
    print(json.dumps({key: report[key] for key in (
        "seed", "champion_changed", "champion_minus_untrained")}, indent=2))


if __name__ == "__main__":
    main()
