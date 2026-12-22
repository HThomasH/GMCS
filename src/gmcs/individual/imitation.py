"""Opt-in, versioned pursuit demonstrations and action-only warm starts.

No collection or optimization happens on import. Demonstrations are never PPO
trajectories: they contain no rewards, old log probabilities or value targets.
"""

import argparse
import json
from collections import defaultdict
from dataclasses import asdict
from hashlib import sha256
from math import isfinite
from pathlib import Path
from statistics import fmean
from time import perf_counter

import torch
from torch.nn import functional as F

from gmcs.contact_policy import ContactPursuitPolicy
from gmcs.erl.checkpoint import load_state, save
from gmcs.erl.opponents import Stream, fixed_pool, held_out
from gmcs.erl.population import Candidate
from gmcs.game_rules import PIVOT_REVISIONS, allows_pivot
from gmcs.individual.encoding import execution_input, execution_width, width
from gmcs.individual.experiment import WARM_FORMAT, _metadata, _settings, load, warm_population
from gmcs.individual.matches import collect, references
from gmcs.individual.policy import Roster
from gmcs.individual.training import initial, summarize
from gmcs.provenance import archive_source, environment

FORMAT = "gmcs-action-demonstrations-v1"
TEACHER = "contact-pursuit-v1"


def _positive(value, name):
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")


def _check(experiment):
    spec = experiment.architecture
    if (experiment.version != 4 or experiment.scenario.rules_revision not in PIVOT_REVISIONS
            or spec.execution_mode != "goal_free" or spec.train_goals
            or not spec.train_execution or set(spec.train_types) != {"tank", "ship", "drone"}):
        raise ValueError("Imitation requires a version 4 goal-free revision 10 or 11 profile")


def _write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


class TeacherRoster:
    """A factory giving each unit its own teacher and recording only its input."""

    policy_schema = 2

    def __init__(self, capacity, records=None):
        self.capacity = capacity
        self.records = records

    def agent(self, kind, uid):
        teacher = ContactPursuitPolicy()
        records, capacity = self.records, self.capacity

        class Teacher:
            def decide(self, inputs, rng, *, autonomous):
                if not autonomous or inputs.report.goal is not None:
                    raise ValueError("The goal-free teacher requires autonomous units")
                if records is None:
                    return teacher.decide(inputs, rng, autonomous=autonomous)
                observation, options = execution_input(inputs, capacity, 2, goal_free=True)
                action = teacher.decide(inputs, rng, autonomous=autonomous)
                try:
                    label = options.index(action)
                except ValueError as exc:
                    raise ValueError("Teacher action cannot be encoded") from exc
                if not observation.mask[label]:
                    raise ValueError("Teacher action is illegal under the execution mask")
                if records is not None:
                    records.append({
                        "kind": kind, "unit_id": uid, "tick": inputs.report.tick,
                        "features": list(observation.features), "mask": list(observation.mask),
                        "action": label,
                    })
                return action

        return Teacher()


def prepare(config: Path, output: Path, *, pairs: int, seed=None):
    """Collect paired training-only fixtures; this is an explicit future run command."""
    if output.exists():
        raise ValueError("Output already exists; choose a fresh demonstration directory")
    _positive(pairs, "pairs")
    if pairs % 2:
        raise ValueError("Use an even number of pairs to balance the two fixed opponents")
    experiment = load(config)
    _check(experiment)
    settings = _settings(experiment, None, seed)
    pool = fixed_pool(references(experiment.scenario.rules_revision))
    trials = held_out(settings.seed, pool, Stream.DEMONSTRATION, pairs)
    records, summaries = [], []
    # Sequential collection preserves record order independent of the worker setting.
    for trial in trials:
        for side in (0, 1):
            local = []
            candidate = Candidate(TEACHER, TeacherRoster(experiment.architecture.capacity, local))
            from gmcs.individual.matches import play
            match = play(experiment.scenario, candidate, "train", trial,
                         pool[trial.opponent], side)
            for record in local:
                record.update(seed=str(trial.seed), side=side, opponent=trial.opponent)
            records.extend(local)
            summaries.append(match)
    protocol = {
        "format": FORMAT, "teacher": TEACHER, "experiment": _metadata(experiment),
        "root_seed": settings.seed, "split": "train", "seed_stream": int(Stream.DEMONSTRATION),
        "pairs": pairs, "games": 2 * pairs, "max_ticks_per_game": experiment.scenario.max_steps,
        "execution_mode": "goal_free", "goal_labels": False,
        "trials": [{"seed": str(t.seed), "opponent": t.opponent} for t in trials],
    }
    _validate_records(records, experiment, protocol)
    output.mkdir(parents=True, exist_ok=False)
    dataset = output / "demonstrations.json"
    _write(dataset, {"protocol": protocol, "records": records})
    for name, path in experiment.inputs.items():
        (output / name).write_bytes(path.read_bytes())
    _write(output / "manifest.json", {
        "protocol": protocol, "dataset_sha256": sha256(dataset.read_bytes()).hexdigest(),
        "samples": len(records), "metrics": summarize(summaries),
        "optimizer_steps": 0, "source": archive_source(output), "runtime": environment("torch"),
    })
    return dataset


def _validate_records(records, experiment, protocol):
    if (protocol.get("format") != FORMAT or protocol.get("teacher") != TEACHER
            or protocol.get("experiment") != _metadata(experiment)
            or protocol.get("split") != "train" or protocol.get("goal_labels") is not False
            or protocol.get("execution_mode") != "goal_free"
            or protocol.get("seed_stream") != int(Stream.DEMONSTRATION)):
        raise ValueError("Incompatible demonstration protocol or source")
    pairs = protocol.get("pairs")
    _positive(pairs, "pairs")
    if (pairs % 2 or protocol.get("games") != 2 * pairs
            or protocol.get("max_ticks_per_game") != experiment.scenario.max_steps):
        raise ValueError("Demonstrations must contain balanced paired games")
    pool = fixed_pool(references(experiment.scenario.rules_revision))
    expected = held_out(protocol["root_seed"], pool, Stream.DEMONSTRATION, pairs)
    if protocol.get("trials") != [{"seed": str(t.seed), "opponent": t.opponent} for t in expected]:
        raise ValueError("Demonstrations use an invalid or held-out seed schedule")
    fixtures = {(str(t.seed), t.opponent) for t in expected}
    spec = experiment.architecture
    seen = set()
    initial_units = {u.unit_id: (u.team_id, u.unit_type)
                     for u in experiment.scenario.initial(0).units}
    if not isinstance(records, list) or not records:
        raise ValueError("Empty demonstrations")
    for record in records:
        if set(record) != {"kind", "unit_id", "tick", "features", "mask", "action",
                           "seed", "side", "opponent"}:
            raise ValueError("Unexpected demonstration fields")
        features, mask, action = record["features"], record["mask"], record["action"]
        if (record["kind"] not in spec.train_types or type(record["side"]) is not int
                or record["side"] not in (0, 1)
                or (record["seed"], record["opponent"]) not in fixtures
                or type(record["tick"]) is not int
                or not 0 <= record["tick"] < experiment.scenario.max_steps
                or type(record["unit_id"]) is not int
                or not 0 <= record["unit_id"] < 2 * spec.capacity
                or initial_units.get(record["unit_id"]) != (record["side"], record["kind"])
                or not isinstance(features, list) or len(features) != width(spec.capacity, 2) + 3
                or any(type(v) not in (float, int) or not isfinite(v) for v in features)
                or features[-3:] != [0.0, 0.0, 0.0]
                or not isinstance(mask, list) or len(mask) != execution_width(spec.capacity, 2)
                or any(type(v) is not bool for v in mask)
                or type(action) is not int or not 0 <= action < len(mask) or not mask[action]):
            raise ValueError("Invalid, conditioned or illegal demonstration")
        kind = initial_units[record["unit_id"]][1]
        if not allows_pivot(kind, experiment.scenario.rules_revision) and any(mask[-8:]):
            raise ValueError("Demonstration mask enables an illegal pivot")
        key = (record["seed"], record["side"], record["unit_id"], record["tick"])
        if key in seen:
            raise ValueError("Duplicate demonstration decision")
        seen.add(key)
    if {(key[0], key[1]) for key in seen} != {
        (str(t.seed), side) for t in expected for side in (0, 1)
    }:
        raise ValueError("Missing demonstration fixture or seat")


def read_dataset(path, experiment):
    data = json.loads(path.read_text(encoding="utf-8"))
    manifest = json.loads((path.parent / "manifest.json").read_text(encoding="utf-8"))
    if (manifest["dataset_sha256"] != sha256(path.read_bytes()).hexdigest()
            or manifest["protocol"] != data["protocol"]):
        raise ValueError("Demonstration archive checksum mismatch")
    _validate_records(data["records"], experiment, data["protocol"])
    return data


def imitate(model, records, *, epochs, learning_rate, batch_size=256):
    """Action cross entropy only. No PPO update, goal target or critic target."""
    _positive(epochs, "epochs")
    _positive(batch_size, "batch_size")
    if not isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("learning_rate must be positive and finite")
    if model.execution_mode != "goal_free":
        raise ValueError("Imitation requires goal-free execution")
    grouped = defaultdict(list)
    for record in records:
        grouped[record["kind"]].append(record)
    losses, steps = [], 0
    frozen = {kind: item.goal.fingerprint() for kind, item in model.types.items()}
    for kind, batch in sorted(grouped.items()):
        head = model.types[kind].execution
        optimizer = torch.optim.Adam((p for p in head.parameters() if p.requires_grad),
                                     lr=learning_rate)
        device = next(head.parameters()).device
        for _ in range(epochs):
            for start in range(0, len(batch), batch_size):
                chunk = batch[start:start + batch_size]
                x = torch.tensor([r["features"] for r in chunk], dtype=torch.float32, device=device)
                mask = torch.tensor([r["mask"] for r in chunk], dtype=torch.bool, device=device)
                labels = torch.tensor([r["action"] for r in chunk], dtype=torch.long, device=device)
                if not mask.gather(1, labels[:, None]).all():
                    raise ValueError("Illegal imitation label")
                logits, _ = head(x, mask)
                loss = F.cross_entropy(logits, labels)
                if not torch.isfinite(loss):
                    raise ValueError("Nonfinite imitation loss")
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                if not all(torch.isfinite(p).all() for p in head.parameters()):
                    raise ValueError("Nonfinite imitation weights")
                losses.append(float(loss.detach()))
                steps += 1
    if frozen != {kind: item.goal.fingerprint() for kind, item in model.types.items()}:
        raise RuntimeError("Imitation modified an unused goal head")
    return {"optimizer_steps": steps, "losses": losses, "samples": len(records)}


def fit(config, dataset, output, *, epochs, learning_rate, batch_size=256, seed=None):
    if output.exists():
        raise ValueError("Output already exists; choose a fresh imitation directory")
    experiment = load(config)
    _check(experiment)
    settings = _settings(experiment, None, seed)
    data = read_dataset(dataset, experiment)
    if data["protocol"]["root_seed"] != settings.seed:
        raise ValueError("Dataset and initialization root seeds must match")
    state = initial(settings, experiment.architecture)
    reports = {}
    for candidate in state.population:
        started = perf_counter()
        reports[candidate.version] = {
            **imitate(candidate.model, data["records"], epochs=epochs,
                      learning_rate=learning_rate, batch_size=batch_size),
            "elapsed_seconds": perf_counter() - started,
            "fingerprint": candidate.model.fingerprint(),
        }
    protocol = {
        "format": WARM_FORMAT, "experiment": _metadata(experiment), "settings": asdict(settings),
        "dataset_sha256": sha256(dataset.read_bytes()).hexdigest(),
        "demonstrations": data["protocol"], "epochs": epochs,
        "learning_rate": learning_rate, "batch_size": batch_size,
        "ppo_optimizer_steps": 0,
    }
    output.mkdir(parents=True, exist_ok=False)
    for name, path in experiment.inputs.items():
        (output / name).write_bytes(path.read_bytes())
    save(output / "post-imitation.pt", state, protocol)
    _write(output / "imitation.json", {
        "protocol": protocol, "policies": reports, "source": archive_source(output),
        "runtime": environment("torch"),
    })
    return output / "post-imitation.pt"


def _champion(experiment, settings, directory):
    protocol = json.loads((directory / "manifest.json").read_text())["protocol"]
    metadata = _metadata(experiment)
    if (any(protocol.get(k) != v for k, v in metadata.items())
            or protocol["settings"] != asdict(settings)):
        raise ValueError("Comparison arm uses another configuration, source or budget")
    checkpoint = directory / f"generation-{settings.generations}.pt"
    state = load_state(checkpoint, protocol, settings,
                       lambda: Roster(experiment.architecture, 0, settings.seed))
    if state.generation != settings.generations:
        raise ValueError("Comparison requires the complete PPO budget")
    return state.population[0]


def compare(config, warm_start, imitation_ppo, random_ppo, output, *, seed=None,
            split="validation"):
    """Evaluate A/B/C/D on identical held-out fixtures, with no PPO collection."""
    if output.exists():
        raise ValueError("Output already exists; choose a fresh comparison directory")
    if split not in ("validation", "test"):
        raise ValueError("Comparison requires a held-out split")
    experiment = load(config)
    _check(experiment)
    settings = _settings(experiment, None, seed)
    warm = warm_population(experiment, settings, warm_start).population[0]
    c = _champion(experiment, settings, imitation_ppo)
    d = _champion(experiment, settings, random_ppo)
    c_manifest = json.loads((imitation_ppo / "manifest.json").read_text())["protocol"]
    d_manifest = json.loads((random_ppo / "manifest.json").read_text())["protocol"]
    if (c_manifest.get("warm_start_sha256") != sha256(warm_start.read_bytes()).hexdigest()
            or "warm_start_sha256" in d_manifest):
        raise ValueError("C must start from B; D must start from random weights")
    pool = fixed_pool(references(experiment.scenario.rules_revision))
    count = settings.validation_episodes if split == "validation" else settings.test_episodes
    stream = Stream.VALIDATION if split == "validation" else Stream.TEST
    trials = held_out(settings.seed, pool, stream, count)
    candidates = {
        "A_pursuit": Candidate(TEACHER, TeacherRoster(experiment.architecture.capacity)),
        "B_imitation": warm, "C_imitation_ppo": c, "D_random_ppo": d,
    }
    metrics = {}
    for name, candidate in candidates.items():
        metrics[name] = summarize(collect(experiment.scenario, candidate, split, trials,
                                          pool, settings.workers, training=False))
        contacts = sum(m["contact_episodes"] for m in metrics[name]["matches"])
        metrics[name]["contact_conversion"] = {
            "episodes": contacts,
            **{f"{outcome}_rate": sum(m[f"episodes_with_{outcome}"]
                                     for m in metrics[name]["matches"]) / contacts
               if contacts else None for outcome in ("attack", "hit")},
        }
    deltas = [c - d for c, d in zip(metrics["C_imitation_ppo"]["scores"],
                                    metrics["D_random_ppo"]["scores"], strict=True)]
    output.mkdir(parents=True, exist_ok=False)
    report = {
        "experiment": _metadata(experiment), "root_seed": settings.seed, "split": split,
        "trials": [{"seed": str(t.seed), "opponent": t.opponent} for t in trials],
        "metrics": metrics, "optimizer_steps": 0, "ppo_trajectories": 0,
        "paired_C_minus_D": {
            "mean": fmean(deltas), "scores": deltas,
            "matches": [{"seed": str(trial.seed), "opponent": trial.opponent,
                         "side": side, "delta": delta}
                        for (trial, side), delta in zip(
                            ((trial, side) for trial in trials for side in (0, 1)),
                            deltas, strict=True)],
        },
        "teacher": TEACHER, "checkpoint_sha256": {
            "B": sha256(warm_start.read_bytes()).hexdigest(),
            **{name: sha256((directory / f"generation-{settings.generations}.pt")
                           .read_bytes()).hexdigest()
               for name, directory in (("C", imitation_ppo), ("D", random_ppo))},
        }, "policies": {
            name: {"version": candidate.version,
                   "fingerprint": candidate.model.fingerprint(),
                   "selection": "predeclared_initial_slot_0" if name == "B_imitation"
                   else "final_training_fitness_champion"}
            for name, candidate in candidates.items() if name != "A_pursuit"
        },
        "selection_caveat": "B is a predeclared warm-start member; C/D are ERL champions. "
                            "C versus D is the primary matched-budget PPO comparison.",
        "source": archive_source(output), "runtime": environment("torch"),
    }
    _write(output / "comparison.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("prepare", "fit", "compare"):
        command = commands.add_parser(name)
        command.add_argument("config", type=Path)
        command.add_argument("--output", type=Path, required=True)
        command.add_argument("--seed", type=int)
        if name == "prepare":
            command.add_argument("--pairs", type=int, required=True)
        elif name == "fit":
            command.add_argument("--dataset", type=Path, required=True)
            command.add_argument("--epochs", type=int, required=True)
            command.add_argument("--learning-rate", type=float, required=True)
            command.add_argument("--batch-size", type=int, default=256)
        else:
            command.add_argument("--warm-start", type=Path, required=True)
            command.add_argument("--imitation-ppo", type=Path, required=True)
            command.add_argument("--random-ppo", type=Path, required=True)
            command.add_argument("--split", choices=("validation", "test"), default="validation")
    args = vars(parser.parse_args())
    name = args.pop("command")
    try:
        result = {"prepare": prepare, "fit": fit, "compare": compare}[name](**args)
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    print(result if isinstance(result, Path) else args["output"] / "comparison.json")


if __name__ == "__main__":
    main()
