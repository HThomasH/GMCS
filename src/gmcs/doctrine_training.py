"""Evolve tactical doctrines, starting from the scripted tactical policy.

A roster holds one doctrine per unit type. Each generation samples rosters
around the current mean, scores them on shared fixtures and moves the mean
toward the best ones. The mean is the trained result.
"""

import argparse
import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass, fields
from hashlib import sha256
from pathlib import Path
from statistics import fmean

import numpy as np

from gmcs.config import Config, load_config, load_unit_setup
from gmcs.contact_policy import ContactPursuitPolicy
from gmcs.initialization import initialize_game
from gmcs.provenance import archive_source, environment
from gmcs.scoring import EpisodeScoring
from gmcs.session import GameSession
from gmcs.tactical_policy import DOCTRINE_BOUNDS, Doctrine, TacticalPolicy
from gmcs.terrain import TerrainMap
from gmcs.units import Lifecycle, UnitSpec, UnitType
from gmcs.yaml_io import load_yaml

Roster = Mapping[UnitType, Doctrine]
KINDS = tuple(UnitType)
NAMES = tuple(DOCTRINE_BOUNDS)
SCRIPTED: Roster = {kind: Doctrine() for kind in KINDS}
SAMPLE, FITNESS, EVALUATION = range(3)
_LOW, _HIGH = (np.array([DOCTRINE_BOUNDS[name][i] for name in NAMES]) for i in (0, 1))


@dataclass(frozen=True)
class Settings:
    generations: int
    population_size: int
    elite_count: int
    tactical_fixtures: int
    history_fixtures: int
    history_size: int
    initial_std: float
    minimum_std: float
    step: float

    def __post_init__(self):
        for item in fields(self):
            value = getattr(self, item.name)
            if item.type is int and (type(value) is not int or value < 1):
                raise ValueError(f"{item.name} must be a positive integer")
            if item.type is float and (
                type(value) not in (int, float) or not 0 < value <= 1
            ):
                raise ValueError(f"{item.name} must be in (0, 1]")
        if not 2 <= self.elite_count < self.population_size:
            raise ValueError("elite_count must be at least 2 and below population_size")


@dataclass(frozen=True)
class Experiment:
    settings: Settings
    config: Config
    specs: dict[UnitType, UnitSpec]
    composition: dict[UnitType, int]
    terrain: TerrainMap
    max_steps: int
    game_revision: int
    inputs: dict[str, Path]


def load(path: Path) -> Experiment:
    data = load_yaml(path)
    expected = {"version", "game_config", "unit_config", "training_map", "game_revision",
                "max_steps", "evolution"}
    if not isinstance(data, dict) or set(data) != expected:
        raise ValueError(f"Expected doctrine experiment fields {sorted(expected)}")
    if type(data["version"]) is not int or data["version"] != 1:
        raise ValueError("Expected doctrine experiment version 1")
    if type(data["game_revision"]) is not int or data["game_revision"] != 11:
        raise ValueError("Doctrine experiments require game revision 11")
    if type(data["max_steps"]) is not int or data["max_steps"] < 1:
        raise ValueError("max_steps must be a positive integer")
    inputs = {"config.yaml": path}
    for name in ("game_config", "unit_config", "training_map"):
        if not isinstance(data[name], str) or not data[name].strip():
            raise ValueError(f"{name} must be a YAML path")
        inputs[f"{name}.yaml"] = path.parent / data[name]
    if not isinstance(data["evolution"], dict):
        raise ValueError("Expected an evolution settings mapping")
    try:
        settings = Settings(**data["evolution"])
    except TypeError as exc:
        raise ValueError(f"Invalid evolution settings: {exc}") from exc
    terrain = load_yaml(inputs["training_map.yaml"])
    if not isinstance(terrain, dict) or terrain.get("version") != 1:
        raise ValueError("Expected training map version 1")
    specs, composition = load_unit_setup(inputs["unit_config.yaml"])
    return Experiment(
        settings, load_config(inputs["game_config.yaml"]), specs, composition,
        TerrainMap.from_ascii(terrain["rows"], start=tuple(terrain["start"])),
        data["max_steps"], data["game_revision"], inputs,
    )


def encode(roster: Roster) -> np.ndarray:
    """Scale each doctrine value to [0, 1], in unit type then field order."""
    values = np.array([[getattr(roster[kind], name) for name in NAMES] for kind in KINDS])
    return ((values - _LOW) / (_HIGH - _LOW)).ravel()


def decode(vector: np.ndarray) -> dict[UnitType, Doctrine]:
    if vector.shape != (len(KINDS) * len(NAMES),):
        raise ValueError("Unexpected doctrine vector length")
    values = _LOW + np.clip(vector.reshape(len(KINDS), -1), 0, 1) * (_HIGH - _LOW)
    # Rounding must not push a value outside its bounds.
    return {kind: Doctrine(**dict(zip(NAMES, map(float, np.clip(row, _LOW, _HIGH)))))
            for kind, row in zip(KINDS, values, strict=True)}


def roster_data(roster: Roster) -> dict:
    return {kind.value: asdict(roster[kind]) for kind in KINDS}


def roster_from_data(data: dict) -> dict[UnitType, Doctrine]:
    return {kind: Doctrine(**data[kind.value]) for kind in KINDS}


def derive(root: int, stream: int, generation: int, index: int = 0) -> int:
    sequence = np.random.SeedSequence(root, spawn_key=(stream, generation, index))
    return int(sequence.generate_state(1, dtype=np.uint64)[0] >> np.uint64(1))


def play(
    experiment: Experiment, roster: Roster, opponent: Roster | None, seed: int, side: int,
    *, observe=None,
) -> float:
    """Return the roster's final score. An opponent of None is the pursuit policy.

    ``observe`` receives the session and tick event after each step, and the
    session with None before the first one.
    """
    state = initial = initialize_game(
        experiment.terrain, experiment.specs, experiment.composition)
    session = GameSession(
        state, seed=seed, time_step=experiment.config.game.time_step,
        max_steps=experiment.max_steps, rules_revision=experiment.game_revision,
    )
    policies, streams, slots = {}, {}, {0: 0, 1: 0}
    for unit in state.units:
        own = unit.team_id == side
        side_roster = roster if own else opponent
        policies[unit.unit_id] = (
            ContactPursuitPolicy() if side_roster is None
            else TacticalPolicy(experiment.specs, side_roster[unit.unit_type])
        )
        key = (1 if own else 2, slots[unit.team_id])
        slots[unit.team_id] += 1
        streams[unit.unit_id] = np.random.default_rng(
            np.random.SeedSequence(seed, spawn_key=key))
    if observe is not None:
        observe(session, state, None)
    while session.outcome is None:
        result = session.step({
            unit.unit_id: session.decide_unit_action(
                unit.unit_id, {unit.unit_type: policies[unit.unit_id]}, streams[unit.unit_id])
            for unit in state.units if unit.lifecycle is Lifecycle.ACTIVE
        })
        state = result.state
        if observe is not None:
            observe(session, state, result.event)
    return EpisodeScoring.from_initial_state(initial).scores(state)[side]


def fixture_scores(experiment, roster, fixtures) -> list[float]:
    """Play both seats of each (seed, opponent) fixture, seat 0 first."""
    return [play(experiment, roster, opponent, seed, side)
            for seed, opponent in fixtures for side in (0, 1)]


def advance(experiment: Experiment, root: int, history: list[dict]) -> dict:
    """Compute one generation from the recorded ones. All randomness derives from the root."""
    settings, previous = experiment.settings, history[-1]
    generation = previous["generation"] + 1
    rng = np.random.default_rng(derive(root, SAMPLE, generation))
    mean, std = np.array(previous["mean"]), np.array(previous["std"])
    samples = np.clip(
        mean + std * rng.standard_normal((settings.population_size, len(mean))), 0, 1)
    # Scoring the current mean keeps it in contention.
    samples[0] = mean
    past = history[-settings.history_size:]
    rivals = [int(rng.integers(len(past))) for _ in range(settings.history_fixtures)]
    opponents = [SCRIPTED] * settings.tactical_fixtures + [
        decode(np.array(past[i]["mean"])) for i in rivals]
    fixtures = [(derive(root, FITNESS, generation, i), opponent)
                for i, opponent in enumerate(opponents)]
    scores = [fixture_scores(experiment, decode(sample), fixtures) for sample in samples]
    fitness = [fmean(values) for values in scores]
    ranked = sorted(range(len(samples)), key=lambda i: (-fitness[i], i))
    elites = samples[ranked[:settings.elite_count]]
    updated = mean + settings.step * (elites.mean(axis=0) - mean)
    spread = np.maximum(
        std + settings.step * (elites.std(axis=0) - std), settings.minimum_std)
    return {
        "generation": generation, "mean": updated.tolist(), "std": spread.tolist(),
        "roster": roster_data(decode(updated)), "fitness": fitness, "scores": scores,
        "tactical_fitness": [fmean(v[:2 * settings.tactical_fixtures]) for v in scores],
        "samples": samples.tolist(), "elites": ranked[:settings.elite_count],
        "history_opponents": [past[i]["generation"] for i in rivals],
    }


def _write(path: Path, data: dict) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def protocol(experiment: Experiment, root: int) -> dict:
    """Identify what a run depends on: settings, seed, inputs, code and runtime."""
    package = Path(__file__).resolve().parent
    digest = sha256()
    for path in sorted(package.rglob("*.py")):
        digest.update(path.relative_to(package).as_posix().encode())
        digest.update(path.read_bytes())
    return {
        "version": 1, "seed": root, "settings": asdict(experiment.settings),
        "package_digest": digest.hexdigest(), "environment": environment(),
        "inputs_sha256": {name: sha256(path.read_bytes()).hexdigest()
                          for name, path in experiment.inputs.items()},
    }


def read_history(output: Path) -> list[dict]:
    paths = sorted(output.glob("generation-*.json"), key=lambda p: int(p.stem.split("-")[1]))
    history = [json.loads(path.read_text(encoding="utf-8")) for path in paths]
    if not history or [item["generation"] for item in history] != list(range(len(history))):
        raise ValueError("Expected consecutive generation files starting at zero")
    return history


def run(config: Path, output: Path, root: int, *, resume=False, until=None) -> list[dict]:
    """Write one JSON file per complete generation. A resumed run repeats none of them."""
    if type(root) is not int or root < 0:
        raise ValueError("The root seed must be a nonnegative integer")
    experiment = load(config)
    stop = experiment.settings.generations if until is None else until
    if type(stop) is not int or not 1 <= stop <= experiment.settings.generations:
        raise ValueError("Invalid stopping generation")
    current = protocol(experiment, root)
    if resume:
        manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
        if manifest["protocol"] != current:
            raise ValueError("Cannot resume with different settings, seed, inputs or code")
        history = read_history(output)
    else:
        output.mkdir(parents=True, exist_ok=False)
        for name, path in experiment.inputs.items():
            (output / name).write_bytes(path.read_bytes())
        _write(output / "manifest.json",
               {"protocol": current, "source": archive_source(output)})
        mean = encode(SCRIPTED)
        history = [{
            "generation": 0, "mean": mean.tolist(),
            "std": [experiment.settings.initial_std] * len(mean),
            "roster": roster_data(SCRIPTED),
        }]
        _write(output / "generation-0.json", history[0])
    while history[-1]["generation"] < stop:
        history.append(advance(experiment, root, history))
        _write(output / f"generation-{history[-1]['generation']}.json", history[-1])
    return history


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--until", type=int, help="Stop after this generation")
    args = parser.parse_args()
    history = run(args.config, args.output, args.seed, resume=args.resume, until=args.until)
    print(json.dumps(history[-1]["roster"], indent=2))


if __name__ == "__main__":
    main()
