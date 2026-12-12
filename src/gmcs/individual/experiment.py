"""Load a decentralized experiment and plug its match callbacks into Stage 11."""

from copy import deepcopy
from dataclasses import asdict, dataclass, replace
from functools import partial
from hashlib import sha256
from pathlib import Path

import torch

from gmcs.config import load_config, load_unit_setup
from gmcs.erl.checkpoint import load_state
from gmcs.erl.config import Settings
from gmcs.erl.experiment import run_loop
from gmcs.erl.opponents import fixed_pool
from gmcs.individual.matches import Scenario, references
from gmcs.individual.policy import Architecture, Roster
from gmcs.individual.training import advance, initial
from gmcs.terrain import TerrainMap
from gmcs.yaml_io import load_yaml


@dataclass(frozen=True)
class Experiment:
    settings: Settings
    architecture: Architecture
    scenario: Scenario
    inputs: dict[str, Path]
    version: int = 1
    opponent_schedule: str | None = None


def _training_map(path: Path, size: int) -> TerrainMap:
    """Load a versioned handcrafted terrain without coercing coordinates or rows."""
    data = load_yaml(path)
    if not isinstance(data, dict) or set(data) != {"version", "start", "rows"}:
        raise ValueError("Expected training map fields: version, start, rows")
    if type(data["version"]) is not int or data["version"] != 1:
        raise ValueError("Expected training map version 1")
    start = data["start"]
    if (
        not isinstance(start, list) or len(start) != 2
        or any(type(index) is not int for index in start)
    ):
        raise ValueError("Training map start must be a list of two integers")
    rows = data["rows"]
    if (
        not isinstance(rows, list) or len(rows) != size
        or any(not isinstance(row, str) or len(row) != size for row in rows)
    ):
        raise ValueError("Training map rows must match the game size")
    return TerrainMap.from_ascii(rows, start=tuple(start))


def load(path: Path) -> Experiment:
    data = load_yaml(path)
    if (
        not isinstance(data, dict) or type(data.get("version")) is not int
        or data["version"] not in (1, 2)
    ):
        raise ValueError("Expected individual experiment version 1 or 2")
    version = data["version"]
    fields = {
        "version", "game_config", "unit_config", "max_steps", "goal_hidden",
        "train_goals", "train_execution", "train_types", "erl",
    }
    if version == 2:
        fields.add("training_map")
    optional = {"opponent_schedule"} if version == 2 else set()
    if fields - set(data) or set(data) - fields - optional:
        raise ValueError(f"Expected individual experiment fields {sorted(fields)}")
    opponent_schedule = data.get("opponent_schedule")
    if "opponent_schedule" in data and opponent_schedule != "rule_mix_v1":
        raise ValueError("Expected opponent_schedule: rule_mix_v1")
    if type(data["max_steps"]) is not int or data["max_steps"] < 1:
        raise ValueError("max_steps must be a positive integer")
    if not isinstance(data["train_types"], list) or not all(
        isinstance(kind, str) for kind in data["train_types"]
    ):
        raise ValueError("train_types must be a list of unit type names")
    if not all(isinstance(data[key], str) for key in ("game_config", "unit_config")):
        raise ValueError("Expected paths to game and unit YAML")
    game_path = path.parent / data["game_config"]
    units_path = path.parent / data["unit_config"]
    game = load_config(game_path)
    if game.game.terrain is None:
        raise ValueError("Use a version 2 game configuration")
    inputs = {"config.yaml": path, "game.yaml": game_path, "units.yaml": units_path}
    training_map = None
    if version == 2:
        if not isinstance(data["training_map"], str) or not data["training_map"].strip():
            raise ValueError("training_map must be a non-empty YAML path")
        map_path = path.parent / data["training_map"]
        training_map = _training_map(map_path, game.game.rows)
        inputs["training_map.yaml"] = map_path
    specs, composition = load_unit_setup(units_path)
    if not isinstance(data["erl"], dict):
        raise ValueError("Expected an ERL settings mapping")
    try:
        settings = Settings(seed=game.experiment.seed, **data["erl"])
    except TypeError as exc:
        raise ValueError(f"Invalid ERL settings: {exc}") from exc
    if opponent_schedule is not None:
        if {"current_weight", "history_weight", "fixed_weight"} & data["erl"].keys():
            raise ValueError("rule_mix_v1 does not accept explicit family weights")
        if settings.rollout_episodes != 4 or settings.fitness_episodes != 4:
            raise ValueError("rule_mix_v1 requires four rollout and four fitness trials")
        if settings.history_size <= 0:
            raise ValueError("rule_mix_v1 requires history_size > 0")
    architecture = Architecture(
        sum(composition.values()), data["goal_hidden"], settings.hidden,
        data["train_goals"], data["train_execution"], tuple(data["train_types"]),
    )
    if settings.gradient_candidates and not (
        (architecture.train_execution or architecture.train_goals)
        and any(composition.get(kind) for kind in architecture.train_types)
    ):
        raise ValueError("PPO requires at least one enabled head on a deployed type")
    return Experiment(
        settings, architecture,
        Scenario(game, specs, composition, data["max_steps"], training_map), inputs, version,
        opponent_schedule,
    )


def run(config: Path, output: Path, *, resume=False, until=None, device=None):
    experiment = load(config)
    settings = experiment.settings
    if device is not None:
        settings = replace(settings, device=device)
    spec = experiment.architecture
    root = Path(__file__).resolve().parents[1]
    digest = sha256()
    for path in sorted(root.rglob("*.py")):
        digest.update(path.relative_to(root).as_posix().encode())
        digest.update(path.read_bytes())
    metadata = {
        "task": f"gmcs-individual-v{experiment.version}", "game_revision": 9,
        "architecture": {**asdict(spec), "train_types": list(spec.train_types)},
        "max_steps": experiment.scenario.max_steps,
        "package_digest": digest.hexdigest(),
        "inputs_sha256": {
            name: sha256(path.read_bytes()).hexdigest() for name, path in experiment.inputs.items()
        },
    }
    if experiment.scenario.training_map is not None:
        terrain = experiment.scenario.training_map
        metadata["training_map"] = {
            "sha256": sha256(terrain.cells.tobytes()).hexdigest(),
            "size": terrain.size, "starts": [list(start) for start in terrain.starts],
            "generation_seed": None,
        }
    if experiment.opponent_schedule is not None:
        metadata["opponent_schedule"] = experiment.opponent_schedule
    state = run_loop(
        output, settings, fixed_pool(references()), resume=resume, until=until,
        metadata=metadata, inputs=experiment.inputs,
        initial=partial(initial, settings, spec),
        restore_state=partial(load_state, factory=lambda: Roster(spec, 0, settings.seed)),
        step=partial(advance, settings, experiment.scenario,
                     opponent_schedule=experiment.opponent_schedule),
    )
    # Publish independent, portable heads from the current champion.
    champion = state.population[0]
    for kind, model in champion.model.types.items():
        for name, head in model.named_children():
            path = output / f"{kind}-{name}.pt"
            temporary = path.with_suffix(".tmp")
            torch.save({
                "format": 1, "version": champion.version, "kind": kind, "component": name,
                "fingerprint": head.fingerprint(), "weights": head.state_dict(),
            }, temporary)
            temporary.replace(path)
    return state


def restore_head(path: Path, model, component: str) -> None:
    data = torch.load(path, map_location="cpu", weights_only=True)
    if (
        data["format"] != 1 or data["kind"] != model.kind or data["component"] != component
        or component not in ("goal", "execution")
    ):
        raise ValueError("Incompatible unit type or policy component")
    head = getattr(model, component)
    copy = deepcopy(head)
    copy.load_state_dict(data["weights"])
    if data["fingerprint"] != copy.fingerprint():
        raise ValueError("Invalid component fingerprint")
    head.load_state_dict(copy.state_dict())
