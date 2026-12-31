"""Load a training profile and plug its matches into the learning loop."""

import json
from copy import deepcopy
from dataclasses import asdict, dataclass, replace
from functools import partial
from hashlib import sha256
from pathlib import Path

import torch

from gmcs.config import load_config, load_map, load_unit_setup
from gmcs.erl.checkpoint import load_state
from gmcs.erl.config import Settings
from gmcs.erl.experiment import run_loop
from gmcs.erl.opponents import Stream, fixed_pool, held_out
from gmcs.individual.matches import Scenario, references
from gmcs.individual.policy import LISTS, Architecture, Roster
from gmcs.individual.training import advance, evaluate, initial
from gmcs.provenance import archive_source, environment
from gmcs.simulator import RULES_REVISION
from gmcs.yaml_io import load_yaml


@dataclass(frozen=True)
class Experiment:
    settings: Settings
    architecture: Architecture
    scenario: Scenario
    inputs: dict[str, Path]
    version: int
    opponent_schedule: str
    # Names of frozen trained rosters. Their checkpoints are listed in inputs.
    trained_opponents: tuple[str, ...] = ()


# Opponent schedules by profile version. Versions 1 to 5 and 7 needed the removed Python engine.
SCHEDULES = {6: ("tactical_mix_v1",), 8: ("varied_mix_v2", "varied_mix_v3"),
             9: ("varied_mix_v3", "best_rules_v1", "best_opponents_v1")}


def load(path: Path) -> Experiment:
    data = load_yaml(path)
    if not isinstance(data, dict) or type(data.get("version")) is not int or (
        data["version"] not in SCHEDULES
    ):
        raise ValueError("Expected individual experiment version 6, 8 or 9")
    version = data["version"]
    fields = {
        "version", "game_config", "unit_config", "training_map", "max_steps", "goal_hidden",
        "train_goals", "train_execution", "train_types", "erl", "game_revision",
        "policy_schema", "opponent_schedule", "execution_mode", "rule_exploration",
    }
    fields.add("command" if version == 9 else "maneuver_ticks")
    if version >= 8:
        fields.update(("base_policy", "simulator"))
    # Training against scripted policies only needs no frozen network.
    frozen = version >= 8 and data.get("opponent_schedule") != "best_rules_v1"
    if frozen:
        fields.add("trained_opponents")
    if version == 9:
        fields.update({"groups"} & set(data))
    if set(data) != fields:
        raise ValueError(f"Expected individual experiment fields {sorted(fields)}")
    mode = "command" if version == 9 else "tactical_maneuvers"
    if data["execution_mode"] != mode or data["opponent_schedule"] not in SCHEDULES[version]:
        raise ValueError(f"Version {version} requires {mode} execution and one of the schedules "
                         f"{', '.join(SCHEDULES[version])}")
    if type(data["game_revision"]) is not int or data["game_revision"] != RULES_REVISION:
        raise ValueError(f"The simulator plays game revision {RULES_REVISION}")
    if version >= 8 and data["simulator"] != "native":
        raise ValueError("simulator must be native")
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
    if not isinstance(data["training_map"], str) or not data["training_map"].strip():
        raise ValueError("training_map must be a non-empty YAML path")
    map_path = path.parent / data["training_map"]
    terrain = load_map(map_path)
    if terrain.size != game.game.rows:
        raise ValueError("The training map must match the game size")
    inputs = {"config.yaml": path, "game.yaml": game_path, "units.yaml": units_path,
              "training_map.yaml": map_path}
    trained = _trained_opponents(path, data["trained_opponents"]) if frozen else {}
    inputs.update({f"opponent-{name}.pt": checkpoint for name, checkpoint in trained.items()})
    specs, composition = load_unit_setup(units_path)
    if not isinstance(data["erl"], dict):
        raise ValueError("Expected an ERL settings mapping")
    try:
        settings = Settings(seed=game.experiment.seed, **data["erl"])
    except TypeError as exc:
        raise ValueError(f"Invalid ERL settings: {exc}") from exc
    schedule = data["opponent_schedule"]
    if {"current_weight", "history_weight", "fixed_weight"} & data["erl"].keys():
        raise ValueError(f"{schedule} does not accept explicit family weights")
    block = 4 if version == 6 else 8
    if settings.rollout_episodes % block:
        raise ValueError(f"{schedule} requires rollout trials in multiples of {block}")
    if settings.history_size <= 0:
        raise ValueError(f"{schedule} requires history_size > 0")
    if settings.validation_episodes % 2 or settings.test_episodes % 2:
        raise ValueError("Validation and test require balanced reference pairs")
    architecture = Architecture(
        sum(composition.values()), data["goal_hidden"], settings.hidden,
        data["train_goals"], data["train_execution"], tuple(data["train_types"]),
        data["policy_schema"], data["execution_mode"], data["rule_exploration"],
        data.get("maneuver_ticks", 0), data.get("base_policy", "tactical"),
        data.get("command", ""),
    )
    if settings.gradient_candidates and not (
        architecture.train_execution
        and any(composition.get(kind) for kind in architecture.train_types)
    ):
        raise ValueError("PPO requires a trained network on a deployed type")
    return Experiment(
        settings, architecture,
        Scenario(game, specs, composition, data["max_steps"], terrain, _groups(data)),
        inputs, version, schedule, tuple(trained),
    )


def _groups(data) -> tuple[tuple[int, int], ...]:
    groups = data.get("groups", [])
    if not isinstance(groups, list) or ("groups" in data and not groups) or not all(
        isinstance(cell, list) and len(cell) == 2 and all(type(i) is int for i in cell)
        for cell in groups
    ):
        raise ValueError("groups must list the starting cell of each group")
    return tuple(tuple(cell) for cell in groups)


def _trained_opponents(config: Path, entries) -> dict[str, Path]:
    """Resolve frozen checkpoints and check that they are the intended files."""
    if not isinstance(entries, dict) or not entries:
        raise ValueError("trained_opponents must name at least one checkpoint")
    paths = {}
    for name, entry in entries.items():
        if not isinstance(name, str) or not name.isidentifier() or (
            name in ("pursuit", "tactical", "squad")
        ):
            raise ValueError("Trained opponents need simple names other than the scripted ones")
        if not isinstance(entry, dict) or set(entry) != {"checkpoint", "sha256"} or not all(
            isinstance(value, str) for value in entry.values()
        ):
            raise ValueError("Each trained opponent requires a checkpoint and its sha256")
        path = config.parent / entry["checkpoint"]
        if sha256(path.read_bytes()).hexdigest() != entry["sha256"]:
            raise ValueError(f"Checkpoint of trained opponent {name} has a different sha256")
        paths[name] = path
    return paths


def trained_opponent(experiment, path: Path):
    """Freeze the champion of a checkpoint as an opponent.

    It keeps its scripted base, its command and the team size it was trained for. A network of
    another kind keeps all its settings. Other settings come from this profile.
    """
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    saved = checkpoint["population"][0]
    architecture = dict(checkpoint["protocol"]["architecture"])
    if architecture.get("command") == "hive":  # The first name of centralized control.
        architecture["command"] = "centralized"
    spec = replace(experiment.architecture, capacity=architecture["capacity"],
                   policy_schema=architecture["policy_schema"],
                   goal_hidden=architecture["goal_hidden"],
                   execution_hidden=architecture["execution_hidden"],
                   command=architecture.get("command", ""),
                   base_policy=architecture.get("base_policy", "tactical")) if (
        architecture.get("execution_mode") == experiment.architecture.execution_mode
    ) else Architecture(**{**architecture, "train_types": tuple(architecture["train_types"])})
    roster = Roster(spec, 0, 0)
    roster.load_state_dict(saved["weights"])
    if roster.fingerprint() != saved["fingerprint"]:
        raise ValueError(f"Damaged checkpoint: {path}")
    return roster.requires_grad_(False).brain


def _metadata(experiment):
    spec = experiment.architecture
    root = Path(__file__).resolve().parents[1]
    digest = sha256()
    for path in sorted((*root.rglob("*.py"), *root.rglob("*.c"))):
        digest.update(path.relative_to(root).as_posix().encode())
        digest.update(path.read_bytes())
    architecture = {**asdict(spec), "train_types": list(spec.train_types)}
    # Settings that a profile leaves out stay out, as in earlier manifests.
    if spec.execution_mode != "tactical_maneuvers":
        del architecture["maneuver_ticks"]
    if spec.base_policy == "tactical":
        del architecture["base_policy"]
    if not spec.command:
        del architecture["command"]
    terrain = experiment.scenario.terrain
    metadata = {
        "task": f"gmcs-individual-v{experiment.version}",
        "game_revision": RULES_REVISION,
        "architecture": architecture,
        "max_steps": experiment.scenario.max_steps,
        "package_digest": digest.hexdigest(),
        "inputs_sha256": {
            name: sha256(path.read_bytes()).hexdigest() for name, path in experiment.inputs.items()
        },
        "training_map": {
            "sha256": experiment.scenario.layout, "size": terrain.size,
            "starts": [list(start) for start in terrain.starts], "generation_seed": None,
        },
        "opponent_schedule": experiment.opponent_schedule,
        "terrain_protocol": "fixed_all_splits",
    }
    if experiment.scenario.groups:
        metadata["groups"] = [list(cell) for cell in experiment.scenario.groups]
    if experiment.version >= 8:
        metadata["simulator"] = "native"
    return metadata


def _settings(experiment, device, seed):
    settings = experiment.settings
    settings = replace(settings, device=settings.device if device is None else device,
                       seed=settings.seed if seed is None else seed)
    if experiment.architecture.policy_schema == LISTS and settings.device != "cpu":
        raise ValueError("Networks with lists learn on the processor. Use device cpu")
    return settings


def _start(experiment, settings, path: Path):
    """The first state of a run whose networks continue from the champion of another run.

    Networks with lists accept a champion trained with another team size.
    """
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    ours, theirs = _metadata(experiment)["architecture"], checkpoint["protocol"]["architecture"]
    if experiment.architecture.policy_schema != LISTS or any(
        ours[key] != theirs.get(key) for key in ours.keys() - {"capacity"}
    ):
        raise ValueError("A run can only continue from networks with lists of the same kind")
    state, saved = initial(settings, experiment.architecture), checkpoint["population"][0]
    for candidate in state.population:
        candidate.model.load_state_dict(saved["weights"])
        if candidate.model.fingerprint() != saved["fingerprint"]:
            raise ValueError(f"Damaged checkpoint: {path}")
    return state


def opponents(experiment):
    """Return the fixed opponents named by the experiment: scripted, then frozen networks."""
    return fixed_pool({
        **references(experiment.architecture.base_policy),
        **{name: trained_opponent(experiment, experiment.inputs[f"opponent-{name}.pt"])
           for name in experiment.trained_opponents},
    })


def empty_roster(experiment, seed):
    """Build a roster with the right shapes before loading checkpoint weights."""
    return Roster(experiment.architecture, 0, seed)


def evaluate_only(config: Path, output: Path, *, device=None, seed=None):
    """Play one untouched roster on the paired validation suite."""
    experiment = load(config)
    settings = _settings(experiment, device, seed)
    if settings.device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA unavailable. Use --device cpu")
    metadata = _metadata(experiment)
    fixed = opponents(experiment)
    trials = held_out(settings.seed, fixed, Stream.VALIDATION, settings.validation_episodes)
    output.mkdir(parents=True, exist_ok=False)
    for name, path in experiment.inputs.items():
        (output / name).write_bytes(path.read_bytes())
    candidate = initial(settings, experiment.architecture).population[0]
    fingerprint = candidate.model.fingerprint()
    metrics = evaluate(experiment.scenario, [candidate], "validation", trials,
                       fixed, settings.workers)[candidate.version]
    if candidate.model.fingerprint() != fingerprint:
        raise RuntimeError("Inference changed policy parameters")
    report = {
        "protocol": {**metadata, "settings": asdict(settings), "split": "validation"},
        "source": archive_source(output), "runtime": environment("torch"),
        "policy": candidate.version, "fingerprint": fingerprint,
        "trials": [asdict(trial) for trial in trials], "metrics": metrics,
        "optimizer_steps": 0,
    }
    (output / "evaluation.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n",
                                           encoding="utf-8")
    return report


def run(config: Path, output: Path, *, resume=False, until=None, device=None, seed=None,
        start: Path | None = None):
    experiment = load(config)
    settings = _settings(experiment, device, seed)
    spec = experiment.architecture
    metadata = _metadata(experiment)
    first = partial(initial, settings, spec)
    if start is not None:
        metadata["start_sha256"] = sha256(start.read_bytes()).hexdigest()
        first = partial(_start, experiment, settings, start)
    state = run_loop(
        output, settings, opponents(experiment),
        resume=resume, until=until,
        metadata=metadata, inputs=experiment.inputs,
        initial=first,
        restore_state=partial(load_state, factory=partial(empty_roster, experiment, settings.seed)),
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
                "format": spec.policy_schema, "version": champion.version,
                "kind": kind, "component": name,
                "execution_mode": spec.execution_mode, "rule_exploration": spec.rule_exploration,
                **({"maneuver_ticks": spec.maneuver_ticks} if spec.maneuver_ticks else {}),
                **({"base_policy": spec.base_policy} if spec.base_policy != "tactical" else {}),
                **({"command": spec.command} if spec.command else {}),
                "fingerprint": head.fingerprint(), "weights": head.state_dict(),
            }, temporary)
            temporary.replace(path)
    return state


def restore_head(path: Path, model, component: str) -> None:
    data = torch.load(path, map_location="cpu", weights_only=True)
    spec = model.spec
    if (
        type(data["format"]) is not int or data["format"] != spec.policy_schema
        or data["kind"] != model.kind or data["component"] != component
        or component not in ("goal", "execution")
        or data["execution_mode"] != spec.execution_mode
        or data["rule_exploration"] != spec.rule_exploration
        or data.get("maneuver_ticks", 0) != spec.maneuver_ticks
    ):
        raise ValueError("Incompatible unit type or policy component")
    head = getattr(model, component)
    copy = deepcopy(head)
    try:
        copy.load_state_dict(data["weights"])
    except RuntimeError as error:
        raise ValueError("Incompatible policy component dimensions") from error
    if data["fingerprint"] != copy.fingerprint():
        raise ValueError("Invalid component fingerprint")
    head.load_state_dict(copy.state_dict())
