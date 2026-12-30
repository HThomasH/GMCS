"""Load a decentralized experiment and plug its match callbacks into Stage 11."""

import json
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
from gmcs.erl.opponents import Stream, fixed_pool, held_out
from gmcs.game_rules import PIVOT_REVISIONS
from gmcs.individual.encoding import LEGACY_SCHEMA, PIVOT_SCHEMA
from gmcs.individual.matches import Scenario, references, tactical_references
from gmcs.individual.policy import Architecture, Roster
from gmcs.individual.training import advance, evaluate, initial
from gmcs.provenance import archive_source, environment
from gmcs.terrain import TerrainMap
from gmcs.yaml_io import load_yaml

WARM_FORMAT = "gmcs-action-imitation-v1"


@dataclass(frozen=True)
class Experiment:
    settings: Settings
    architecture: Architecture
    scenario: Scenario
    inputs: dict[str, Path]
    version: int = 1
    opponent_schedule: str | None = None
    # Names of frozen trained rosters. Their checkpoints are listed in inputs.
    trained_opponents: tuple[str, ...] = ()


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
        or data["version"] not in (1, 2, 3, 4, 5, 6, 8, 9)
    ):
        raise ValueError("Expected individual experiment version from 1 to 6, 8 or 9")
    version = data["version"]
    fields = {
        "version", "game_config", "unit_config", "max_steps", "goal_hidden",
        "train_goals", "train_execution", "train_types", "erl",
    }
    if version >= 2:
        fields.add("training_map")
    if version >= 3:
        fields.update(("game_revision", "policy_schema", "opponent_schedule"))
    if version >= 4:
        fields.add("execution_mode")
    if version >= 5:
        fields.add("rule_exploration")
    if version in (6, 8):
        fields.add("maneuver_ticks")
    if version == 9:
        fields.add("command")
    if version >= 8:
        fields.update(("trained_opponents", "base_policy", "simulator"))
    optional = {"opponent_schedule"} if version == 2 else set()
    if fields - set(data) or set(data) - fields - optional:
        raise ValueError(f"Expected individual experiment fields {sorted(fields)}")
    if version == 4 and (data["execution_mode"] != "goal_free" or data["train_goals"] is not False):
        raise ValueError("Version 4 requires goal_free execution and train_goals: false")
    if version >= 5:
        mode = {5: "rule_residual", 9: "command"}.get(version, "tactical_maneuvers")
        if data["execution_mode"] != mode or data["train_goals"] is not False:
            raise ValueError(
                f"Version {version} requires {mode} execution and train_goals: false")
    opponent_schedule = data.get("opponent_schedule")
    if version == 2 and "opponent_schedule" in data and opponent_schedule != "rule_mix_v1":
        raise ValueError("Expected opponent_schedule: rule_mix_v1")
    if version >= 3 and (
        type(data["game_revision"]) is not int
        or data["game_revision"] not in ((10,) if version == 3 else PIVOT_REVISIONS)
        or type(data["policy_schema"]) is not int or data["policy_schema"] != PIVOT_SCHEMA
        or opponent_schedule not in (
            {3: ("contact_mix_v1",), 4: ("contact_mix_v1", "contact_mix_v2"),
             5: ("contact_mix_v1", "contact_mix_v2", "contact_mix_v3"),
             6: ("tactical_mix_v1",), 8: ("varied_mix_v2", "varied_mix_v3"),
             9: ("varied_mix_v3",)}[version]
        )
    ):
        raise ValueError(
            "Version 3 requires game revision 10, policy schema 2 and contact_mix_v1. "
            "Later versions also accept game revision 11 and contact_mix_v2. "
            "Version 5 also accepts contact_mix_v3. Version 6 requires tactical_mix_v1 "
            "and version 8 requires varied_mix_v2 or varied_mix_v3. "
            "Version 9 requires varied_mix_v3."
        )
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
    if version >= 2:
        if not isinstance(data["training_map"], str) or not data["training_map"].strip():
            raise ValueError("training_map must be a non-empty YAML path")
        map_path = path.parent / data["training_map"]
        training_map = _training_map(map_path, game.game.rows)
        inputs["training_map.yaml"] = map_path
    trained = _trained_opponents(path, data["trained_opponents"]) if version >= 8 else {}
    inputs.update({f"opponent-{name}.pt": checkpoint for name, checkpoint in trained.items()})
    specs, composition = load_unit_setup(units_path)
    if not isinstance(data["erl"], dict):
        raise ValueError("Expected an ERL settings mapping")
    try:
        settings = Settings(seed=game.experiment.seed, **data["erl"])
    except TypeError as exc:
        raise ValueError(f"Invalid ERL settings: {exc}") from exc
    if opponent_schedule is not None:
        if {"current_weight", "history_weight", "fixed_weight"} & data["erl"].keys():
            raise ValueError(f"{opponent_schedule} does not accept explicit family weights")
        if opponent_schedule == "contact_mix_v3":
            if settings.rollout_episodes % 4 or settings.fitness_episodes != 4:
                raise ValueError("contact_mix_v3 requires rollout trials in multiples of four "
                                 "and four fitness trials")
        elif opponent_schedule == "tactical_mix_v1":
            if settings.rollout_episodes % 4:
                raise ValueError("tactical_mix_v1 requires rollout trials in multiples of four")
        elif opponent_schedule in ("varied_mix_v2", "varied_mix_v3"):
            if settings.rollout_episodes % 8:
                raise ValueError(
                    f"{opponent_schedule} requires rollout trials in multiples of eight")
        elif settings.rollout_episodes != 4 or settings.fitness_episodes != 4:
            raise ValueError(f"{opponent_schedule} requires four rollout and four fitness trials")
        if settings.history_size <= 0:
            raise ValueError(f"{opponent_schedule} requires history_size > 0")
    if version >= 3 and (settings.validation_episodes % 2 or settings.test_episodes % 2):
        raise ValueError("Revisions 10 and 11 validation and test require balanced reference pairs")
    architecture = Architecture(
        sum(composition.values()), data["goal_hidden"], settings.hidden,
        data["train_goals"], data["train_execution"], tuple(data["train_types"]),
        data.get("policy_schema", LEGACY_SCHEMA),
        data.get("execution_mode", "goal_conditioned"), data.get("rule_exploration", 0.0),
        data.get("maneuver_ticks", 0), data.get("base_policy", "tactical"),
        data.get("command", ""),
    )
    if settings.gradient_candidates and not (
        (architecture.train_execution or architecture.train_goals)
        and any(composition.get(kind) for kind in architecture.train_types)
    ):
        raise ValueError("PPO requires at least one enabled head on a deployed type")
    if version >= 8 and data["simulator"] not in ("python", "native"):
        raise ValueError("simulator must be python or native")
    return Experiment(
        settings, architecture,
        Scenario(game, specs, composition, data["max_steps"], training_map,
                 data.get("game_revision", 9), data.get("simulator") == "native"), inputs, version,
        opponent_schedule, tuple(trained),
    )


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

    It keeps its scripted base and its command. A network of another kind keeps all its settings.
    Other settings come from this profile.
    """
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    saved = checkpoint["population"][0]
    architecture = checkpoint["protocol"]["architecture"]
    spec = replace(experiment.architecture, command=architecture.get("command", ""),
                   base_policy=architecture.get("base_policy", "tactical")) if (
        architecture.get("execution_mode") == experiment.architecture.execution_mode
    ) else Architecture(**{**architecture, "train_types": tuple(architecture["train_types"])})
    roster = Roster(spec, 0, 0, experiment.scenario.specs)
    roster.load_state_dict(saved["weights"])
    if roster.fingerprint() != saved["fingerprint"]:
        raise ValueError(f"Damaged checkpoint: {path}")
    return roster.requires_grad_(False).agent


def _metadata(experiment):
    spec = experiment.architecture
    root = Path(__file__).resolve().parents[1]
    digest = sha256()
    for path in sorted((*root.rglob("*.py"), *root.rglob("*.c"))):
        digest.update(path.relative_to(root).as_posix().encode())
        digest.update(path.read_bytes())
    architecture = {**asdict(spec), "train_types": list(spec.train_types)}
    if spec.execution_mode == "goal_conditioned":
        del architecture["execution_mode"]
    if not spec.starts_from_rule:
        del architecture["rule_exploration"]
    if spec.execution_mode != "tactical_maneuvers":
        del architecture["maneuver_ticks"]
    if spec.base_policy == "tactical":
        del architecture["base_policy"]
    if not spec.command:
        del architecture["command"]
    if spec.policy_schema == LEGACY_SCHEMA:
        del architecture["policy_schema"]
    metadata = {
        "task": f"gmcs-individual-v{experiment.version}",
        "game_revision": experiment.scenario.rules_revision,
        "architecture": architecture,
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
    if experiment.version >= 8:
        metadata["simulator"] = "native" if experiment.scenario.native else "python"
    if experiment.version >= 3:
        metadata["terrain_protocol"] = "fixed_all_splits"
    return metadata


def _settings(experiment, device, seed):
    settings = experiment.settings
    return replace(settings, device=settings.device if device is None else device,
                   seed=settings.seed if seed is None else seed)


def opponents(experiment):
    """Return the fixed opponents named by the experiment: scripted, then frozen networks."""
    scenario = experiment.scenario
    if experiment.architecture.execution_mode not in ("tactical_maneuvers", "command"):
        return fixed_pool(references(scenario.rules_revision))
    return fixed_pool({
        **tactical_references(scenario.specs, experiment.architecture.base_policy),
        **{name: trained_opponent(experiment, experiment.inputs[f"opponent-{name}.pt"])
           for name in experiment.trained_opponents},
    })


def empty_roster(experiment, seed):
    """Build a roster with the right shapes before loading checkpoint weights."""
    return Roster(experiment.architecture, 0, seed, experiment.scenario.specs)


def evaluate_only(config: Path, output: Path, *, device=None, seed=None):
    """Play one untouched roster on the paired validation suite."""
    experiment = load(config)
    if experiment.version < 3:
        raise ValueError("Inference verification requires a revision 10 or 11 experiment")
    settings = _settings(experiment, device, seed)
    if settings.device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA unavailable. Use --device cpu")
    metadata = _metadata(experiment)
    fixed = opponents(experiment)
    trials = held_out(settings.seed, fixed, Stream.VALIDATION, settings.validation_episodes)
    output.mkdir(parents=True, exist_ok=False)
    for name, path in experiment.inputs.items():
        (output / name).write_bytes(path.read_bytes())
    candidate = initial(
        settings, experiment.architecture, experiment.scenario.specs,
    ).population[0]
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
        warm_start: Path | None = None):
    experiment = load(config)
    settings = _settings(experiment, device, seed)
    spec = experiment.architecture
    metadata = _metadata(experiment)
    inputs = dict(experiment.inputs)
    initializer = partial(initial, settings, spec, experiment.scenario.specs)
    if warm_start is not None:
        metadata["warm_start_sha256"] = sha256(warm_start.read_bytes()).hexdigest()
        inputs["post-imitation.pt"] = warm_start
        initializer = partial(warm_population, experiment, settings, warm_start)
    state = run_loop(
        output, settings, opponents(experiment),
        resume=resume, until=until,
        metadata=metadata, inputs=inputs,
        initial=initializer,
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
                **({"execution_mode": spec.execution_mode}
                   if spec.execution_mode != "goal_conditioned" else {}),
                **({"rule_exploration": spec.rule_exploration} if spec.starts_from_rule else {}),
                **({"maneuver_ticks": spec.maneuver_ticks} if spec.maneuver_ticks else {}),
                **({"base_policy": spec.base_policy} if spec.base_policy != "tactical" else {}),
                **({"command": spec.command} if spec.command else {}),
                "fingerprint": head.fingerprint(), "weights": head.state_dict(),
            }, temporary)
            temporary.replace(path)
    return state


def warm_population(experiment, settings, path):
    """Restore an action-only warm start before the first PPO generation."""
    if experiment.version != 4 or experiment.architecture.execution_mode != "goal_free":
        raise ValueError("Warm starts require a version 4 goal-free profile")
    protocol = torch.load(path, map_location="cpu", weights_only=True)["protocol"]
    if (protocol.get("format") != WARM_FORMAT
            or protocol.get("experiment") != _metadata(experiment)
            or protocol.get("settings") != asdict(settings)
            or protocol.get("ppo_optimizer_steps") != 0):
        raise ValueError("Incompatible post-imitation checkpoint")
    state = load_state(path, protocol, settings,
                       lambda: Roster(experiment.architecture, 0, settings.seed))
    if state.generation != 0 or state.history:
        raise ValueError("Expected a separate pre-PPO imitation checkpoint")
    return state


def restore_head(path: Path, model, component: str) -> None:
    data = torch.load(path, map_location="cpu", weights_only=True)
    if (
        type(data["format"]) is not int or data["format"] != model.policy_schema
        or data["kind"] != model.kind or data["component"] != component
        or component not in ("goal", "execution")
        or data.get("execution_mode", "goal_conditioned") != model.execution_mode
        or data.get("rule_exploration", 0.0) != model.rule_exploration
        or data.get("maneuver_ticks", 0) != model.maneuver_ticks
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
