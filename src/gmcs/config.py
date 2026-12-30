"""Load and validate versioned experiment configuration files."""

from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

from gmcs.terrain import TerrainMap
from gmcs.terrain_generation import TerrainSettings
from gmcs.timing import validate_time_step
from gmcs.units import StateValidationError, UnitSpec, UnitType, parse_specs, validate_composition
from gmcs.yaml_io import load_yaml

_DEFAULT_TIME_STEP = 0.25


class Mode(StrEnum):
    DECENTRALIZED = "decentralized"
    CENTRALIZED = "centralized"
    HIERARCHICAL = "hierarchical"


@dataclass(frozen=True)
class GameConfig:
    rows: int
    columns: int
    terrain: TerrainSettings | None = None
    time_step: float = _DEFAULT_TIME_STEP


@dataclass(frozen=True)
class ExperimentConfig:
    seed: int
    replicates: int
    modes: tuple[Mode, ...]


@dataclass(frozen=True)
class Config:
    game: GameConfig
    experiment: ExperimentConfig


def _mapping(
    value: Any, name: str, keys: set[str], *, optional: set[str] | None = None,
) -> dict:
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be a mapping")
    missing = keys - value.keys()
    unknown = value.keys() - keys - (optional or set())
    if missing:
        raise ValueError(f"{name} is missing keys: {', '.join(sorted(missing))}")
    if unknown:
        raise ValueError(f"{name} has unknown keys: {', '.join(sorted(map(str, unknown)))}")
    return value


def _integer(value: Any, name: str, minimum: int, maximum: int | None = None) -> int:
    if type(value) is not int or value < minimum or (maximum is not None and value > maximum):
        bounds = (
            f"between {minimum} and {maximum}" if maximum is not None else f"at least {minimum}"
        )
        raise ValueError(f"{name} must be an integer {bounds}")
    return value


def _game_config(value: Any, version: int) -> GameConfig:
    if version == 1:
        game = _mapping(value, "game", {"rows", "columns"})
        return GameConfig(
            rows=_integer(game["rows"], "game.rows", 1),
            columns=_integer(game["columns"], "game.columns", 1),
        )
    game = _mapping(
        value, "game", {"size", "island_fraction", "mountain_fraction"}, optional={"time_step"}
    )
    time_step = validate_time_step(game.get("time_step", _DEFAULT_TIME_STEP))
    terrain = TerrainSettings(game["size"], game["island_fraction"], game["mountain_fraction"])
    return GameConfig(rows=terrain.size, columns=terrain.size, terrain=terrain, time_step=time_step)


def load_config(path: str | Path) -> Config:
    """Read a versioned YAML file and return its immutable configuration.

    File-system errors propagate; malformed YAML or invalid configuration raises
    ValueError with a description suitable for a user.
    """
    root = _mapping(load_yaml(path), "configuration", {"version", "game", "experiment"})
    version = root["version"]
    if type(version) is not int or version not in (1, 2):
        raise ValueError("version must be the integer 1 or 2")
    experiment = _mapping(root["experiment"], "experiment", {"seed", "replicates", "modes"})
    modes = experiment["modes"]
    if not isinstance(modes, list) or not modes:
        raise ValueError("experiment.modes must be a non-empty list")
    try:
        if any(not isinstance(mode, str) for mode in modes):
            raise ValueError("mode names must be strings")
        parsed_modes = tuple(Mode(mode) for mode in modes)
    except ValueError as exc:
        raise ValueError(f"Invalid experiment.modes: {exc}") from exc
    if len(set(parsed_modes)) != len(parsed_modes):
        raise ValueError("experiment.modes must list each selected mode only once")
    return Config(
        game=_game_config(root["game"], version),
        experiment=ExperimentConfig(
            seed=_integer(experiment["seed"], "experiment.seed", 0, 2**64 - 1),
            replicates=_integer(experiment["replicates"], "experiment.replicates", 1),
            modes=parsed_modes,
        ),
    )


def load_unit_setup(path: str | Path) -> tuple[dict[UnitType, UnitSpec], dict[UnitType, int]]:
    """Load a version-1 unit catalog and the shared team composition."""
    root = _mapping(load_yaml(path), "unit setup", {"version", "specs", "composition"})
    if type(root["version"]) is not int or root["version"] != 1:
        raise StateValidationError("Unit setup version must be the integer 1")
    if not isinstance(root["composition"], dict):
        raise StateValidationError("Composition must be a mapping")
    try:
        composition = {UnitType(kind): count for kind, count in root["composition"].items()}
    except ValueError as error:
        raise StateValidationError(f"Invalid composition: {error}") from error
    validate_composition(composition)
    return parse_specs(root["specs"]), composition


def load_map(path: str | Path) -> TerrainMap:
    """Load a version-1 handcrafted map without coercing coordinates or rows."""
    data = _mapping(load_yaml(path), "map", {"version", "start", "rows"})
    if type(data["version"]) is not int or data["version"] != 1:
        raise ValueError("Expected map version 1")
    start, rows = data["start"], data["rows"]
    if (
        not isinstance(start, list) or len(start) != 2
        or any(type(index) is not int for index in start)
    ):
        raise ValueError("Map start must be a list of two integers")
    if not isinstance(rows, list):
        raise ValueError("Map rows must be a list")
    return TerrainMap.from_ascii(rows, start=tuple(start))
