"""Load and validate versioned experiment configuration files."""

from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

import yaml


class Mode(StrEnum):
    DECENTRALIZED = "decentralized"
    CENTRALIZED = "centralized"
    HIERARCHICAL = "hierarchical"


@dataclass(frozen=True)
class GameConfig:
    rows: int
    columns: int


@dataclass(frozen=True)
class ExperimentConfig:
    seed: int
    replicates: int
    modes: tuple[Mode, ...]


@dataclass(frozen=True)
class Config:
    game: GameConfig
    experiment: ExperimentConfig


class _UniqueKeyLoader(yaml.SafeLoader):
    """Safe YAML loader that rejects duplicate mapping keys."""


def _construct_mapping(loader: _UniqueKeyLoader, node: yaml.MappingNode) -> dict:
    mapping: dict = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=True)
        try:
            if key in mapping:
                raise ValueError(f"Duplicate configuration key: {key!r}")
            mapping[key] = loader.construct_object(value_node, deep=True)
        except TypeError as exc:
            raise ValueError("Configuration keys must be scalar values") from exc
    return mapping


_UniqueKeyLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _construct_mapping)


def _mapping(value: Any, name: str, keys: set[str]) -> dict:
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be a mapping")
    missing = keys - value.keys()
    unknown = value.keys() - keys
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


def load_config(path: str | Path) -> Config:
    """Read a version-1 YAML file and return its immutable configuration.

    File-system errors propagate; malformed YAML or invalid configuration raises
    ValueError with a description suitable for a user.
    """
    try:
        with open(path, encoding="utf-8") as file:
            data = yaml.load(file, Loader=_UniqueKeyLoader)
    except yaml.YAMLError as exc:
        raise ValueError(f"Invalid YAML: {exc}") from exc

    root = _mapping(data, "configuration", {"version", "game", "experiment"})
    if type(root["version"]) is not int or root["version"] != 1:
        raise ValueError("version must be the integer 1")
    game = _mapping(root["game"], "game", {"rows", "columns"})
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
        game=GameConfig(
            rows=_integer(game["rows"], "game.rows", 1),
            columns=_integer(game["columns"], "game.columns", 1),
        ),
        experiment=ExperimentConfig(
            seed=_integer(experiment["seed"], "experiment.seed", 0, 2**64 - 1),
            replicates=_integer(experiment["replicates"], "experiment.replicates", 1),
            modes=parsed_modes,
        ),
    )
