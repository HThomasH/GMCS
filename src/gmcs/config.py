"""Load and validate the versioned foundation experiment configuration."""

from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

import yaml


class DecisionMode(StrEnum):
    """Execution architectures to compare; no policy implementation is implied."""

    DECENTRALIZED = "decentralized"
    CENTRALIZED = "centralized"
    HIERARCHICAL = "hierarchical"


@dataclass(frozen=True, slots=True)
class ExperimentConfig:
    """Validated version-1 configuration (gameplay is not yet specified)."""

    seed: int
    decision_mode: DecisionMode
    schema_version: int = 1

    def __post_init__(self) -> None:
        if type(self.schema_version) is not int or self.schema_version != 1:
            raise ValueError("schema_version must be the integer 1")
        if type(self.seed) is not int or not 0 <= self.seed < 2**64:
            raise ValueError("seed must be an integer in [0, 2**64)")
        if not isinstance(self.decision_mode, DecisionMode):
            raise ValueError("decision_mode must be a DecisionMode")


class _UniqueKeyLoader(yaml.SafeLoader):
    """Safe YAML loader that rejects ambiguous duplicate mapping keys."""

    def construct_mapping(self, node: yaml.MappingNode, deep: bool = False) -> dict:
        keys = set()
        for key_node, _ in node.value:
            key = self.construct_object(key_node, deep=deep)
            if not isinstance(key, str):
                raise ValueError("configuration mapping keys must be strings")
            if key in keys:
                raise ValueError(f"duplicate configuration key: {key}")
            keys.add(key)
        return super().construct_mapping(node, deep=deep)


def _require_keys(value: Any, expected: set[str], context: str) -> dict:
    if not isinstance(value, dict) or set(value) != expected:
        raise ValueError(f"{context} must contain exactly: {', '.join(sorted(expected))}")
    return value


def load_config(path: str | Path) -> ExperimentConfig:
    """Load a UTF-8 YAML file; reject unknown, missing or invalid parameters."""
    with Path(path).open(encoding="utf-8") as stream:
        try:
            raw = yaml.load(stream, Loader=_UniqueKeyLoader)
        except yaml.YAMLError as exc:
            raise ValueError(f"invalid YAML configuration: {path}") from exc

    root = _require_keys(raw, {"schema_version", "experiment", "gameplay"}, "root")
    exp = _require_keys(root["experiment"], {"seed", "decision_mode"}, "experiment")
    _require_keys(root["gameplay"], set(), "gameplay (not yet specified)")
    return ExperimentConfig(
        seed=exp["seed"],
        decision_mode=DecisionMode(exp["decision_mode"]),
        schema_version=root["schema_version"],
    )
