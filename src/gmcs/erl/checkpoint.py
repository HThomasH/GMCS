"""Portable generation boundaries. No experience or live Python objects are persisted."""

from dataclasses import dataclass
from math import isfinite
from pathlib import Path

import torch

from gmcs.erl.config import Settings
from gmcs.erl.model import ActorCritic
from gmcs.erl.population import Candidate
from gmcs.training import Task


@dataclass(frozen=True)
class State:
    generation: int
    population: tuple[Candidate, ...]
    history: tuple[Candidate, ...] = ()
    elapsed: float = 0.0


def _pack(candidate: Candidate) -> dict:
    return {
        "version": candidate.version,
        "fingerprint": candidate.model.fingerprint(),
        "weights": candidate.model.state_dict(),
    }


def save(path: Path, state: State, protocol: dict) -> None:
    temporary = path.with_suffix(".tmp")
    torch.save({
        "protocol": protocol,
        "generation": state.generation,
        "elapsed": state.elapsed,
        "population": [_pack(item) for item in state.population],
        "history": [_pack(item) for item in state.history],
    }, temporary)
    temporary.replace(path)


def restore(path: Path, protocol: dict, settings: Settings, task: Task) -> State:
    return load_state(
        path, protocol, settings,
        lambda: ActorCritic(task.inputs, task.actions, settings.hidden, 0),
    )


def load_state(path, protocol, settings, factory) -> State:
    """Reconstruct each policy from a trusted factory before loading tensor weights."""
    data = torch.load(path, map_location="cpu", weights_only=True)
    if data["protocol"] != protocol:
        raise ValueError("Checkpoint belongs to another experiment")
    generation = data["generation"]
    if (
        type(generation) is not int or not 0 <= generation <= settings.generations
        or not isfinite(data["elapsed"]) or data["elapsed"] < 0
        or len(data["population"]) != settings.population_size
        or len(data["history"]) > settings.history_size
    ):
        raise ValueError("Invalid checkpoint generation or population")

    def unpack(group: list[dict]) -> tuple[Candidate, ...]:
        items = []
        seen = set()
        for record in group:
            version = record["version"]
            if not isinstance(version, str) or not version or version in seen:
                raise ValueError("Invalid checkpoint policy version")
            seen.add(version)
            model = factory()
            model.load_state_dict(record["weights"])
            if model.fingerprint() != record["fingerprint"]:
                raise ValueError("Checkpoint parameter fingerprint mismatch")
            items.append(Candidate(version, model.to(settings.device)))
        return tuple(items)

    return State(generation, unpack(data["population"]), unpack(data["history"]), data["elapsed"])
