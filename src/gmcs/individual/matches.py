"""Play the matches of a roster with the simulator and collect its training experience."""

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from functools import cached_property
from hashlib import sha256
from math import fsum, isclose

import numpy as np
import torch

from gmcs.config import Config
from gmcs.erl.collection import SPLITS
from gmcs.erl.ppo import ArrayTrajectory
from gmcs.individual.policy import LISTS
from gmcs.initialization import initialize_game
from gmcs.simulator import ACTIONS, Brain, Choices, Recorder, World, shape
from gmcs.terrain import Cell, TerrainMap
from gmcs.units import UnitSpec, UnitState, UnitType

# An opponent gives the brain of each unit type.
Opponent = Callable[[UnitType], Brain]


def references(base_policy: str) -> dict[str, Opponent]:
    """The scripted opponents. The policy the networks start from is one of them."""
    return {name: lambda kind, name=name: Brain(name)
            for name in dict.fromkeys((base_policy, "pursuit", "tactical"))}


@dataclass(frozen=True)
class Scenario:
    config: Config
    specs: dict[UnitType, UnitSpec]
    composition: dict[UnitType, int]
    max_steps: int
    terrain: TerrainMap
    # Where the groups of team 0 start, or none for one group at the start of the map.
    groups: tuple[Cell, ...] = ()

    @cached_property
    def layout(self) -> str:
        return sha256(self.terrain.cells.tobytes()).hexdigest()

    @cached_property
    def units(self) -> tuple[UnitState, ...]:
        """The starting positions of both teams."""
        return initialize_game(self.terrain, self.specs, self.composition,
                               groups=self.groups or None).units

    @cached_property
    def recorders(self) -> tuple[list[Recorder], list[Recorder]]:
        """Free recorders of each side."""
        return [], []

    @cached_property
    def world(self) -> World:
        return World(self.terrain, self.specs, time_step=self.config.game.time_step,
                     max_steps=self.max_steps, capacity=sum(self.composition.values()))


@dataclass(frozen=True)
class Match:
    opponent: str
    side: int
    map_seed: int | None
    layout: str
    score: float
    rewards: tuple[float, ...]
    actions: dict[str, int]
    trajectories: dict[tuple[str, str, int], ArrayTrajectory]
    metrics: dict
    # The choices of networks with lists, by unit type.
    choices: dict[str, Choices] = field(default_factory=dict)


def _metrics(result) -> dict:
    """Contacts of the candidate's units, and what they made of them."""
    def tick(value):
        return None if value < 0 else value

    episodes = result.episodes
    return {
        "first_contact_tick": tick(result.first_contact),
        "first_attack_tick": tick(result.first_attack),
        "first_hit_tick": tick(result.first_hit), "contact_episodes": episodes,
        "first_legal_attack_tick": tick(result.first_legal),
        "episodes_with_attack": result.attacked, "episodes_with_hit": result.hit,
        "contact_attack_conversion": result.attacked / episodes if episodes else None,
        "contact_hit_conversion": result.hit / episodes if episodes else None,
    }


def _verify(candidate, matches):
    """Recompute the recorded choices with PyTorch to catch any drift in the simulator."""
    for kind, model in candidate.model.types.items():
        for choices in [m.choices[kind] for m in matches if kind in m.choices][:4]:
            few = choices.first(256)
            with torch.no_grad():
                logits, expected = model.execution(few)
            chosen = logits.gather(1, torch.from_numpy(few.action).long()[:, None]).squeeze(1)
            _agree(chosen, torch.from_numpy(few.log_prob), expected,
                   torch.from_numpy(few.value))
        batch = [t for m in matches for (k, _, _), t in m.trajectories.items() if k == kind]
        if not batch:
            continue
        device = model.execution.encoder.weight.device
        features, masks, actions, log_probs, values = (
            torch.from_numpy(np.concatenate([getattr(t, name) for t in batch])).to(device)
            for name in ("features", "masks", "actions", "log_probs", "values"))
        with torch.no_grad():
            logits, expected = model.execution(features, masks.bool())
        chosen = logits.log_softmax(-1).gather(1, actions.long()[:, None]).squeeze(1)
        _agree(chosen, log_probs, expected, values)


def _agree(chosen, log_probs, expected, values):
    if (chosen - log_probs).abs().max() > 1e-4 or (expected - values).abs().max() > 1e-4:
        raise RuntimeError("The simulator disagrees with PyTorch")


def collect(scenario, candidate, split, trials, pool, workers, *, training=False):
    """Play both sides of each trial. Training also records every choice of the networks."""
    if split not in SPLITS or (training and split != "train"):
        raise ValueError("Only training matches can produce experience")
    world, units, spec = scenario.world, scenario.units, candidate.model.spec
    lists = spec.policy_schema == LISTS
    record = shape(spec.execution_mode, spec.capacity) if training and not lists else None
    fingerprints = {
        kind: model.execution.fingerprint() for kind, model in candidate.model.types.items()
        if model.trained
    } if training else {}
    # Copy the weights of each network once. Matches only read them.
    kinds = {unit.unit_type for unit in units}
    own = {kind: candidate.model.brain(kind) for kind in kinds}
    others = {name: {kind: pool[name](kind) for kind in kinds}
              for name in {trial.opponent for trial in trials}}

    recorders = scenario.recorders

    def run(job):
        trial, side = job
        brains = [(own if unit.team_id == side else others[trial.opponent])[unit.unit_type]
                  for unit in units]
        # Matches reuse the recorders, whose memory is large.
        recorder = None
        if training and lists:
            recorder = recorders[side].pop() if recorders[side] else Recorder(world, units, side)
            recorder.clear()
        result, rewards, arrays = world.play(units, brains, trial.seed, side, record=record,
                                             recorder=recorder)
        choices = {}
        if recorder is not None:
            choices = {kind.value: made for kind, made in recorder.choices().items()
                       if kind.value in fingerprints}
            recorders[side].append(recorder)
        if not isclose(fsum(rewards), result.score, abs_tol=1e-12):
            raise RuntimeError("Score and accumulated team reward disagree")
        trajectories = {}
        for unit in units:
            kind, i = unit.unit_type.value, unit.unit_id
            if lists or unit.team_id != side or kind not in fingerprints:
                continue
            rows = slice(i * world.max_steps, i * world.max_steps + result.samples[i])
            trajectories[kind, "execution", i] = ArrayTrajectory(
                f"{candidate.version}/{kind}/execution", fingerprints[kind], split,
                np.concatenate((arrays["x"][rows], arrays["prior"][rows]), axis=1),
                *(arrays[name][rows].copy()
                  for name in ("legal", "action", "log_prob", "value", "reward")),
                rewards[result.lived[i]:],
            )
        actions = {kind.value: n for kind, n in zip(ACTIONS, result.kinds) if n}
        return Match(trial.opponent, side, None, scenario.layout, result.score, rewards,
                     actions, trajectories, _metrics(result), choices)

    jobs = [(trial, side) for trial in trials for side in (0, 1)]
    if workers == 1:
        matches = tuple(map(run, jobs))
    else:
        with ThreadPoolExecutor(max_workers=min(len(jobs), workers)) as executor:
            matches = tuple(executor.map(run, jobs))
    if training:
        _verify(candidate, matches)
    return matches
