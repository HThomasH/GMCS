"""Trusted collector. Only GameSession invokes policies, with each actor's own view."""

from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from hashlib import sha256
from math import fsum, isclose

import numpy as np

from gmcs.config import Config
from gmcs.erl.collection import SPLITS, Trial
from gmcs.erl.population import Candidate
from gmcs.erl.ppo import Trajectory
from gmcs.individual.policy import Agent
from gmcs.initialization import initialize_game
from gmcs.reference_policies import random_legal_policies, rule_based_policies, stationary_policies
from gmcs.rewards import ScoreDeltaReward
from gmcs.scoring import EpisodeScoring
from gmcs.session import GameSession
from gmcs.terrain import TerrainMap
from gmcs.terrain_generation import generate_map
from gmcs.units import Lifecycle, UnitSpec, UnitType


def references():
    return {
        "random": lambda kind, uid: random_legal_policies(),
        "rule": lambda kind, uid: rule_based_policies(),
        "stationary": lambda kind, uid: stationary_policies(),
    }


@dataclass(frozen=True)
class Scenario:
    config: Config
    specs: dict[UnitType, UnitSpec]
    composition: dict[UnitType, int]
    max_steps: int
    training_map: TerrainMap | None = None

    def terrain_for(self, seed: int, split: str):
        """Partition by realized cell layout, since different seeds can generate the same map."""
        buckets = {"train": {0, 1, 2}, "validation": {3}, "test": {4}}[split]
        fixed_digest = (
            sha256(self.training_map.cells.tobytes()).hexdigest()
            if self.training_map is not None else None
        )
        if split == "train" and self.training_map is not None:
            # Trial seeds still drive opponents and dynamics, but never generate this map.
            return self.training_map, None, fixed_digest
        for attempt in range(128):
            map_seed = seed
            if attempt:
                stream = np.random.SeedSequence(seed, spawn_key=(0, attempt))
                map_seed = int(stream.generate_state(1, dtype=np.uint64)[0])
            terrain = generate_map(map_seed, self.config.game.terrain)
            digest = sha256(terrain.cells.tobytes()).hexdigest()
            if digest != fixed_digest and int(digest, 16) % 5 in buckets:
                return terrain, map_seed, digest
        raise ValueError(f"No {split} layout found in 128 attempts. Check terrain diversity")

    def initial(self, seed: int):
        terrain, _, _ = self.terrain_for(seed, "train")
        return initialize_game(terrain, self.specs, self.composition)


@dataclass(frozen=True)
class Match:
    opponent: str
    side: int
    map_seed: int | None
    layout: str
    score: float
    rewards: tuple[float, ...]
    actions: dict[str, int]
    trajectories: dict[tuple[str, str, int], Trajectory]


def play(
    scenario: Scenario, candidate: Candidate, split: str, trial: Trial, opponent, side: int,
    *, training: bool = False,
) -> Match:
    if split not in SPLITS or (training and split != "train"):
        raise ValueError("Only training matches can produce experience")
    terrain, map_seed, layout = scenario.terrain_for(trial.seed, split)
    state = initialize_game(terrain, scenario.specs, scenario.composition)
    scoring = EpisodeScoring.from_initial_state(state)
    initial_score = scoring.scores(state)[side]
    reward = ScoreDeltaReward(scoring)
    session = GameSession(
        state, seed=trial.seed, time_step=scenario.config.game.time_step,
        max_steps=scenario.max_steps,
    )
    agents: dict[int, Agent] = {}
    policies, streams = {}, {}
    samples = defaultdict(list)
    fingerprints = {}
    counts = Counter()
    rewards = []
    slots = Counter()
    for unit in state.units:
        uid, kind = unit.unit_id, unit.unit_type.value
        own = unit.team_id == side
        if own:
            agents[uid] = candidate.model.agent(kind, uid)
            policies[uid] = agents[uid]
        else:
            policies[uid] = opponent(kind, uid)
        slot = slots[unit.team_id]
        slots[unit.team_id] += 1
        seed = np.random.SeedSequence(trial.seed, spawn_key=(1 if own else 2, slot))
        streams[uid] = np.random.Generator(np.random.PCG64(seed))
    if training:
        for kind, model in candidate.model.types.items():
            for name, head in model.named_children():
                if next(head.parameters()).requires_grad:
                    fingerprints[kind, name] = head.fingerprint()

    while session.outcome is None:
        actions = {}
        for unit in state.units:
            if unit.lifecycle != Lifecycle.ACTIVE:
                continue
            uid = unit.unit_id
            actions[uid] = session.decide_unit_action(
                uid, {unit.unit_type: policies[uid]}, streams[uid],
            )
            if uid in agents:
                counts[actions[uid].kind.value] += 1
        successor = session.step(actions).state
        delta = reward(state, actions, successor)[side]
        rewards.append(delta)
        if training:
            for uid, agent in agents.items():
                if uid in actions:
                    for name, step in agent.last.items():
                        kind = agent.model.kind
                        if (kind, name) in fingerprints:
                            samples[kind, name, uid].append(replace(step, reward=delta))
        state = successor

    score = scoring.scores(state)[side]
    if not isclose(fsum(rewards), score - initial_score, abs_tol=1e-12):
        raise RuntimeError("Score and accumulated team reward disagree")
    trajectories = {}
    for (kind, name, uid), steps in samples.items():
        trajectories[kind, name, uid] = Trajectory(
            f"{candidate.version}/{kind}/{name}", fingerprints[kind, name], split,
            tuple(steps), tuple(rewards[len(steps):]),
        )
    return Match(
        trial.opponent, side, map_seed, layout, score, tuple(rewards), dict(counts), trajectories,
    )


def collect(scenario, candidate, split, trials, pool, workers, *, training=False):
    """Run both sides of each fixture. One environment and one agent set per match."""
    def run(job):
        trial, side = job
        return play(
            scenario, candidate, split, trial, pool[trial.opponent], side, training=training,
        )

    jobs = [(trial, side) for trial in trials for side in (0, 1)]
    if workers == 1:
        return tuple(map(run, jobs))
    with ThreadPoolExecutor(max_workers=min(len(jobs), workers)) as executor:
        return tuple(executor.map(run, jobs))
