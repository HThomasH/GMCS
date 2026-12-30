"""Collect isolated episodes under one fixed policy version."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from math import isfinite

import numpy as np

from gmcs.erl.model import ActorCritic
from gmcs.erl.ppo import Step, Trajectory
from gmcs.training import Observation, Task

# A policy sees only its own observation and the random stream it is given.
Policy = Callable[[Observation, np.random.Generator], int]
SPLITS = ("train", "validation", "test")


@dataclass(frozen=True, slots=True)
class Trial:
    seed: int
    opponent: str


@dataclass(frozen=True, slots=True)
class Result:
    fitness: float
    steps: int
    trajectory: Trajectory | None


def _action_for(action: int, observation: Observation) -> int:
    if (
        isinstance(action, (bool, np.bool_))
        or not isinstance(action, (int, np.integer))
        or not 0 <= action < len(observation.mask)
        or not observation.mask[action]
    ):
        raise ValueError("Policy must select an action enabled by its observation mask")
    return int(action)


def collect(
    task: Task,
    model: ActorCritic,
    version: str,
    split: str,
    trials: Sequence[Trial],
    opponents: Mapping[str, Policy],
    *,
    workers: int = 1,
    training: bool = False,
) -> tuple[Result, ...]:
    """Run trials in input order with per-trial environments and policy streams.

    The model stays read-only throughout collection. Opponents must use only
    their current observation and the supplied random stream to make decisions.
    """
    if split not in SPLITS:
        raise ValueError(f"Unknown split: {split!r}")
    if training and split != "train":
        raise ValueError("Training trajectories require the train split")
    if type(workers) is not int or workers < 1:
        raise ValueError("workers must be a positive integer")

    jobs = []
    for trial in trials:
        if type(trial.seed) is not int or trial.seed < 0:
            raise ValueError("Trial seed must be a nonnegative integer")
        if trial.opponent not in opponents:
            raise ValueError(f"Unknown opponent: {trial.opponent!r}")
        jobs.append((trial.seed, opponents[trial.opponent]))

    fingerprint = model.fingerprint() if training else ""

    def run(job: tuple[int, Policy]) -> Result:
        seed, opponent = job
        episode = task.make(split, seed)
        candidate_rng, opponent_rng = (
            np.random.Generator(np.random.PCG64(np.random.SeedSequence(seed, spawn_key=(role,))))
            for role in (1, 2)
        )
        steps = 0
        records: list[Step] = []
        while not episode.done:
            observation = episode.observe(0)
            opponent_observation = episode.observe(1)
            if training:
                action, log_prob, value = model.act(observation, candidate_rng)
            else:
                action = model.choose(observation, candidate_rng)
            action = _action_for(action, observation)
            reply = _action_for(opponent(opponent_observation, opponent_rng), opponent_observation)
            reward = float(episode.step(action, reply))
            if not isfinite(reward):
                raise ValueError("Episode reward must be finite")
            if training:
                records.append(Step(observation, action, log_prob, value, reward))
            steps += 1

        fitness = float(episode.fitness)
        if not isfinite(fitness):
            raise ValueError("Episode fitness must be finite")
        trajectory = Trajectory(version, fingerprint, split, tuple(records)) if training else None
        return Result(fitness, steps, trajectory)

    if workers == 1 or len(jobs) < 2:
        return tuple(map(run, jobs))
    with ThreadPoolExecutor(max_workers=min(workers, len(jobs))) as executor:
        return tuple(executor.map(run, jobs))
