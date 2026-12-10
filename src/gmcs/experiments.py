"""Construct paired trial assignments without running a simulation."""

from collections.abc import Iterator
from dataclasses import dataclass

from numpy.random import SeedSequence

from gmcs.config import Config, Mode

# These stream IDs are part of the reproducibility contract for plan version 1.
_SCENARIO = 0
_POLICY = {Mode.DECENTRALIZED: 1, Mode.CENTRALIZED: 2, Mode.HIERARCHICAL: 3}


@dataclass(frozen=True, slots=True)
class Trial:
    """One planned execution condition and its independently usable PCG64 seeds."""

    replicate: int
    mode: Mode
    scenario_seed: int
    policy_seed: int


def _seed(root: int, replicate: int, stream: int) -> int:
    sequence = SeedSequence(root, spawn_key=(stream, replicate))
    # Explicit word order keeps the exported 64-bit integer independent of byte order.
    low, high = sequence.generate_state(2)
    return int(low) | (int(high) << 32)


def plan_trials(config: Config) -> Iterator[Trial]:
    """Yield zero-based replicates, crossing each one with every requested mode."""
    experiment = config.experiment
    for replicate in range(experiment.replicates):
        scenario = _seed(experiment.seed, replicate, _SCENARIO)
        for mode in experiment.modes:
            yield Trial(replicate, mode, scenario, _seed(experiment.seed, replicate, _POLICY[mode]))
