"""Networks of a team: one independent set of parameters per unit type."""

from dataclasses import dataclass
from hashlib import sha256
from random import Random

import numpy as np
from torch import Tensor, nn

from gmcs.erl.model import ActorCritic
from gmcs.simulator import Brain, shape
from gmcs.units import UnitType

KINDS = tuple(kind.value for kind in UnitType)
# Numbers the inputs and actions of a network. Checkpoints and profiles record it.
POLICY_SCHEMA = 2


@dataclass(frozen=True)
class Architecture:
    capacity: int
    goal_hidden: int
    execution_hidden: int
    # The goal head is a frozen leftover of the first experiments. It never plays, but the
    # fingerprint of every checkpoint covers it.
    train_goals: bool = False
    train_execution: bool = True
    train_types: tuple[str, ...] = KINDS
    policy_schema: int = POLICY_SCHEMA
    execution_mode: str = "command"
    # Probability the initial policy spreads over every legal choice around its rule.
    rule_exploration: float = 0.05
    # Longest time a tactical_maneuvers choice lasts.
    maneuver_ticks: int = 0
    # Scripted policy the networks follow at first.
    base_policy: str = "tactical"
    # Units one command network decides for: its whole team (centralized) or one
    # (independent).
    command: str = ""

    def __post_init__(self):
        if self.execution_mode not in ("tactical_maneuvers", "command"):
            raise ValueError("execution_mode must be tactical_maneuvers or command")
        if self.train_goals is not False or type(self.train_execution) is not bool:
            raise ValueError("train_goals must be false and train_execution a boolean")
        if type(self.policy_schema) is not int or self.policy_schema != POLICY_SCHEMA:
            raise ValueError(f"policy_schema must be {POLICY_SCHEMA}")
        if type(self.rule_exploration) not in (int, float) or not 0 < self.rule_exploration < 1:
            raise ValueError("rule_exploration must be in (0, 1)")
        if type(self.maneuver_ticks) is not int or (
            (self.maneuver_ticks > 0) != (self.execution_mode == "tactical_maneuvers")
        ):
            raise ValueError("maneuver_ticks must be positive and requires tactical_maneuvers")
        if self.base_policy not in ("tactical", "squad"):
            raise ValueError("base_policy must be tactical or squad")
        if self.command not in (
            ("centralized", "independent") if self.execution_mode == "command" else ("",)
        ):
            raise ValueError("command must be centralized or independent and requires "
                             "command execution")
        for size in (self.capacity, self.goal_hidden, self.execution_hidden):
            if type(size) is not int or size < 1:
                raise ValueError("Policy dimensions must be positive integers")
        if not set(self.train_types) <= set(KINDS) or len(set(self.train_types)) != len(
            self.train_types
        ):
            raise ValueError("Expected distinct unit types")


class ResidualActorCritic(ActorCritic):
    """Learn corrections to prior logits appended to each observation.

    Zero output layers make the initial policy equal to the prior and the
    initial value estimate zero. The encoder keeps its seeded weights.
    """

    def __init__(self, inputs: int, actions: int, hidden: int, seed: int) -> None:
        super().__init__(inputs, actions, hidden, seed)
        nn.init.zeros_(self.actor.weight)
        nn.init.zeros_(self.critic.weight)

    def forward(self, features: Tensor, mask: Tensor) -> tuple[Tensor, Tensor]:
        inputs = self.encoder.in_features
        if features.shape[-1] != inputs + self.actor.out_features:
            raise ValueError("Expected an observation followed by one prior logit per action")
        corrections, values = super().forward(features[..., :inputs], mask)
        return corrections + features[..., inputs:], values


class UnitModel(nn.Module):
    """One unit type's parameters. No observation or per-unit state lives here."""

    def __init__(self, spec: Architecture, kind: str, rng: Random, frozen: Random):
        super().__init__()
        self.kind = kind
        self.spec = spec
        for name, build, inputs, outputs, hidden in (
            ("goal", ActorCritic, 75 + 10 * spec.capacity, 11 + spec.capacity, spec.goal_hidden),
            ("execution", ResidualActorCritic, *shape(spec.execution_mode, spec.capacity),
             spec.execution_hidden),
        ):
            train = name == "execution" and spec.train_execution and kind in spec.train_types
            seed, shared_seed = rng.getrandbits(63), frozen.getrandbits(63)
            head = build(inputs, outputs, hidden, seed if train else shared_seed)
            self.add_module(name, head.requires_grad_(train))


class Roster(nn.Module):
    """The networks of a team, trained and selected together."""

    def __init__(self, spec: Architecture, seed: int, frozen_seed: int):
        super().__init__()
        rng, frozen = Random(seed), Random(frozen_seed)
        self.spec = spec
        self.types = nn.ModuleDict({kind: UnitModel(spec, kind, rng, frozen) for kind in KINDS})

    def fingerprint(self) -> str:
        digest = sha256()
        for model in self.types.values():
            for head in (model.goal, model.execution):
                digest.update(head.fingerprint().encode())
        return digest.hexdigest()

    def brain(self, kind: UnitType) -> Brain:
        """Copy one type's current weights for the simulator."""
        spec, head = self.spec, self.types[UnitType(kind).value].execution
        weights = (head.encoder.weight.T, head.encoder.bias, head.actor.weight, head.actor.bias,
                   head.critic.weight, head.critic.bias)
        return Brain(
            spec.command or spec.execution_mode, spec.base_policy, spec.execution_mode,
            tuple(w.detach().cpu().contiguous().numpy().astype(np.float32, copy=True)
                  for w in weights),
            spec.rule_exploration, spec.maneuver_ticks,
        )
