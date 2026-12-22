"""Separate parameter storage, local goal selection and goal-conditioned execution."""

from dataclasses import dataclass
from hashlib import sha256
from random import Random

from numpy.random import Generator
from torch import nn

from gmcs.actions import Action
from gmcs.erl.model import ActorCritic
from gmcs.erl.ppo import Step
from gmcs.goals import Goal
from gmcs.individual.encoding import (
    KINDS,
    LEGACY_SCHEMA,
    PIVOT_SCHEMA,
    encode,
    execution_input,
    execution_width,
    goal_options,
    width,
)
from gmcs.policies import UnitDecisionInput, resolve_goal
from gmcs.training import Observation


@dataclass(frozen=True)
class Architecture:
    capacity: int
    goal_hidden: int
    execution_hidden: int
    train_goals: bool = True
    train_execution: bool = True
    train_types: tuple[str, ...] = KINDS
    policy_schema: int = LEGACY_SCHEMA
    execution_mode: str = "goal_conditioned"

    def __post_init__(self):
        if self.execution_mode not in ("goal_conditioned", "goal_free"):
            raise ValueError("Unknown execution mode")
        if self.execution_mode == "goal_free" and self.train_goals:
            raise ValueError("Goal-free execution requires a frozen, unused goal head")
        for size in (self.capacity, self.goal_hidden, self.execution_hidden):
            if type(size) is not int or size < 1:
                raise ValueError("Policy dimensions must be positive integers")
        if type(self.train_goals) is not bool or type(self.train_execution) is not bool:
            raise ValueError("Training switches must be boolean")
        if type(self.policy_schema) is not int or self.policy_schema not in (
            LEGACY_SCHEMA, PIVOT_SCHEMA,
        ):
            raise ValueError("Unknown observation/action schema")
        if not set(self.train_types) <= set(KINDS) or len(set(self.train_types)) != len(
            self.train_types
        ):
            raise ValueError("Expected distinct unit types")


class UnitModel(nn.Module):
    """One type's independent heads. No reports or per-unit state live here."""

    def __init__(self, spec: Architecture, kind: str, rng: Random, frozen: Random):
        super().__init__()
        self.kind = kind
        self.capacity = spec.capacity
        self.policy_schema = spec.policy_schema
        self.execution_mode = spec.execution_mode
        inputs = width(spec.capacity, self.policy_schema)
        for name, enabled, inputs, outputs, hidden in (
            ("goal", spec.train_goals, inputs, 11 + spec.capacity, spec.goal_hidden),
            ("execution", spec.train_execution, inputs + 3,
             execution_width(spec.capacity, self.policy_schema), spec.execution_hidden),
        ):
            train = enabled and kind in spec.train_types
            seed, shared_seed = rng.getrandbits(63), frozen.getrandbits(63)
            head = ActorCritic(inputs, outputs, hidden, seed if train else shared_seed)
            self.add_module(name, head.requires_grad_(train))


class Roster(nn.Module):
    """ERL selects a set of type models together. Each unit receives only its own model."""

    def __init__(self, spec: Architecture, seed: int, frozen_seed: int):
        super().__init__()
        rng, frozen = Random(seed), Random(frozen_seed)
        self.policy_schema = spec.policy_schema
        self.execution_mode = spec.execution_mode
        self.types = nn.ModuleDict({kind: UnitModel(spec, kind, rng, frozen) for kind in KINDS})

    def fingerprint(self) -> str:
        digest = sha256()
        for model in self.types.values():
            for head in (model.goal, model.execution):
                digest.update(head.fingerprint().encode())
        return digest.hexdigest()

    def agent(self, kind: str, unit_id: int) -> "Agent":
        return Agent(self.types[kind], unit_id)


def sample(model: ActorCritic, obs: Observation, rng: Generator) -> Step:
    index, log_prob, value = model.act(obs, rng)
    if not 0 <= index < len(obs.mask) or not obs.mask[index]:
        raise ValueError("Policy selected a masked choice")
    return Step(obs, index, log_prob, value, 0.0)


class Agent:
    """One unit for one episode. Sighting memory belongs to its session projector."""

    def __init__(self, model: UnitModel, unit_id: int):
        self.model = model
        self.unit_id = unit_id
        self.last: dict[str, Step] = {}

    def select_goal(self, inputs: UnitDecisionInput, rng: Generator) -> Goal:
        options = goal_options(inputs, self.model.capacity)
        obs = Observation(
            encode(inputs, self.model.capacity, self.model.policy_schema),
            tuple(g is not None for g in options),
        )
        step = sample(self.model.goal, obs, rng)
        self.last["goal"] = step
        return options[step.action]

    def execute(self, decision: UnitDecisionInput, rng: Generator) -> Action:
        obs, options = execution_input(
            decision, self.model.capacity, self.model.policy_schema,
            goal_free=self.model.execution_mode == "goal_free",
        )
        step = sample(self.model.execution, obs, rng)
        self.last["execution"] = step
        action = options[step.action]
        if action is None or not decision.mask.allows(action):
            raise ValueError("Execution violated the effective action mask")
        return action

    def decide(self, inputs: UnitDecisionInput, rng: Generator, *, autonomous: bool) -> Action:
        own = inputs.report.own_unit
        if own.unit_id != self.unit_id or own.unit_type != self.model.kind:
            raise ValueError("Agent is bound to another unit")
        self.last.clear()
        if self.model.execution_mode == "goal_free":
            if not autonomous or inputs.report.goal is not None:
                raise ValueError("Goal-free policies do not accept external goal conditioning")
            decision = inputs
        else:
            decision = resolve_goal(inputs, self.select_goal, rng, autonomous=autonomous)
        return self.execute(decision, rng)
