"""Separate parameter storage, local goal selection and goal-conditioned execution."""

from dataclasses import dataclass
from functools import partial
from hashlib import sha256
from math import log
from random import Random

from numpy.random import Generator
from torch import Tensor, nn

from gmcs.actions import Action, ActionKind
from gmcs.contact_policy import ContactPursuitPolicy
from gmcs.erl.model import ActorCritic
from gmcs.erl.ppo import Step
from gmcs.goals import Goal
from gmcs.individual.command import Commander, command_width, order_count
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
from gmcs.individual.maneuvers import MANEUVERS, available, maneuver_action, sees_enemy
from gmcs.policies import UnitDecisionInput, resolve_goal
from gmcs.squad_policy import SquadPolicy
from gmcs.tactical_policy import TacticalPolicy
from gmcs.training import Observation

# Scripted policies a tactical_maneuvers network can start from.
BASES = {"tactical": TacticalPolicy, "squad": SquadPolicy}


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
    # Probability the initial policy spreads over every legal choice around its rule.
    rule_exploration: float = 0.0
    # Longest time a tactical_maneuvers choice lasts.
    maneuver_ticks: int = 0
    # Scripted policy a tactical_maneuvers or command network follows by default.
    base_policy: str = "tactical"
    # Units one command network decides for: its whole team (hive) or one (independent).
    command: str = ""

    def __post_init__(self):
        if self.execution_mode not in (
            "goal_conditioned", "goal_free", "rule_residual", "tactical_maneuvers", "command",
        ):
            raise ValueError("Unknown execution mode")
        if self.execution_mode != "goal_conditioned" and self.train_goals:
            raise ValueError("Goal-free execution requires a frozen, unused goal head")
        if type(self.rule_exploration) not in (int, float) or (
            not 0 < self.rule_exploration < 1 if self.starts_from_rule
            else self.rule_exploration != 0
        ):
            raise ValueError("rule_exploration must be in (0, 1) and requires a rule-based mode")
        if type(self.maneuver_ticks) is not int or (
            (self.maneuver_ticks > 0) != (self.execution_mode == "tactical_maneuvers")
        ):
            raise ValueError("maneuver_ticks must be positive and requires tactical_maneuvers")
        if self.base_policy not in BASES or (
            self.base_policy != "tactical"
            and self.execution_mode not in ("tactical_maneuvers", "command")
        ):
            raise ValueError("base_policy must be tactical, or squad with maneuvers or commands")
        if self.command not in (
            ("hive", "independent") if self.execution_mode == "command" else ("",)
        ):
            raise ValueError("command must be hive or independent and requires command execution")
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

    @property
    def starts_from_rule(self) -> bool:
        return self.execution_mode in ("rule_residual", "tactical_maneuvers", "command")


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


def rule_prior(
    inputs: UnitDecisionInput, actions: tuple[Action | None, ...], legal: tuple[bool, ...],
    exploration: float,
) -> tuple[float, ...]:
    """Log probabilities of the pursuit rule mixed with uniform legal exploration."""
    choices = ContactPursuitPolicy().options(inputs)
    available = {action for action, allowed in zip(actions, legal, strict=True) if allowed}
    if not available.issuperset(choices):
        raise ValueError("The scripted prior proposed an illegal action")
    uniform = exploration / len(available)
    preferred = uniform + (1 - exploration) / len(choices)
    # Illegal entries are masked later. Zero keeps the stored observation finite.
    return tuple(
        log(preferred if action in choices else uniform) if allowed else 0.0
        for action, allowed in zip(actions, legal, strict=True)
    )


def follow_prior(mask: tuple[bool, ...], exploration: float) -> tuple[float, ...]:
    """Log probabilities that follow the tactical policy except for uniform exploration."""
    uniform = exploration / sum(mask)
    return tuple(log(uniform + (1 - exploration) * (i == 0)) if allowed else 0.0
                 for i, allowed in enumerate(mask))


class UnitModel(nn.Module):
    """One type's independent heads. No reports or per-unit state live here."""

    def __init__(self, spec: Architecture, kind: str, rng: Random, frozen: Random):
        super().__init__()
        self.kind = kind
        self.capacity = spec.capacity
        self.policy_schema = spec.policy_schema
        self.execution_mode = spec.execution_mode
        self.rule_exploration = spec.rule_exploration
        self.maneuver_ticks = spec.maneuver_ticks
        self.base_policy = spec.base_policy
        self.command = spec.command
        inputs = width(spec.capacity, self.policy_schema)
        execution = (inputs + 3, len(MANEUVERS) if spec.execution_mode == "tactical_maneuvers"
                     else execution_width(spec.capacity, self.policy_schema))
        if spec.execution_mode == "command":
            execution = command_width(spec.capacity), order_count(spec.capacity)
        for name, enabled, inputs, outputs, hidden in (
            ("goal", spec.train_goals, inputs, 11 + spec.capacity, spec.goal_hidden),
            ("execution", spec.train_execution, *execution, spec.execution_hidden),
        ):
            train = enabled and kind in spec.train_types
            seed, shared_seed = rng.getrandbits(63), frozen.getrandbits(63)
            head_type = (
                ResidualActorCritic
                if name == "execution" and spec.starts_from_rule
                else ActorCritic
            )
            head = head_type(inputs, outputs, hidden, seed if train else shared_seed)
            self.add_module(name, head.requires_grad_(train))


class Roster(nn.Module):
    """ERL selects a set of type models together. Each unit receives only its own model."""

    def __init__(self, spec: Architecture, seed: int, frozen_seed: int, catalog=None):
        super().__init__()
        if spec.execution_mode in ("tactical_maneuvers", "command") and catalog is None:
            raise ValueError("The tactical policy requires the public unit catalog")
        self.catalog = None if catalog is None else dict(catalog)
        rng, frozen = Random(seed), Random(frozen_seed)
        self.spec = spec
        self.policy_schema = spec.policy_schema
        self.execution_mode = spec.execution_mode
        self.types = nn.ModuleDict({kind: UnitModel(spec, kind, rng, frozen) for kind in KINDS})

    def fingerprint(self) -> str:
        digest = sha256()
        for model in self.types.values():
            for head in (model.goal, model.execution):
                digest.update(head.fingerprint().encode())
        return digest.hexdigest()

    def agent(self, kind: str, unit_id: int) -> "Agent | Commanded":
        if self.execution_mode == "command":
            return Commanded(self, kind, unit_id)
        return Agent(self.types[kind], unit_id, self.catalog)


def sample(model: ActorCritic, obs: Observation, rng: Generator) -> Step:
    index, log_prob, value = model.act(obs, rng)
    if not 0 <= index < len(obs.mask) or not obs.mask[index]:
        raise ValueError("Policy selected a masked choice")
    return Step(obs, index, log_prob, value, 0.0)


class Agent:
    """One unit for one episode. Sighting memory belongs to its session projector.

    With tactical maneuvers it also owns its private scripted base policy.
    """

    def __init__(self, model: UnitModel, unit_id: int, catalog=None):
        self.model = model
        self.unit_id = unit_id
        # Choices sampled this tick. A maneuver in progress adds none.
        self.last: dict[str, Step] = {}
        if model.execution_mode == "tactical_maneuvers":
            self.rule = BASES[model.base_policy](catalog)
            self.maneuver = 0
            self.maneuver_end = -1
            self.saw_enemy = False

    def select_goal(self, inputs: UnitDecisionInput, rng: Generator) -> Goal:
        options = goal_options(inputs, self.model.capacity)
        obs = Observation(
            encode(inputs, self.model.capacity, self.model.policy_schema),
            tuple(g is not None for g in options),
        )
        step = sample(self.model.goal, obs, rng)
        self.last["goal"] = step
        return options[step.action]

    def maneuver_step(self, inputs: UnitDecisionInput, rng: Generator) -> Action:
        """Choose a maneuver when the last one ends, then carry out one tick of it."""
        report, legal, enemy = inputs.report, available(inputs), sees_enemy(inputs)
        if (report.tick >= self.maneuver_end or enemy != self.saw_enemy
                or not legal[self.maneuver]):
            prior = follow_prior(legal, self.model.rule_exploration)
            features = encode(inputs, self.model.capacity, self.model.policy_schema)
            # The three goal inputs of the shared execution width stay empty.
            step = sample(self.model.execution,
                          Observation((*features, 0.0, 0.0, 0.0, *prior), legal), rng)
            self.last["execution"] = step
            self.maneuver = step.action
            self.maneuver_end = report.tick + self.model.maneuver_ticks
            self.saw_enemy = enemy
        # The rule always runs, which keeps its map memory current and its shots available.
        action = self.rule.decide(inputs, rng, autonomous=True)
        if self.maneuver and action.kind is not ActionKind.ATTACK:
            action = maneuver_action(MANEUVERS[self.maneuver], inputs)
            # Its blocked-move detection must follow the submitted action.
            self.rule._attempted_move = (
                (report.own_unit.position, report.tick)
                if action.kind is ActionKind.MOVE else None
            )
        if not inputs.mask.allows(action):
            raise ValueError("Execution violated the effective action mask")
        return action

    def execute(self, decision: UnitDecisionInput, rng: Generator) -> Action:
        obs, options = execution_input(
            decision, self.model.capacity, self.model.policy_schema,
            goal_free=self.model.execution_mode != "goal_conditioned",
        )
        if self.model.execution_mode == "rule_residual":
            prior = rule_prior(decision, options, obs.mask, self.model.rule_exploration)
            obs = Observation(obs.features + prior, obs.mask)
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
        if self.model.execution_mode != "goal_conditioned":
            if not autonomous or inputs.report.goal is not None:
                raise ValueError("Goal-free policies do not accept external goal conditioning")
            decision = inputs
        else:
            decision = resolve_goal(inputs, self.select_goal, rng, autonomous=autonomous)
        if self.model.execution_mode == "tactical_maneuvers":
            return self.maneuver_step(decision, rng)
        return self.execute(decision, rng)


class Commanded:
    """One unit of a command network. It has no behavior of its own.

    The match host pools the units of a hive under one commander. An independent
    unit keeps a commander that only ever receives its own report.
    """

    def __init__(self, roster: Roster, kind: str, unit_id: int):
        self.roster, self.model, self.unit_id = roster, roster.types[kind], unit_id
        self.rule = BASES[roster.spec.base_policy](roster.catalog)
        self.last: dict[str, Step] = {}
        self.commander = None if self.pooled else commander([self])

    @property
    def pooled(self) -> bool:
        return self.model.command == "hive"

    def decide(self, inputs: UnitDecisionInput, rng: Generator, *, autonomous: bool) -> Action:
        if self.commander is None or not autonomous or inputs.report.goal is not None:
            raise ValueError("A hive decides for its whole team at once")
        return command(self.commander, [self], {self.unit_id: inputs}, (), {self.unit_id: rng})[
            self.unit_id]


def commander(units: list[Commanded]) -> Commander:
    """Put units of one network under the same command for one episode."""
    roster = units[0].roster
    if any(unit.roster is not roster for unit in units):
        raise ValueError("A commander uses a single network")
    networks = {kind: partial(sample, model.execution) for kind, model in roster.types.items()}
    return Commander(networks, {unit.unit_id: unit.rule for unit in units},
                     roster.spec.rule_exploration, roster.spec.capacity)


def command(leader: Commander, units: list[Commanded], views, fallen, streams):
    """Decide for every active unit and keep each recorded choice for training."""
    actions, steps = leader.decide(views, fallen, streams)
    for unit in units:
        unit.last = {"execution": steps[unit.unit_id]} if unit.unit_id in steps else {}
    return actions
