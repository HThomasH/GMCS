"""Composable interfaces for unit decisions and team goal assignment."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Protocol, TypeVar

from gmcs.actions import Action, ActionKind, ActionMask, Direction
from gmcs.communication import ControllerReport, Instruction
from gmcs.goals import Goal, GoalKind
from gmcs.observations import UnitReport

if TYPE_CHECKING:
    from numpy.random import Generator

ObservationT = TypeVar("ObservationT", contravariant=True)
RandomT = TypeVar("RandomT", contravariant=True)
ActionT = TypeVar("ActionT", covariant=True)


class Policy(Protocol[ObservationT, RandomT, ActionT]):
    """Make decisions using an observation and caller-owned randomness."""

    def __call__(self, observation: ObservationT, rng: RandomT, /) -> ActionT:
        """Select an action from the supplied observation."""
        ...


@dataclass(frozen=True, slots=True)
class UnitDecisionInput:
    """This unit's authorized report, including its sightings, and action mask."""

    report: UnitReport
    mask: ActionMask

    def detached(self) -> "UnitDecisionInput":
        """Copy the report and mask, so that a policy cannot reach the original records."""
        return UnitDecisionInput(self.report.detached(), replace(self.mask))


class GoalSelector(Protocol):
    def __call__(self, inputs: UnitDecisionInput, rng: Generator, /) -> Goal: ...


class UnitPolicy(Protocol):
    def decide(self, inputs: UnitDecisionInput, rng: Generator, *, autonomous: bool) -> Action: ...


def resolve_goal(
    inputs: UnitDecisionInput, selector: GoalSelector, rng: Generator, *, autonomous: bool,
) -> UnitDecisionInput:
    """Apply the shared goal selection and movement restrictions before execution."""
    report, mask = inputs.report, inputs.mask
    goal = selector(deepcopy(inputs), rng) if autonomous else report.goal or Goal.hold()
    if type(goal) is not Goal:
        raise ValueError("Goal selector must return a Goal")
    goal = replace(goal)
    goal.validate_bounds(report.terrain.size)
    if goal.kind is GoalKind.HOLD or goal.destination == report.own_unit.position:
        mask = replace(mask, moves=(False,) * len(Direction))
    return UnitDecisionInput(replace(report, goal=goal), mask)


class MovementPolicy(Protocol):
    def __call__(self, inputs: UnitDecisionInput, rng: Generator, /) -> Direction | None: ...


class TargetSelector(Protocol):
    def __call__(self, inputs: UnitDecisionInput, rng: Generator, /) -> int | None: ...


class ActionPolicy(Protocol):
    def __call__(
        self, inputs: UnitDecisionInput, move: Direction | None, target: int | None,
        rng: Generator, /,
    ) -> Action: ...


class TeamController(Protocol):
    def __call__(
        self, report: ControllerReport, rng: Generator, /,
    ) -> Mapping[int, Instruction]: ...


@dataclass(frozen=True, slots=True)
class UnitPolicies:
    """A unit type's reusable decision components."""

    goal: GoalSelector
    movement: MovementPolicy
    target: TargetSelector
    action: ActionPolicy

    def decide(self, inputs: UnitDecisionInput, rng: Generator, *, autonomous: bool) -> Action:
        """Resolve the goal, request allowed proposals and choose a primary action."""
        decision = resolve_goal(inputs, self.goal, rng, autonomous=autonomous)
        mask = decision.mask
        move = self.movement(deepcopy(decision), rng) if mask.directions else None
        if move is not None and (type(move) is not Direction or move not in mask.directions):
            raise ValueError("Movement policy must propose a direction enabled by the mask")
        target = self.target(deepcopy(decision), rng) if mask.targets else None
        if target is not None and (type(target) is not int or target not in mask.targets):
            raise ValueError("Target selector must propose a target enabled by the mask")
        action = self.action(deepcopy(decision), move, target, rng)
        if type(action) is not Action:
            raise ValueError("Action policy must return an Action")
        action = replace(action)
        if (
            (action.kind is ActionKind.MOVE and action.direction is not move)
            or (action.kind is ActionKind.ATTACK and action.target_id != target)
            or not mask.allows(action)
        ):
            raise ValueError("Action policy must select an available proposal or legal idle")
        return action
