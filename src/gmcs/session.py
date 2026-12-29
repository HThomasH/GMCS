"""Trusted orchestration of an engine and its authorized policy views."""

from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import replace
from types import MappingProxyType
from typing import TypeVar

from numpy.random import Generator

from gmcs.action_masks import build_action_mask
from gmcs.actions import Action, ActionMask
from gmcs.communication import Controller, ControllerReport, Instruction
from gmcs.engine import EpisodeOutcome, GameEngine, StepResult, TickEvent
from gmcs.game_state import GameState
from gmcs.information import InformationProjector
from gmcs.observations import UnitReport
from gmcs.policies import Policy, TeamController, UnitDecisionInput, UnitPolicy
from gmcs.units import UnitType

DecisionT = TypeVar("DecisionT", Action, Instruction)
_EMPTY_ACTIONS: Mapping[int, Action] = MappingProxyType({})


def _validate_rng(rng: Generator) -> None:
    if type(rng) is not Generator:
        raise ValueError("Policy rng must be a NumPy Generator")


class GameSession:
    """Own tick capture and pass only the selected role's report to its policy."""

    def __init__(
        self,
        initial_state: GameState,
        *,
        seed: int,
        time_step: float,
        max_steps: int,
        controllers: Sequence[Controller] = (),
        assignments: Mapping[int, int] | None = None,
        rules_revision: int = 9,
    ) -> None:
        self._engine = GameEngine(
            initial_state, seed=seed, time_step=time_step, max_steps=max_steps,
            rules_revision=rules_revision,
        )
        team_ids = {team.team_id for team in initial_state.teams}
        self._controllers: dict[int, Controller] = {}
        for controller in controllers:
            if type(controller) is not Controller:
                raise ValueError("Controllers must be Controller values")
            if controller.controller_id in self._controllers:
                raise ValueError(f"Duplicate controller ID: {controller.controller_id}")
            if controller.team_id not in team_ids:
                raise ValueError(f"Unknown controller team: {controller.team_id}")
            self._controllers[controller.controller_id] = replace(controller)

        unit_teams = {unit.unit_id: unit.team_id for unit in initial_state.units}
        self._parents: dict[int, int] = {}
        for unit_id, controller_id in ({} if assignments is None else assignments).items():
            if type(unit_id) is not int or unit_id not in unit_teams:
                raise ValueError(f"Unknown subordinate unit ID: {unit_id!r}")
            if type(controller_id) is not int or controller_id not in self._controllers:
                raise ValueError(f"Unknown controller ID: {controller_id!r}")
            if self._controllers[controller_id].team_id != unit_teams[unit_id]:
                raise ValueError("A controller and its direct subordinate must share a team")
            self._parents[unit_id] = controller_id

        self._projector = InformationProjector()
        self._start_reports(self._engine.state)

    @property
    def tick(self) -> int:
        return self._engine.tick

    @property
    def rules_revision(self) -> int:
        return self._engine.rules_revision

    @property
    def outcome(self) -> EpisodeOutcome | None:
        return self._engine.outcome

    @property
    def history(self) -> tuple[TickEvent, ...]:
        """Return the episode log to the trusted caller."""
        return self._engine.history

    def _start_reports(self, state: GameState) -> None:
        self._instructions: dict[int, Instruction] = {}
        self._mask_state: GameState | None = None
        self._projector.reset(state)
        self._reports = self._projector.capture(state, 0)

    def reset(self) -> GameState:
        """Reset episode state, observation history and assignments."""
        state = self._engine.reset()
        self._start_reports(state)
        return state

    def step(self, actions: Mapping[int, Action] = _EMPTY_ACTIONS) -> StepResult:
        """Advance with trusted actions and sample every report once on success."""
        result = self._engine.step(actions)
        self._mask_state = None
        self._reports = self._projector.capture(
            result.state, result.event.tick,
            incoming_fire_directions=result.event.incoming_fire_directions,
        )
        return result

    def report_for_unit(self, unit_id: int) -> UnitReport:
        """Read a unit's observations with its current downlink applied."""
        if type(unit_id) is not int:
            raise KeyError(unit_id)
        report = self._reports[unit_id]
        instruction = self._instructions.get(unit_id)
        if instruction is None:
            return report
        return replace(report, goal=instruction.goal, parameters=instruction.parameters)

    def report_for_controller(self, controller_id: int) -> ControllerReport:
        """Read only the reports and parameters of a controller's direct units."""
        if type(controller_id) is not int:
            raise KeyError(controller_id)
        controller = self._controllers[controller_id]
        reports = tuple(
            self.report_for_unit(unit_id)
            for unit_id in sorted(self._parents)
            if self._parents[unit_id] == controller_id
        )
        return ControllerReport(
            tick=self.tick,
            controller_id=controller_id,
            team_id=controller.team_id,
            parameters=controller.parameters,
            unit_reports=reports,
            subordinate_parameters=tuple(
                (report.own_unit.unit_id, report.parameters) for report in reports
            ),
        )

    def _require_direct_unit(self, controller_id: int, unit_id: int) -> None:
        if (
            type(controller_id) is not int
            or type(unit_id) is not int
            or self._parents.get(unit_id) != controller_id
        ):
            raise PermissionError("Controller decisions require a direct controller-to-unit edge")
        if self._reports[unit_id].own_unit.lifecycle != "active":
            raise ValueError("Only active units can receive controller decisions")

    def _validate_goal(self, unit_id: int, instruction: Instruction) -> None:
        if instruction.goal is not None:
            instruction.goal.validate_bounds(self._reports[unit_id].terrain.size)

    def _require_running(self) -> None:
        if self.outcome is not None:
            raise ValueError("Policy decisions and instructions require a running episode")

    def _validate_action(self, unit_id: int, action: Action) -> None:
        if not self.action_mask(unit_id).allows(action):
            raise ValueError(f"Action must be enabled by the tick-start mask for unit {unit_id}")

    def set_instruction(
        self, controller_id: int, unit_id: int, instruction: Instruction,
    ) -> None:
        """Deliver an instruction immediately along a direct ownership edge."""
        self._require_running()
        self._require_direct_unit(controller_id, unit_id)
        if type(instruction) is not Instruction:
            raise ValueError("Expected an Instruction")
        self._validate_goal(unit_id, instruction)
        self._instructions[unit_id] = replace(instruction)

    def decide_unit(
        self, unit_id: int, policy: Policy[UnitReport, Generator, Action], rng: Generator,
    ) -> Action:
        """Ask an active unit for its own action."""
        self._require_running()
        report = self.report_for_unit(unit_id)
        if report.own_unit.lifecycle != "active":
            raise ValueError("Only active units can make decisions")
        _validate_rng(rng)
        action = policy(report.detached(), rng)
        if type(action) is not Action:
            raise ValueError("Unit policy must return an Action")
        action = replace(action)
        self._validate_action(unit_id, action)
        return action

    def action_mask(self, unit_id: int) -> ActionMask:
        """Return the unit's tick-start mask before goal restrictions."""
        report = self.report_for_unit(unit_id)
        if self._mask_state is None:
            # The engine checks this private snapshot, which every unit's mask can then share.
            self._mask_state = self._engine.state
        mask = build_action_mask(self._mask_state, report, time_step=self._engine.time_step,
                                 rules_revision=self.rules_revision, validated=True)
        if self.outcome is not None:
            return replace(mask, moves=(False,) * len(mask.moves),
                           attacks=(False,) * len(mask.attacks), idle=False,
                           pivots=(False,) * len(mask.pivots))
        return mask

    def decide_unit_action(
        self, unit_id: int, policies: Mapping[UnitType, UnitPolicy], rng: Generator,
    ) -> Action:
        """Use the same unit-type bundle with a local or controller-assigned goal."""
        self._require_running()
        report = self.report_for_unit(unit_id)
        if report.own_unit.lifecycle != "active":
            raise ValueError("Only active units can make decisions")
        _validate_rng(rng)
        inputs = UnitDecisionInput(report, self.action_mask(unit_id))
        bundle = policies[UnitType(report.own_unit.unit_type)]
        action = bundle.decide(inputs.detached(), rng, autonomous=unit_id not in self._parents)
        if type(action) is not Action or not inputs.mask.allows(action):
            raise ValueError("Unit policy must return an action allowed by the tick-start mask")
        return replace(action)

    def assign_goals(
        self, controller_id: int, policy: TeamController, rng: Generator,
    ) -> dict[int, Instruction]:
        """Validate and deliver a batch, returning a detached record of the instructions."""
        batch = self.decide_controller(controller_id, policy, rng)
        if any(type(instruction) is not Instruction for instruction in batch.values()):
            raise ValueError("Team controller must return instructions")
        self._instructions.update(batch)
        return deepcopy(batch)

    def decide_controller(
        self,
        controller_id: int,
        policy: Policy[ControllerReport, Generator, Mapping[int, DecisionT]],
        rng: Generator,
    ) -> dict[int, DecisionT]:
        """Collect a complete batch of actions or instructions for direct units."""
        self._require_running()
        _validate_rng(rng)
        decisions = policy(deepcopy(self.report_for_controller(controller_id)), rng)
        if not isinstance(decisions, Mapping):
            raise ValueError("Controller policy must return a mapping")
        batch: dict[int, DecisionT] = {}
        kinds = set()
        for unit_id, decision in decisions.items():
            self._require_direct_unit(controller_id, unit_id)
            kind = type(decision)
            if kind not in (Action, Instruction):
                raise ValueError("Controller decisions must be Action or Instruction values")
            decision = replace(decision)
            if kind is Instruction:
                self._validate_goal(unit_id, decision)
            else:
                self._validate_action(unit_id, decision)
            if unit_id in batch:
                raise ValueError(f"Multiple decisions for unit {unit_id}")
            batch[unit_id] = decision
            kinds.add(kind)
        if len(kinds) > 1:
            raise ValueError("Controller decision batches cannot mix actions and instructions")
        return batch
