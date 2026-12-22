"""Run deterministic headless episodes from joint unit actions."""

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from enum import StrEnum
from math import isfinite
from types import MappingProxyType
from typing import NamedTuple

from numpy.random import PCG64, Generator

from gmcs.actions import Action as Action
from gmcs.actions import ActionKind, is_unit_id
from gmcs.actions import Direction as Direction
from gmcs.game_rules import PIVOT_REVISIONS, allows_pivot, validate_rules_revision
from gmcs.game_state import GameState, TeamState
from gmcs.interactions import InteractionStatus, resolve_interactions
from gmcs.movement import MoveStatus, plan_move, resolve_movement
from gmcs.outcomes import EndReason as EndReason
from gmcs.outcomes import EpisodeOutcome, determine_outcome
from gmcs.terrain import Cell, TerrainMap
from gmcs.timing import validate_time_step
from gmcs.units import Lifecycle, UnitSpec, UnitType

_IDLE_ACTION = Action.idle()
_EMPTY_ACTIONS: Mapping[int, Action] = MappingProxyType({})


class IdleStatus(StrEnum):
    IDLED = "idled"
    INACTIVE = "inactive"


class PivotStatus(StrEnum):
    PIVOTED = "pivoted"
    INACTIVE = "inactive"


class UnitSnapshot(NamedTuple):
    unit_id: int
    team_id: int
    unit_type: UnitType
    position: Cell
    orientation: float
    health: float
    attack_cooldown: float
    movement_cooldown: float
    lifecycle: Lifecycle


@dataclass(frozen=True, slots=True)
class StateCheckpoint:
    """Immutable transition boundary. Terrain and specs are shared across ticks."""

    terrain: TerrainMap
    specs: Mapping[UnitType, UnitSpec]
    teams: tuple[TeamState, ...]
    units: tuple[UnitSnapshot, ...]

    @classmethod
    def from_state(cls, state: GameState) -> "StateCheckpoint":
        return cls(
            state.terrain,
            state.specs,
            tuple(sorted(state.teams, key=lambda team: team.team_id)),
            _unit_snapshots(state),
        )


def _unit_snapshots(state: GameState) -> tuple[UnitSnapshot, ...]:
    return tuple(
        UnitSnapshot(
            unit.unit_id, unit.team_id, unit.unit_type, unit.position, unit.orientation,
            unit.health, unit.attack_cooldown, unit.movement_cooldown, unit.lifecycle,
        )
        for unit in sorted(state.units, key=lambda unit: unit.unit_id)
    )


@dataclass(frozen=True, slots=True)
class TickEvent:
    tick: int
    elapsed_time: float
    actions: Mapping[int, Action]
    outcomes: Mapping[int, MoveStatus | InteractionStatus | IdleStatus | PivotStatus]
    destroyed_unit_ids: tuple[int, ...]
    outcome: EpisodeOutcome | None
    before: StateCheckpoint | None = field(default=None, repr=False)
    after: StateCheckpoint | None = field(default=None, repr=False)
    episode: object | None = field(default=None, compare=False, repr=False)
    incoming_fire_directions: Mapping[int, Direction] = field(
        default_factory=lambda: MappingProxyType({})
    )


@dataclass(frozen=True, slots=True)
class StepResult:
    state: GameState
    event: TickEvent


def _copy_state(state: GameState) -> GameState:
    return replace(state, units=tuple(replace(unit) for unit in state.units))


def _active_units(state: GameState) -> set[int]:
    return {unit.unit_id for unit in state.units if unit.lifecycle is Lifecycle.ACTIVE}


def _normalize_actions(state: GameState, actions: Mapping[int, Action]) -> dict[int, Action]:
    if not isinstance(actions, Mapping):
        raise ValueError("Action batches must map unit IDs to Action values")
    known_units = {unit.unit_id for unit in state.units}
    normalized = {}
    for unit_id, action in actions.items():
        if not is_unit_id(unit_id) or unit_id not in known_units:
            raise ValueError(f"Unknown acting unit ID: {unit_id!r}")
        if unit_id in normalized:
            raise ValueError(f"Multiple actions for unit {unit_id}")
        if type(action) is not Action:
            raise ValueError(f"Expected an Action for unit {unit_id}")
        normalized[unit_id] = action
    for unit_id in _active_units(state):
        normalized.setdefault(unit_id, _IDLE_ACTION)
    return dict(sorted(normalized.items()))


class GameEngine:
    """Own mutable episode state, the tick log and movement randomness."""

    def __init__(
        self, initial_state: GameState, *, seed: int, time_step: float, max_steps: int,
        rules_revision: int = 9,
    ) -> None:
        if not isinstance(initial_state, GameState):
            raise ValueError("initial_state must be a GameState")
        if type(seed) is not int or not 0 <= seed < 2**64:
            raise ValueError("seed must be an unsigned 64-bit integer")
        if type(max_steps) is not int or max_steps <= 0:
            raise ValueError("max_steps must be a positive integer")
        validate_rules_revision(rules_revision)
        self._rules_revision = rules_revision
        self._time_step = validate_time_step(time_step)
        try:
            duration = max_steps * self._time_step
        except OverflowError as error:
            raise ValueError("The maximum elapsed time must be finite") from error
        if not isfinite(duration):
            raise ValueError("The maximum elapsed time must be finite")
        self._initial_state = _copy_state(initial_state)
        self._seed = seed
        self._max_steps = max_steps
        self._restart()

    @property
    def state(self) -> GameState:
        """Return a detached copy of the current state."""
        snapshot = _copy_state(self._state)
        object.__setattr__(snapshot, "_episode_tick", (self._episode, self.tick))
        return snapshot

    @property
    def tick(self) -> int:
        return len(self._history)

    @property
    def elapsed_time(self) -> float:
        return self.tick * self._time_step

    @property
    def time_step(self) -> float:
        return self._time_step

    @property
    def rules_revision(self) -> int:
        return self._rules_revision

    @property
    def history(self) -> tuple[TickEvent, ...]:
        return tuple(self._history)

    @property
    def outcome(self) -> EpisodeOutcome | None:
        return self._outcome

    def _restart(self) -> None:
        self._state = _copy_state(self._initial_state)
        self._rng = Generator(PCG64(self._seed))
        self._history: list[TickEvent] = []
        self._episode = object()
        self._checkpoint = StateCheckpoint.from_state(self._state)
        self._outcome = determine_outcome(self._state, at_limit=False)

    def reset(self) -> GameState:
        """Restore the initial state, counters, log and random stream."""
        self._restart()
        return self.state

    def step(self, actions: Mapping[int, Action] = _EMPTY_ACTIONS) -> StepResult:
        """Apply one joint tick and return its event and detached successor."""
        if self._outcome is not None:
            raise RuntimeError("The episode has ended. Reset it before stepping again.")
        normalized = _normalize_actions(self._state, actions)
        pivoting = tuple(
            uid for uid, action in normalized.items() if action.kind is ActionKind.PIVOT
        )
        if pivoting and self._rules_revision not in PIVOT_REVISIONS:
            raise ValueError("PIVOT requires rules revision 10 or 11")
        for unit_id in pivoting:
            if not allows_pivot(self._state.get_unit(unit_id).unit_type, self._rules_revision):
                raise ValueError(f"Drone unit {unit_id} cannot pivot in rules revision 11")
        movement = {
            unit_id: action.direction for unit_id, action in normalized.items()
            if action.kind is ActionKind.MOVE and action.direction is not None
        }
        attacks = {
            unit_id: action.target_id for unit_id, action in normalized.items()
            if action.kind is ActionKind.ATTACK and action.target_id is not None
        }
        active_before = _active_units(self._state)
        rng_state = self._rng.bit_generator.state
        try:
            moved = resolve_movement(self._state, movement, self._rng, time_step=self._time_step)
            for unit_id in pivoting:
                if unit_id in active_before:
                    unit = moved.state.get_unit(unit_id)
                    direction = normalized[unit_id].direction
                    unit.orientation = plan_move(unit.position, direction).heading
            resolved = resolve_interactions(
                moved.state, attacks, time_step=self._time_step,
                include_incoming_directions=self._rules_revision in PIVOT_REVISIONS,
            )
        except Exception:
            self._rng.bit_generator.state = rng_state
            raise

        outcomes = {
            unit_id: (
                IdleStatus.IDLED if unit_id in active_before else IdleStatus.INACTIVE
            )
            for unit_id, action in normalized.items() if action.kind is ActionKind.IDLE
        }
        tick = self.tick + 1
        outcome = determine_outcome(resolved.state, at_limit=tick == self._max_steps)
        pivots = {unit_id: (PivotStatus.PIVOTED if unit_id in active_before
                            else PivotStatus.INACTIVE)
                  for unit_id in pivoting}
        all_outcomes = {**outcomes, **moved.outcomes, **resolved.outcomes, **pivots}
        after = replace(self._checkpoint, units=_unit_snapshots(resolved.state))
        event = TickEvent(
            tick=tick,
            elapsed_time=tick * self._time_step,
            actions=MappingProxyType(normalized),
            outcomes=MappingProxyType(dict(sorted(all_outcomes.items()))),
            destroyed_unit_ids=tuple(sorted(active_before - _active_units(resolved.state))),
            outcome=outcome,
            incoming_fire_directions=resolved.incoming_fire_directions,
            before=self._checkpoint,
            after=after,
            episode=self._episode,
        )
        self._state = resolved.state
        self._checkpoint = after
        self._outcome = outcome
        self._history.append(event)
        return StepResult(self.state, event)
