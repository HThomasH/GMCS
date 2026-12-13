"""Trusted projection of engine state into independent per-unit reports."""

from collections import Counter
from collections.abc import Mapping
from math import floor

from gmcs.actions import Direction
from gmcs.game_state import GameState
from gmcs.memory import ObservationMemory
from gmcs.observations import (
    Contact,
    OwnUnitView,
    TerrainView,
    UnitReport,
    UnitSpecView,
)
from gmcs.perception import can_see_cell
from gmcs.units import Lifecycle, UnitSpec, UnitState, UnitType


def _read_contact(unit: UnitState) -> Contact:
    row, column = unit.position
    return Contact(
        unit.unit_id, unit.team_id, unit.unit_type.value, (row, column),
        unit.orientation, unit.health,
    )


def _read_own_unit(contact: Contact, unit: UnitState) -> OwnUnitView:
    return OwnUnitView(
        contact.unit_id, contact.team_id, contact.unit_type, contact.position,
        contact.orientation, contact.health, unit.attack_cooldown,
        unit.movement_cooldown, unit.lifecycle.value,
    )


def _read_spec(spec: UnitSpec) -> UnitSpecView:
    return UnitSpecView(
        spec.health, spec.damage, spec.attack_frequency, spec.interaction_range,
        spec.vision_range, spec.field_of_view, spec.movement_speed, spec.point_value,
    )


def _visibility(state: GameState, observer: UnitState) -> bytes:
    size = state.terrain.size
    if observer.lifecycle is not Lifecycle.ACTIVE:
        return bytes(size * size)
    spec = state.specs[observer.unit_type]
    radius = floor(spec.vision_range)
    row, column = observer.position
    mask = bytearray(size * size)
    for r in range(max(0, row - radius), min(size, row + radius + 1)):
        for c in range(max(0, column - radius), min(size, column + radius + 1)):
            if can_see_cell(state.terrain, observer, spec, (r, c)):
                mask[r * size + c] = 1
    return bytes(mask)


class InformationProjector:
    """Keep private sighting histories for one episode."""

    def __init__(self) -> None:
        self._terrain: TerrainView | None = None
        self._own_specs: dict[UnitType, UnitSpecView] = {}
        self._opponent_counts: dict[int, tuple[tuple[str, int], ...]] = {}
        self._deployments: dict[int, tuple[int, int]] = {}
        self._memory: dict[int, ObservationMemory] = {}
        self._tick: int | None = None
        self._reports: dict[int, UnitReport] = {}

    def reset(self, initial_state: GameState) -> None:
        """Snapshot static public values and discard reports from the old episode."""
        terrain = initial_state.terrain
        self._terrain = TerrainView(terrain.size, terrain.cells.tobytes(), terrain.starts)
        self._own_specs = {kind: _read_spec(spec) for kind, spec in initial_state.specs.items()}
        counts = Counter(
            (unit.team_id, unit.unit_type)
            for unit in initial_state.units
        )
        self._opponent_counts = {
            own.team_id: tuple((kind.value, counts[opponent.team_id, kind]) for kind in UnitType)
            for own, opponent in (initial_state.teams, initial_state.teams[::-1])
        }
        self._memory = {unit.unit_id: ObservationMemory() for unit in initial_state.units}
        self._deployments = {unit.unit_id: tuple(unit.position) for unit in initial_state.units}
        self._tick = None
        self._reports = {}

    def capture(self, state: GameState, tick: int, *,
                incoming_fire_directions: Mapping[int, Direction] | None = None,
                ) -> dict[int, UnitReport]:
        """Capture a decision tick once and return reports indexed by observer ID."""
        terrain = self._terrain
        if terrain is None:
            raise RuntimeError("Reset the information projector before capturing reports")
        if type(tick) is not int or tick < 0 or (self._tick is not None and tick < self._tick):
            raise ValueError("Report ticks must be nonnegative and nondecreasing")
        if tick == self._tick:
            return self._reports.copy()

        units = sorted(state.units, key=lambda unit: unit.unit_id)
        snapshots = {unit.unit_id: _read_contact(unit) for unit in units}
        active = [snapshots[unit.unit_id] for unit in units if unit.lifecycle is Lifecycle.ACTIVE]
        reports = {}
        for observer in units:
            mask = _visibility(state, observer)
            visible = []
            for contact in active:
                row, column = contact.position
                if contact.unit_id != observer.unit_id and mask[row * terrain.size + column]:
                    visible.append(contact)
            reports[observer.unit_id] = UnitReport(
                tick,
                terrain,
                _read_own_unit(snapshots[observer.unit_id], observer),
                self._own_specs[observer.unit_type],
                mask,
                self._memory[observer.unit_id].observe(tuple(visible), tick),
                self._opponent_counts[observer.team_id],
                deployment=self._deployments[observer.unit_id],
                incoming_fire_direction=(incoming_fire_directions or {}).get(observer.unit_id),
            )
        self._tick = tick
        self._reports = reports
        return reports.copy()
