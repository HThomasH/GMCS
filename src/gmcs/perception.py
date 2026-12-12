"""Terrain line of sight and geometric limits on unit perception."""

from collections.abc import Iterator
from math import atan2, degrees, dist, isclose

from gmcs.game_state import GameState
from gmcs.terrain import Cell, Terrain, TerrainMap
from gmcs.units import Lifecycle, UnitSpec, UnitState, UnitType


def _intervening_cells(origin: Cell, target: Cell) -> Iterator[Cell]:
    """Trace the cells touched between endpoints, including exact corner contacts."""
    row, column = origin
    dr, dc = target[0] - row, target[1] - column
    row_step, column_step = 1 if dr > 0 else -1, 1 if dc > 0 else -1
    height, width = abs(dr), abs(dc)
    rows_crossed = columns_crossed = 0
    while (row, column) != target:
        # Compare distances to the next boundary as fractions with a common denominator.
        next_row = (2 * rows_crossed + 1) * width
        next_column = (2 * columns_crossed + 1) * height
        if next_row == next_column:
            yield row + row_step, column
            yield row, column + column_step
        if next_row <= next_column:
            row += row_step
            rows_crossed += 1
        if next_column <= next_row:
            column += column_step
            columns_crossed += 1
        if (row, column) != target:
            yield row, column


def has_line_of_sight(
    terrain: TerrainMap, origin: Cell, target: Cell, observer_type: UnitType,
) -> bool:
    """Check terrain occlusion, independently of field of view and range."""
    terrain.terrain_at(origin)
    terrain.terrain_at(target)
    if not isinstance(observer_type, UnitType):
        raise ValueError("Line of sight requires a UnitType")
    return observer_type is UnitType.DRONE or all(
        terrain.terrain_at(cell) is not Terrain.MOUNTAIN
        for cell in _intervening_cells(origin, target)
    )


def can_see_cell(terrain: TerrainMap, observer: UnitState, spec: UnitSpec, target: Cell) -> bool:
    """Check range, field of view and line of sight for an active observing unit."""
    terrain.terrain_at(target)
    if (
        observer.lifecycle is not Lifecycle.ACTIVE
        or dist(observer.position, target) > spec.vision_range
    ):
        return False
    if observer.position != target and spec.field_of_view < 360:
        dr = target[0] - observer.position[0]
        dc = target[1] - observer.position[1]
        bearing = degrees(atan2(dc, -dr))
        angle = abs((bearing - observer.orientation + 180) % 360 - 180)
        limit = spec.field_of_view / 2
        if angle > limit and not isclose(angle, limit, rel_tol=1e-12):
            return False
    return has_line_of_sight(terrain, observer.position, target, observer.unit_type)


def visible_unit_ids(state: GameState, observer_id: int) -> tuple[int, ...]:
    """Return IDs of other visible active units, including allies, in ID order."""
    if type(observer_id) is not int or observer_id < 0:
        raise KeyError(observer_id)
    observer = state.get_unit(observer_id)
    spec = state.specs[observer.unit_type]
    return tuple(sorted(
        unit.unit_id
        for unit in state.units
        if unit.unit_id != observer_id and unit.lifecycle is Lifecycle.ACTIVE
        and can_see_cell(state.terrain, observer, spec, unit.position)
    ))
