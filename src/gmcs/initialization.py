"""Initialize a pair of teams on rotated positions."""

from collections.abc import Mapping, Sequence

import numpy as np

from gmcs.game_state import GameState, TeamState, can_occupy
from gmcs.terrain import Cell, TerrainMap
from gmcs.units import (
    StateValidationError,
    UnitSpec,
    UnitState,
    UnitType,
    validate_composition,
    validate_specs,
)


def _rotate(cell: Cell, size: int) -> Cell:
    row, column = cell
    return size - 1 - row, size - 1 - column


def _distance_to_start(cell: Cell, start: Cell) -> int:
    row, column = cell
    r, c = start
    return max(r - row, row - r - 1, 0) + max(c - column, column - c - 1, 0)


def _automatic_positions(
    terrain: TerrainMap, composition: Mapping[UnitType, int],
) -> list[tuple[UnitType, Cell]]:
    start = terrain.starts[0]
    candidates = []
    for row in range(terrain.size):
        for column in range(terrain.size):
            cell = row, column
            other = _rotate(cell, terrain.size)
            rank = _distance_to_start(cell, start), cell
            if rank < (_distance_to_start(other, start), other):
                candidates.append(rank)
    candidates.sort()
    used: set[Cell] = set()
    placements = []
    for kind in UnitType:
        count = composition.get(kind, 0)
        if count == 0:
            continue
        available = [
            cell for _, cell in candidates
            if cell not in used and can_occupy(terrain, kind, cell)
        ]
        if len(available) < count:
            raise StateValidationError(
                f"Cannot place {count} {kind} units per team on symmetric valid cells"
            )
        cells = available[:count]
        used.update(cells)
        placements.extend((kind, cell) for cell in cells)
    return placements


def _group_positions(
    terrain: TerrainMap, composition: Mapping[UnitType, int], groups: Sequence[Cell],
) -> list[tuple[UnitType, Cell]]:
    """Share each unit type equally between groups. Units take the cells nearest to theirs.

    Cells closer to a group of the other team are left to it.
    """
    if not groups or any(count % len(groups) for count in composition.values()):
        raise StateValidationError("Each unit type must split equally between the groups")

    def nearest(cell: Cell) -> tuple[int, Cell]:
        return min(abs(r - cell[0]) + abs(c - cell[1]) for r, c in groups), cell

    free = [cell for cell in np.ndindex(terrain.size, terrain.size)
            if nearest(cell) < nearest(_rotate(cell, terrain.size))]
    placements = []
    for row, column in groups:
        for kind in UnitType:
            count = composition.get(kind, 0) // len(groups)
            cells = sorted((abs(r - row) + abs(c - column), (r, c)) for r, c in free
                           if can_occupy(terrain, kind, (r, c)))[:count]
            if len(cells) < count:
                raise StateValidationError(f"Cannot place {count} {kind} units in each group")
            placements.extend((kind, cell) for _, cell in cells)
            taken = {cell for _, cell in cells}
            free = [cell for cell in free if cell not in taken]
    # Units of one type follow each other, as with a single group.
    return [item for kind in UnitType for item in placements if item[0] is kind]


def _explicit_positions(
    positions: Mapping[UnitType, Sequence[Cell]], composition: Mapping[UnitType, int],
) -> list[tuple[UnitType, Cell]]:
    required = {kind for kind, count in composition.items() if count}
    if set(positions) != required or not all(isinstance(kind, UnitType) for kind in positions):
        raise StateValidationError("Provide positions for each unit type with a positive count")
    placements = []
    for kind in UnitType:
        if kind not in required:
            continue
        cells = positions[kind]
        if len(cells) != composition[kind]:
            raise StateValidationError(f"Expected {composition[kind]} positions for {kind}")
        for cell in cells:
            if (
                not isinstance(cell, tuple) or len(cell) != 2
                or any(type(index) is not int for index in cell)
            ):
                raise StateValidationError("Starting positions must be integer coordinate pairs")
            placements.append((kind, cell))
    return placements


def initialize_game(
    terrain: TerrainMap,
    specs: Mapping[UnitType, UnitSpec],
    composition: Mapping[UnitType, int],
    *,
    positions: Mapping[UnitType, Sequence[Cell]] | None = None,
    groups: Sequence[Cell] | None = None,
) -> GameState:
    """Build a validated state using one composition and one set of starting positions.

    Give the positions of team 0, or one cell per group of team 0, or neither.
    """
    if positions is not None and groups is not None:
        raise StateValidationError("Give positions or groups, not both")
    if not isinstance(terrain, TerrainMap):
        raise StateValidationError("Initialization requires a validated TerrainMap")
    validate_specs(specs)
    validate_composition(composition)
    placements = (
        _automatic_positions(terrain, composition)
        if positions is None and groups is None
        else _group_positions(terrain, composition, groups)
        if positions is None
        else _explicit_positions(positions, composition)
    )
    teams = TeamState(0), TeamState(1)
    units = []
    for team in teams:
        for kind, cell in placements:
            units.append(UnitState(
                unit_id=len(units),
                team_id=team.team_id,
                unit_type=kind,
                position=_rotate(cell, terrain.size) if team.team_id else cell,
                orientation=180 if team.team_id else 0,
                health=specs[kind].health,
            ))
    return GameState(terrain, specs, teams, tuple(units))
