"""Terrain-aware routing for the reference policies, using authorized unit reports."""

from collections.abc import Set
from functools import lru_cache
from heapq import heappop, heappush
from itertools import product
from math import atan2, dist, inf, isclose

from gmcs.actions import Direction
from gmcs.goals import Goal
from gmcs.movement import plan_move
from gmcs.observations import TerrainView, UnitReport
from gmcs.policies import UnitDecisionInput
from gmcs.terrain import Cell, Terrain
from gmcs.units import UnitType

_DIRECTIONS = tuple(Direction)
_CARDINAL_DIRECTIONS = _DIRECTIONS[::2]
_TERRAIN_BY_TYPE = {UnitType.TANK: Terrain.LAND, UnitType.SHIP: Terrain.WATER}


def _passable(terrain: TerrainView, allowed: Terrain | None, cell: Cell) -> bool:
    row, col = cell
    return (
        0 <= row < terrain.size and 0 <= col < terrain.size
        and (allowed is None or terrain.cells[row * terrain.size + col] == allowed)
    )


def _objective_region(report: UnitReport) -> int:
    """Choose the far side of the deployment cell using the two region centers."""
    origin = report.deployment or report.own_unit.position
    opposite = tuple(report.terrain.size - 1 - index for index in origin)
    tie_side = int(origin < opposite)

    def rank(side: int) -> tuple[int, bool]:
        start = report.terrain.starts[side]
        distance = sum((2 * a - 2 * b - 1) ** 2 for a, b in zip(origin, start))
        return distance, side == tie_side

    return max(range(2), key=rank)


def staging_goal(report: UnitReport, reserved: Set[Cell] = frozenset()) -> Goal:
    """Choose compatible terrain near the opposing region's center."""
    terrain = report.terrain
    side = _objective_region(report)
    row, col = terrain.starts[side]
    allowed = _TERRAIN_BY_TYPE.get(UnitType(report.own_unit.unit_type))

    def rank(cell: Cell) -> tuple[int, int, int]:
        r, c = cell
        distance = (2 * r - 2 * row - 1) ** 2 + (2 * c - 2 * col - 1) ** 2
        return (distance, r, c) if side == 0 else (distance, -r, -c)

    cells = (
        divmod(index, terrain.size) for index, code in enumerate(terrain.cells)
        if allowed is None or code == allowed
    )
    best = min((cell for cell in cells if cell not in reserved), key=rank, default=None)
    return Goal.goto(best[1], best[0]) if best is not None else Goal.hold()


@lru_cache(maxsize=64)
def _open_moves(
    terrain: TerrainView, allowed: Terrain | None,
) -> dict[Cell, tuple[tuple[Cell, float, int], ...]]:
    """List the destination, distance and heading of each move the static terrain permits.

    Unit occupancy is checked by the caller, which must not change the shared result.
    """
    graph = {}
    for cell in product(range(terrain.size), repeat=2):
        plans = (plan_move(cell, direction) for direction in _DIRECTIONS)
        graph[cell] = tuple(
            (plan.destination, plan.distance, plan.heading) for plan in plans
            if _passable(terrain, allowed, plan.destination)
            and all(_passable(terrain, allowed, flank) for flank in plan.flanks)
        )
    return graph


def _distances(
    terrain: TerrainView, allowed: Terrain | None, occupied: Set[Cell],
    goals: tuple[Cell, ...], stop_at: Cell | None = None, *, max_cost: float = inf,
) -> dict[Cell, float]:
    """Find terrain distances from the given cells, optionally stopping early."""
    moves = _open_moves(terrain, allowed)
    distance = dict.fromkeys(goals, 0.0)
    queue = [(0.0, goal) for goal in sorted(goals)]
    while queue:
        cost, cell = heappop(queue)
        if cost > distance[cell]:
            continue
        if cell == stop_at:
            break
        for destination, length, _ in moves[cell]:
            step_cost = cost + length
            if (step_cost < distance.get(destination, inf) and step_cost <= max_cost
                    and destination not in occupied):
                distance[destination] = step_cost
                heappush(queue, (step_cost, destination))
    return distance


def _observed_occupancy(report: UnitReport) -> set[Cell]:
    return {item.contact.position for item in report.contacts if item.current}


def _is_coastal_water(terrain: TerrainView, cell: Cell) -> bool:
    for direction in _CARDINAL_DIRECTIONS:
        shore = plan_move(cell, direction).destination
        if _passable(terrain, None, shore) and not _passable(terrain, Terrain.WATER, shore):
            return True
    return False


def patrol_destination(report: UnitReport, reserved: Set[Cell]) -> Cell | None:
    """Find the next reachable coast cell, falling back to other open water."""
    terrain = report.terrain
    origin = report.own_unit.position
    reachable = _distances(terrain, Terrain.WATER, _observed_occupancy(report), (origin,))
    center = (terrain.size - 1) / 2
    sweep = 1 if _objective_region(report) else -1

    def angular_order(cell: Cell) -> tuple[float, int, int]:
        row, col = cell
        return sweep * atan2(row - center, col - center), sweep * row, sweep * col

    origin_order = angular_order(origin)

    def rank(cell: Cell) -> tuple[bool, bool, tuple[float, int, int]]:
        order = angular_order(cell)
        return not _is_coastal_water(terrain, cell), order <= origin_order, order

    candidates = (cell for cell in reachable if cell != origin and cell not in reserved)
    return min(candidates, key=rank, default=None)


def visible_positions(report: UnitReport, *, allies: bool) -> list[Cell]:
    """List where the unit currently sees its allies, or its enemies."""
    return [memory.contact.position for memory in report.contacts if memory.current
            and (memory.contact.team_id == report.own_unit.team_id) == allies]


def nearest_step(inputs: UnitDecisionInput, cells: list[Cell], *, away=False) -> Direction | None:
    """Take one legal step toward the nearest cell, or away from it. Ignores obstacles ahead."""
    if not cells:
        return None
    origin = inputs.report.own_unit.position
    target = min(cells, key=lambda cell: (dist(cell, origin), cell))
    sign = -1 if away else 1
    steps = [(sign * dist(plan_move(origin, direction).destination, target), i, direction)
             for i, direction in enumerate(inputs.mask.directions)]
    if not steps or min(steps)[0] >= sign * dist(origin, target):
        return None
    return min(steps)[2]


def shortest_move(inputs: UnitDecisionInput) -> Direction | None:
    """Select a legal first step that makes progress on a shortest path."""
    report = inputs.report
    terrain = report.terrain
    origin = report.own_unit.position
    goal = report.goal.destination if report.goal is not None else None
    allowed = _TERRAIN_BY_TYPE.get(UnitType(report.own_unit.unit_type))
    if goal is None or not _passable(terrain, allowed, goal):
        return None

    occupied = _observed_occupancy(report)
    goals = (goal,) if goal not in occupied else tuple(
        cell for cell, _, _ in _open_moves(terrain, allowed)[goal] if cell not in occupied
    )
    distance = _distances(terrain, allowed, occupied, goals, origin)
    if origin not in distance:
        return None

    directions = _DIRECTIONS if _objective_region(report) else _DIRECTIONS[4:] + _DIRECTIONS[:4]
    legal = inputs.mask.directions
    best = None
    best_cost = inf
    for direction in directions:
        if direction not in legal:
            continue
        plan = plan_move(origin, direction)
        remaining = distance.get(plan.destination, inf)
        cost = plan.distance + remaining
        if remaining < distance[origin] and cost < best_cost and not isclose(cost, best_cost):
            best, best_cost = direction, cost
    return best
