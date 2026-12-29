"""Opt-in contact pursuit using only the deciding unit's report."""

from dataclasses import dataclass
from heapq import heappop, heappush
from math import atan2, degrees, dist, isclose

from numpy.random import Generator

from gmcs.actions import Action, Direction
from gmcs.perception import _intervening_cells
from gmcs.policies import UnitDecisionInput
from gmcs.reference_navigation import _TERRAIN_BY_TYPE, _observed_occupancy, _open_moves
from gmcs.terrain import Terrain
from gmcs.units import UnitType

_HEADINGS = {direction: index * 45 for index, direction in enumerate(Direction)}
_DIRECTIONS = {heading: direction for direction, heading in _HEADINGS.items()}


def _firing_cell(report, cell, heading, enemies):
    terrain = report.terrain
    for enemy in enemies:
        if dist(cell, enemy.position) > min(
            report.own_spec.interaction_range, report.own_spec.vision_range,
        ):
            continue
        dr, dc = enemy.position[0] - cell[0], enemy.position[1] - cell[1]
        bearing = degrees(atan2(dc, -dr))
        angle = abs((bearing - heading + 180) % 360 - 180)
        limit = report.own_spec.field_of_view / 2
        if angle > limit and not isclose(angle, limit, rel_tol=1e-12):
            continue
        if UnitType(report.own_unit.unit_type) is UnitType.DRONE or all(
            terrain.cells[r * terrain.size + c] != Terrain.MOUNTAIN
            for r, c in _intervening_cells(cell, enemy.position)
        ):
            return True
    return False


def _pursuit_move(inputs, enemies, *, firing_rank=None):
    report, mask = inputs.report, inputs.mask
    origin = report.own_unit.position
    terrain = report.terrain
    occupied = _observed_occupancy(report)
    allowed = _TERRAIN_BY_TYPE.get(UnitType(report.own_unit.unit_type))
    queue = []
    best = {}
    first_firing_cost = None
    preferred = None
    # The first move is constrained by the authoritative mask. Subsequent steps
    # use only public terrain and current sightings, never concealed occupancy.
    moves = _open_moves(terrain, allowed)
    for destination, length, heading in moves[origin]:
        direction = _DIRECTIONS[heading]
        if destination not in occupied and direction in mask.directions:
            best[(destination, direction)] = length
            heappush(queue, (length, destination, direction, direction))
    while queue:
        cost, cell, heading, first = heappop(queue)
        if first_firing_cost is not None and cost > first_firing_cost + 2:
            break
        if cost > best[(cell, heading)]:
            continue
        if _firing_cell(report, cell, _HEADINGS[heading], enemies):
            if firing_rank is None:
                return first
            if first_firing_cost is None:
                first_firing_cost = cost
            option = (*firing_rank(cell), cost, first)
            if preferred is None or option < preferred:
                preferred = option
        for destination, length, next_heading in moves[cell]:
            if destination in occupied:
                continue
            new_cost = cost + length
            direction = _DIRECTIONS[next_heading]
            state = (destination, direction)
            if new_cost < best.get(state, float("inf")):
                best[state] = new_cost
                heappush(queue, (new_cost, destination, direction, first))
    return preferred[-1] if preferred is not None else None


@dataclass(frozen=True)
class ContactPursuitPolicy:
    """Shoot, respond to a cue, maintain or pursue contact, otherwise roam."""

    respond_to_cue: bool = True

    def decide(self, inputs: UnitDecisionInput, rng: Generator, *, autonomous: bool) -> Action:
        options = self.options(inputs)
        # NumPy consumes no randomness when there is a single option.
        return options[int(rng.integers(len(options)))]

    def options(self, inputs: UnitDecisionInput) -> tuple[Action, ...]:
        """Return the equally likely legal actions, without drawing randomness."""
        report, mask = inputs.report, inputs.mask
        if mask.targets:
            return tuple(map(Action.attack, mask.targets))
        direction = report.incoming_fire_direction if self.respond_to_cue else None
        if direction is not None and report.own_unit.unit_type != UnitType.DRONE:
            angle = abs((_HEADINGS[direction] - report.own_unit.orientation + 180) % 360 - 180)
            if angle > report.own_spec.field_of_view / 2:
                pivot = Action.pivot(direction)
                if mask.allows(pivot):
                    return (pivot,)
        enemies = tuple(
            item.contact for item in report.contacts
            if item.current and item.contact.team_id != report.own_unit.team_id
        )
        if enemies:
            if any(dist(report.own_unit.position, enemy.position)
                   <= report.own_spec.interaction_range for enemy in enemies):
                return (Action.idle(),)
            direction = _pursuit_move(inputs, enemies)
            return (Action.move(direction) if direction is not None else Action.idle(),)
        return tuple(map(Action.move, mask.directions)) or (Action.idle(),)
