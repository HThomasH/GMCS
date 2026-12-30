"""One network that commands a set of units and chooses every action at every tick.

A commander reads the reports and action masks of the units it commands and nothing
else. A hive commands its whole team. An independent unit is a commander of one, with
the same network, orders and training. Pooled reports are the only difference.
"""

from collections.abc import Mapping
from dataclasses import replace
from functools import lru_cache
from math import atan2, cos, degrees, dist, floor, log, radians, sin

from numpy.random import Generator

from gmcs.actions import Action, ActionKind, Direction
from gmcs.goals import Goal
from gmcs.observations import ContactMemory, UnitReport
from gmcs.policies import UnitDecisionInput
from gmcs.reference_navigation import (
    _TERRAIN_BY_TYPE,
    _objective_region,
    _passable,
    shortest_move,
)
from gmcs.tactical_policy import _can_fire
from gmcs.training import Observation
from gmcs.units import UnitType

DIRECTIONS = tuple(Direction)
KINDS = ("tank", "ship", "drone")
OWN, ENEMY, ALLY = 27, 16, 11
RULE, HOLD, ENGAGE = 0, 1, 2


def command_width(capacity: int) -> int:
    return OWN + ENEMY * capacity + ALLY * (capacity - 1)


def order_count(capacity: int) -> int:
    """Follow the rule, hold, engage one known enemy, move or turn in one direction."""
    return ENGAGE + capacity + 2 * len(DIRECTIONS)


def sightings(reports: Mapping[int, UnitReport]) -> dict[int, ContactMemory]:
    """Keep the latest sighting of each enemy, unless its cell is now seen without it."""
    latest = {}
    for _, report in sorted(reports.items()):
        for memory in report.contacts:
            contact = memory.contact
            if contact.team_id == report.own_unit.team_id:
                continue
            known = latest.get(contact.unit_id)
            if known is None or memory.observed_tick > known.observed_tick:
                latest[contact.unit_id] = memory

    def checked(memory):
        row, col = memory.contact.position
        return any(r.visible_cells[row * r.terrain.size + col] for r in reports.values())

    return {uid: m for uid, m in latest.items() if m.current or not checked(m)}


@lru_cache(maxsize=4096)
def nearest_open(terrain, kind: UnitType, cell):
    """The cell this type can enter that lies closest to the given one."""
    allowed = _TERRAIN_BY_TYPE.get(kind)
    cells = (divmod(i, terrain.size) for i in range(terrain.size ** 2))
    return min((c for c in cells if _passable(terrain, allowed, c)),
               key=lambda c: (dist(c, cell), c))


def engage(inputs: UnitDecisionInput, enemy: ContactMemory) -> Action:
    """Fire if possible, else face the enemy when in range, else take one step toward it."""
    report, mask = inputs.report, inputs.mask
    own, target = report.own_unit, enemy.contact
    if enemy.current and target.unit_id in mask.targets:
        return Action.attack(target.unit_id)
    kind = UnitType(own.unit_type)

    def fires(heading):
        return _can_fire(report.terrain, kind, own.position, heading, report.own_spec,
                         target.position)

    if any(fires(45 * i) for i in range(len(DIRECTIONS))):
        dr, dc = (a - b for a, b in zip(target.position, own.position, strict=True))
        turn = Action.pivot(DIRECTIONS[floor((degrees(atan2(dc, -dr)) % 360 + 22.5) / 45) % 8])
        return turn if not fires(own.orientation) and mask.allows(turn) else Action.idle()
    row, col = nearest_open(report.terrain, kind, target.position)
    step = shortest_move(replace(inputs, report=replace(report, goal=Goal.goto(col, row))))
    return Action.idle() if step is None else Action.move(step)


class Commander:
    """Private memory of one episode: a scripted suggestion per commanded unit."""

    def __init__(self, models, rules, exploration: float, capacity: int):
        self.models, self.rules = models, rules
        self.exploration, self.capacity = exploration, capacity
        self.catalog = next(iter(rules.values())).specs

    def decide(self, views: Mapping[int, UnitDecisionInput], fallen: tuple[UnitReport, ...],
               streams: Mapping[int, Generator]):
        """Choose one action per active unit, each knowing the orders already given."""
        reports = {uid: view.report for uid, view in views.items()}
        known = sightings({**reports, **{r.own_unit.unit_id: r for r in fallen}})
        actions, steps, damage = {}, {}, {}
        for uid, inputs in sorted(views.items()):
            own = inputs.report.own_unit
            enemies = sorted(known.values(), key=lambda m: (
                dist(m.contact.position, own.position), m.contact.unit_id))
            legal = self.legal(inputs, len(enemies))
            uniform = self.exploration / sum(legal)
            prior = tuple(log(uniform + (1 - self.exploration) * (i == RULE)) if allowed else 0.0
                          for i, allowed in enumerate(legal))
            observation = Observation(
                self.encode(inputs, reports, enemies, actions, damage) + prior, legal)
            steps[uid] = self.models[own.unit_type](observation, streams[uid])
            suggestion = self.rules[uid].decide(inputs, streams[uid], autonomous=True)
            action = self.resolve(steps[uid].action, inputs, enemies, suggestion)
            # The rule's blocked-move detection must follow the submitted action.
            self.rules[uid]._attempted_move = (
                (own.position, inputs.report.tick) if action.kind is ActionKind.MOVE else None)
            if not inputs.mask.allows(action):
                raise ValueError("An order violated the action mask")
            if action.kind is ActionKind.ATTACK:
                target = action.target_id
                damage[target] = damage.get(target, 0) + inputs.report.own_spec.damage
            actions[uid] = action
        return actions, steps

    def legal(self, inputs, enemies: int) -> tuple[bool, ...]:
        turned, mask = _turned(inputs.report), inputs.mask
        heading = int(inputs.report.own_unit.orientation // 45)
        directions = [(d + turned) % 8 for d in range(8)]
        return (True, True, *(i < enemies for i in range(self.capacity)),
                *(mask.moves[d] for d in directions),
                *(bool(mask.pivots) and mask.pivots[d] and d != heading for d in directions))

    def resolve(self, order: int, inputs, enemies, suggestion: Action) -> Action:
        if order == RULE:
            return suggestion
        if order == HOLD:
            return Action.idle()
        if order < ENGAGE + self.capacity:
            return engage(inputs, enemies[order - ENGAGE])
        turning, direction = divmod(order - ENGAGE - self.capacity, 8)
        direction = DIRECTIONS[(direction + _turned(inputs.report)) % 8]
        return Action.pivot(direction) if turning else Action.move(direction)

    def encode(self, inputs, reports, enemies, actions, damage) -> tuple[float, ...]:
        """Describe the unit, then known enemies and allies from nearest to farthest.

        Both seats use the same frame: the second one sees the map turned by 180 degrees.
        """
        report = inputs.report
        own, size, turned = report.own_unit, report.terrain.size, _turned(report)
        sign, (row, col) = -1 if turned else 1, own.position
        allies = {m.contact.unit_id: m.contact for m in report.contacts
                  if m.current and m.contact.team_id == own.team_id}
        allies.update((uid, r.own_unit) for uid, r in reports.items() if uid != own.unit_id)
        allies = sorted(allies.values(),
                        key=lambda unit: (dist(unit.position, own.position), unit.unit_id))

        def frame(orientation):
            angle = radians((orientation + 45 * turned) % 360)
            return sin(angle), cos(angle)

        cue = report.incoming_fire_direction
        cue = None if cue is None else (DIRECTIONS.index(cue) + turned) % 8
        values = [
            (size - 1 - row if turned else row) / size, (size - 1 - col if turned else col) / size,
            own.health / report.own_spec.health, *frame(own.orientation),
            own.attack_cooldown, own.movement_cooldown, report.tick / 256,
            len(enemies) / self.capacity, len(allies) / self.capacity,
            cue is None, *(cue == d for d in range(8)),
            *(inputs.mask.moves[(d + turned) % 8] for d in range(8)),
        ]
        for memory in enemies:
            unit = memory.contact
            spec, age = self.catalog[UnitType(unit.unit_type)], report.tick - memory.observed_tick
            (y, x) = unit.position
            values.extend((
                1, memory.current and bool(report.visible_cells[y * size + x]), memory.current,
                age / (1 + age), sign * (y - row) / size, sign * (x - col) / size,
                dist(unit.position, own.position) / size, unit.health / spec.health,
                *frame(unit.orientation), *(unit.unit_type == kind for kind in KINDS),
                memory.current and unit.unit_id in inputs.mask.targets,
                _can_fire(report.terrain, UnitType(unit.unit_type), unit.position,
                          unit.orientation, spec, own.position),
                damage.get(unit.unit_id, 0) / spec.health,
            ))
        values.extend([0.0] * (ENEMY * (self.capacity - len(enemies))))
        for unit in allies:
            (y, x), order = unit.position, actions.get(unit.unit_id)
            step = (0, 0)
            if order is not None and order.kind is ActionKind.MOVE:
                step = _STEPS[(DIRECTIONS.index(order.direction) + turned) % 8]
            values.extend((
                1, sign * (y - row) / size, sign * (x - col) / size,
                dist(unit.position, own.position) / size,
                unit.health / self.catalog[UnitType(unit.unit_type)].health,
                *(unit.unit_type == kind for kind in KINDS),
                order is not None and order.kind is ActionKind.ATTACK, *step,
            ))
        values.extend([0.0] * (ALLY * (self.capacity - 1 - len(allies))))
        return tuple(map(float, values))


_STEPS = ((-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1))


def _turned(report: UnitReport) -> int:
    """Four sectors for the seat whose objective is the first start, else zero."""
    return 0 if _objective_region(report) else 4
