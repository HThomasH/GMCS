"""Small, fixed-width observations derived exclusively from one unit's public input."""

from math import cos, radians, sin

from gmcs.actions import Action, Direction
from gmcs.goals import Goal
from gmcs.observations import ContactMemory, UnitReport
from gmcs.policies import UnitDecisionInput
from gmcs.training import Observation

OFFSETS = ((-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1))
KINDS = ("tank", "ship", "drone")
LEGACY_SCHEMA = 1
PIVOT_SCHEMA = 2


def width(capacity: int, schema: int = LEGACY_SCHEMA) -> int:
    return 10 + 8 * 7 + 10 * capacity + (9 if schema == PIVOT_SCHEMA else 0)


def execution_width(capacity: int, schema: int) -> int:
    return 9 + capacity + (8 if schema == PIVOT_SCHEMA else 0)


def enemies(report: UnitReport, capacity: int) -> tuple[ContactMemory, ...]:
    sightings = sorted(
        (m for m in report.contacts if m.contact.team_id != report.own_unit.team_id),
        key=lambda m: m.contact.unit_id,
    )
    if len(sightings) > capacity:
        raise ValueError("Opponent roster exceeds model capacity")
    return tuple(sightings)


def encode(inputs: UnitDecisionInput, capacity: int,
           schema: int = LEGACY_SCHEMA) -> tuple[float, ...]:
    report = inputs.report
    own, grid = report.own_unit, report.terrain
    row, col = own.position
    size = grid.size
    heading = radians(own.orientation)
    counts = dict(report.initial_opponent_composition)
    result = [
        row / size, col / size, own.health / report.own_spec.health,
        sin(heading), cos(heading), own.attack_cooldown, own.movement_cooldown,
        *(counts.get(kind, 0) / capacity for kind in KINDS),
    ]
    occupied = {m.contact.position for m in report.contacts if m.current}
    for (dy, dx), allowed in zip(OFFSETS, inputs.mask.moves, strict=True):
        y, x = row + dy, col + dx
        inside = 0 <= y < size and 0 <= x < size
        index = y * size + x
        terrain = grid.cells[index] if inside else -1
        result.extend((
            inside, terrain == 0, terrain == 1, terrain == 2,
            inside and bool(report.visible_cells[index]), (y, x) in occupied, allowed,
        ))
    contacts = enemies(report, capacity)
    for memory in contacts:
        contact = memory.contact
        y, x = contact.position
        age = report.tick - memory.observed_tick
        result.extend((
            1, memory.current, age / (1 + age), (y - row) / size, (x - col) / size,
            contact.health / (1 + contact.health),
            *(contact.unit_type == kind for kind in KINDS),
            memory.current and contact.unit_id in inputs.mask.targets,
        ))
    # A missing slot has known=0. Historical records have known=1 and current=0.
    result.extend([0.0] * (10 * (capacity - len(contacts))))
    if schema == PIVOT_SCHEMA:
        cue = report.incoming_fire_direction
        result.extend((cue is None, *(cue == sector for sector in Direction)))
    return tuple(map(float, result))


def goal_options(inputs: UnitDecisionInput, capacity: int) -> tuple[Goal | None, ...]:
    report = inputs.report
    row, col = report.own_unit.position
    size = report.terrain.size
    positions = [(row + dy, col + dx) for dy, dx in OFFSETS]
    positions.extend(report.terrain.starts)
    positions.extend(m.contact.position for m in enemies(report, capacity))
    options = [
        Goal.goto(x, y) if 0 <= x < size and 0 <= y < size else None for y, x in positions
    ]
    return (Goal.hold(), *options, *([None] * (10 + capacity - len(options))))


def execution_input(
    inputs: UnitDecisionInput, capacity: int, schema: int = LEGACY_SCHEMA,
    *, goal_free: bool = False,
) -> tuple[Observation, tuple[Action | None, ...]]:
    report, mask = inputs.report, inputs.mask
    if report.goal is None and not goal_free:
        raise ValueError("Execution requires a resolved goal")
    row, col = report.own_unit.position
    destination = None if goal_free else report.goal.destination
    y, x = destination or (row, col)
    goal = (float(destination is not None), (y - row) / report.terrain.size,
            (x - col) / report.terrain.size)
    actions = [Action.idle(), *(Action.move(direction) for direction in Direction)]
    actions.extend(
        Action.attack(m.contact.unit_id) if m.current else None
        for m in enemies(report, capacity)
    )
    actions.extend([None] * (9 + capacity - len(actions)))
    if schema == PIVOT_SCHEMA:
        actions.extend(Action.pivot(direction) for direction in Direction)
    legal = tuple(action is not None and mask.allows(action) for action in actions)
    return Observation(encode(inputs, capacity, schema) + goal, legal), tuple(actions)
