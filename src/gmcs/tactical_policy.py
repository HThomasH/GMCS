"""Autonomous reference policy with private exploration and contact goals."""

from collections.abc import Mapping
from dataclasses import dataclass, field, fields, replace
from math import atan2, degrees, dist, isclose

from numpy.random import Generator

from gmcs.actions import Action, ActionKind, Direction
from gmcs.contact_policy import _pursuit_move
from gmcs.goals import Goal
from gmcs.movement import plan_move
from gmcs.observations import Contact, ContactMemory, UnitReport
from gmcs.perception import _intervening_cells
from gmcs.policies import UnitDecisionInput
from gmcs.reference_navigation import (
    _TERRAIN_BY_TYPE,
    _distances,
    _objective_region,
    _observed_occupancy,
    shortest_move,
)
from gmcs.terrain import Cell, Terrain
from gmcs.units import UnitSpec, UnitType

_HEADINGS = {direction: index * 45 for index, direction in enumerate(Direction)}
_CARDINAL_OFFSETS = ((-1, 0), (1, 0), (0, -1), (0, 1))


def _can_fire(terrain, kind, origin, heading, spec, target):
    if dist(origin, target) > min(spec.vision_range, spec.interaction_range):
        return False
    dr, dc = target[0] - origin[0], target[1] - origin[1]
    angle = abs((degrees(atan2(dc, -dr)) - heading + 180) % 360 - 180)
    limit = spec.field_of_view / 2
    if (dr or dc) and angle > limit and not isclose(angle, limit, rel_tol=1e-12):
        return False
    return kind is UnitType.DRONE or all(
        terrain.cells[row * terrain.size + col] != Terrain.MOUNTAIN
        for row, col in _intervening_cells(origin, target)
    )


@dataclass(frozen=True, slots=True)
class Doctrine:
    """Tactical choices that training may change. The defaults are the scripted policy.

    Regrouping and pace apply only while a unit explores, with no enemy, recent
    sighting or incoming fire to react to.
    """

    # Probability of waiting when fewer than group_size allies are visible nearby.
    regroup: float = 0.0
    group_size: float = 1.0
    group_radius: float = 3.0
    # Probability of waiting at any time, which slows a unit type down.
    pace: float = 0.0
    # Regrouping and pace stop applying at this tick.
    patience: float = 200.0
    # Weight of keeping away from allies when choosing a waypoint. Negative attracts.
    spacing: float = 1.0
    # Weight of progress toward the opposing region when choosing a waypoint.
    advance: float = 1.0
    # Multiply the estimated enemy fire when deciding whether to retreat.
    caution: float = 1.0
    # Probability of holding a safe position instead of chasing a visible enemy.
    restraint: float = 0.0

    def __post_init__(self) -> None:
        for item in fields(self):
            low, high = DOCTRINE_BOUNDS[item.name]
            value = getattr(self, item.name)
            if not isinstance(value, (int, float)) or not low <= value <= high:
                raise ValueError(f"{item.name} must be in [{low}, {high}]")


DOCTRINE_BOUNDS = {
    "regroup": (0.0, 0.95), "group_size": (1.0, 4.0), "group_radius": (1.5, 6.0),
    "pace": (0.0, 0.95), "patience": (0.0, 360.0), "spacing": (-3.0, 3.0),
    "advance": (0.0, 3.0), "caution": (0.0, 3.0), "restraint": (0.0, 1.0),
}


@dataclass
class TacticalPolicy:
    """Create one instance per unit and episode. The catalog contains public static stats."""

    specs: Mapping[UnitType, UnitSpec]
    doctrine: Doctrine = Doctrine()
    _seen: dict[Cell, int] = field(default_factory=dict, init=False)
    _target: int | None = field(default=None, init=False)
    _intent: str = field(default="explore", init=False)
    _waypoint: Cell | None = field(default=None, init=False)
    _search_cell: Cell | None = field(default=None, init=False)
    _search_until: int = field(default=-1, init=False)
    _cue_direction: Direction | None = field(default=None, init=False)
    _attempted_move: tuple[Cell, int] | None = field(default=None, init=False)
    _blocked: int = field(default=0, init=False)
    _avoid: Cell | None = field(default=None, init=False)

    def _exposure(self, report: UnitReport, cell: Cell, enemies: tuple[Contact, ...]) -> float:
        # A visible enemy may be ready. Only its last reported heading and
        # public catalog are used for this conservative one-tick estimate.
        total = 0.0
        for enemy in enemies:
            kind = UnitType(enemy.unit_type)
            spec = self.specs[kind]
            if _can_fire(report.terrain, kind, enemy.position, enemy.orientation, spec, cell):
                total += spec.damage
        return total

    def _relocate(self, inputs, enemies, danger, *, lethal):
        report, mask = inputs.report, inputs.mask
        own = report.own_unit
        kind = UnitType(own.unit_type)
        occupied = _observed_occupancy(report)
        choices = []
        for direction in mask.directions:
            plan = plan_move(own.position, direction)
            if plan.destination in occupied:
                continue
            exposure = self._exposure(report, plan.destination, enemies)
            retains_shot = any(
                _can_fire(report.terrain, kind, plan.destination, plan.heading,
                          report.own_spec, enemy.position)
                for enemy in enemies
            )
            if exposure < danger and (lethal or retains_shot):
                choices.append(((exposure >= own.health, not retains_shot, exposure, plan.distance),
                                direction))
        return min(choices, key=lambda item: item[0])[1] if choices else None

    def _pick_waypoint(self, report, origin, search_cell, rng):
        terrain = report.terrain
        occupied = _observed_occupancy(report)
        allowed = _TERRAIN_BY_TYPE.get(UnitType(report.own_unit.unit_type))
        lookahead = max(2, 2 * report.own_spec.vision_range)
        reachable = _distances(terrain, allowed, occupied, (origin,), max_cost=lookahead)
        radius = max(1, int(report.own_spec.vision_range / 2))
        allies = [m.contact.position for m in report.contacts
                  if m.current and m.contact.team_id == report.own_unit.team_id]
        center = terrain.starts[_objective_region(report)]
        center_unseen = center not in self._seen
        if search_cell is None:
            candidates = [cell for cell in reachable if cell != origin and cell != self._avoid]
        else:
            candidates = [cell for cell in reachable if cell != origin and cell != self._avoid
                          and dist(cell, search_cell) <= report.own_spec.vision_range]
        if not candidates:
            return None

        def rank(cell):
            row, col = cell
            samples = [cell, *((row + dr * radius, col + dc * radius)
                               for dr, dc in _CARDINAL_OFFSETS)]
            freshness = sum(
                1.0 if pos not in self._seen else min(0.5, (report.tick - self._seen[pos]) / 64)
                for pos in samples if all(0 <= n < terrain.size for n in pos)
            )
            crowded = sum(dist(cell, ally) < radius for ally in allies)
            # Novelty is balanced against progress through the map. A search
            # waypoint stays near the report that prompted it.
            if search_cell is not None:
                return (-dist(cell, search_cell), freshness, -reachable[cell], rng.random())
            progress = (dist(origin, center) - dist(cell, center)) / radius if center_unseen else 0
            value = freshness + self.doctrine.advance * progress - self.doctrine.spacing * crowded
            return (value, -reachable[cell], rng.random())

        return max(sorted(candidates), key=rank)

    def _navigate(self, inputs, intent, search_cell, rng):
        report, mask = inputs.report, inputs.mask
        position = report.own_unit.position
        if intent != self._intent or search_cell != self._search_cell:
            self._intent, self._search_cell = intent, search_cell
            self._waypoint, self._avoid, self._blocked = None, None, 0
        if self._waypoint == position:
            self._waypoint = None
        if not mask.directions:
            return Action.idle()
        if self._blocked >= 2:
            self._avoid, self._waypoint, self._blocked = self._waypoint, None, 0
        if self._waypoint is None:
            self._waypoint = self._pick_waypoint(report, position, search_cell, rng)
        if self._waypoint is None:
            return Action.idle()
        row, col = self._waypoint
        direction = shortest_move(replace(inputs, report=replace(report, goal=Goal.goto(col, row))))
        if direction is None:
            self._blocked += 1
            return Action.idle()
        return Action.move(direction)

    def _search(self, inputs, remembered: ContactMemory | None, rng):
        report, mask = inputs.report, inputs.mask
        own, terrain = report.own_unit, report.terrain
        cue = report.incoming_fire_direction
        if remembered is not None and report.tick - remembered.observed_tick <= 8:
            target = remembered.contact.position
            # A currently visible empty location has already been checked.
            if not report.visible_cells[target[0] * terrain.size + target[1]]:
                self._search_until = remembered.observed_tick + 8
                return self._navigate(inputs, "search", target, rng)
        if cue is not None:
            cell = own.position
            for _ in range(max(1, int(report.own_spec.vision_range / 2))):
                candidate = plan_move(cell, cue).destination
                if all(0 <= n < terrain.size for n in candidate):
                    cell = candidate
            continuing = (self._intent == "cue" and self._search_until >= report.tick
                          and self._cue_direction == cue)
            self._search_until = report.tick + 4
            self._cue_direction = cue
            if not continuing:
                self._intent, self._search_cell, self._waypoint = "cue", cell, None
                angle = abs((_HEADINGS[cue] - own.orientation + 180) % 360 - 180)
                pivot = Action.pivot(cue)
                if angle > report.own_spec.field_of_view / 2 and mask.allows(pivot):
                    return pivot
        if self._intent == "cue" and self._search_until >= report.tick:
            return self._navigate(inputs, "cue", self._search_cell, rng)
        if self._waits(report, rng):
            return Action.idle()
        return self._navigate(inputs, "explore", None, rng)

    def _waits(self, report, rng):
        doctrine = self.doctrine
        if report.tick >= doctrine.patience:
            return False
        # Draw only when needed so that the default doctrine keeps its random stream.
        if doctrine.pace > 0 and rng.random() < doctrine.pace:
            return True
        if doctrine.regroup <= 0:
            return False
        own = report.own_unit
        nearby = sum(
            memory.current and memory.contact.team_id == own.team_id
            and dist(memory.contact.position, own.position) <= doctrine.group_radius
            for memory in report.contacts
        )
        return nearby < round(doctrine.group_size) and rng.random() < doctrine.regroup

    def decide(self, inputs: UnitDecisionInput, rng: Generator, *, autonomous: bool) -> Action:
        report = inputs.report
        own = report.own_unit
        size = report.terrain.size
        self._seen.update((divmod(i, size), report.tick)
                          for i, visible in enumerate(report.visible_cells) if visible)
        if self._attempted_move is not None:
            origin, tick = self._attempted_move
            if report.tick > tick:
                self._blocked = self._blocked + 1 if origin == own.position else 0
        self._attempted_move = None
        action = self._decide(inputs, rng, autonomous)
        if action.kind is ActionKind.MOVE:
            self._attempted_move = (own.position, report.tick)
        return action

    def _decide(self, inputs, rng, autonomous):
        report, mask = inputs.report, inputs.mask
        own = report.own_unit
        memories = tuple(m for m in report.contacts if m.contact.team_id != own.team_id)
        enemies = tuple(m.contact for m in memories if m.current)
        visible = {enemy.unit_id: enemy for enemy in enemies}
        legal = tuple(visible[target] for target in mask.targets if target in visible)
        decisive = tuple(enemy for enemy in legal if enemy.health <= report.own_spec.damage)
        if decisive:
            target = max(decisive, key=lambda enemy: (
                self.specs[UnitType(enemy.unit_type)].point_value, enemy.unit_id == self._target,
                -dist(own.position, enemy.position), -enemy.unit_id,
            ))
            self._target = target.unit_id
            return Action.attack(target.unit_id)

        if enemies:
            if self._intent != "engage":
                self._intent, self._waypoint, self._blocked = "engage", None, 0
            danger = self._exposure(report, own.position, enemies)
            lethal = danger > 0 and danger * self.doctrine.caution >= own.health
            if lethal:
                direction = self._relocate(inputs, enemies, danger, lethal=True)
                if direction is not None:
                    return Action.move(direction)
            if legal:
                target = min(legal, key=lambda enemy: (
                    enemy.unit_id != self._target, dist(own.position, enemy.position),
                    enemy.unit_id,
                ))
                self._target = target.unit_id
                return Action.attack(target.unit_id)

            target = visible.get(self._target)
            if target is None:
                target = min(enemies, key=lambda enemy: (
                    dist(own.position, enemy.position), enemy.unit_id,
                ))
            self._target = target.unit_id
            in_range = any(dist(own.position, enemy.position)
                           <= report.own_spec.interaction_range for enemy in enemies)
            if in_range:
                direction = (
                    self._relocate(inputs, enemies, danger, lethal=False) if danger else None
                )
            elif not danger and self.doctrine.restraint > 0 and (
                rng.random() < self.doctrine.restraint
            ):
                direction = None
            else:
                def rank(cell):
                    return self._exposure(report, cell, enemies), -dist(cell, target.position)

                direction = _pursuit_move(inputs, (target,), firing_rank=rank)
                if direction is None and len(enemies) > 1:
                    direction = _pursuit_move(
                        inputs, enemies, firing_rank=lambda cell: (
                            self._exposure(report, cell, enemies),
                            -min(dist(cell, enemy.position) for enemy in enemies),
                        ),
                    )
            return Action.move(direction) if direction is not None else Action.idle()

        if not autonomous:
            direction = shortest_move(inputs)
            return Action.move(direction) if direction is not None else Action.idle()
        recent = (m for m in memories if report.tick - m.observed_tick <= 8)
        remembered = max(recent, key=lambda m: (m.contact.unit_id == self._target,
                                               m.observed_tick), default=None)
        return self._search(inputs, remembered, rng)
