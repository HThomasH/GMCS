"""Record descriptive metrics from episode snapshots and tick events."""

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass

from gmcs.engine import IdleStatus, StateCheckpoint, TickEvent
from gmcs.game_state import GameState
from gmcs.interactions import InteractionStatus
from gmcs.movement import MoveStatus
from gmcs.perception import can_see_cell
from gmcs.scoring import surviving_values
from gmcs.units import Lifecycle, UnitState, UnitType


@dataclass(frozen=True, slots=True)
class UnitMetrics:
    unit_id: int
    team_id: int
    unit_type: UnitType
    active_at_start: bool
    active_at_end: bool
    initial_health: float
    final_health: float
    moves_succeeded: int
    attacks_hit: int
    damage_received: float = 0.0
    active_ticks: int = 0
    idle_ticks: int = 0


@dataclass(frozen=True, slots=True)
class TeamMetrics:
    team_id: int
    initial_units: int
    surviving_units: int
    initial_value: int
    surviving_value: int
    moves_succeeded: int
    attacks_hit: int
    damage_dealt: float = 0.0
    damage_received: float = 0.0
    active_unit_ticks: int = 0
    idle_unit_ticks: int = 0
    first_enemy_contact_tick: int | None = None
    first_enemy_contact_time: float | None = None


@dataclass(frozen=True, slots=True)
class EpisodeMetrics:
    ticks: int
    elapsed_time: float
    units: tuple[UnitMetrics, ...]
    teams: tuple[TeamMetrics, ...]


def _find_contacts(
    checkpoint: StateCheckpoint, contacts: dict[int, tuple[int, float]], tick: int, elapsed: float,
) -> None:
    if len(contacts) == len(checkpoint.teams):
        return
    active = tuple(unit for unit in checkpoint.units if unit.lifecycle is Lifecycle.ACTIVE)
    for snapshot in active:
        if snapshot.team_id in contacts:
            continue
        observer = UnitState(*snapshot)
        if any(
            enemy.team_id != observer.team_id
            and can_see_cell(
                checkpoint.terrain, observer, checkpoint.specs[observer.unit_type], enemy.position,
            )
            for enemy in active
        ):
            contacts[observer.team_id] = (tick, elapsed)


def collect_metrics(
    initial: GameState, final: GameState, events: Iterable[TickEvent],
) -> EpisodeMetrics:
    """Summarize a tick-zero prefix of engine events with matching endpoints.

    Activity counts units active at the start of each transition. Idle counts
    accepted IDLE actions, including defaults. Contact is first opposing
    visibility in a tick snapshot, including tick zero. Damage counts HP lost.
    """
    initial_values = surviving_values(initial)
    final_values = surviving_values(final)
    final_units = {unit.unit_id: unit for unit in final.units}
    if initial_values.keys() != final_values.keys() or final_units.keys() != {
        unit.unit_id for unit in initial.units
    }:
        raise ValueError("Metrics require snapshots from the same episode roster")

    moves: Counter[int] = Counter()
    hits: Counter[int] = Counter()
    active: Counter[int] = Counter()
    idle: Counter[int] = Counter()
    contacts: dict[int, tuple[int, float]] = {}
    checkpoint = StateCheckpoint.from_state(initial)
    if initial._episode_tick is not None and initial._episode_tick[1] != 0:
        raise ValueError("Metrics require the initial snapshot at tick zero")
    ticks = 0
    elapsed_time = 0.0
    episode = initial._episode_tick[0] if initial._episode_tick is not None else None
    _find_contacts(checkpoint, contacts, ticks, elapsed_time)
    for event in events:
        if event.tick != ticks + 1:
            raise ValueError("Metrics require consecutive events starting at tick one")
        if (
            event.episode is None or event.before != checkpoint or event.after is None
            or (episode is not None and event.episode is not episode)
        ):
            raise ValueError("Metrics require events from one episode matching the snapshots")
        episode = event.episode
        active.update(unit.unit_id for unit in checkpoint.units
                      if unit.lifecycle is Lifecycle.ACTIVE)
        for unit_id, status in event.outcomes.items():
            if status is MoveStatus.MOVED:
                moves[unit_id] += 1
            elif status is InteractionStatus.HIT:
                hits[unit_id] += 1
            elif status is IdleStatus.IDLED:
                idle[unit_id] += 1
        ticks = event.tick
        elapsed_time = event.elapsed_time
        checkpoint = event.after
        _find_contacts(checkpoint, contacts, ticks, elapsed_time)

    if (
        checkpoint != StateCheckpoint.from_state(final)
        or (
            final._episode_tick is not None and (
                final._episode_tick[1] != ticks
                or (episode is not None and final._episode_tick[0] is not episode)
            )
        )
    ):
        raise ValueError("Metrics require a final snapshot matching the last logged tick")

    units = []
    for unit in sorted(initial.units, key=lambda unit: unit.unit_id):
        end = final_units[unit.unit_id]
        if (unit.team_id, unit.unit_type) != (end.team_id, end.unit_type):
            raise ValueError("Metrics require consistent team and type for each unit")
        units.append(UnitMetrics(
            unit_id=unit.unit_id,
            team_id=unit.team_id,
            unit_type=unit.unit_type,
            active_at_start=unit.lifecycle is Lifecycle.ACTIVE,
            active_at_end=end.lifecycle is Lifecycle.ACTIVE,
            initial_health=unit.health,
            final_health=end.health,
            moves_succeeded=moves[unit.unit_id],
            attacks_hit=hits[unit.unit_id],
            damage_received=unit.health - end.health,
            active_ticks=active[unit.unit_id],
            idle_ticks=idle[unit.unit_id],
        ))

    teams = []
    for team_id in sorted(initial_values):
        members = [unit for unit in units if unit.team_id == team_id]
        contact_tick, contact_time = contacts.get(team_id, (None, None))
        teams.append(TeamMetrics(
            team_id=team_id,
            initial_units=sum(unit.active_at_start for unit in members),
            surviving_units=sum(unit.active_at_end for unit in members),
            initial_value=initial_values[team_id],
            surviving_value=final_values[team_id],
            moves_succeeded=sum(unit.moves_succeeded for unit in members),
            attacks_hit=sum(unit.attacks_hit for unit in members),
            damage_dealt=sum(unit.damage_received for unit in units if unit.team_id != team_id),
            damage_received=sum(unit.damage_received for unit in members),
            active_unit_ticks=sum(unit.active_ticks for unit in members),
            idle_unit_ticks=sum(unit.idle_ticks for unit in members),
            first_enemy_contact_tick=contact_tick,
            first_enemy_contact_time=contact_time,
        ))
    return EpisodeMetrics(ticks, elapsed_time, tuple(units), tuple(teams))
