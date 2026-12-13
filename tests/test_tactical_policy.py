"""Verify tactical decisions with small, authorized observation fixtures."""

from dataclasses import replace

from numpy.random import default_rng

from gmcs.actions import Action, ActionKind, ActionMask, Direction
from gmcs.observations import Contact, ContactMemory, OwnUnitView, TerrainView, UnitReport
from gmcs.policies import UnitDecisionInput
from gmcs.tactical_policy import TacticalPolicy
from gmcs.units import UnitSpec, UnitType

CATALOG = {
    UnitType.TANK: UnitSpec(90, 45, 1 / 4.5, 3, 5, 120, 1, 3),
    UnitType.SHIP: UnitSpec(200, 20, 1 / 3, 4, 6, 180, 2, 4),
    UnitType.DRONE: UnitSpec(45, 12, 1, 3, 8, 360, 3, 2),
}


def observation(*memories, tick=20, health=90, cooldown=0, kind=UnitType.TANK,
                moves=None, targets=(), position=(6, 6), terrain_code=0):
    terrain = TerrainView(13, bytes([terrain_code]) * 169, ((10, 6), (1, 6)))
    own = OwnUnitView(0, 0, kind, position, 270, health, cooldown, 0, "active")
    report = UnitReport(tick, terrain, own, CATALOG[kind], bytes(169), memories, ())
    mask = ActionMask(
        (True,) * 8 if moves is None else tuple(direction in moves for direction in Direction),
        targets, (True,) * len(targets), True, (True,) * 8,
    )
    return UnitDecisionInput(report, mask)


def contact(position, *, uid=10, current=True, tick=20, kind=UnitType.TANK,
            heading=90, health=90):
    return ContactMemory(Contact(uid, 1, kind, position, heading, health), tick, current)


def decide(policy, inputs, seed=42):
    return policy.decide(inputs, default_rng(seed), autonomous=True)


def test_lethal_exposure_during_reload_produces_a_legal_escape():
    policy = TacticalPolicy(CATALOG)
    inputs = observation(contact((6, 3)), health=45, cooldown=3.5,
                         moves=(Direction.N, Direction.NE, Direction.E))
    result = decide(policy, inputs)
    assert result.kind is ActionKind.MOVE
    assert inputs.mask.allows(result)
    assert result.direction in (Direction.N, Direction.NE, Direction.E)


def test_ship_keeps_a_safe_firing_position_during_reload():
    inputs = observation(contact((6, 2)), health=200, cooldown=2.5,
                         kind=UnitType.SHIP, terrain_code=1)
    assert decide(TacticalPolicy(CATALOG), inputs) == Action.idle()


def test_instant_kill_takes_priority_over_retreat():
    inputs = observation(contact((6, 3), health=45), health=45, targets=(10,))
    assert decide(TacticalPolicy(CATALOG), inputs) == Action.attack(10)


def test_fresh_memory_can_guide_pursuit_but_cannot_enable_an_attack():
    policy = TacticalPolicy(CATALOG)
    inputs = observation(contact((3, 6), current=False, tick=19),
                         moves=(Direction.N, Direction.S))
    assert decide(policy, inputs) == Action.move(Direction.N)
    assert policy._intent == "search"
    expired = replace(inputs, report=replace(inputs.report, tick=40))
    decide(policy, expired)
    assert policy._intent == "explore"


def test_exploration_goal_persists_and_state_is_local_to_one_unit():
    policy, other = TacticalPolicy(CATALOG), TacticalPolicy(CATALOG)
    inputs = observation()
    first = decide(policy, inputs)
    waypoint = policy._waypoint
    assert waypoint is not None
    assert first.kind is ActionKind.MOVE
    cooldown = replace(
        inputs, report=replace(inputs.report, tick=21),
        mask=replace(inputs.mask, moves=(False,) * 8),
    )
    assert decide(policy, cooldown) == Action.idle()
    assert policy._waypoint == waypoint
    assert other._waypoint is None and not other._seen


def test_directional_hit_hint_prompts_a_pivot_then_a_search():
    policy = TacticalPolicy(CATALOG)
    inputs = observation(moves=(Direction.E, Direction.W))
    inputs = replace(inputs, report=replace(inputs.report, incoming_fire_direction=Direction.E))
    assert decide(policy, inputs) == Action.pivot(Direction.E)
    followup = replace(inputs, report=replace(
        inputs.report, tick=21, incoming_fire_direction=None,
        own_unit=replace(inputs.report.own_unit, orientation=90),
    ))
    assert decide(policy, followup) == Action.move(Direction.E)


def test_stalled_exploration_selects_another_waypoint():
    policy = TacticalPolicy(CATALOG)
    inputs = observation()
    assert decide(policy, inputs).kind is ActionKind.MOVE
    waypoint = policy._waypoint
    for tick in (21, 22):
        stalled = replace(inputs, report=replace(inputs.report, tick=tick))
        assert decide(policy, stalled).kind is ActionKind.MOVE
    assert policy._waypoint != waypoint


def test_exploration_follows_the_action_mask_and_avoids_a_visible_ally():
    ally = contact((5, 6), uid=1)
    ally = replace(ally, contact=replace(ally.contact, team_id=0))
    inputs = observation(ally, moves=(Direction.N,))
    assert decide(TacticalPolicy(CATALOG), inputs) == Action.idle()


def test_exploration_leaves_the_opposing_anchor_once_observed():
    policy = TacticalPolicy(CATALOG)
    inputs = observation(position=(1, 6), tick=100)
    report = replace(inputs.report, deployment=(10, 6))
    policy._seen.update({(row, col): 0 for row in range(7) for col in range(13)})
    destination = policy._pick_waypoint(report, (1, 6), None, default_rng(42))
    assert destination is not None
    assert destination[0] >= 7
