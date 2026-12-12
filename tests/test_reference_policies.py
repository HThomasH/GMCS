from dataclasses import replace

from numpy.random import default_rng

from gmcs.actions import Action, ActionMask, Direction
from gmcs.communication import ControllerReport
from gmcs.goals import Goal
from gmcs.observations import (
    Contact,
    ContactMemory,
    OwnUnitView,
    TerrainView,
    UnitReport,
    UnitSpecView,
)
from gmcs.policies import UnitDecisionInput
from gmcs.reference_policies import (
    direct_destination_controller,
    random_legal_policies,
    rule_based_policies,
    stationary_policies,
)
from gmcs.terrain import Terrain


def inputs(mask=None, goal=None):
    report = UnitReport(
        0, TerrainView(5, bytes(25), ((0, 0), (4, 4))),
        OwnUnitView(0, 0, "tank", (2, 2), 0, 10, 0, 0, "active"),
        UnitSpecView(10, 1, 1, 1, 2, 360, 1, 1), bytes(25), (), (), goal,
    )
    return UnitDecisionInput(report, mask or ActionMask(
        (True, False, True, False, False, False, False, False),
        (8, 3), (True, True), True,
    ))


def test_random_actions_are_reproducible_uniform_and_legal():
    decision = inputs(goal=Goal.goto(4, 4))
    policy = random_legal_policies()
    def sample(seed):
        rng = default_rng(seed)
        return [policy.decide(decision, rng, autonomous=False) for _ in range(5000)]
    actions = sample(42)
    assert actions == sample(42)
    expected = {Action.move(Direction.N), Action.move(Direction.E),
                Action.attack(8), Action.attack(3), Action.idle()}
    assert set(actions) == expected
    assert all(850 < actions.count(action) < 1150 for action in expected)


def test_autonomous_random_goal_never_selects_current_cell():
    policy = random_legal_policies()
    rng = default_rng(3)
    decision = inputs()
    assert all(policy.goal(decision, rng).destination != (2, 2) for _ in range(200))


def test_stationary_and_rule_policies_respect_goal_and_mask():
    rng = default_rng(9)
    decision = inputs(goal=Goal.goto(4, 4))
    assert stationary_policies().decide(decision, rng, autonomous=False) == Action.idle()
    assert rule_based_policies().decide(decision, rng, autonomous=False) == Action.attack(3)
    no_attacks = replace(decision, report=replace(decision.report, goal=Goal.goto(4, 2)),
                         mask=replace(decision.mask, attacks=(False, False)))
    assert rule_based_policies().decide(no_attacks, rng, autonomous=False) == (
        Action.move(Direction.E)
    )
    away = replace(no_attacks, report=replace(no_attacks.report, goal=Goal.goto(2, 3)),
                   mask=replace(no_attacks.mask, moves=(True, False, False, False,
                                                       False, False, False, False)))
    assert rule_based_policies().decide(away, rng, autonomous=False) == Action.idle()
    hold = replace(decision, report=replace(decision.report, goal=Goal.hold()))
    assert rule_based_policies().decide(hold, rng, autonomous=False) == Action.attack(3)


def test_direct_controller_assigns_only_reported_units():
    unit = inputs().report
    unit = replace(unit, own_unit=replace(unit.own_unit, team_id=8, position=(1, 1)))
    other = replace(unit, own_unit=replace(unit.own_unit, unit_id=7, position=(3, 3)))
    dead = replace(unit, own_unit=replace(unit.own_unit, unit_id=9, lifecycle="destroyed"))
    report = ControllerReport(0, 5, 8, (), (unit, other, dead), ())
    assigned = direct_destination_controller(report, default_rng(1))
    assert {key: value.goal for key, value in assigned.items()} == {
        0: Goal.goto(4, 4), 7: Goal.goto(0, 0),
    }


def test_routes_around_mountains_when_step_cannot_reduce_direct_distance():
    cells = bytearray(25)
    for row in (1, 2, 3):
        cells[row * 5 + 1] = Terrain.MOUNTAIN
    legal = ActionMask(tuple(direction in (Direction.N, Direction.S) for direction in Direction),
                       (), (), True)
    decision = inputs(mask=legal, goal=Goal.goto(2, 2))
    report = replace(
        decision.report,
        terrain=replace(decision.report.terrain, cells=bytes(cells)),
        own_unit=replace(decision.report.own_unit, position=(2, 0)),
    )
    action = rule_based_policies().decide(
        replace(decision, report=report), default_rng(3), autonomous=False,
    )
    assert action == Action.move(Direction.N)


def test_routes_around_a_confirmed_blocker_only():
    legal = ActionMask(
        tuple(direction in (Direction.N, Direction.E, Direction.S) for direction in Direction),
        (), (), True,
    )
    decision = inputs(mask=legal, goal=Goal.goto(4, 2))
    blocker = Contact(10, 0, "tank", (2, 3), 90, 10)
    policy = rule_based_policies()
    rng = default_rng(3)

    def choose(current):
        report = replace(decision.report, contacts=(ContactMemory(blocker, 0, current),))
        return policy.decide(replace(decision, report=report), rng, autonomous=False)

    assert choose(current=True) == Action.move(Direction.N)
    assert choose(current=False) == Action.move(Direction.E)


def test_holds_firing_position_while_enemy_is_in_range_and_attack_is_cooling_down():
    legal = ActionMask(tuple(direction is Direction.E for direction in Direction), (), (), True)
    decision = inputs(mask=legal, goal=Goal.goto(4, 2))
    opponent = Contact(3, 1, "tank", (2, 3), 270, 10)
    report = replace(
        decision.report,
        contacts=(ContactMemory(opponent, 0, True),),
        own_unit=replace(decision.report.own_unit, attack_cooldown=1),
    )
    assert rule_based_policies().decide(
        replace(decision, report=report), default_rng(3), autonomous=False,
    ) == Action.idle()


def test_mirrored_ship_goals_are_on_water_and_remain_stable_past_middle():
    base = inputs().report
    starts = ((1, 1), (2, 2))
    cells = bytes(Terrain.WATER if index % 5 in (0, 4) else Terrain.LAND for index in range(25))
    base = replace(base, terrain=TerrainView(5, cells, starts))
    ship = replace(base.own_unit, unit_type="ship", position=(1, 0))
    first = replace(base, own_unit=ship, deployment=(1, 0))
    second = replace(base, own_unit=replace(ship, position=(3, 4)), deployment=(3, 4))
    policy = rule_based_policies()
    rng = default_rng(3)

    def goal(report):
        return policy.goal(UnitDecisionInput(report, inputs().mask), rng)

    a, b = goal(first).destination, goal(second).destination
    assert b == tuple(4 - coordinate for coordinate in a)
    assert all(cells[row * 5 + col] == Terrain.WATER for row, col in (a, b))
    assert goal(replace(first, own_unit=replace(ship, position=(4, 4)))) == goal(first)


def test_controller_keeps_a_ship_waypoint_until_arrival_and_retries_blocked_patrol():
    base = inputs().report
    cells = bytes(Terrain.WATER if index in (11, 12, 13) else Terrain.LAND
                  for index in range(25))
    ship = replace(base.own_unit, unit_type="ship", position=(2, 1))
    west = Goal.goto(1, 2)
    middle = Goal.goto(2, 2)
    east = Goal.goto(3, 2)
    blocker = Contact(10, 1, "ship", (2, 2), 90, 10)
    blocked = replace(
        base, terrain=replace(base.terrain, cells=cells), own_unit=ship, goal=west,
        contacts=(ContactMemory(blocker, 0, True),), parameters=(("example", 1),),
    )
    rng = default_rng(3)

    def assign(unit):
        controller = ControllerReport(unit.tick, 0, 0, (), (unit,), ())
        return direct_destination_controller(controller, rng)[0]

    assert assign(blocked).goal == west  # A contact occupies the only route east.
    cleared = replace(blocked, tick=1, contacts=(ContactMemory(blocker, 0, False),))
    next_instruction = assign(cleared)
    assert next_instruction.goal == middle
    assert next_instruction.parameters == blocked.parameters
    traveling = replace(cleared, goal=next_instruction.goal)
    assert assign(traveling).goal == middle
    arrived = replace(traveling, own_unit=replace(ship, position=middle.destination))
    assert assign(arrived).goal == east
    assert assign(replace(arrived, goal=Goal.hold())).goal == Goal.hold()


def test_controller_sweeps_coastal_cells_in_opposite_orders():
    base = inputs().report
    cells = bytes(Terrain.LAND if index == 12 else Terrain.WATER for index in range(25))
    ship = replace(base.own_unit, unit_type="ship", position=(2, 1))
    west = Goal.goto(1, 2)
    north = Goal.goto(2, 1)
    east = Goal.goto(3, 2)
    south = Goal.goto(2, 3)
    base = replace(base, terrain=replace(base.terrain, cells=cells), own_unit=ship, goal=west)
    rng = default_rng(3)

    for deployment, expected in (
        ((0, 0), (north, east, south, west)), ((4, 4), (south, east, north, west)),
    ):
        unit = replace(base, deployment=deployment)
        for goal in expected:
            report = ControllerReport(unit.tick, 0, 0, (), (unit,), ())
            instruction = direct_destination_controller(report, rng)[0]
            assert instruction.goal == goal
            unit = replace(unit, goal=goal, own_unit=replace(ship, position=goal.destination))

