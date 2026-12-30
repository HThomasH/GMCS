"""Knowledge and orders of a commander, for a hive and for independent units."""

from dataclasses import replace
from pathlib import Path

import pytest
from numpy.random import default_rng

torch = pytest.importorskip("torch")

from test_tactical_policy import CATALOG, contact, observation  # noqa: E402

from gmcs.actions import Action, ActionKind, Direction  # noqa: E402
from gmcs.individual import experiment  # noqa: E402
from gmcs.individual.command import (  # noqa: E402
    ENEMY,
    ENGAGE,
    OWN,
    RULE,
    command_width,
    engage,
    order_count,
    sightings,
)
from gmcs.individual.encoding import PIVOT_SCHEMA  # noqa: E402
from gmcs.individual.policy import Architecture, Roster, command, commander  # noqa: E402
from gmcs.squad_policy import SquadPolicy  # noqa: E402
from gmcs.units import UnitType  # noqa: E402

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def team():
    """A tank that sees nothing and a drone that sees an enemy tank."""
    tank = observation(targets=())
    drone = observation(contact((2, 6)), kind=UnitType.DRONE, position=(3, 3), health=45)
    report = replace(drone.report, own_unit=replace(drone.report.own_unit, unit_id=1))
    return {0: tank, 1: replace(drone, report=report)}


def decide(kind, views, order=RULE):
    """Play one tick with a network that always picks the given order when it is legal."""
    spec = Architecture(8, 4, 8, False, True, execution_mode="command", command=kind,
                        base_policy="squad", policy_schema=PIVOT_SCHEMA, rule_exploration=0.05)
    roster = Roster(spec, 1, 2, CATALOG)
    with torch.no_grad():
        for model in roster.types.values():
            model.execution.actor.bias[order] = 1000.0
    units = [roster.agent(v.report.own_unit.unit_type.value, uid) for uid, v in views.items()]
    streams = {uid: default_rng(uid) for uid in views}
    if kind == "hive":
        actions = command(commander(units), units, views, (), streams)
    else:
        actions = {u.unit_id: u.decide(views[u.unit_id], streams[u.unit_id], autonomous=True)
                   for u in units}
    return actions, {u.unit_id: u.last["execution"].observation for u in units}


def test_only_a_hive_can_send_a_unit_toward_an_enemy_seen_by_another():
    actions, seen = decide("hive", team(), ENGAGE)
    assert actions[0] == Action.move(Direction.N)
    assert seen[0].mask[ENGAGE] and seen[0].features[OWN] == 1
    _, alone = decide("independent", team(), ENGAGE)
    assert not alone[0].mask[ENGAGE] and alone[0].features[OWN] == 0
    assert alone[1].mask[ENGAGE]


def test_a_shared_sighting_never_enables_an_attack():
    near = contact((6, 4))
    views = team()
    views[1] = replace(views[1], report=replace(views[1].report, contacts=(near,)))
    actions, _ = decide("hive", views, ENGAGE)
    assert actions[0].kind is not ActionKind.ATTACK
    legal = replace(observation(near, targets=(10,)))
    assert engage(legal, near) == Action.attack(10)


@pytest.mark.parametrize("kind", ("hive", "independent"))
def test_following_the_rule_gives_the_squad_action(kind):
    views = {0: observation(contact((6, 4)), targets=(10,)), 1: team()[1]}
    actions, _ = decide(kind, views)
    rule = SquadPolicy(CATALOG).decide(views[0], default_rng(0), autonomous=True)
    assert actions[0] == rule == Action.attack(10)
    pursuit = SquadPolicy(CATALOG).decide(views[1], default_rng(0), autonomous=True)
    assert actions[1] == pursuit and pursuit.kind is ActionKind.MOVE


def test_a_sighting_expires_when_a_commanded_unit_sees_its_cell_empty():
    old = contact((2, 6), current=False, tick=10)
    fresh = contact((2, 5), current=False, tick=15)
    first, second = observation(old).report, observation(fresh).report
    assert sightings({0: first, 1: second}) == {10: fresh}
    cells = bytearray(169)
    cells[2 * 13 + 5] = 1
    assert sightings({0: first, 1: replace(second, visible_cells=bytes(cells))}) == {}


def test_later_units_know_the_orders_already_given():
    enemy = contact((6, 4))
    views = {0: observation(enemy, targets=(10,)), 1: team()[1]}
    _, seen = decide("hive", views, ENGAGE)
    assert seen[1].features[OWN + ENEMY - 1] == 0.5


def test_the_pilot_and_its_control_differ_only_in_command(monkeypatch):
    # The frozen opponents are generated files outside source control.
    monkeypatch.setattr(experiment, "_trained_opponents", lambda *_: {})
    hive, alone = (experiment.load(CONFIGS / f"hive_pilot{name}.yaml")
                   for name in ("", "_independent"))
    assert (hive.architecture.command, alone.architecture.command) == ("hive", "independent")
    assert replace(hive.architecture, command="independent") == alone.architecture
    assert hive.settings == alone.settings
    capacity = hive.architecture.capacity
    networks = [Roster(e.architecture, 3, 4, e.scenario.specs) for e in (hive, alone)]
    assert networks[0].fingerprint() == networks[1].fingerprint()
    head = networks[0].types["tank"].execution
    assert head.encoder.in_features == command_width(capacity)
    assert head.actor.out_features == order_count(capacity)
