from dataclasses import replace
from math import dist

from numpy.random import default_rng

from gmcs.actions import Action, ActionMask, Direction
from gmcs.contact_policy import ContactPursuitPolicy
from gmcs.movement import plan_move
from gmcs.observations import (
    Contact,
    ContactMemory,
    OwnUnitView,
    TerrainView,
    UnitReport,
    UnitSpecView,
)
from gmcs.policies import UnitDecisionInput
from gmcs.terrain import Terrain


def decision(position=(27, 30), kind="drone", enemies=((24, 28),), cells=None):
    terrain = TerrainView(32, bytes(1024) if cells is None else bytes(cells), ((0, 0), (30, 30)))
    own = OwnUnitView(7, 0, kind, position, 225, 45, 4, 0, "active")
    spec = UnitSpecView(45, 12, 1, 3, 5, 360 if kind == "drone" else 90, 1, 1)
    contacts = tuple(ContactMemory(Contact(i + 12, 1, "ship", p, 0, 200), 31, True)
                     for i, p in enumerate(enemies))
    report = UnitReport(31, terrain, own, spec, bytes(1024), contacts, ())
    mask = ActionMask((True,) * 8, (), (), True, (True,) * 8)
    return UnitDecisionInput(report, mask)


def choose(inputs, seed=42):
    return ContactPursuitPolicy().decide(inputs, default_rng(seed), autonomous=True)


def test_drone_pursues_visible_out_of_range_ship():
    inputs = decision()
    action = choose(inputs)
    assert action.kind == "move"
    destination = plan_move(inputs.report.own_unit.position, action.direction).destination
    assert dist(destination, (24, 28)) <= 3
    assert inputs.mask.allows(action)


def test_tank_holds_visible_target_during_reload():
    inputs = decision((24, 18), "tank", ((24, 14), (25, 15), (24, 15)))
    assert choose(inputs) == Action.idle()


def test_shot_and_fresh_cue_take_priority_over_pursuit():
    inputs = decision(kind="tank")
    report = replace(inputs.report, incoming_fire_direction=Direction.N)
    inputs = replace(inputs, report=report)
    assert choose(inputs) == Action.pivot(Direction.N)
    attack_mask = replace(inputs.mask, target_ids=(12,), attacks=(True,))
    assert choose(replace(inputs, mask=attack_mask)) == Action.attack(12)


def test_stale_contact_does_not_change_fallback_rng():
    inputs = decision()
    stale = replace(inputs.report.contacts[0], current=False)
    without = replace(inputs, report=replace(inputs.report, contacts=()))
    with_stale = replace(inputs, report=replace(inputs.report, contacts=(stale,)))
    assert [choose(with_stale, n) for n in range(20)] == [choose(without, n) for n in range(20)]


def test_mask_and_corner_restrictions_prevent_invalid_pursuit():
    cells = bytearray(1024)
    cells[26 * 32 + 30] = Terrain.MOUNTAIN
    cells[27 * 32 + 29] = Terrain.MOUNTAIN
    inputs = decision(kind="tank", cells=cells)
    # NW would cut through blocked flanks; no other move is enabled.
    mask = replace(inputs.mask, moves=tuple(d == Direction.NW for d in Direction))
    inputs = replace(inputs, mask=mask)
    assert choose(inputs) == Action.idle()


def test_no_reachable_firing_cell_holds():
    cells = bytearray([Terrain.MOUNTAIN] * 1024)
    cells[27 * 32 + 30] = Terrain.LAND
    inputs = decision(kind="tank", cells=cells)
    assert choose(inputs) == Action.idle()


def test_options_list_the_equally_likely_choices_without_randomness():
    roaming = decision(enemies=())
    options = ContactPursuitPolicy().options(roaming)
    assert options == tuple(map(Action.move, Direction))
    assert {choose(roaming, seed) for seed in range(100)} == set(options)
    rng = default_rng(42)
    before = rng.bit_generator.state
    single = decision((24, 18), "tank", ((24, 15),))
    assert ContactPursuitPolicy().decide(single, rng, autonomous=True) == Action.idle()
    assert ContactPursuitPolicy().options(single) == (Action.idle(),)
    assert rng.bit_generator.state == before
