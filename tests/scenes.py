"""Small scenes shared by the simulator tests."""

from dataclasses import replace

import numpy as np

from gmcs.simulator import ALLY, ENEMY, FIXED, OWN, Brain, Game, World, shape
from gmcs.terrain import TerrainMap
from gmcs.units import UnitSpec, UnitState, UnitType

TANK, SHIP, DRONE = UnitType
ISLAND = TerrainMap.from_ascii("""\
~~~~~~~~
~......~
~......~
~..^^..~
~..^^..~
~......~
~......~
~~~~~~~~
""")
PLAIN = TerrainMap.from_ascii(
    ["~" * 16] * 2 + ["~~" + "." * 12 + "~~"] * 12 + ["~" * 16] * 2)
# The unit catalog of game revision 11.
CATALOG = {
    TANK: UnitSpec(90, 45, 1 / 4.5, 3, 5, 120, 1, 3),
    SHIP: UnitSpec(200, 20, 1 / 3, 4, 6, 180, 2, 4),
    DRONE: UnitSpec(45, 12, 1, 3, 8, 360, 3, 2),
}
CAPACITY = 4


def unit(unit_id, team, cell, kind=TANK, *, heading=0, health=None, **changes):
    health = CATALOG[kind].health if health is None else health
    return UnitState(unit_id, team, kind, cell, heading, health, **changes)


def play(*units, terrain=ISLAND, brains=None, seed=3, max_steps=60, **stats):
    """Start a game. Stats replace the same statistic of every unit type."""
    catalog = {kind: replace(spec, **stats) for kind, spec in CATALOG.items()}
    world = World(terrain, catalog, time_step=0.5, max_steps=max_steps, capacity=CAPACITY)
    return Game(world, units, brains, seed=seed)


def stubborn(controller, choice, base="squad"):
    """A network that always takes one choice when it is legal."""
    maneuvers = controller == "tactical_maneuvers"
    mode = "tactical_maneuvers" if maneuvers else "command"
    inputs, choices = shape(mode, CAPACITY)
    bias = np.zeros(choices, np.float32)
    bias[choice] = 1000
    zeros = [np.zeros(size, np.float32) for size in (
        (inputs, 1), (1,), (choices, 1), (1, 1), (1,))]
    return Brain(controller, base, mode, (*zeros[:3], bias, *zeros[3:]), 0.05,
                 8 if maneuvers else 0)


def random_network(controller, capacity, seed):
    """A network with random weights. It ignores the number of enemy units of each type."""
    maneuvers = controller == "tactical_maneuvers"
    mode = "tactical_maneuvers" if maneuvers else "command"
    inputs, choices = shape(mode, capacity)
    rng = np.random.default_rng(seed)
    weights = [rng.normal(size=size).astype(np.float32) for size in (
        (inputs, 8), (8,), (choices, 8), (choices,), (1, 8), (1,))]
    if maneuvers:
        weights[0][7:10] = 0
    return Brain(controller, "squad", mode, tuple(weights), 0.05, 8 if maneuvers else 0)


def listed(command, choice=None, *, hidden=2, seed=None):
    """A network with lists that always takes one order, or has random weights.

    Choice is an order of FIXED, or FIXED for any enemy.
    """
    entry, stream = hidden // 2, np.random.default_rng(seed)
    parts = []
    for inputs, outputs in ((ENEMY, entry), (ALLY, entry), (OWN + 4 * entry, hidden),
                            (hidden, FIXED), (hidden, entry), (hidden, 1)):
        size = (inputs + 1) * outputs
        parts.append(np.zeros(size) if seed is None else stream.normal(size=size))
    if choice is not None:
        parts[3][-FIXED:] = -1000 * (np.arange(FIXED) != choice)
    return Brain(command, "squad", "lists", (np.concatenate(parts).astype(np.float32),), 0.05)
