"""The simulator must keep playing the recorded reference games.

The Python engine that the simulator replaced recorded data/reference_games.json at commit
bd62768. Each game keeps digests of its states, of what every unit knew, of the actions and
of the training samples. A change of any rule, scripted policy or network input breaks them.
"""

import json
from hashlib import sha256
from pathlib import Path
from random import Random

import numpy as np
import pytest

from gmcs.actions import Action
from gmcs.config import load_map, load_unit_setup
from gmcs.game_state import can_occupy
from gmcs.initialization import initialize_game
from gmcs.simulator import SCRIPTED, Brain, Game, World, shape
from gmcs.units import Lifecycle, UnitState, UnitType

ROOT = Path(__file__).resolve().parents[1]
REFERENCES = json.loads((ROOT / "tests/data/reference_games.json").read_text())
KINDS, CAPACITY, HIDDEN = tuple(UnitType), 8, 16
# Name: controller, scripted base, mode, exploration, ticks.
NETWORKS = {
    "maneuvers": ("tactical_maneuvers", "squad", "tactical_maneuvers", 0.05, 8),
    "maneuvers-tactical": ("tactical_maneuvers", "tactical", "tactical_maneuvers", 0.05, 8),
    "centralized": ("centralized", "squad", "command", 0.3, 0),
    "independent": ("independent", "squad", "command", 0.3, 0),
}


class Digest:
    """Hash plain values in a readable, exact form."""

    def __init__(self):
        self.hash = sha256()

    def add(self, value):
        self.hash.update(json.dumps(value).encode())

    def __str__(self):
        return self.hash.hexdigest()[:32]


def weights(name, kind):
    """Random weights of one network: encoder, actor and critic, each with its biases."""
    inputs, choices = shape(NETWORKS[name][2], CAPACITY)
    stream = np.random.default_rng((list(NETWORKS).index(name), KINDS.index(kind)))
    return tuple(
        (scale * (2 * stream.random(size) - 1)).astype(np.float32) for size, scale in (
            ((inputs, HIDDEN), 0.3), ((HIDDEN,), 0.3), ((choices, HIDDEN), 0.4),
            ((choices,), 0.4), ((1, HIDDEN), 0.4), ((1,), 0.4))
    )


def brain(name, kind):
    if name in SCRIPTED:
        return Brain(name)
    controller, base, mode, exploration, ticks = NETWORKS[name]
    return Brain(controller, base, mode, weights(name, kind), exploration, ticks)


def described(units):
    return [[*u.position, int(u.orientation), float(u.health), float(u.attack_cooldown),
             float(u.movement_cooldown), u.lifecycle.value] for u in units]


def known(look):
    return [[d.value for d in look.moves], bool(look.pivots), list(look.targets),
            list(look.contacts), [[i, t, *cell] for i, (t, cell) in sorted(look.memory.items())],
            look.visible.hex(), look.incoming_fire]


def listed(actions):
    return [[i, a.kind.value, a.direction, a.target_id] for i, a in sorted(actions.items())]


def random_units(rng, terrain, specs):
    """A crowd of 4 to 24 damaged units in one small area."""
    side = rng.randrange(4, 9)
    top, left = (rng.randrange(terrain.size - side) for _ in range(2))
    cells = [(top + r, left + c) for r in range(side) for c in range(side)]
    rng.shuffle(cells)
    units, count = [], rng.randrange(4, 25)
    for cell in cells:
        kinds = [kind for kind in KINDS if can_occupy(terrain, kind, cell)]
        kind, team = kinds[rng.randrange(len(kinds))], len(units) % 2
        if len(units) < min(count, 2 * CAPACITY):
            units.append(UnitState(
                len(units), team, kind, cell, 45 * rng.randrange(8),
                rng.randrange(1, specs[kind].health + 1), (0, 0, 0.5, 1.5)[rng.randrange(4)],
                (0, 0, 0, 0.5, 0.7)[rng.randrange(5)]))
    return units


def random_actions(rng, looks):
    """One random legal action per unit, shots first."""
    actions = {}
    for unit_id, look in looks.items():
        draw = rng.random()
        if look.targets and draw < 0.6:
            actions[unit_id] = Action.attack(look.targets[rng.randrange(len(look.targets))])
        elif look.moves and draw < 0.9:
            actions[unit_id] = Action.move(look.moves[rng.randrange(len(look.moves))])
        elif look.pivots and draw < 0.95:
            actions[unit_id] = Action.pivot(look.pivots[rng.randrange(8)])
        else:
            actions[unit_id] = Action.idle()
    return actions


@pytest.fixture(scope="module")
def world():
    specs, _ = load_unit_setup(ROOT / "configs/units_rev10.yaml")
    terrain = load_map(ROOT / "configs/les_trois_passes.yaml")
    return World(terrain, specs, time_step=0.5, max_steps=360, capacity=CAPACITY)


def deployment(world):
    _, composition = load_unit_setup(ROOT / "configs/units_rev10.yaml")
    return initialize_game(world.terrain, world.specs, composition).units


@pytest.mark.parametrize("expected", REFERENCES["games"],
                         ids=lambda g: f"{g['candidate']}-{g['opponent']}-{g['side']}")
def test_a_whole_game_is_unchanged(world, expected):
    units, side, seed = deployment(world), expected["side"], expected["seed"]
    brains = [brain(expected["candidate" if u.team_id == side else "opponent"], u.unit_type)
              for u in units]
    game = Game(world, units, brains, seed=seed, side=side)
    states, looks, actions, samples = (Digest() for _ in range(4))
    while not game.over:
        states.add(described(game.units))
        looks.add([known(game.look(i)) for i in range(len(units))])
        chosen = game.decide()
        actions.add(listed(chosen))
        actions.add(list(game.step(chosen)))
    states.add(described(game.units))
    score = game.score if side == 0 else -game.score
    mode = NETWORKS.get(expected["candidate"], (None,) * 3)[2]
    # Training plays the same game in one call and records the choices of the networks.
    result, rewards, arrays = world.play(
        units, brains, seed, side, record=shape(mode, CAPACITY) if mode else None)
    assert result.score == score and result.ticks == len(rewards) == game.tick
    for unit in units if mode else ():
        if unit.team_id == side:
            first = unit.unit_id * world.max_steps
            rows = slice(first, first + result.samples[unit.unit_id])
            samples.hash.update(arrays["x"][rows].tobytes())
            for name in ("legal", "action", "reward"):
                samples.add(arrays[name][rows].tolist())
    assert {"ticks": game.tick, "score": score, "states": str(states), "looks": str(looks),
            "actions": str(actions), "samples": str(samples)} == {
        key: expected[key] for key in ("ticks", "score", "states", "looks", "actions", "samples")}


def test_random_crowds_resolve_unchanged(world):
    """Contested moves, exchanges, blocked chains, shared targets and mutual destruction."""
    results = []
    for seed in range(REFERENCES["crowds"]["count"]):
        rng, digest = Random(seed), Digest()
        game = Game(world, random_units(rng, world.terrain, world.specs), seed=seed)
        while not game.over and game.tick < 12:
            looks = {u.unit_id: game.look(u.unit_id) for u in game.units
                     if u.lifecycle is Lifecycle.ACTIVE}
            digest.add([known(look) for look in looks.values()])
            digest.add(list(game.step(random_actions(rng, looks))))
            digest.add(described(game.units))
        results.append(str(digest)[:12])
    assert results == REFERENCES["crowds"]["digests"]
