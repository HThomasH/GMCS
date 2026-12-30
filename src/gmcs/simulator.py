"""Play the game with simulator.c, which owns the rules, scripted policies and networks.

The network for teams of any size and its learning gradient are in network.c.

World holds the static tables of one map. World.play runs a whole match for training.
Game plays tick by tick, to record a match or to check a rule. Both use the same C code.
"""

import ctypes
import os
import subprocess
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from functools import lru_cache
from hashlib import sha256
from math import atan2, cos, degrees, dist, log, radians, sin
from pathlib import Path
from shutil import which

import numpy as np

from gmcs.actions import Action, ActionKind, Direction
from gmcs.game_state import GameState, TeamState, can_occupy
from gmcs.terrain import Cell, TerrainMap
from gmcs.units import Lifecycle, UnitSpec, UnitState, UnitType

SOURCE = Path(__file__).with_name("simulator.c")
NETWORK = Path(__file__).with_name("network.c")
# The rules need exact arithmetic. The network prefers speed.
FLAGS = ("-O3", "-march=native", "-fPIC", "-ffp-contract=off")
NETWORK_FLAGS = ("-O3", "-march=native", "-fPIC", "-ffast-math",
                 "-mprefer-vector-width=512")
RULES_REVISION = 11
# Controllers of one unit, in the order of the C enumeration.
SCRIPTED = ("pursuit", "tactical", "squad")
CONTROLLERS = (*SCRIPTED, "tactical_maneuvers", "independent", "centralized")
# Choices of a tactical_maneuvers network.
MANEUVERS = ("follow", "wait", "advance", "regroup", "approach", "retreat")
# Choices of a command network: follow the squad rules, hold, engage one known enemy per
# slot, move in eight directions, turn to eight headings.
RULE, HOLD, ENGAGE = 0, 1, 2
OWN, ENEMY, ALLY = 27, 16, 11
# Choices of a network with lists: rule, hold, eight moves, eight turns, then one per enemy.
FIXED = 18
# Largest map side and number of units of each compiled version of the simulator.
LIMITS = ((64, 64), (128, 128))
_HIDDEN, _WIDTH, _ORDERS = 256, 1024, 48
_KINDS, _DIRECTIONS = tuple(UnitType), tuple(Direction)
ACTIONS = (ActionKind.IDLE, ActionKind.MOVE, ActionKind.ATTACK, ActionKind.PIVOT)
_int, _double, _pointer = ctypes.c_int, ctypes.c_double, ctypes.c_void_p


def _struct(name, *fields):
    return type(name, (ctypes.Structure,), {"_fields_": list(fields)})


_Spec = _struct("_Spec", *((name, _double) for name in (
    "health", "damage", "period", "range", "vision", "fov", "step", "points")))
_Moves = _struct("_Moves", ("count", _int), ("cell", _int * 8), ("dir", _int * 8),
                 ("length", _double * 8))
_Setup = _struct(
    "_Setup", *((name, _int) for name in (
        "type", "team", "cell", "region", "policy", "base", "hidden", "ticks", "capacity",
        "lists")),
    ("rng", ctypes.c_uint64 * 4), ("net", _pointer * 6), ("prior", _pointer),
)
_Out = _struct("_Out", *((name, _pointer) for name in (
    "x", "prior", "log_prob", "value", "legal", "action", "reward")))
_RECORD = {
    # Name: numbers per row, type, and whether rows are choices, listed enemies or allies.
    "own": (OWN, np.float32, "rows"), "enemy": (ENEMY, np.float32, "enemies"),
    "ally": (ALLY, np.float32, "allies"), "favor": (1, np.float32, "rows"),
    "log_prob": (1, np.float32, "rows"), "value": (1, np.float32, "rows"),
    "enemy_count": (1, np.uint8, "rows"), "ally_count": (1, np.uint8, "rows"),
    "legal": (FIXED, np.uint8, "rows"), "action": (1, np.uint8, "rows"),
    "tick": (1, np.int32, "rows"),
}
_Record = _struct("_Record", *((name, ctypes.c_int64) for name in ("rows", "enemies", "allies")),
                  *((name, _pointer) for name in _RECORD))
_Samples = _struct("_Samples", ("rows", ctypes.c_int64), *((name, _pointer) for name in (
    "own", "enemy", "ally", "enemy_count", "ally_count", "legal", "action", "favor", "log_prob",
    "advantage", "target")))
_Unit = _struct("_Unit", *((name, _int) for name in (
    "type", "team", "cell", "heading", "alive", "region", "cue")), *((name, _double) for name in (
        "health", "attack_cooldown", "move_cooldown")))
_Act = _struct("_Act", ("kind", _int), ("arg", _int))


@dataclass(frozen=True)
class _Layout:
    """One compiled version of the simulator and the structures that its limits size."""

    library: ctypes.CDLL
    side: int
    units: int
    world: type
    result: type
    look: type


def _structures(side: int, units: int):
    cells = side * side
    world = _struct(
        "_World", ("size", _int), ("max_steps", _int), ("capacity", _int),
        ("dt", _double), ("cells", ctypes.c_uint8 * cells),
        ("spec", _Spec * 3), ("dist", _double * side * side),
        ("bearing", _double * (2 * side) * (2 * side)), ("sine", _double * 8),
        ("cosine", _double * 8), ("starts", _int * 2),
        ("staging", _int * 2 * 3), ("moves", _Moves * cells * 3), ("radius", _int * 3),
        ("nearest", _int * cells * 3), ("sees", _pointer * 3), ("fires", _pointer * 3),
        ("row", ctypes.c_uint8 * cells), ("col", ctypes.c_uint8 * cells),
        ("routes", _pointer * 2 * 3),
    )
    result = _struct(
        "_Result", ("score", _double), *((name, _int) for name in (
            "ticks", "first_contact", "first_attack", "first_hit", "first_legal", "episodes",
            "attacked", "hit")),
        ("kinds", _int * 4), ("samples", _int * units), ("lived", _int * units),
    )
    look = _struct(
        "_Look", ("open", _int * 8), ("pivots", _int), ("targets", _int),
        ("target", _int * units), ("contacts", _int), ("contact", _int * units),
        ("tick", _int * units), ("cell", _int * units), ("sees", ctypes.c_uint8 * cells),
    )
    return world, result, look


@lru_cache(maxsize=len(LIMITS))
def library(large: bool = False) -> _Layout:
    """Compile the simulator once per source version, then load it.

    Small games use narrower tables, which are faster. Both versions play the same game.
    """
    flags = (*FLAGS, "-DLARGE") if large else FLAGS
    compiler = which(os.environ.get("CC", "cc")) or which("gcc") or which("clang")
    steps = ((SOURCE, flags), (NETWORK, NETWORK_FLAGS))
    digest = sha256()
    for source, options in steps:
        digest.update(source.read_bytes() + " ".join(options).encode())
    key = digest.hexdigest()[:16]
    folder = Path(os.environ.get("GMCS_NATIVE_CACHE", Path.home() / ".cache" / "gmcs"))
    target = folder / f"simulator-{key}.so"
    if not target.exists():
        if compiler is None:
            raise RuntimeError("The simulator needs a C compiler, such as gcc or clang")
        folder.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=folder) as build:
            path, objects = Path(build) / "simulator.so", []
            for source, options in steps:
                objects.append(str(Path(build) / f"{source.stem}.o"))
                subprocess.run([compiler, *options, "-c", str(source), "-o", objects[-1]],
                               check=True)
            subprocess.run([compiler, "-shared", *objects, "-o", str(path), "-lm"], check=True)
            path.replace(target)
    lib = ctypes.CDLL(str(target))
    world, result, look = _structures(*LIMITS[large])
    for name, structure in (("world", world), ("setup", _Setup), ("result", result),
                            ("unit", _Unit), ("look", look), ("record", _Record),
                            ("samples", _Samples)):
        if getattr(lib, f"gmcs_{name}_size")() != ctypes.sizeof(structure):
            raise RuntimeError(f"The {name} layout differs between C and Python")
    lib.gmcs_open.restype, lib.gmcs_units.restype = _pointer, ctypes.POINTER(_Unit)
    lib.gmcs_open.argtypes = [_pointer, _pointer, _int, _pointer]
    lib.gmcs_close.argtypes = lib.gmcs_units.argtypes = [_pointer]
    lib.gmcs_order.argtypes = [_pointer, _int]
    lib.gmcs_look.argtypes = [_pointer, _int, _pointer]
    lib.gmcs_decide.argtypes = [_pointer, _pointer, _int, *[_pointer] * 5]
    lib.gmcs_step.argtypes = [_pointer] * 3
    lib.gmcs_play.argtypes = [_pointer, _pointer, _int, _pointer, _int, *[_pointer] * 4]
    lib.gmcs_gradient.argtypes = [_pointer, _int, _pointer, ctypes.c_float, ctypes.c_float,
                                  _pointer, _pointer]
    return _Layout(lib, *LIMITS[large], world, result, look)


def shape(mode: str, capacity: int) -> tuple[int, int]:
    """The number of inputs and choices of a network."""
    if mode == "command":
        return OWN + ENEMY * capacity + ALLY * (capacity - 1), ENGAGE + capacity + 16
    if mode == "tactical_maneuvers":
        return 10 + 8 * 7 + 10 * capacity + 9 + 3, len(MANEUVERS)
    raise ValueError(f"Unknown network mode: {mode!r}")


@dataclass(frozen=True, eq=False)
class Brain:
    """What decides for one unit: a scripted policy, or a network around a scripted base."""

    controller: str
    base: str = "squad"
    mode: str = ""
    # Encoder, actor and critic: input-major weights, then biases, as 32-bit floats. A network
    # with lists has one array, laid out as in network.c.
    weights: tuple[np.ndarray, ...] = ()
    exploration: float = 0.0
    ticks: int = 0
    prior: np.ndarray | None = None

    def __post_init__(self):
        if self.controller not in CONTROLLERS or self.base not in SCRIPTED[1:]:
            raise ValueError(f"Unknown controller: {self.controller!r} around {self.base!r}")
        if self.controller in SCRIPTED:
            return
        if any(w.dtype != np.float32 or not w.flags.c_contiguous for w in self.weights):
            raise ValueError("Network weights must be contiguous 32-bit floats")
        # Initial log probabilities by number of legal choices, for the others and the first.
        rows = [(0.0, 0.0)]
        most = FIXED + LIMITS[-1][1] // 2 if self.lists else self.weights[3].size
        for legal in range(1, most + 1):
            uniform = self.exploration / legal
            rows.append((log(uniform), log(uniform + (1 - self.exploration))))
        object.__setattr__(self, "prior", np.array(rows))

    @property
    def lists(self) -> bool:
        """Whether the network reads lists of any length."""
        return self.mode == "lists"

    @property
    def capacity(self) -> int:
        """The largest team this network can list. In a larger one it reads the nearest units."""
        first, second = shape(self.mode, 1)[0], shape(self.mode, 2)[0]
        return max(1, 1 + (len(self.weights[0]) - first) // (second - first))


@lru_cache
def network_width(size: int) -> int:
    """The number of hidden units of a network with lists, from its number of weights."""
    for hidden in range(2, _HIDDEN + 1, 2):
        if library().library.gmcs_network_size(hidden) == size:
            return hidden
    raise ValueError("The simulator cannot play a network of this shape")


@dataclass(frozen=True)
class Choices:
    """The choices that networks with lists made for one unit type during one match.

    Rows of enemy and ally follow each other: the first choice owns the first enemy_count[0]
    rows of enemy, and so on.
    """

    own: np.ndarray
    enemy: np.ndarray
    ally: np.ndarray
    favor: np.ndarray
    log_prob: np.ndarray
    value: np.ndarray
    enemy_count: np.ndarray
    ally_count: np.ndarray
    legal: np.ndarray
    action: np.ndarray
    tick: np.ndarray

    def __len__(self) -> int:
        return len(self.action)

    @staticmethod
    def join(parts: Sequence["Choices"]) -> "Choices":
        """The choices of several matches."""
        return Choices(**{name: np.concatenate([getattr(part, name) for part in parts])
                          for name in _RECORD})

    def first(self, rows: int) -> "Choices":
        """The first choices only."""
        ends = {"rows": rows, "enemies": int(self.enemy_count[:rows].sum()),
                "allies": int(self.ally_count[:rows].sum())}
        return Choices(**{name: getattr(self, name)[:ends[count]]
                          for name, (_, _, count) in _RECORD.items()})


class Recorder:
    """Memory that receives the choices of matches, one at a time."""

    def __init__(self, world, units: Sequence[UnitState], side: int):
        self.records, self.arrays = (_Record * len(_KINDS))(), []
        for record, kind in zip(self.records, _KINDS):
            rows = world.max_steps * sum(
                u.unit_type is kind and u.team_id == side for u in units)
            most = {"rows": rows, "enemies": rows * world.capacity,
                    "allies": rows * (world.capacity - 1)}
            # Untouched memory costs nothing: few matches come close to these sizes.
            arrays = {name: np.empty((most[count], width) if width > 1 else most[count], dtype)
                      for name, (width, dtype, count) in _RECORD.items()}
            self.arrays.append(arrays)
            for name, array in arrays.items():
                setattr(record, name, array.ctypes.data)

    def clear(self) -> None:
        for record in self.records:
            record.rows = record.enemies = record.allies = 0

    def choices(self) -> dict[UnitType, Choices]:
        """A copy of what was recorded."""
        return {kind: Choices(**{
            name: arrays[name][:getattr(record, count)].copy()
            for name, (_, _, count) in _RECORD.items()
        }) for kind, record, arrays in zip(_KINDS, self.records, self.arrays) if record.rows}


def gradient(weights: np.ndarray, choices: Choices, advantage: np.ndarray, target: np.ndarray,
             *, clip: float, scale: float, into: np.ndarray) -> tuple[float, float]:
    """Add the PPO gradient of some choices, each weighted by scale, to an array.

    Return the sums of the policy losses and of the squared value errors.
    """
    count, floats = len(choices), (weights, advantage, target, into)
    if any(a.dtype != np.float32 or not a.flags.c_contiguous for a in floats) or (
            into.shape != weights.shape or {len(advantage), len(target)} != {count}):
        raise ValueError("Expected matching contiguous 32-bit floats")
    arrays = {name: getattr(choices, name) for name in _RECORD if name not in ("value", "tick")}
    samples = _Samples(count, **{name: array.ctypes.data for name, array in arrays.items()},
                       advantage=advantage.ctypes.data, target=target.ctypes.data)
    loss = (_double * 2)()
    if library().library.gmcs_gradient(
        weights.ctypes.data, network_width(weights.size), ctypes.byref(samples), clip, scale,
        into.ctypes.data, loss):
        raise MemoryError("Cannot allocate a learning step")
    return loss[0], loss[1]


def objective(terrain: TerrainMap, origin: Cell) -> int:
    """The start on the far side of a deployment cell, which its unit advances to."""
    tie = int(origin < tuple(terrain.size - 1 - index for index in origin))

    def rank(side):
        gap = sum((2 * a - 2 * b - 1) ** 2 for a, b in zip(origin, terrain.starts[side]))
        return gap, side == tie

    return max(range(2), key=rank)


def _staging(terrain: TerrainMap, kind: UnitType, side: int) -> int:
    """The cell a unit type can enter that lies closest to a starting region's center."""
    row, col = terrain.starts[side]
    sign = -1 if side else 1
    cells = [cell for cell in np.ndindex(terrain.size, terrain.size)
             if can_occupy(terrain, kind, cell)]
    r, c = min(cells, key=lambda cell: (
        (2 * cell[0] - 2 * row - 1) ** 2 + (2 * cell[1] - 2 * col - 1) ** 2,
        sign * cell[0], sign * cell[1]), default=(0, 0))
    return r * terrain.size + c


def _random_state(seed):
    state, low = np.random.PCG64(seed).state["state"], 2**64 - 1
    return (ctypes.c_uint64 * 4)(state["state"] >> 64, state["state"] & low,
                                 state["inc"] >> 64, state["inc"] & low)


class World:
    """Static tables of one map and unit catalog, shared by every match."""

    def __init__(self, terrain: TerrainMap, specs: Mapping[UnitType, UnitSpec], *,
                 time_step: float, max_steps: int, capacity: int):
        size = terrain.size
        side, units = LIMITS[-1]
        if size > side or capacity > units // 2:
            raise ValueError(f"The simulator plays maps up to {side} cells wide and "
                             f"{units // 2} units a side")
        layout = self.layout = library(size > LIMITS[0][0] or capacity > LIMITS[0][1] // 2)
        side = layout.side
        self.terrain, self.specs = terrain, dict(specs)
        self.max_steps, self.capacity = max_steps, capacity
        data = self.data = layout.world()
        data.size, data.max_steps, data.capacity = size, max_steps, capacity
        data.dt = float(time_step)
        data.cells[:size * size] = terrain.cells.ravel().tolist()
        for i, kind in enumerate(_KINDS):
            unit = specs[kind]
            if float(unit.health) % 1 or float(unit.damage) % 1 or unit.movement_speed <= 0:
                raise ValueError("The simulator requires whole health and damage values and "
                                 "units that move")
            data.spec[i] = _Spec(
                unit.health, unit.damage, 1 / unit.attack_frequency, unit.interaction_range,
                unit.vision_range, unit.field_of_view, 1 / unit.movement_speed, unit.point_value)
        for r in range(side):
            for c in range(side):
                data.dist[r][c] = dist((r, c), (0, 0))
        for r in range(-side, side):
            for c in range(-side, side):
                data.bearing[r + side][c + side] = degrees(atan2(c, -r))
        for i in range(8):
            data.sine[i], data.cosine[i] = sin(radians(45 * i)), cos(radians(45 * i))
        for region, (row, col) in enumerate(terrain.starts):
            data.starts[region] = row * size + col
            for i, kind in enumerate(_KINDS):
                data.staging[i][region] = _staging(terrain, kind, region)
        self.library = layout.library
        if self.library.gmcs_prepare(ctypes.byref(data)):
            raise MemoryError("Cannot allocate the simulator tables")

    def __del__(self):
        if hasattr(self, "library"):
            self.library.gmcs_free(ctypes.byref(self.data))

    def _setups(self, units: Sequence[UnitState], brains: Sequence[Brain], seed: int, side: int):
        if [u.unit_id for u in units] != list(range(len(units))) or (
                len(units) > self.layout.units):
            raise ValueError(f"Units need consecutive IDs from zero, {self.layout.units} at most")
        if {u.team_id for u in units} - {0, 1} or max(
                sum(u.team_id == team for u in units) for team in (0, 1)) > self.capacity:
            raise ValueError("Units belong to team 0 or 1, within the capacity of the world")
        setups, slots = (_Setup * len(units))(), [0, 0]
        for unit, brain, setup in zip(units, brains, setups, strict=True):
            team, (row, col) = unit.team_id, unit.position
            setup.type, setup.team = _KINDS.index(unit.unit_type), team
            setup.cell = row * self.data.size + col
            setup.region = objective(self.terrain, unit.position)
            setup.policy = CONTROLLERS.index(brain.controller)
            setup.base = SCRIPTED.index(brain.base)
            if brain.lists:
                hidden = network_width(brain.weights[0].size)
                setup.net[0], setup.prior = brain.weights[0].ctypes.data, brain.prior.ctypes.data
                setup.hidden, setup.capacity, setup.lists = hidden, self.capacity, 1
            elif brain.controller not in SCRIPTED:
                hidden, capacity = brain.weights[1].size, brain.capacity
                inputs, choices = shape(brain.mode, capacity)
                if (hidden > _HIDDEN or inputs > _WIDTH or choices > _ORDERS
                        or [w.shape for w in brain.weights] != [
                            (inputs, hidden), (hidden,), (choices, hidden), (choices,),
                            (1, hidden), (1,)]):
                    raise ValueError("The simulator cannot play a network of this shape")
                setup.net[:] = [array.ctypes.data for array in brain.weights]
                setup.prior = brain.prior.ctypes.data
                setup.hidden, setup.ticks, setup.capacity = hidden, brain.ticks, capacity
            stream = np.random.SeedSequence(seed, spawn_key=(1 if team == side else 2, slots[team]))
            setup.rng[:] = _random_state(stream)
            slots[team] += 1
        return setups

    def play(self, units, brains, seed: int, side: int, *, record=None, recorder=None):
        """Play one match and return its result, rewards and recorded choices.

        Record gives the inputs and choices of the side's networks, for training. Choices of
        unit i then start at row i * max_steps. A recorder receives those of networks with lists.
        """
        steps, setups = self.max_steps, self._setups(units, brains, seed, side)
        rewards, result, out, arrays = np.empty(steps), self.layout.result(), None, None
        if record is not None:
            rows, (inputs, choices) = len(units) * steps, record
            arrays = {
                "x": np.empty((rows, inputs), np.float32),
                "prior": np.empty((rows, choices), np.float32),
                "log_prob": np.empty(rows, np.float32), "value": np.empty(rows, np.float32),
                "legal": np.empty((rows, choices), np.uint8), "action": np.empty(rows, np.uint8),
                "reward": np.empty(rows),
            }
            out = _Out(*(array.ctypes.data for array in arrays.values()))
        if self.library.gmcs_play(
            ctypes.byref(self.data), setups, len(units), _random_state(seed), side,
            None if out is None else ctypes.byref(out),
            None if recorder is None else recorder.records,
            rewards.ctypes.data, ctypes.byref(result),
        ):
            raise MemoryError("Cannot allocate a match")
        return result, tuple(rewards[:result.ticks].tolist()), arrays


@dataclass(frozen=True)
class Look:
    """What one unit knows and may do at the start of a tick."""

    moves: tuple[Direction, ...]
    pivots: tuple[Direction, ...]
    targets: tuple[int, ...]
    contacts: tuple[int, ...]
    # Units seen earlier and out of sight now: their last known tick and cell.
    memory: dict[int, tuple[int, Cell]]
    visible: bytes
    incoming_fire: Direction | None

    def allows(self, action: Action) -> bool:
        return {
            ActionKind.IDLE: True, ActionKind.MOVE: action.direction in self.moves,
            ActionKind.PIVOT: action.direction in self.pivots,
            ActionKind.ATTACK: action.target_id in self.targets,
        }[action.kind]


class EndReason(StrEnum):
    ELIMINATION = "elimination"
    DRAW = "draw"
    TIME_LIMIT = "time_limit"


@dataclass(frozen=True)
class Outcome:
    reason: EndReason
    # The team with more surviving points, if any.
    winner: int | None


class Game:
    """One match played tick by tick from any valid state.

    Side is the team whose random streams are those of a candidate in World.play.
    """

    def __init__(self, world: World, units: Sequence[UnitState], brains=None, *, seed=0, side=0):
        units = tuple(units)
        GameState(world.terrain, world.specs, (TeamState(0), TeamState(1)), units)
        self.world, self.tick, self._library = world, 0, world.library
        # The simulator reads their weights during the match.
        self._brains = tuple(brains or [Brain("squad")] * len(units))
        self._setups = world._setups(units, self._brains, seed, side)
        self._game = self._library.gmcs_open(
            ctypes.byref(world.data), self._setups, len(units), _random_state(seed))
        if not self._game:
            raise MemoryError("Cannot allocate a match")
        self._units = self._library.gmcs_units(self._game)
        for unit, own in zip(units, self._units):
            if unit.orientation % 45:
                raise ValueError("Orientations are multiples of 45 degrees")
            own.heading, own.health = int(unit.orientation // 45), unit.health
            own.alive = unit.lifecycle is Lifecycle.ACTIVE
            own.attack_cooldown = unit.attack_cooldown
            own.move_cooldown = unit.movement_cooldown
        self.total = sum(self._values().values())

    def __del__(self):
        if getattr(self, "_game", None):
            self._library.gmcs_close(self._game)

    @property
    def units(self) -> tuple[UnitState, ...]:
        """A copy of the current state of every unit, destroyed ones included."""
        return tuple(UnitState(
            i, u.team, _KINDS[u.type], divmod(u.cell, self.world.terrain.size), 45 * u.heading,
            u.health, u.attack_cooldown, u.move_cooldown,
            Lifecycle.ACTIVE if u.alive else Lifecycle.DESTROYED,
        ) for i, u in enumerate(self._units[:len(self._setups)]))

    def _values(self) -> dict[int, int]:
        """The surviving points of each team that still has active units."""
        values = {}
        for unit in self.units:
            if unit.lifecycle is Lifecycle.ACTIVE:
                points = self.world.specs[unit.unit_type].point_value
                values[unit.team_id] = values.get(unit.team_id, 0) + points
        return values

    @property
    def score(self) -> float:
        """The score of team 0. The score of team 1 is its opposite."""
        values = self._values()
        return (values.get(0, 0) - values.get(1, 0)) / self.total if self.total else 0.0

    @property
    def outcome(self) -> Outcome | None:
        """How the match ended, or None while it goes on."""
        values = self._values()
        if len(values) == 2 and self.tick < self.world.max_steps:
            return None
        first, second = values.get(0, 0), values.get(1, 0)
        reason = (EndReason.DRAW if not values else
                  EndReason.ELIMINATION if len(values) == 1 else EndReason.TIME_LIMIT)
        return Outcome(reason, None if first == second else int(second > first))

    @property
    def over(self) -> bool:
        return self.outcome is not None

    def look(self, unit_id: int) -> Look:
        if not 0 <= unit_id < len(self._setups):
            raise KeyError(unit_id)
        look, size = self.world.layout.look(), self.world.terrain.size
        self._library.gmcs_look(self._game, unit_id, ctypes.byref(look))
        cue, contacts = self._units[unit_id].cue, tuple(look.contact[:look.contacts])
        return Look(
            tuple(d for d, allowed in zip(_DIRECTIONS, look.open) if allowed),
            _DIRECTIONS if look.pivots else (), tuple(look.target[:look.targets]), contacts,
            {i: (look.tick[i], divmod(look.cell[i], size)) for i in range(len(self._setups))
             if look.tick[i] >= 0 and i not in contacts},
            bytes(look.sees[:size * size]), None if cue < 0 else _DIRECTIONS[cue],
        )

    def decide(self) -> dict[int, Action]:
        """Let every active unit's brain choose. Call it once per tick."""
        count = len(self._setups)
        acts, scratch = (_Act * count)(), (_int * self.world.layout.units)()
        self._library.gmcs_decide(self._game, self._setups, 0, None, scratch, None, acts, scratch)
        return {i: _action(act) for i, act in enumerate(acts) if self._units[i].alive}

    def choice(self, unit_id: int) -> int | None:
        """The current maneuver or order of a unit's network."""
        order = self._library.gmcs_order(self._game, unit_id)
        return None if order < 0 else order

    def step(self, actions: Mapping[int, Action]) -> tuple[int, ...]:
        """Resolve one tick and return the units whose shot hit. Missing units stay idle."""
        if self.over:
            raise ValueError("The match is over")
        acts, hits = (_Act * len(self._setups))(), (_int * self.world.layout.units)()
        for unit_id, action in actions.items():
            if (not 0 <= unit_id < len(acts) or not self._units[unit_id].alive
                    or not self.look(unit_id).allows(action)):
                raise ValueError(f"Unit {unit_id} cannot {action.kind.value} now")
            acts[unit_id].kind = ACTIONS.index(action.kind)
            acts[unit_id].arg = (action.target_id if action.kind is ActionKind.ATTACK else
                                 0 if action.direction is None
                                 else _DIRECTIONS.index(action.direction))
        self._library.gmcs_step(self._game, acts, hits)
        self.tick += 1
        return tuple(i for i in range(len(acts)) if hits[i])


def _action(act) -> Action:
    kind = ACTIONS[act.kind]
    if kind is ActionKind.IDLE:
        return Action.idle()
    if kind is ActionKind.ATTACK:
        return Action.attack(act.arg)
    return Action(kind, direction=_DIRECTIONS[act.arg])
