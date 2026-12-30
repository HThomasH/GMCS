"""Play matches with native.c, a compiled replica of the fixed-map revision 11 game.

The replica repeats the Python session, scripted policies, tactical_maneuvers networks
and command networks in the same order with the same random streams. It covers only what
those profiles use and raises ValueError for anything else. tests/test_native.py compares
both simulators.
"""

import ctypes
import os
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from hashlib import sha256
from math import atan2, cos, degrees, dist, fsum, isclose, log, radians, sin
from pathlib import Path
from shutil import which

import numpy as np
import torch

from gmcs.actions import ActionKind
from gmcs.contact_policy import ContactPursuitPolicy
from gmcs.erl.collection import SPLITS
from gmcs.erl.ppo import ArrayTrajectory
from gmcs.individual.command import command_width, order_count
from gmcs.individual.encoding import PIVOT_SCHEMA, width
from gmcs.individual.maneuvers import MANEUVERS
from gmcs.individual.matches import Match
from gmcs.individual.policy import Agent, Commanded, ResidualActorCritic
from gmcs.information import InformationProjector
from gmcs.initialization import initialize_game
from gmcs.reference_navigation import _objective_region, staging_goal
from gmcs.squad_policy import SquadPolicy
from gmcs.tactical_policy import TacticalPolicy
from gmcs.units import UnitType

SOURCE = Path(__file__).with_name("native.c")
FLAGS = ("-O3", "-march=native", "-ffp-contract=off", "-shared", "-fPIC")
_SIZE, _CELLS, _UNITS, _HIDDEN, _WIDTH = 64, 64 * 64, 32, 256, 1024
_KINDS = tuple(UnitType)
_CHOICES, _ORDERS = len(MANEUVERS), 48
_PURSUIT, _TACTICAL, _SQUAD, _NETWORK, _INDEPENDENT, _HIVE = range(6)
_ACTIONS = (ActionKind.IDLE, ActionKind.MOVE, ActionKind.ATTACK, ActionKind.PIVOT)
_int, _double, _pointer = ctypes.c_int, ctypes.c_double, ctypes.c_void_p


def _struct(name, *fields):
    return type(name, (ctypes.Structure,), {"_fields_": list(fields)})


_Spec = _struct("_Spec", *((name, _double) for name in (
    "health", "damage", "period", "range", "vision", "fov", "step", "points")))
_Moves = _struct("_Moves", ("count", _int), ("cell", _int * 8), ("dir", _int * 8),
                 ("length", _double * 8))
_World = _struct(
    "_World", ("size", _int), ("max_steps", _int), ("capacity", _int),
    ("dt", _double), ("cells", ctypes.c_uint8 * _CELLS),
    ("spec", _Spec * 3), ("dist", _double * _SIZE * _SIZE),
    ("bearing", _double * (2 * _SIZE) * (2 * _SIZE)), ("sine", _double * 8),
    ("cosine", _double * 8), ("starts", _int * 2),
    ("staging", _int * 2 * 3), ("moves", _Moves * _CELLS * 3), ("radius", _int * 3),
    ("nearest", _int * _CELLS * 3),
    ("sees", _pointer * 3), ("fires", _pointer * 3),
)
_Setup = _struct(
    "_Setup", *((name, _int) for name in (
        "type", "team", "cell", "region", "policy", "base", "hidden", "ticks")),
    ("rng", ctypes.c_uint64 * 4), ("net", _pointer * 6), ("prior", _pointer),
)
_Result = _struct(
    "_Result", ("score", _double), *((name, _int) for name in (
        "ticks", "first_contact", "first_attack", "first_hit", "first_legal", "episodes",
        "attacked", "hit")),
    ("kinds", _int * 4), ("samples", _int * _UNITS), ("lived", _int * _UNITS),
)
_Out = _struct("_Out", *((name, _pointer) for name in (
    "x", "prior", "log_prob", "value", "legal", "action", "reward")))


@lru_cache(maxsize=1)
def library():
    """Compile the replica once per source version, then load it."""
    compiler = which(os.environ.get("CC", "cc")) or which("gcc") or which("clang")
    key = sha256(SOURCE.read_bytes() + " ".join(FLAGS).encode()).hexdigest()[:16]
    folder = Path(os.environ.get("GMCS_NATIVE_CACHE", Path.home() / ".cache" / "gmcs"))
    target = folder / f"native-{key}.so"
    if not target.exists():
        if compiler is None:
            raise RuntimeError("The native simulator needs a C compiler. Use simulator: python")
        folder.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=folder) as build:
            path = Path(build) / "native.so"
            subprocess.run([compiler, *FLAGS, str(SOURCE), "-o", str(path), "-lm"], check=True)
            path.replace(target)
    lib = ctypes.CDLL(str(target))
    for name, structure in (("world", _World), ("setup", _Setup), ("result", _Result)):
        if getattr(lib, f"gmcs_{name}_size")() != ctypes.sizeof(structure):
            raise RuntimeError(f"The native {name} layout differs from Python")
    lib.gmcs_play.argtypes = [_pointer, _pointer, _int, _pointer, _int, *[_pointer] * 3]
    return lib


class World:
    """Static tables of one scenario, shared by every match."""

    def __init__(self, scenario, capacity):
        terrain = scenario.training_map
        if scenario.rules_revision != 11 or terrain is None or terrain.size > _SIZE:
            raise ValueError("The native simulator requires revision 11 and a fixed map")
        self.max_steps = scenario.max_steps
        self.layout = sha256(terrain.cells.tobytes()).hexdigest()
        self.state = initialize_game(terrain, scenario.specs, scenario.composition)
        units, size = self.state.units, terrain.size
        if (len(units) > _UNITS or [u.unit_id for u in units] != list(range(len(units)))
                or any(u.orientation != 180 * u.team_id for u in units)):
            raise ValueError("The native simulator requires the standard deployment")
        projector = InformationProjector()
        projector.reset(self.state)
        reports = projector.capture(self.state, 0)
        self.regions = [_objective_region(reports[u.unit_id]) for u in units]
        data = self.data = _World()
        data.size, data.max_steps, data.capacity = size, scenario.max_steps, capacity
        data.dt = float(scenario.config.game.time_step)
        data.cells[:size * size] = terrain.cells.ravel().tolist()
        for i, kind in enumerate(_KINDS):
            unit = scenario.specs[kind]
            if (float(unit.health) % 1 or float(unit.damage) % 1 or unit.movement_speed <= 0
                    or unit.vision_range >= size):
                raise ValueError("The native simulator requires whole health and damage values")
            data.spec[i] = _Spec(
                unit.health, unit.damage, 1 / unit.attack_frequency, unit.interaction_range,
                unit.vision_range, unit.field_of_view, 1 / unit.movement_speed, unit.point_value)
        for r in range(_SIZE):
            for c in range(_SIZE):
                data.dist[r][c] = dist((r, c), (0, 0))
        for r in range(-_SIZE, _SIZE):
            for c in range(-_SIZE, _SIZE):
                data.bearing[r + _SIZE][c + _SIZE] = degrees(atan2(c, -r))
        for i in range(8):
            data.sine[i], data.cosine[i] = sin(radians(45 * i)), cos(radians(45 * i))
        for i, (row, col) in enumerate(terrain.starts):
            data.starts[i] = row * size + col
        for unit, region in zip(units, self.regions, strict=True):
            row, col = staging_goal(reports[unit.unit_id]).destination
            data.staging[_KINDS.index(unit.unit_type)][region] = row * size + col
        self.library = library()
        if self.library.gmcs_prepare(ctypes.byref(data)):
            raise MemoryError("Cannot allocate the native tables")

    def __del__(self):
        if hasattr(self, "library"):
            self.library.gmcs_free(ctypes.byref(self.data))


@lru_cache(maxsize=8)
def _world(key):
    return World(key.scenario, key.capacity)


class _Key:
    """Cache tables by scenario identity and roster size."""

    def __init__(self, scenario, capacity):
        self.scenario, self.capacity = scenario, capacity
        self.value = (id(scenario), capacity)

    def __hash__(self):
        return hash(self.value)

    def __eq__(self, other):
        return self.value == other.value


def _shape(model):
    """The number of inputs and choices of a network, without its prior."""
    if model.execution_mode == "command":
        return command_width(model.capacity), order_count(model.capacity)
    return width(model.capacity, PIVOT_SCHEMA) + 3, _CHOICES


def _prior(model):
    """Initial log probabilities by number of legal choices, for the first and the others."""
    exploration, rows = model.rule_exploration, [(0.0, 0.0)]
    for legal in range(1, _shape(model)[1] + 1):
        uniform = exploration / legal
        rows.append((log(uniform), log(uniform + (1 - exploration))))
    return np.array(rows)


class _Networks:
    """Contiguous copies of the weights, kept alive during one collection."""

    def __init__(self, world):
        self.world, self.arrays = world, {}

    def install(self, setup, model):
        """Point one unit to its network and settings."""
        if id(model) not in self.arrays:
            head = model.execution
            inputs, choices = _shape(model) if model.policy_schema == PIVOT_SCHEMA else (0, 0)
            hidden = head.encoder.out_features
            if (type(head) is not ResidualActorCritic
                    or model.capacity != self.world.data.capacity
                    or hidden > _HIDDEN or inputs > _WIDTH or choices > _ORDERS
                    or (head.encoder.in_features, head.actor.out_features) != (inputs, choices)):
                raise ValueError("The native simulator cannot play this network")
            weights = [head.encoder.weight.T, head.encoder.bias, head.actor.weight,
                       head.actor.bias, head.critic.weight, head.critic.bias]
            # Threads can race here. Keep the first copy, whose addresses may be in use.
            self.arrays.setdefault(id(model), (model, [
                w.detach().cpu().contiguous().numpy().astype(np.float32, copy=True)
                for w in weights], _prior(model)))
        _, weights, prior = self.arrays[id(model)]
        setup.net[:] = [array.ctypes.data for array in weights]
        setup.prior = prior.ctypes.data
        setup.hidden, setup.ticks = len(weights[1]), model.maneuver_ticks


def _describe(policy):
    """Translate a policy object into its native controller and base policy."""
    if type(policy) is ContactPursuitPolicy and policy.respond_to_cue:
        return _PURSUIT, 0
    if type(policy) in (TacticalPolicy, SquadPolicy):
        return (_SQUAD if type(policy) is SquadPolicy else _TACTICAL), 0
    if type(policy) is Agent and policy.model.execution_mode == "tactical_maneuvers":
        return _NETWORK, _describe(policy.rule)[0]
    if type(policy) is Commanded:
        return (_HIVE if policy.pooled else _INDEPENDENT), _describe(policy.rule)[0]
    raise ValueError(f"The native simulator cannot play {type(policy).__name__}")


def _random_state(seed):
    state = np.random.PCG64(seed).state["state"]
    low = 2**64 - 1
    return state["state"] >> 64, state["state"] & low, state["inc"] >> 64, state["inc"] & low


def play(world, networks, candidate, split, trial, opponent, side, fingerprints):
    units, size, steps = world.state.units, world.data.size, world.max_steps
    setups, slots = (_Setup * len(units))(), [0, 0]
    for unit, region, setup in zip(units, world.regions, setups, strict=True):
        own, team = unit.team_id == side, unit.team_id
        policy = (candidate.model.agent if own else opponent)(unit.unit_type.value, unit.unit_id)
        setup.type, setup.team = _KINDS.index(unit.unit_type), team
        setup.cell, setup.region = unit.position[0] * size + unit.position[1], region
        setup.policy, setup.base = _describe(policy)
        if setup.policy >= _NETWORK:
            networks.install(setup, policy.model)
        setup.rng[:] = _random_state(np.random.SeedSequence(
            trial.seed, spawn_key=(1 if own else 2, slots[team])))
        slots[team] += 1
    rewards, result, out = np.empty(steps), _Result(), None
    if fingerprints is not None:
        rows = len(units) * steps
        inputs, choices = _shape(next(iter(candidate.model.types.values())))
        arrays = {
            "x": np.empty((rows, inputs), np.float32),
            "prior": np.empty((rows, choices), np.float32),
            "log_prob": np.empty(rows, np.float32), "value": np.empty(rows, np.float32),
            "legal": np.empty((rows, choices), np.uint8), "action": np.empty(rows, np.uint8),
            "reward": np.empty(rows),
        }
        out = _Out(*(array.ctypes.data for array in arrays.values()))
    seed = (ctypes.c_uint64 * 4)(*_random_state(trial.seed))
    if world.library.gmcs_play(
        ctypes.byref(world.data), setups, len(units), seed, side,
        None if out is None else ctypes.byref(out), rewards.ctypes.data, ctypes.byref(result),
    ):
        raise MemoryError("Cannot allocate a native match")
    rewards = tuple(rewards[:result.ticks].tolist())
    if not isclose(fsum(rewards), result.score, abs_tol=1e-12):
        raise RuntimeError("Score and accumulated team reward disagree")
    trajectories = {}
    for unit in units if fingerprints is not None else ():
        kind, i = unit.unit_type.value, unit.unit_id
        if unit.team_id != side or kind not in fingerprints:
            continue
        rows = slice(i * steps, i * steps + result.samples[i])
        trajectories[kind, "execution", i] = ArrayTrajectory(
            f"{candidate.version}/{kind}/execution", fingerprints[kind], split,
            np.concatenate((arrays["x"][rows], arrays["prior"][rows]), axis=1),
            arrays["legal"][rows].copy(), arrays["action"][rows].copy(),
            arrays["log_prob"][rows].copy(), arrays["value"][rows].copy(),
            arrays["reward"][rows].copy(), rewards[result.lived[i]:],
        )

    def tick(value):
        return None if value < 0 else value

    episodes = result.episodes
    return Match(
        trial.opponent, side, None, world.layout, result.score, rewards,
        {kind.value: count for kind, count in zip(_ACTIONS, result.kinds) if count},
        trajectories, {
            "first_contact_tick": tick(result.first_contact),
            "first_attack_tick": tick(result.first_attack),
            "first_hit_tick": tick(result.first_hit), "contact_episodes": episodes,
            "first_legal_attack_tick": tick(result.first_legal),
            "episodes_with_attack": result.attacked, "episodes_with_hit": result.hit,
            "contact_attack_conversion": result.attacked / episodes if episodes else None,
            "contact_hit_conversion": result.hit / episodes if episodes else None,
        },
    )


def _verify(candidate, matches):
    """Recompute a batch of choices with PyTorch to catch any drift in the replica."""
    for kind, model in candidate.model.types.items():
        batch = [t for m in matches for (k, _, _), t in m.trajectories.items() if k == kind]
        if not batch:
            continue
        device = model.execution.encoder.weight.device
        features, masks, actions, log_probs, values = (
            torch.from_numpy(np.concatenate([getattr(t, name) for t in batch])).to(device)
            for name in ("features", "masks", "actions", "log_probs", "values"))
        with torch.no_grad():
            logits, expected = model.execution(features, masks.bool())
        chosen = logits.log_softmax(-1).gather(1, actions.long()[:, None]).squeeze(1)
        if (chosen - log_probs).abs().max() > 1e-4 or (expected - values).abs().max() > 1e-4:
            raise RuntimeError("The native network disagrees with PyTorch")


def collect(scenario, candidate, split, trials, pool, workers, *, training=False):
    """Run both sides of each fixture, like gmcs.individual.matches.collect."""
    if split not in SPLITS or (training and split != "train"):
        raise ValueError("Only training matches can produce experience")
    world = _world(_Key(scenario, candidate.model.spec.capacity))
    networks = _Networks(world)
    fingerprints = {
        kind: model.execution.fingerprint() for kind, model in candidate.model.types.items()
        if model.execution.encoder.weight.requires_grad
    } if training else None
    jobs = [(trial, side) for trial in trials for side in (0, 1)]
    for model in candidate.model.types.values():
        networks.install(_Setup(), model)

    def run(job):
        trial, side = job
        return play(world, networks, candidate, split, trial, pool[trial.opponent], side,
                    fingerprints)

    if workers == 1:
        matches = tuple(map(run, jobs))
    else:
        with ThreadPoolExecutor(max_workers=min(len(jobs), workers)) as executor:
            matches = tuple(executor.map(run, jobs))
    if training:
        _verify(candidate, matches)
    return matches
