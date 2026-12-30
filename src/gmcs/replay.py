"""Record versioned display data without owning or advancing the simulation."""

import json
from base64 import b64decode, b64encode
from collections.abc import Iterable
from math import isfinite

from gmcs.actions import Direction
from gmcs.simulator import RULES_REVISION, EndReason, Game
from gmcs.terrain import Terrain
from gmcs.units import Lifecycle, UnitType

REPLAY_VERSION = 3


def _record(value: object, fields: str, label: str) -> dict:
    if not isinstance(value, dict) or not set(fields.split()) <= value.keys():
        raise ValueError(f"{label} requires fields {fields}")
    return value


def _identifier(value: object) -> bool:
    return isinstance(value, str) and value.isascii() and value.isdecimal()


def _number(value: object) -> bool:
    if type(value) not in (float, int):
        return False
    try:
        return isfinite(value)
    except OverflowError:
        return False


def _cell(value: object, size: int) -> bool:
    return (
        isinstance(value, list) and len(value) == 2
        and all(type(index) is int and 0 <= index < size for index in value)
    )


def _validate_units(frame: dict, size: int, teams: list[str], label: str) -> None:
    if not isinstance(frame["units"], list):
        raise ValueError(f"{label} requires a list of units")
    unit_types = {kind.value for kind in UnitType}
    seen = set()
    for datum in frame["units"]:
        unit = _record(datum, "id team type cell health max_health orientation", f"{label} unit")
        if (
            not _identifier(unit["id"]) or unit["id"] in seen or unit["team"] not in teams
            or not isinstance(unit["type"], str) or unit["type"] not in unit_types
            or not _cell(unit["cell"], size) or not _number(unit["health"])
            or not _number(unit["max_health"]) or not 0 < unit["health"] <= unit["max_health"]
            or not _number(unit["orientation"]) or not 0 <= unit["orientation"] < 360
        ):
            raise ValueError(f"{label} has an invalid unit")
        seen.add(unit["id"])


def _validate_observers(frame: dict, size: int, teams: list[str], label: str) -> None:
    if not isinstance(frame["observers"], dict):
        raise ValueError(f"{label} requires an observer mapping")
    for unit_id, datum in frame["observers"].items():
        observer = _record(
            datum, "vision current memory incoming_fire_direction", f"{label} observer")
        vision = observer["vision"]
        if not isinstance(vision, str):
            raise ValueError(f"{label} requires a base64 vision mask")
        try:
            mask = b64decode(vision, validate=True)
        except ValueError as error:
            raise ValueError(f"{label} has an invalid base64 vision mask") from error
        if len(mask) != size**2 or mask.translate(None, b"\x00\x01"):
            raise ValueError(f"{label} has a vision mask that does not match the grid")
        if (
            not _identifier(unit_id) or not isinstance(observer["current"], list)
            or not all(_identifier(contact) for contact in observer["current"])
            or not isinstance(observer["memory"], list)
        ):
            raise ValueError(f"{label} has an invalid observer")
        if observer["incoming_fire_direction"] not in (None, *Direction):
            raise ValueError(f"{label} has an invalid incoming fire direction")
        for datum in observer["memory"]:
            memory = _record(datum, "id team cell tick", f"{label} memory")
            if (
                not _identifier(memory["id"]) or memory["team"] not in teams
                or not _cell(memory["cell"], size) or type(memory["tick"]) is not int
                or not 0 <= memory["tick"] < frame["tick"]
            ):
                raise ValueError(f"{label} has an invalid remembered contact")


def _validate_frame(datum: object, tick: int, size: int, teams: list[str]) -> dict:
    label = f"Replay frame {tick}"
    frame = _record(datum, "tick units pivoted scores outcome observers", label)
    if type(frame["tick"]) is not int or frame["tick"] != tick:
        raise ValueError("Replay frame ticks must be consecutive starting at zero")
    _validate_units(frame, size, teams, label)
    pivoted = frame["pivoted"]
    if (not isinstance(pivoted, list) or not all(map(_identifier, pivoted))
            or len(set(pivoted)) != len(pivoted)):
        raise ValueError(f"{label} has invalid pivoted unit IDs")
    scores = frame["scores"]
    if (not isinstance(scores, dict) or scores.keys() != set(teams)
            or not all(_number(score) for score in scores.values())):
        raise ValueError(f"{label} requires a finite score for each team")
    if frame["outcome"] is not None:
        outcome = _record(frame["outcome"], "reason winner", f"{label} outcome")
        if (
            outcome["reason"] not in tuple(EndReason)
            or (outcome["winner"] is not None and outcome["winner"] not in teams)
        ):
            raise ValueError(f"{label} has an invalid outcome")
    _validate_observers(frame, size, teams, label)
    return frame


def parse_replay(recording: str) -> dict:
    """Decode and validate the versioned display format before embedding it."""
    data = json.loads(recording)
    if not isinstance(data, dict) or type(data.get("version")) is not int:
        raise ValueError("Replay recording must have an integer version")
    if data["version"] != REPLAY_VERSION:
        raise ValueError(f"Unsupported replay version {data['version']}")
    if data.get("rules_revision") != RULES_REVISION:
        raise ValueError("Unsupported replay rules revision")
    _record(data, "size terrain teams frames", "Replay recording")
    size, terrain, teams, frames = (data[key] for key in ("size", "terrain", "teams", "frames"))
    if type(size) is not int or size <= 0:
        raise ValueError("Replay recording requires a positive integer grid size")
    if (
        not isinstance(terrain, list) or len(terrain) != size**2
        or any(type(cell) is not int or not 0 <= cell < len(Terrain) for cell in terrain)
    ):
        raise ValueError("Replay terrain must contain one valid terrain code per grid cell")
    if (
        not isinstance(teams, list) or len(teams) != 2 or not all(map(_identifier, teams))
        or len(set(teams)) != 2
    ):
        raise ValueError("Replay recording requires two distinct team IDs")
    if not isinstance(frames, list) or not frames:
        raise ValueError("Replay recording must contain at least one frame")
    observer_ids = None
    for tick, datum in enumerate(frames):
        frame = _validate_frame(datum, tick, size, teams)
        if observer_ids is None:
            observer_ids = frame["observers"].keys()
            drones = {unit["id"] for unit in frame["units"] if unit["type"] == UnitType.DRONE}
        elif frame["observers"].keys() != observer_ids:
            raise ValueError("Replay requires the same observers in every frame")
        if drones.intersection(frame["pivoted"]):
            raise ValueError("Replay contains a pivot of a drone")
        if frame["outcome"] is not None and tick < len(frames) - 1:
            raise ValueError("Replay frames cannot continue after a terminal outcome")
    return data


class ReplayRecorder:
    """Collect one frame per tick of a game, with optional unit overlays, as portable JSON."""

    def __init__(self, game: Game, *, observers: Iterable[int] = ()) -> None:
        self._game, self._observers = game, sorted(set(observers))
        if not set(self._observers) <= {unit.unit_id for unit in game.units}:
            raise ValueError("Replay observers must be known unit IDs")
        self._frames: list[dict] = []
        self.capture()

    def capture(self, pivoted: Iterable[int] = ()) -> None:
        """Record the current tick, with the units that turned to reach it."""
        game = self._game
        if game.tick != len(self._frames):
            raise ValueError("Capture every tick exactly once")
        units, outcome = game.units, game.outcome
        overlays = {}
        for unit_id in self._observers:
            look = game.look(unit_id)
            overlays[str(unit_id)] = {
                "vision": b64encode(look.visible).decode("ascii"),
                "current": [str(contact) for contact in look.contacts],
                "memory": [
                    {"id": str(contact), "team": str(units[contact].team_id), "cell": cell,
                     "tick": tick}
                    for contact, (tick, cell) in sorted(look.memory.items())
                ],
                "incoming_fire_direction": look.incoming_fire,
            }
        self._frames.append({
            "tick": game.tick,
            "units": [
                {"id": str(unit.unit_id), "team": str(unit.team_id), "type": unit.unit_type.value,
                 "cell": unit.position, "health": unit.health,
                 "max_health": game.world.specs[unit.unit_type].health,
                 "orientation": unit.orientation}
                for unit in units if unit.lifecycle is Lifecycle.ACTIVE
            ],
            "pivoted": [str(unit_id) for unit_id in sorted(pivoted)],
            "scores": {"0": game.score, "1": -game.score},
            "outcome": None if outcome is None else {
                "reason": outcome.reason,
                "winner": None if outcome.winner is None else str(outcome.winner),
            },
            "observers": overlays,
        })

    def to_json(self) -> str:
        """Return a self-contained recording with one static terrain grid."""
        terrain = self._game.world.terrain
        return json.dumps({
            "version": REPLAY_VERSION, "rules_revision": RULES_REVISION, "size": terrain.size,
            "terrain": terrain.cells.ravel().tolist(), "teams": ["0", "1"],
            "frames": self._frames,
        }, separators=(",", ":"), allow_nan=False)
