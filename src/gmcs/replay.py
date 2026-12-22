"""Record versioned display data without owning or advancing the simulation."""

import json
from base64 import b64decode, b64encode
from collections.abc import Iterable
from math import isfinite

from gmcs.actions import Direction
from gmcs.game_rules import PIVOT_REVISIONS, allows_pivot, validate_rules_revision
from gmcs.game_state import GameState
from gmcs.goals import GoalKind
from gmcs.observations import UnitReport
from gmcs.outcomes import EndReason, EpisodeOutcome
from gmcs.scoring import EpisodeScoring
from gmcs.terrain import Terrain
from gmcs.units import Lifecycle, UnitType

REPLAY_VERSION = 1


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


def _validate_units(frame: dict, size: int, teams: list[str], label: str, version: int) -> None:
    if not isinstance(frame["units"], list):
        raise ValueError(f"{label} requires a list of units")
    unit_types = {kind.value for kind in UnitType}
    seen = set()
    for datum in frame["units"]:
        unit = _record(datum, "id team type cell health max_health", f"{label} unit")
        if (
            not _identifier(unit["id"]) or unit["id"] in seen or unit["team"] not in teams
            or not isinstance(unit["type"], str) or unit["type"] not in unit_types
            or not _cell(unit["cell"], size) or not _number(unit["health"])
            or not _number(unit["max_health"]) or not 0 < unit["health"] <= unit["max_health"]
        ):
            raise ValueError(f"{label} has an invalid unit")
        if version == 2 and (not _number(unit.get("orientation"))
                             or not 0 <= unit["orientation"] < 360):
            raise ValueError(f"{label} has an invalid unit orientation")
        seen.add(unit["id"])


def _validate_observers(frame: dict, size: int, teams: list[str], label: str, version: int) -> None:
    if not isinstance(frame["observers"], dict):
        raise ValueError(f"{label} requires an observer mapping")
    for unit_id, datum in frame["observers"].items():
        observer = _record(datum, "vision current memory", f"{label} observer")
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
        if version == 2 and ("incoming_fire_direction" not in observer or
                             observer["incoming_fire_direction"] not in (None, *Direction)):
            raise ValueError(f"{label} has an invalid incoming fire direction")
        for datum in observer["memory"]:
            memory = _record(datum, "id team cell tick", f"{label} memory")
            if (
                not _identifier(memory["id"]) or memory["team"] not in teams
                or not _cell(memory["cell"], size) or type(memory["tick"]) is not int
                or not 0 <= memory["tick"] < frame["tick"]
            ):
                raise ValueError(f"{label} has an invalid remembered contact")


def _validate_frame(datum: object, tick: int, size: int, teams: list[str], version: int) -> dict:
    label = f"Replay frame {tick}"
    frame = _record(datum, "tick units goals scores outcome observers", label)
    if type(frame["tick"]) is not int or frame["tick"] != tick:
        raise ValueError("Replay frame ticks must be consecutive starting at zero")
    _validate_units(frame, size, teams, label, version)
    if version == 2 and (not isinstance(frame.get("pivoted"), list)
                         or not all(_identifier(item) for item in frame["pivoted"])
                         or len(set(frame["pivoted"])) != len(frame["pivoted"])):
        raise ValueError(f"{label} has invalid pivoted unit IDs")
    if not isinstance(frame["goals"], dict):
        raise ValueError(f"{label} requires a goal mapping")
    for unit_id, datum in frame["goals"].items():
        goal = _record(datum, "kind destination", f"{label} goal")
        valid = (
            (goal["kind"] == GoalKind.HOLD and goal["destination"] is None)
            or (goal["kind"] == GoalKind.GOTO and _cell(goal["destination"], size))
        )
        if not _identifier(unit_id) or not valid:
            raise ValueError(f"{label} has an invalid goal")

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
    _validate_observers(frame, size, teams, label, version)
    return frame


def parse_replay(recording: str) -> dict:
    """Decode and validate the versioned display format before embedding it."""
    data = json.loads(recording)
    if not isinstance(data, dict) or type(data.get("version")) is not int:
        raise ValueError("Replay recording must have an integer version")
    if data["version"] not in (1, 2):
        raise ValueError(f"Unsupported replay version {data['version']}")
    version = data["version"]
    revision = data.get("rules_revision", 10 if version == 2 else 9)
    validate_rules_revision(revision)
    if (version == 2) != (revision in PIVOT_REVISIONS):
        raise ValueError("Replay format does not match the game rules revision")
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
    ineligible_pivots = set()
    for tick, datum in enumerate(frames):
        frame = _validate_frame(datum, tick, size, teams, version)
        if observer_ids is None:
            observer_ids = frame["observers"].keys()
            if revision == 11:
                ineligible_pivots = {
                    unit["id"] for unit in frame["units"]
                    if not allows_pivot(UnitType(unit["type"]), revision)
                }
        elif frame["observers"].keys() != observer_ids:
            raise ValueError("Replay requires the same observers in every frame")
        if revision == 11 and ineligible_pivots.intersection(frame["pivoted"]):
            raise ValueError("Replay contains a pivot forbidden by its game rules revision")
        if frame["outcome"] is not None and tick < len(frames) - 1:
            raise ValueError("Replay frames cannot continue after a terminal outcome")
    return data


class ReplayRecorder:
    """Collect tick snapshots and optional unit overlays as portable JSON."""

    def __init__(
        self, initial: GameState, *, observers: Iterable[int] = (), rules_revision: int = 9,
    ) -> None:
        validate_rules_revision(rules_revision)
        self._rules_revision = rules_revision
        self._version = 2 if rules_revision in PIVOT_REVISIONS else 1
        self._terrain = initial.terrain
        self._scoring = EpisodeScoring.from_initial_state(initial)
        self._observers = frozenset(observers)
        initial_ids = {unit.unit_id for unit in initial.units}
        if any(type(unit_id) is not int or unit_id not in initial_ids
               for unit_id in self._observers):
            raise ValueError("Replay observers must be known unit IDs")
        self._frames: list[dict] = []

    def capture(
        self,
        state: GameState,
        *,
        tick: int,
        outcome: EpisodeOutcome | None = None,
        reports: Iterable[UnitReport] = (),
        pivoted_unit_ids: Iterable[int] = (),
    ) -> None:
        """Record one snapshot, with goals and overlays from reports for that tick."""
        if type(tick) is not int or tick != len(self._frames):
            raise ValueError("Replay capture requires consecutive ticks starting at zero")
        if self._frames and self._frames[-1]["outcome"] is not None:
            raise ValueError("Replay capture cannot continue after a terminal frame")
        if state.terrain != self._terrain:
            raise ValueError("Replay terrain changed between frames")

        unit_ids = {unit.unit_id for unit in state.units}
        pivots = tuple(pivoted_unit_ids)
        if (len(set(pivots)) != len(pivots) or
                any(type(unit_id) is not int or unit_id not in unit_ids for unit_id in pivots)):
            raise ValueError("Replay pivots must be unique known unit IDs")
        if self._version == 1 and pivots:
            raise ValueError("Replay version 1 cannot record pivots")
        if any(not allows_pivot(state.get_unit(uid).unit_type, self._rules_revision)
               for uid in pivots):
            raise ValueError("Replay contains a pivot forbidden by its game rules revision")
        by_unit = {}
        for report in reports:
            unit_id = report.own_unit.unit_id
            if report.tick != tick or unit_id not in unit_ids or unit_id in by_unit:
                raise ValueError("Replay reports must be unique unit reports from the capture tick")
            by_unit[unit_id] = report
        if self._observers - by_unit.keys():
            raise ValueError("Replay capture requires a report for each selected observer")

        goals = {}
        for unit_id, report in by_unit.items():
            if report.goal is not None:
                goals[str(unit_id)] = {
                    "kind": report.goal.kind.value, "destination": report.goal.destination,
                }

        overlays = {}
        for unit_id in sorted(self._observers):
            report = by_unit[unit_id]
            if len(report.visible_cells) != self._terrain.size**2:
                raise ValueError("Replay vision mask does not match the terrain size")
            overlays[str(unit_id)] = {
                "vision": b64encode(report.visible_cells).decode("ascii"),
                "current": [str(item.contact.unit_id) for item in report.contacts if item.current],
                "memory": [
                    {"id": str(item.contact.unit_id), "team": str(item.contact.team_id),
                     "cell": item.contact.position, "tick": item.observed_tick}
                    for item in report.contacts if not item.current
                ],
            }

        if self._version == 2:
            for unit_id in self._observers:
                direction = by_unit[unit_id].incoming_fire_direction
                overlays[str(unit_id)]["incoming_fire_direction"] = (
                    None if direction is None else direction.value
                )

        frame = {
            "tick": tick,
            "units": [
                {"id": str(unit.unit_id), "team": str(unit.team_id), "type": unit.unit_type.value,
                 "cell": unit.position, "health": unit.health,
                 "max_health": state.specs[unit.unit_type].health}
                for unit in sorted(state.units, key=lambda unit: unit.unit_id)
                if unit.lifecycle is Lifecycle.ACTIVE
            ],
            "goals": goals,
            "scores": self._scoring.scores(state),
            "outcome": None if outcome is None else {
                "reason": outcome.reason.value,
                "winner": None if outcome.winning_team_id is None else str(outcome.winning_team_id),
            },
            "observers": overlays,
        }
        if self._version == 2:
            for unit, datum in zip(
                (unit for unit in sorted(state.units, key=lambda unit: unit.unit_id)
                 if unit.lifecycle is Lifecycle.ACTIVE), frame["units"],
            ):
                datum["orientation"] = unit.orientation
            frame["pivoted"] = [str(unit_id) for unit_id in sorted(pivots)]
        self._frames.append(frame)

    def to_json(self) -> str:
        """Return a self-contained recording with one static terrain grid."""
        if not self._frames:
            raise ValueError("Capture at least one frame before exporting a replay")
        return json.dumps({
            "version": self._version,
            **({"rules_revision": self._rules_revision} if self._rules_revision == 11 else {}),
            "size": self._terrain.size,
            "terrain": self._terrain.cells.ravel().tolist(),
            "teams": [str(team_id) for team_id in self._scoring.team_ids],
            "frames": self._frames,
        }, separators=(",", ":"), allow_nan=False)
