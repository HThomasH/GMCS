"""Value schemas for direct communication within a team."""

from dataclasses import dataclass
from math import isfinite

from gmcs.goals import Goal
from gmcs.observations import UnitReport

Parameter = bool | int | float | str
Parameters = tuple[tuple[str, Parameter], ...]


def _validate_parameters(parameters: Parameters) -> None:
    if type(parameters) is not tuple:
        raise ValueError("Parameters must be a tuple of name and value pairs")
    names = set()
    for pair in parameters:
        if type(pair) is not tuple or len(pair) != 2:
            raise ValueError("Each parameter must be a name and value pair")
        name, value = pair
        if type(name) is not str or not name or name in names:
            raise ValueError("Parameter names must be nonempty and unique")
        if type(value) not in (bool, int, float, str) or (
            type(value) is float and not isfinite(value)
        ):
            raise ValueError("Parameter values must be bool, int, finite float or str")
        names.add(name)


@dataclass(frozen=True, slots=True)
class Controller:
    """A controller identity and its episode-start parameters."""

    controller_id: int
    team_id: int
    parameters: Parameters = ()

    def __post_init__(self) -> None:
        for value in (self.controller_id, self.team_id):
            if type(value) is not int or value < 0:
                raise ValueError("Controller and team IDs must be nonnegative integers")
        _validate_parameters(self.parameters)


@dataclass(frozen=True, slots=True, init=False)
class Instruction:
    """Replace a direct subordinate's goal and parameters."""

    goal: Goal | None = None
    parameters: Parameters = ()

    def __init__(
        self, goal: Goal | tuple[int, int] | None = None, parameters: Parameters = (),
    ) -> None:
        if type(goal) is tuple and len(goal) == 2:
            row, column = goal
            goal = Goal.goto(column, row)
        if goal is not None:
            if type(goal) is not Goal:
                raise ValueError("Expected a Goal or a (row, column) destination")
            goal = Goal(goal.kind, goal.destination)
        _validate_parameters(parameters)
        object.__setattr__(self, "goal", goal)
        object.__setattr__(self, "parameters", parameters)


@dataclass(frozen=True, slots=True)
class ControllerReport:
    """A controller's own parameters and reports from its direct units."""

    tick: int
    controller_id: int
    team_id: int
    parameters: Parameters
    unit_reports: tuple[UnitReport, ...]
    subordinate_parameters: tuple[tuple[int, Parameters], ...]
