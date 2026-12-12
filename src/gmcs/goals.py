"""Destination intents shared by individual and team decision makers."""

from dataclasses import dataclass
from enum import StrEnum


class GoalKind(StrEnum):
    HOLD = "hold"
    GOTO = "goto"


@dataclass(frozen=True, slots=True)
class Goal:
    kind: GoalKind
    destination: tuple[int, int] | None = None

    def __post_init__(self) -> None:
        kind = GoalKind(self.kind)
        object.__setattr__(self, "kind", kind)
        cell = self.destination
        if kind is GoalKind.HOLD:
            if cell is not None:
                raise ValueError("HOLD has no destination")
        elif (
            type(cell) is not tuple
            or len(cell) != 2
            or any(type(index) is not int or index < 0 for index in cell)
        ):
            raise ValueError("GOTO requires nonnegative integer coordinates")

    @classmethod
    def hold(cls) -> "Goal":
        return cls(GoalKind.HOLD)

    @classmethod
    def goto(cls, x: int, y: int) -> "Goal":
        """Create a destination with x as column and y as row."""
        return cls(GoalKind.GOTO, (y, x))

    def validate_bounds(self, size: int) -> None:
        if self.destination is not None and any(index >= size for index in self.destination):
            raise ValueError("Goal coordinates must be inside the map")
