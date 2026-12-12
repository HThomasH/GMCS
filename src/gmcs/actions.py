"""Public action values shared by the engine and decision interfaces."""

from dataclasses import dataclass
from enum import StrEnum


class Direction(StrEnum):
    N = "n"
    NE = "ne"
    E = "e"
    SE = "se"
    S = "s"
    SW = "sw"
    W = "w"
    NW = "nw"


class ActionKind(StrEnum):
    MOVE = "move"
    ATTACK = "attack"
    IDLE = "idle"


def is_unit_id(value: object) -> bool:
    return type(value) is int and value >= 0


@dataclass(frozen=True, slots=True)
class Action:
    """One unit's intent, with a payload only for movement or attack."""

    kind: ActionKind
    direction: Direction | None = None
    target_id: int | None = None

    def __post_init__(self) -> None:
        kind = ActionKind(self.kind)
        object.__setattr__(self, "kind", kind)
        if kind is ActionKind.MOVE:
            if self.target_id is not None:
                raise ValueError("MOVE requires a direction and no target ID")
            object.__setattr__(self, "direction", Direction(self.direction))
        elif kind is ActionKind.ATTACK:
            if self.direction is not None or not is_unit_id(self.target_id):
                raise ValueError("ATTACK requires a nonnegative integer target ID and no direction")
        elif self.direction is not None or self.target_id is not None:
            raise ValueError("IDLE has no direction or target ID")

    @classmethod
    def move(cls, direction: Direction) -> "Action":
        return cls(ActionKind.MOVE, direction=direction)

    @classmethod
    def attack(cls, target_id: int) -> "Action":
        return cls(ActionKind.ATTACK, target_id=target_id)

    @classmethod
    def idle(cls) -> "Action":
        return cls(ActionKind.IDLE)


@dataclass(frozen=True, slots=True)
class ActionMask:
    """Directions in compass order and attack flags aligned with current contact IDs."""

    moves: tuple[bool, ...]
    target_ids: tuple[int, ...]
    attacks: tuple[bool, ...]
    idle: bool

    @property
    def kinds(self) -> tuple[bool, ...]:
        """Flags in ActionKind order (MOVE, ATTACK, IDLE)."""
        return any(self.moves), any(self.attacks), self.idle

    @property
    def directions(self) -> tuple[Direction, ...]:
        return tuple(direction for direction, allowed in zip(Direction, self.moves) if allowed)

    @property
    def targets(self) -> tuple[int, ...]:
        return tuple(unit_id for unit_id, allowed in zip(self.target_ids, self.attacks) if allowed)

    def allows(self, action: Action) -> bool:
        """Check whether the primary action is enabled."""
        match action.kind:
            case ActionKind.MOVE:
                return action.direction in self.directions
            case ActionKind.ATTACK:
                return action.target_id in self.targets
            case ActionKind.IDLE:
                return self.idle
