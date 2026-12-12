"""Determine whether an episode has ended and compare terminal point values."""

from dataclasses import dataclass
from enum import StrEnum

from gmcs.game_state import GameState
from gmcs.scoring import surviving_values
from gmcs.units import Lifecycle


class EndReason(StrEnum):
    ELIMINATION = "elimination"
    DRAW = "draw"
    TIME_LIMIT = "time_limit"


@dataclass(frozen=True, slots=True)
class EpisodeOutcome:
    reason: EndReason
    winning_team_id: int | None = None

    @property
    def is_draw(self) -> bool:
        return self.winning_team_id is None


def determine_outcome(state: GameState, *, at_limit: bool) -> EpisodeOutcome | None:
    """Check elimination before the time limit and compare exact terminal values."""
    active_teams = {unit.team_id for unit in state.units if unit.lifecycle is Lifecycle.ACTIVE}
    if not active_teams:
        return EpisodeOutcome(EndReason.DRAW)
    if len(active_teams) == 1:
        reason = EndReason.ELIMINATION
    elif at_limit:
        reason = EndReason.TIME_LIMIT
    else:
        return None

    values = surviving_values(state)
    first, second = values
    if values[first] == values[second]:
        return EpisodeOutcome(reason)
    winner = first if values[first] > values[second] else second
    return EpisodeOutcome(reason, winner)
