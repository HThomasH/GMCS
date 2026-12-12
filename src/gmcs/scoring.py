"""Compute surviving point values and normalized zero-sum scores."""

from dataclasses import dataclass

from gmcs.game_state import GameState
from gmcs.units import Lifecycle


def surviving_values(state: GameState) -> dict[int, int]:
    """Total the full point values of active units, including empty teams."""
    values = {team.team_id: 0 for team in state.teams}
    for unit in state.units:
        if unit.lifecycle is Lifecycle.ACTIVE:
            values[unit.team_id] += state.specs[unit.unit_type].point_value
    return values


@dataclass(frozen=True, slots=True)
class EpisodeScoring:
    """Fixed normalization for snapshots from one episode."""

    team_ids: tuple[int, int]
    initial_total: int

    @classmethod
    def from_initial_state(cls, state: GameState) -> "EpisodeScoring":
        values = surviving_values(state)
        first, second = sorted(values)
        return cls((first, second), sum(values.values()))

    def scores(self, state: GameState) -> dict[int, float]:
        """Return one signed score per team without changing the snapshot."""
        values = surviving_values(state)
        if values.keys() != set(self.team_ids):
            raise ValueError("Snapshot teams differ from the initial scoring teams")
        if sum(values.values()) > self.initial_total:
            raise ValueError("Snapshot has more surviving value than the initial state")
        first, second = self.team_ids
        if self.initial_total == 0:
            return {first: 0.0, second: 0.0}
        score = (values[first] - values[second]) / self.initial_total
        return {first: score, second: -score}
