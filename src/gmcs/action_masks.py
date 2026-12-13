"""Action mask values and their projection from the start-of-tick state."""

from gmcs.actions import ActionMask, Direction
from gmcs.game_state import GameState
from gmcs.interactions import legal_target_ids
from gmcs.movement import legal_move_directions
from gmcs.observations import UnitReport
from gmcs.units import Lifecycle


def build_action_mask(state: GameState, report: UnitReport, *, time_step: float,
                      rules_revision: int = 9) -> ActionMask:
    """Project rule eligibility onto the observer's current contact IDs."""
    unit_id = report.own_unit.unit_id
    directions = legal_move_directions(state, unit_id, time_step=time_step)
    targets = legal_target_ids(state, unit_id, time_step=time_step)
    current_ids = tuple(sorted(memory.contact.unit_id for memory in report.contacts
                               if memory.current))
    return ActionMask(
        moves=tuple(direction in directions for direction in Direction),
        target_ids=current_ids,
        attacks=tuple(target_id in targets for target_id in current_ids),
        idle=state.get_unit(unit_id).lifecycle is Lifecycle.ACTIVE,
        pivots=((state.get_unit(unit_id).lifecycle is Lifecycle.ACTIVE,) * 8
                if rules_revision == 10 else ()),
    )
