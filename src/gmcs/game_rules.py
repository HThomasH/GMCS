"""Shared revision capabilities for transitions and legal-action masks."""

from gmcs.units import UnitType

PIVOT_REVISIONS = (10, 11)
SUPPORTED_REVISIONS = (9, *PIVOT_REVISIONS)


def validate_rules_revision(revision: int) -> None:
    if type(revision) is not int or revision not in SUPPORTED_REVISIONS:
        raise ValueError("rules_revision must be 9, 10 or 11")


def allows_pivot(unit_type: UnitType, revision: int) -> bool:
    """Return whether the unit type can pivot in this revision."""
    return revision in PIVOT_REVISIONS and (revision == 10 or unit_type != UnitType.DRONE)
