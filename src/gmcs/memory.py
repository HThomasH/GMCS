"""Observation history owned by one unit instance."""

from gmcs.observations import Contact, ContactMemory


class ObservationMemory:
    """Keep the latest authorized sighting of each observed unit."""

    def __init__(self) -> None:
        self._sightings: dict[int, tuple[Contact, int]] = {}

    def observe(self, visible: tuple[Contact, ...], tick: int) -> tuple[ContactMemory, ...]:
        """Ingest this tick's sightings and return current and historical contacts."""
        for contact in visible:
            self._sightings[contact.unit_id] = contact, tick
        return tuple(
            ContactMemory(contact, timestamp, timestamp == tick)
            for _, (contact, timestamp) in sorted(self._sightings.items())
        )
