"""Seeded procedural generation for rotationally symmetric islands."""

from dataclasses import dataclass

import numpy as np
from numpy.random import PCG64, Generator
from numpy.typing import NDArray

from gmcs.terrain import MapValidationError, Terrain, TerrainMap

_ATTEMPTS = 32


@dataclass(frozen=True, slots=True)
class TerrainSettings:
    """Desired grid size, island area and obstacle density."""

    size: int = 64
    island_fraction: float = 0.55
    mountain_fraction: float = 0.16

    def __post_init__(self) -> None:
        if type(self.size) is not int or self.size < 8:
            raise MapValidationError("Terrain size must be an integer of at least 8")
        for name, value in (
            ("island_fraction", self.island_fraction),
            ("mountain_fraction", self.mountain_fraction),
        ):
            if type(value) not in (int, float) or not 0 <= value < 1:
                raise MapValidationError(f"{name} must be a number in [0, 1)")
        if self.island_fraction == 0:
            raise MapValidationError("island_fraction must be positive")


def _count(target: float, size: int) -> int:
    """Round to a count formed by rotated pairs and, on odd grids, the center."""
    center = size % 2
    return max(0, round((target - center) / 2)) * 2 + center


def _ranked_region(
    score: NDArray[np.float64], allowed: NDArray[np.bool_], count: int
) -> NDArray[np.bool_]:
    size = score.shape[0]
    cell_count = size**2
    center = cell_count // 2
    candidates = np.flatnonzero(allowed.ravel()[:center])
    pairs = count // 2
    if len(candidates) < pairs or (count % 2 and not allowed.ravel()[center]):
        raise MapValidationError("Requested area does not fit inside the available terrain")
    # Rank only one representative per rotational pair. Stable sorting breaks score ties.
    ranked = candidates[np.argsort(score.ravel()[candidates], kind="stable")[:pairs]]
    region = np.zeros(cell_count, dtype=bool)
    region[ranked] = True
    region[cell_count - 1 - ranked] = True
    if count % 2:
        region[center] = True
    return region.reshape(size, size)


def _island_score(
    radius: NDArray[np.float64], angle: NDArray[np.float64], rng: Generator
) -> NDArray[np.float64]:
    # Even angular frequencies yield the same shape half a turn later.
    phase = rng.uniform(0, 2 * np.pi, size=4)
    envelope = (
        1
        + 0.19 * np.cos(2 * angle + phase[0])
        + 0.11 * np.cos(4 * angle + phase[1])
        + 0.06 * np.cos(6 * angle + phase[2])
        + 0.03 * np.cos(8 * angle + phase[3])
    )
    return radius / envelope


def _interior(region: NDArray[np.bool_]) -> NDArray[np.bool_]:
    interior = np.zeros_like(region)
    interior[1:-1, 1:-1] = (
        region[1:-1, 1:-1] & region[:-2, 1:-1] & region[2:, 1:-1]
        & region[1:-1, :-2] & region[1:-1, 2:]
    )
    return interior


def generate_map(seed: int, settings: TerrainSettings = TerrainSettings()) -> TerrainMap:
    """Build a reproducible island or raise MapValidationError for infeasible settings."""
    if type(seed) is not int or not 0 <= seed < 2**64:
        raise MapValidationError("Terrain seed must be an unsigned 64-bit integer")
    size = settings.size
    island_count = _count(settings.island_fraction * size**2, size)
    mountain_count = 0
    if settings.mountain_fraction:
        minimum_cluster = 3 if size % 2 else 4
        mountain_count = max(
            minimum_cluster, _count(settings.mountain_fraction * island_count, size)
        )
    if island_count > (size - 2) ** 2 or island_count - mountain_count < 8:
        raise MapValidationError("Requested terrain cannot fit a water border and two LAND starts")

    rng = Generator(PCG64(seed))
    axis = np.arange(size, dtype=float) - (size - 1) / 2
    row, column = axis[:, None], axis[None, :]
    radius, angle = np.hypot(row, column), np.arctan2(row, column)
    inner_grid = np.zeros((size, size), dtype=bool)
    inner_grid[1:-1, 1:-1] = True
    for _ in range(_ATTEMPTS):
        coast_score = _island_score(radius, angle, rng)
        footprint = _ranked_region(coast_score, inner_grid, island_count)
        grid = np.full((size, size), Terrain.WATER, dtype=np.uint8)
        grid[footprint] = Terrain.LAND
        try:
            if mountain_count:
                # Align the ridge with the island's shape while varying its outline.
                ridge_score = 0.6 * coast_score + 0.4 * _island_score(radius, angle, rng)
                ridge = _ranked_region(ridge_score, _interior(footprint), mountain_count)
                grid[ridge] = Terrain.MOUNTAIN
            return TerrainMap(grid)
        except MapValidationError as error:
            last_error = str(error)
    raise MapValidationError(
        f"No valid terrain after {_ATTEMPTS} attempts with seed {seed}: {last_error}"
    )
