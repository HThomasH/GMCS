"""Immutable terrain grids, handcrafted maps and terrain-only passability."""

from collections.abc import Iterable
from dataclasses import dataclass, field
from enum import IntEnum, StrEnum
from numbers import Integral

import numpy as np
from numpy.typing import ArrayLike, NDArray

Cell = tuple[int, int]
_NEIGHBORS = ((-1, 0), (1, 0), (0, -1), (0, 1))


class Terrain(IntEnum):
    LAND = 0
    WATER = 1
    MOUNTAIN = 2


class Passage(StrEnum):
    GROUND = "ground"
    WATER = "water"


class MapValidationError(ValueError):
    """The supplied terrain cannot be used as a GMCS map."""


@dataclass(frozen=True, slots=True, init=False)
class TerrainMap:
    """A validated terrain grid and the top-left cells of its two starting regions."""

    size: int
    starts: tuple[Cell, Cell]
    _data: bytes = field(repr=False)

    def __init__(self, cells: ArrayLike, *, start: Cell | None = None) -> None:
        grid = _checked_grid(cells)
        starts = _validate_layout(grid, start)
        object.__setattr__(self, "size", len(grid))
        object.__setattr__(self, "starts", starts)
        object.__setattr__(self, "_data", grid.tobytes())

    @classmethod
    def from_ascii(cls, rows: str | Iterable[str], *, start: Cell | None = None) -> "TerrainMap":
        """Parse handcrafted map rows using '.', '~' and '^'."""
        lines = rows.strip("\r\n").splitlines() if isinstance(rows, str) else list(rows)
        if any(not isinstance(row, str) for row in lines):
            raise MapValidationError("Handcrafted terrain rows must be strings")
        symbols = {".": Terrain.LAND, "~": Terrain.WATER, "^": Terrain.MOUNTAIN}
        try:
            cells = [[symbols[symbol] for symbol in row] for row in lines]
        except KeyError as error:
            raise MapValidationError(f"Unknown terrain symbol {error.args[0]!r}") from error
        return cls(cells, start=start)

    @property
    def cells(self) -> NDArray[np.uint8]:
        """Expose a read-only NumPy view indexed by row and column."""
        return np.frombuffer(self._data, dtype=np.uint8).reshape(self.size, self.size)

    def terrain_at(self, cell: Cell) -> Terrain:
        """Return the terrain at a zero-based coordinate."""
        row, column = cell
        if not (_valid_index(row, self.size) and _valid_index(column, self.size)):
            raise IndexError(f"Cell outside terrain grid: {cell!r}")
        return Terrain(self._data[int(row) * self.size + int(column)])

    def is_passable(self, cell: Cell, passage: Passage) -> bool:
        """Check ground or water passage at one cell."""
        if not isinstance(passage, Passage):
            raise ValueError(f"Unknown passage type {passage!r}")
        terrain = Terrain.LAND if passage is Passage.GROUND else Terrain.WATER
        return self.terrain_at(cell) is terrain


def _valid_index(index: int, limit: int) -> bool:
    return isinstance(index, Integral) and not isinstance(index, bool) and 0 <= index < limit


def _checked_grid(cells: ArrayLike) -> NDArray[np.uint8]:
    try:
        # Preserve Python cell types in sequences so a boolean or float cannot
        # be silently converted to a valid integer code by array promotion.
        grid = np.asarray(cells, dtype=None if isinstance(cells, np.ndarray) else object)
    except (TypeError, ValueError) as error:
        raise MapValidationError("Terrain must be a nonempty square grid") from error
    if grid.ndim != 2 or not grid.shape[0] or grid.shape[0] != grid.shape[1]:
        raise MapValidationError("Terrain must be a nonempty square grid")
    if grid.dtype.kind == "O":
        valid = all(_valid_index(cell, len(Terrain)) for cell in grid.flat)
    else:
        valid = grid.dtype.kind in "iu" and np.isin(grid, list(Terrain)).all()
    if not valid:
        raise MapValidationError("Every cell must be LAND, WATER or MOUNTAIN")
    return grid.astype(np.uint8)


def _component(mask: NDArray[np.bool_], start: Cell) -> set[Cell]:
    size = len(mask)
    visited = {start}
    frontier = [start]
    while frontier:
        row, column = frontier.pop()
        for dr, dc in _NEIGHBORS:
            neighbor = row + dr, column + dc
            r, c = neighbor
            if 0 <= r < size and 0 <= c < size and mask[r, c] and neighbor not in visited:
                visited.add(neighbor)
                frontier.append(neighbor)
    return visited


def _check_connected(mask: NDArray[np.bool_], name: str) -> None:
    rows, columns = mask.nonzero()
    if not len(rows) or len(_component(mask, (int(rows[0]), int(columns[0])))) != len(rows):
        raise MapValidationError(f"{name} must form one connected region")


def _check_mountains(mountains: NDArray[np.bool_], land: NDArray[np.bool_]) -> None:
    size = len(land)
    remaining = set(zip(*mountains.nonzero(), strict=True))
    while remaining:
        cluster = _component(mountains, next(iter(remaining)))
        if len(cluster) < 2:
            raise MapValidationError("MOUNTAIN clusters must contain at least two cells")
        if not any(
            0 <= r + dr < size and 0 <= c + dc < size and land[r + dr, c + dc]
            for r, c in cluster
            for dr, dc in _NEIGHBORS
        ):
            raise MapValidationError("Each MOUNTAIN cluster must touch LAND")
        remaining.difference_update(cluster)


def _starting_regions(land: NDArray[np.bool_], start: Cell | None) -> tuple[Cell, Cell]:
    size = len(land)
    squares = land[:-1, :-1] & land[1:, :-1] & land[:-1, 1:] & land[1:, 1:]
    if start is None:
        candidates = zip(*squares.nonzero(), strict=True)
    else:
        if (
            not isinstance(start, tuple) or len(start) != 2
            or not all(_valid_index(index, size - 1) for index in start)
        ):
            raise MapValidationError("The starting anchor must index a 2 by 2 square")
        candidates = iter((start,))
    for r, c in candidates:
        row, column = int(r), int(c)
        opposite = size - 2 - row, size - 2 - column
        disjoint = abs(row - opposite[0]) >= 2 or abs(column - opposite[1]) >= 2
        if squares[row, column] and squares[opposite] and disjoint:
            return (row, column), opposite
    raise MapValidationError("Map requires two non-overlapping rotated 2 by 2 LAND starts")


def _validate_layout(grid: NDArray[np.uint8], start: Cell | None) -> tuple[Cell, Cell]:
    if not np.array_equal(grid, grid[::-1, ::-1]):
        raise MapValidationError("Terrain must have 180-degree rotational symmetry")
    land = grid == Terrain.LAND
    water = grid == Terrain.WATER
    _check_connected(land, "LAND")
    _check_connected(water, "WATER")
    if not all(edge.any() for edge in (water[0], water[-1], water[:, 0], water[:, -1])):
        raise MapValidationError("WATER must reach all four edges")
    _check_mountains(grid == Terrain.MOUNTAIN, land)
    return _starting_regions(land, start)
