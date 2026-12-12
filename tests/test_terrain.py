import numpy as np
import pytest

from gmcs.terrain import MapValidationError, Passage, Terrain, TerrainMap

EXAMPLE = """\
~~~~~~~~
~......~
~......~
~..^^..~
~..^^..~
~......~
~......~
~~~~~~~~
"""


def test_handcrafted_map_and_passage():
    terrain = TerrainMap.from_ascii(EXAMPLE)
    assert terrain.size == 8
    assert terrain.cells.dtype == np.uint8
    assert terrain.starts == ((1, 1), (5, 5))
    for cell, kind, ground, water in (
        ((1, 1), Terrain.LAND, True, False),
        ((0, 0), Terrain.WATER, False, True),
        ((3, 3), Terrain.MOUNTAIN, False, False),
    ):
        assert terrain.terrain_at(cell) is kind
        assert terrain.is_passable(cell, Passage.GROUND) is ground
        assert terrain.is_passable(cell, Passage.WATER) is water
    assert TerrainMap.from_ascii(EXAMPLE.splitlines(), start=(1, 2)).starts == ((1, 2), (5, 4))


@pytest.mark.parametrize("cell", [(-1, 0), (0, 8), (True, 1), (1.5, 1)])
def test_passage_rejects_out_of_bounds_and_non_integer_cells(cell):
    with pytest.raises(IndexError):
        TerrainMap.from_ascii(EXAMPLE).is_passable(cell, Passage.GROUND)


def test_grid_is_an_immutable_snapshot():
    source = TerrainMap.from_ascii(EXAMPLE).cells.copy()
    terrain = TerrainMap(source)
    source[1, 1] = Terrain.WATER
    with pytest.raises(ValueError):
        terrain.cells.setflags(write=True)
    assert terrain.terrain_at((1, 1)) is Terrain.LAND


@pytest.mark.parametrize(
    ("source", "message"),
    [
        ("~~~~\n~.~", "square"),
        (EXAMPLE.replace("^", "X", 1), "Unknown terrain symbol"),
        (EXAMPLE.replace(".", "~", 1), "rotational symmetry"),
        ("....\n.~~.\n.~~.\n....", "reach all four edges"),
        ("~~~~~~\n~~~~~~\n~~..~~\n~~..~~\n~~~~~~\n~~~~~~", "LAND starts"),
    ],
)
def test_rejects_invalid_handcrafted_maps(source, message):
    with pytest.raises(MapValidationError, match=message):
        TerrainMap.from_ascii(source)


@pytest.mark.parametrize("value", [3, 256, -1, 1.5, True])
def test_rejects_unknown_numeric_terrain(value):
    grid = TerrainMap.from_ascii(EXAMPLE).cells.tolist()
    grid[0][0] = value
    with pytest.raises(MapValidationError, match="Every cell"):
        TerrainMap(grid)


@pytest.mark.parametrize(
    ("replacements", "message"),
    [
        ([(1, 1, Terrain.LAND), (1, 2, Terrain.WATER), (2, 1, Terrain.WATER)], "LAND"),
        ([(2, 2, Terrain.WATER)], "WATER"),
        ([(2, 2, Terrain.MOUNTAIN)], "MOUNTAIN clusters"),
    ],
)
def test_rejects_invalid_regions_even_when_symmetric(replacements, message):
    cells = TerrainMap.from_ascii(EXAMPLE).cells.copy()
    for row, column, kind in replacements:
        cells[row, column] = cells[7 - row, 7 - column] = kind
    with pytest.raises(MapValidationError, match=message):
        TerrainMap(cells)


def test_rejects_a_start_that_overlaps_mountains():
    with pytest.raises(MapValidationError, match="LAND starts"):
        TerrainMap.from_ascii(EXAMPLE, start=(2, 2))


def test_handcrafted_map_can_have_separate_coherent_mountain_clusters():
    cells = TerrainMap.from_ascii(EXAMPLE).cells.copy()
    cells[3:5, 3:5] = Terrain.LAND
    cells[2, 2:4] = cells[5, 4:6] = Terrain.MOUNTAIN
    assert TerrainMap(cells).terrain_at((5, 4)) is Terrain.MOUNTAIN


def test_rejects_mountain_clusters_isolated_from_land():
    rows = ["~" * 12 for _ in range(12)]
    rows[4:8] = ["~~~......~~~"] * 4
    rows[1], rows[10] = "~^^~~~~~~~~~", "~~~~~~~~~^^~"
    with pytest.raises(MapValidationError, match="MOUNTAIN cluster must touch LAND"):
        TerrainMap.from_ascii(rows)
