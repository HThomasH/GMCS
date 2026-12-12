from pathlib import Path

import numpy as np
import pytest

from gmcs.config import load_config
from gmcs.experiments import plan_trials
from gmcs.terrain import MapValidationError, Terrain
from gmcs.terrain_generation import TerrainSettings, generate_map

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "terrain.yaml"


def reachable(mask):
    unseen = set(zip(*mask.nonzero(), strict=True))
    frontier = [unseen.pop()]
    while frontier:
        row, column = frontier.pop()
        for cell in ((row - 1, column), (row + 1, column), (row, column - 1), (row, column + 1)):
            if cell in unseen:
                unseen.remove(cell)
                frontier.append(cell)
    return not unseen


@pytest.mark.parametrize("seed", [0, 42, 2**64 - 1])
@pytest.mark.parametrize("size", [8, 33, 64])
def test_procedural_topology(seed, size):
    terrain = generate_map(seed, TerrainSettings(size=size))
    cells = terrain.cells
    assert cells.shape == (size, size)
    np.testing.assert_array_equal(cells, cells[::-1, ::-1])
    assert reachable(cells == Terrain.LAND)
    water = cells == Terrain.WATER
    assert reachable(water)
    assert water[0].all() and water[-1].all() and water[:, 0].all() and water[:, -1].all()
    assert reachable(cells == Terrain.MOUNTAIN)
    first, second = terrain.starts
    assert second == tuple(size - 2 - index for index in first)
    starts = [
        {(r, c) for r in range(row, row + 2) for c in range(column, column + 2)}
        for row, column in terrain.starts
    ]
    assert starts[0].isdisjoint(starts[1])
    assert all(cells[cell] == Terrain.LAND for regions in starts for cell in regions)


def test_seeded_generation_replays_and_produces_variety():
    first = generate_map(42)
    assert first.size == 64
    generate_map(43)
    assert generate_map(42) == first
    assert generate_map(43) != first


@pytest.mark.parametrize(
    ("island_fraction", "mountain_fraction"), [(0.42, 0), (0.55, 0.16), (0.71, 0.30)]
)
def test_terrain_proportions_follow_settings(island_fraction, mountain_fraction):
    cells = generate_map(42, TerrainSettings(64, island_fraction, mountain_fraction)).cells
    island = np.count_nonzero(cells != Terrain.WATER)
    mountains = np.count_nonzero(cells == Terrain.MOUNTAIN)
    assert abs(island - island_fraction * cells.size) <= 1
    assert abs(mountains - mountain_fraction * island) <= 1


@pytest.mark.parametrize(
    "kwargs",
    [
        {"size": 7}, {"size": True}, {"island_fraction": 0}, {"island_fraction": 1},
        {"island_fraction": float("nan")}, {"mountain_fraction": True},
        {"mountain_fraction": -0.1}, {"mountain_fraction": 1},
    ],
)
def test_invalid_settings_rejected(kwargs):
    with pytest.raises(MapValidationError):
        TerrainSettings(**kwargs)


@pytest.mark.parametrize("seed", [-1, 2**64, True, 1.0])
def test_invalid_seed_rejected(seed):
    with pytest.raises(MapValidationError, match="seed"):
        generate_map(seed)


@pytest.mark.parametrize("settings", [TerrainSettings(8, 0.99), TerrainSettings(8, 0.01)])
def test_impossible_areas_rejected(settings):
    with pytest.raises(MapValidationError, match="cannot fit"):
        generate_map(42, settings)


def test_yaml_and_paired_trial_seed_generate_the_same_map():
    config = load_config(CONFIG)
    assert config.game.terrain == TerrainSettings()
    assert config.game.rows == config.game.columns == 64
    scenarios = [trial.scenario_seed for trial in plan_trials(config) if trial.replicate == 0]
    maps = [generate_map(seed, config.game.terrain) for seed in scenarios]
    assert len(maps) == 3 and all(terrain == maps[0] for terrain in maps)


def test_yaml_rejects_invalid_terrain_settings(tmp_path):
    path = tmp_path / "invalid.yaml"
    path.write_text(CONFIG.read_text(encoding="utf-8").replace("size: 64", "size: 4"), "utf-8")
    with pytest.raises(MapValidationError, match="size"):
        load_config(path)
