"""Checks for predeclared equal-budget matchup setups."""

import pytest

from gmcs.config import load_unit_setup
from gmcs.terrain import TerrainMap
from gmcs.yaml_io import load_yaml
from scripts.revision10_matchups import CASES, CONFIG, run_case


@pytest.mark.parametrize("name", CASES)
@pytest.mark.parametrize("mirror", [False, True])
@pytest.mark.parametrize("swap", [0, 1])
def test_matchup_initial_state_and_seats(name, mirror, swap):
    config = load_yaml(CONFIG)
    config["max_steps"] = 1
    map_data = load_yaml(CONFIG.parent / config["map"])
    terrain = TerrainMap.from_ascii(map_data["rows"], start=tuple(map_data["start"]))
    specs, _ = load_unit_setup(CONFIG.parent / config["units"])
    result = run_case(terrain, specs, config, name, mirror, swap, 42)
    assert result["initial_values"][0] == result["initial_values"][1] > 0
    assert result["hypothesized_team"] == swap
    assert result["ticks"] == 1
