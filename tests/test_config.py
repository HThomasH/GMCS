from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest
import yaml

from gmcs.config import Mode, load_config, load_map

EXAMPLE = Path(__file__).resolve().parents[1] / "configs" / "example.yaml"


def test_example_and_immutability():
    config = load_config(EXAMPLE)
    assert (config.game.rows, config.game.columns) == (8, 8)
    assert (config.experiment.seed, config.experiment.replicates) == (42, 2)
    assert config.experiment.modes == tuple(Mode)
    with pytest.raises(FrozenInstanceError):
        config.game.rows = 3
    with pytest.raises(FrozenInstanceError):
        config.experiment.seed = 3


def test_seed_boundaries(tmp_path):
    data = yaml.safe_load(EXAMPLE.read_text(encoding="utf-8"))
    for seed in (0, 2**64 - 1):
        data["experiment"]["seed"] = seed
        path = tmp_path / "config.yaml"
        path.write_text(yaml.safe_dump(data), encoding="utf-8")
        assert load_config(path).experiment.seed == seed


@pytest.mark.parametrize(
    ("section", "key", "value"),
    [
        (None, "version", True),
        (None, "version", 2),
        ("game", "rows", 0),
        ("game", "rows", True),
        ("game", "columns", -1),
        ("game", "columns", 1.5),
        ("experiment", "seed", -1),
        ("experiment", "seed", 2**64),
        ("experiment", "seed", False),
        ("experiment", "replicates", 0),
        ("experiment", "replicates", "2"),
        ("experiment", "modes", []),
        ("experiment", "modes", "centralized"),
        ("experiment", "modes", ["unknown"]),
        ("experiment", "modes", ["decentralized", "hierarchical"]),
        ("experiment", "modes", ["centralized", "centralized"]),
        ("experiment", "modes", [True]),
    ],
)
def test_invalid_values(tmp_path, section, key, value):
    data = yaml.safe_load(EXAMPLE.read_text(encoding="utf-8"))
    (data if section is None else data[section])[key] = value
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    with pytest.raises(ValueError):
        load_config(path)


@pytest.mark.parametrize(
    "content",
    [
        "version: 1\nversion: 1\n",
        "version: 1\ngame: {rows: 1, rows: 2, columns: 3}\nexperiment: {}\n",
        "version: 1\ngame: {}\nexperiment: {}\n",
        "version: 1\ngame: {}\nexperiment: {}\nextra: 1\n",
        "!!python/object/apply:os.system ['echo unsafe']",
        "[unterminated",
        "null",
    ],
)
def test_rejects_malformed_or_invalid_documents(tmp_path, content):
    path = tmp_path / "config.yaml"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(ValueError):
        load_config(path)


def test_duplicate_keys_cannot_silently_change_a_valid_plan(tmp_path):
    source = EXAMPLE.read_text(encoding="utf-8").replace("seed: 42", "seed: 42\n  seed: 43")
    path = tmp_path / "duplicate.yaml"
    path.write_text(source, encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate configuration key"):
        load_config(path)


@pytest.mark.parametrize("units, size", ((16, 45), (32, 64), (64, 90)))
def test_mountain_chains_and_inlets_shape_the_maps_for_larger_teams(units, size):
    terrain = load_map(EXAMPLE.with_name(f"front_{units}.yaml"))
    small = load_map(EXAMPLE.with_name("les_trois_passes.yaml"))
    assert terrain.size == size
    mountains, land = [[(t.cells == kind).mean() for t in (terrain, small)] for kind in (2, 0)]
    assert mountains[0] > 1.3 * mountains[1] and land[0] < land[1]
