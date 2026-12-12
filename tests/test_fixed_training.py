"""Conformance of the approved fixed training map and versioned Stage 12 protocol."""

import json
from collections import Counter
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

pytest.importorskip("torch")

from gmcs.erl.collection import Trial  # noqa: E402
from gmcs.individual import matches  # noqa: E402
from gmcs.individual.experiment import load, run  # noqa: E402
from gmcs.individual.training import initial  # noqa: E402
from gmcs.terrain import Terrain  # noqa: E402
from gmcs.units import UnitType  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "individual_fixed.yaml"
MAP = CONFIG.parent / "les_trois_passes.yaml"
APPROVED_SHA256 = "53c0b282e592b60d2b5284c4ba2252806c69e443d9760f07d9bfcd153ace37e3"


@pytest.fixture
def experiment():
    return load(CONFIG)


def write_config(tmp_path, *, map_data=None):
    data = yaml.safe_load(CONFIG.read_text())
    for key in ("game_config", "unit_config", "training_map"):
        data[key] = str(CONFIG.parent / data[key])
    if map_data is not None:
        map_path = tmp_path / "terrain.yaml"
        map_path.write_text(yaml.safe_dump(map_data))
        data["training_map"] = str(map_path)
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump(data))
    return config, data


def test_approved_map_identity_anchors_and_match_settings(experiment):
    terrain = experiment.scenario.training_map
    assert sha256(terrain.cells.tobytes()).hexdigest() == APPROVED_SHA256
    assert terrain.size == 32
    assert terrain.starts == ((25, 15), (5, 15))
    assert Counter(terrain.cells.flat) == {Terrain.LAND: 428, Terrain.WATER: 536,
                                         Terrain.MOUNTAIN: 60}
    assert not terrain.cells.flags.writeable
    assert np.array_equal(terrain.cells, terrain.cells[::-1, ::-1])
    assert experiment.scenario.config.game.time_step == 0.5
    assert experiment.settings.seed == 42
    assert experiment.scenario.max_steps == 120
    assert experiment.scenario.max_steps * experiment.scenario.config.game.time_step == 60
    assert experiment.scenario.composition == {UnitType.TANK: 4, UnitType.SHIP: 2,
                                              UnitType.DRONE: 2}
    assert experiment.architecture.capacity == 8
    historical = load(CONFIG.parent / "individual.yaml")
    assert experiment.scenario.specs == historical.scenario.specs
    assert experiment.inputs["units.yaml"] == CONFIG.parent / "units_fixed.yaml"
    state = experiment.scenario.initial(42)
    assert len(state.units) == 16
    assert Counter((unit.team_id, unit.unit_type) for unit in state.units) == {
        (team, kind): count
        for team in (0, 1)
        for kind, count in experiment.scenario.composition.items()
    }
    assert experiment.inputs["training_map.yaml"] == MAP


def test_train_fitness_and_rollouts_use_fixed_terrain_without_generation(
    experiment, monkeypatch,
):
    def forbidden(*_):
        pytest.fail("Fixed training must not invoke procedural generation")

    monkeypatch.setattr(matches, "generate_map", forbidden)
    candidate = initial(experiment.settings, experiment.architecture).population[0]
    scenario = replace(experiment.scenario, max_steps=1)
    for seed in (0, 42, 2**64 - 1):
        terrain, map_seed, digest = scenario.terrain_for(seed, "train")
        assert terrain is scenario.training_map
        assert map_seed is None
        assert digest == APPROVED_SHA256
    assert scenario.initial(42).terrain == scenario.training_map
    for training in (False, True):
        result = matches.play(scenario, candidate, "train", Trial(42, "stationary"),
                              matches.references()["stationary"], 0, training=training)
        assert result.layout == APPROVED_SHA256
        assert result.map_seed is None
        assert bool(result.trajectories) is training


def test_held_out_layouts_are_procedural_disjoint_and_reproducible(experiment):
    seen = {APPROVED_SHA256}
    for split, bucket in (("validation", 3), ("test", 4)):
        layouts = set()
        for seed in range(5):
            terrain, map_seed, digest = experiment.scenario.terrain_for(seed, split)
            assert terrain.size == 32
            assert type(map_seed) is int
            assert int(digest, 16) % 5 == bucket
            assert experiment.scenario.terrain_for(seed, split) == (terrain, map_seed, digest)
            layouts.add(digest)
        assert not layouts & seen
        seen.update(layouts)


@pytest.mark.parametrize("split,bucket", [("validation", "3"), ("test", "4")])
def test_explicit_fixed_layout_exclusion_even_if_hash_bucket_matches(
    experiment, monkeypatch, split, bucket,
):
    monkeypatch.setattr(matches, "generate_map", lambda *_: experiment.scenario.training_map)
    monkeypatch.setattr(matches, "sha256", lambda *_: SimpleNamespace(hexdigest=lambda: bucket))
    with pytest.raises(ValueError, match="128 attempts"):
        experiment.scenario.terrain_for(42, split)


@pytest.mark.parametrize("key,value", [
    ("version", True), ("version", 2), ("version", "1"),
    ("start", [True, 15]), ("start", [25.0, 15]), ("start", [25]),
    ("start", [32, 15]), ("start", [0, 0]), ("start", "25,15"),
    ("rows", "~" * 32), ("rows", ["~" * 32] * 31),
    ("rows", [False] * 32), ("rows", ["?" * 32] * 32),
    ("rows", ["~" * 31] * 32), ("unexpected", 1),
])
def test_strict_map_schema_and_terrain(tmp_path, key, value):
    data = yaml.safe_load(MAP.read_text())
    data[key] = value
    config, _ = write_config(tmp_path, map_data=data)
    with pytest.raises(ValueError):
        load(config)


@pytest.mark.parametrize("change", ["asymmetry", "missing", "duplicate", "wrong_size"])
def test_invalid_map_layout_and_version_two_inputs(tmp_path, change):
    data = yaml.safe_load(MAP.read_text())
    if change == "asymmetry":
        data["rows"][5] = data["rows"][5].replace(".", "^", 1)
    elif change == "missing":
        del data["start"]
    config, content = write_config(tmp_path, map_data=data)
    if change == "duplicate":
        with Path(content["training_map"]).open("a") as file:
            file.write("version: 1\n")
    elif change == "wrong_size":
        content["game_config"] = str(CONFIG.parent / "individual_game.yaml")
        config.write_text(yaml.safe_dump(content))
    with pytest.raises(ValueError):
        load(config)


@pytest.mark.parametrize("value", [None, "", 42, False])
def test_training_map_path_is_required_string(tmp_path, value):
    config, data = write_config(tmp_path)
    data["training_map"] = value
    config.write_text(yaml.safe_dump(data))
    with pytest.raises(ValueError, match="training_map"):
        load(config)


def test_v1_remains_procedural_and_rejects_v2_fields(tmp_path):
    original = CONFIG.parent / "individual.yaml"
    experiment = load(original)
    assert experiment.version == 1
    assert experiment.scenario.training_map is None
    assert experiment.scenario.config.game.rows == 10
    assert experiment.scenario.max_steps == 40
    assert experiment.scenario.composition == {
        UnitType.TANK: 2, UnitType.SHIP: 1, UnitType.DRONE: 1,
    }
    assert experiment.architecture.capacity == 4
    assert set(experiment.inputs) == {"config.yaml", "game.yaml", "units.yaml"}
    for split, bucket in (("train", {0, 1, 2}), ("validation", {3}), ("test", {4})):
        _, seed, digest = experiment.scenario.terrain_for(42, split)
        assert type(seed) is int
        assert int(digest, 16) % 5 in bucket
    config, data = write_config(tmp_path)
    data["version"] = 1
    config.write_text(yaml.safe_dump(data))
    with pytest.raises(ValueError, match="fields"):
        load(config)


def test_fixed_smoke_resume_archives_and_fingerprints(tmp_path):
    config, data = write_config(tmp_path)
    # This is a tiny mechanics check, not an approved training budget.
    data["max_steps"] = 1
    data["erl"].update(generations=2, population_size=2, rollout_episodes=1,
                        fitness_episodes=1, validation_episodes=1, test_episodes=1, epochs=1)
    config.write_text(yaml.safe_dump(data))
    output = tmp_path / "paused"
    run(config, output, until=1)
    protocol = json.loads((output / "manifest.json").read_text())["protocol"]
    assert protocol["task"] == "gmcs-individual-v2"
    assert protocol["training_map"]["sha256"] == APPROVED_SHA256
    assert protocol["training_map"]["generation_seed"] is None
    assert protocol["training_map"]["starts"] == [[25, 15], [5, 15]]
    assert (output / "training_map.yaml").read_bytes() == MAP.read_bytes()
    approved_units = CONFIG.parent / "units_fixed.yaml"
    assert (output / "units.yaml").read_bytes() == approved_units.read_bytes()
    assert protocol["inputs_sha256"]["units.yaml"] == sha256(
        approved_units.read_bytes()
    ).hexdigest()
    assert protocol["inputs_sha256"]["training_map.yaml"] == sha256(MAP.read_bytes()).hexdigest()
    report = json.loads((output / "generation-1.json").read_text())
    for measurements in [*report["updates"], *report["fitness"].values()]:
        assert measurements["maps"] == [{"seed": None, "sha256": APPROVED_SHA256}]
    assert report["validation"]["maps"][0]["sha256"] != APPROVED_SHA256
    actual = run(config, output, resume=True)
    expected = run(config, tmp_path / "full")
    assert [p.model.fingerprint() for p in actual.population] == [
        p.model.fingerprint() for p in expected.population
    ]
    # Even a byte-only YAML change must invalidate a checkpoint's archived inputs.
    local_map = tmp_path / "changed-map.yaml"
    local_map.write_bytes(MAP.read_bytes() + b"\n# Changed input\n")
    data["training_map"] = str(local_map)
    config.write_text(yaml.safe_dump(data))
    with pytest.raises(ValueError, match="Cannot resume"):
        run(config, output, resume=True)
