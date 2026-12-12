import json
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

from gmcs.actions import Action
from gmcs.config import Mode
from gmcs.engine import GameEngine
from gmcs.runner import run_experiment
from gmcs.state_io import state_from_dict, state_to_dict

ROOT = Path(__file__).resolve().parents[1]


def _pilot(root: Path, name: str, modes: list[str], max_steps: int = 3) -> tuple[Path, dict]:
    config = root / f"{name}.yaml"
    config.write_text(json.dumps({
        "version": 2,
        "game": {
            "size": 16, "island_fraction": 0.55, "mountain_fraction": 0.16, "time_step": 0.5,
        },
        "experiment": {"seed": 12, "replicates": 1, "modes": modes},
    }), encoding="utf-8")
    output = root / name
    run_experiment(config, ROOT / "configs" / "units.yaml", output, max_steps=max_steps)
    assert (output / "experiment.yaml").read_bytes() == config.read_bytes()
    assert (output / "units.yaml").read_bytes() == (ROOT / "configs" / "units.yaml").read_bytes()
    return output, json.loads((output / "manifest.json").read_text(encoding="utf-8"))


def _records(output: Path, episode: dict) -> tuple[dict, list[dict], dict]:
    header, *ticks = [
        json.loads(line)
        for line in (output / episode["trace"]).read_text(encoding="utf-8").splitlines()
    ]
    summary = json.loads((output / episode["summary"]).read_text(encoding="utf-8"))
    return header, ticks, summary


def test_pilot_executes_routes_swaps_sides_and_archives_replay(tmp_path):
    output, manifest = _pilot(tmp_path, "paired", list(Mode))
    assert len(manifest["episodes"]) == 6
    assert {episode["initial_state"] for episode in manifest["episodes"]} == {"scenario-0.json"}
    assert manifest["training_steps"] == 0
    assert manifest["decision_cadence_ticks"] == 1
    archive = output / manifest["source"]["archive"]
    assert sha256(archive.read_bytes()).hexdigest() == manifest["source"]["sha256"]
    with ZipFile(archive) as source:
        for relative in ("engine.py", "runner.py", "replay_viewer.html"):
            assert source.read(f"src/gmcs/{relative}") == (
                ROOT / "src" / "gmcs" / relative
            ).read_bytes()
    initial = state_from_dict(json.loads((output / "scenario-0.json").read_text(encoding="utf-8")))
    episodes = {
        (episode["mode"], episode["treatment_team"]): _records(output, episode)
        for episode in manifest["episodes"]
    }

    opponent_streams = set()
    engine_seeds = set()
    for (mode, side), (header, ticks, summary) in episodes.items():
        treatment = {str(unit.unit_id) for unit in initial.units_for_team(side)}
        opponent = sorted(
            unit.unit_id for unit in initial.units_for_team(1 - side)
        )
        opponent_streams.add(tuple(header["unit_seeds"][str(unit_id)] for unit_id in opponent))
        engine_seeds.add(header["engine_seed"])
        assert header["treatment_team"] == side
        assert header["opponent_team"] == 1 - side
        assert len(ticks) == summary["metrics"]["ticks"] == 3
        decisions = summary["decisions"]
        if mode == Mode.CENTRALIZED:
            assert set(header["assignments"]) == treatment
            assert treatment.isdisjoint(decisions["unit_calls"])
            assert decisions["controller_calls"] == 3
            assert decisions["central_tactical_evaluations"] == 3 * len(treatment)
            assert decisions["downlink_instructions"] == 0
            assert all(set(tick["central_goals"]) == treatment for tick in ticks)
        elif mode == Mode.HIERARCHICAL:
            assert set(header["assignments"]) == treatment
            assert treatment <= decisions["unit_calls"].keys()
            assert decisions["controller_calls"] == 3
            assert decisions["downlink_instructions"] == 3 * len(treatment)
            assert all(set(tick["instructions"]) == treatment for tick in ticks)
        else:
            assert not header["assignments"]
            assert treatment <= decisions["unit_calls"].keys()
            assert decisions["controller_calls"] == decisions["downlink_instructions"] == 0
        assert all(count == 3 for count in decisions["unit_calls"].values())
        assert all(tick["controller_called"] == (mode != Mode.DECENTRALIZED) for tick in ticks)
        assert ticks[-1]["tick"] == header["max_steps"]

        engine = GameEngine(
            initial, seed=header["engine_seed"], time_step=header["time_step"],
            max_steps=header["max_steps"],
        )
        for tick in ticks:
            result = engine.step({
                int(unit_id): Action(**action) for unit_id, action in tick["actions"].items()
            })
            assert result.event.outcomes == {
                int(unit_id): status for unit_id, status in tick["action_outcomes"].items()
            }
        state = json.dumps(state_to_dict(engine.state), sort_keys=True).encode()
        assert sha256(state).hexdigest() == summary["final_state_sha256"]
    assert len(opponent_streams) == len(engine_seeds) == 1
    for side in (0, 1):
        _, central, _ = episodes[Mode.CENTRALIZED, side]
        _, hierarchy, _ = episodes[Mode.HIERARCHICAL, side]
        assert [tick["actions"] for tick in central] == [tick["actions"] for tick in hierarchy]


def test_runner_reordering_and_subsetting_modes_preserves_execution(tmp_path):
    all_modes = list(Mode)
    first, first_manifest = _pilot(tmp_path, "full", all_modes, max_steps=1)
    second, second_manifest = _pilot(tmp_path, "subset", all_modes[:0:-1], max_steps=1)
    first_runs = {
        (episode["mode"], episode["treatment_team"]): _records(first, episode)
        for episode in first_manifest["episodes"]
    }
    for episode in second_manifest["episodes"]:
        key = episode["mode"], episode["treatment_team"]
        assert _records(second, episode) == first_runs[key]
