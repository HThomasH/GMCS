"""Exact opt-in opponent scheduling without changing default or held-out protocols."""

from collections import Counter
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

pytest.importorskip("torch")

from gmcs.erl.checkpoint import State  # noqa: E402
from gmcs.erl.config import Settings  # noqa: E402
from gmcs.erl.opponents import Stream, derive, held_out, schedule  # noqa: E402
from gmcs.erl.population import Candidate  # noqa: E402
from gmcs.erl.trainer import generation_step  # noqa: E402
from gmcs.individual import experiment, training  # noqa: E402
from gmcs.individual.opponents import rule_mix_v1  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "individual_fixed.yaml"


def pool(history=True):
    names = ["fixed/rule", "fixed/random", "fixed/stationary", "current/z", "current/a"]
    if history:
        names += ["history/z", "history/a"]
    return {name: lambda *_: None for name in names}


@pytest.mark.parametrize("stream", [Stream.ROLLOUT, Stream.FITNESS])
@pytest.mark.parametrize("history", [False, True])
def test_exact_mix_and_seeds_are_order_independent(stream, history):
    settings = Settings()
    opponents = pool(history)
    for generation in (1, 2, 8):
        trials = rule_mix_v1(settings, opponents, stream, generation, 4)
        assert trials == rule_mix_v1(settings, dict(reversed(list(opponents.items()))),
                                     stream, generation, 4)
        counts = Counter(t.opponent.split("/")[0] for t in trials)
        assert counts == {"fixed": 2, "current": 1 if history else 2,
                          **({"history": 1} if history else {})}
        assert [t.opponent for t in trials[:2]] == ["fixed/rule", "fixed/rule"]
        assert len({t.seed for t in trials}) == 4
        assert [t.seed for t in trials] == [
            derive(settings.seed, stream, generation, i + 1) for i in range(4)
        ]
        other = Stream.FITNESS if stream == Stream.ROLLOUT else Stream.ROLLOUT
        assert not {t.seed for t in trials} & {
            t.seed for t in rule_mix_v1(settings, opponents, other, generation, 4)
        }


def test_invalid_direct_schedule_and_disabled_rollouts():
    settings = Settings()
    assert rule_mix_v1(settings, {}, Stream.ROLLOUT, 1, 0) == ()
    for stream, count, opponents in [
        (Stream.VALIDATION, 4, pool()), (Stream.TEST, 4, pool()),
        (Stream.ROLLOUT, 3, pool()),
        (Stream.ROLLOUT, 4, {"current/a": lambda: None}),
        (Stream.FITNESS, 4, {"fixed/rule": lambda: None}),
    ]:
        with pytest.raises(ValueError):
            rule_mix_v1(settings, opponents, stream, 1, count)


def config(tmp_path, *, mode="rule_mix_v1", version=2, **erl):
    source = CONFIG if version == 2 else CONFIG.parent / "individual.yaml"
    data = yaml.safe_load(source.read_text())
    for key in ("game_config", "unit_config", "training_map"):
        if key in data:
            data[key] = str(source.parent / data[key])
    data["opponent_schedule"] = mode
    data["erl"].update(rollout_episodes=4, fitness_episodes=4)
    data["erl"].update(erl)
    path = tmp_path / "experiment.yaml"
    path.write_text(yaml.safe_dump(data))
    return path


def test_v2_opt_in_and_default_v1_v2_unchanged(tmp_path):
    assert experiment.load(config(tmp_path)).opponent_schedule == "rule_mix_v1"
    for source in (CONFIG, CONFIG.parent / "individual.yaml"):
        assert experiment.load(source).opponent_schedule is None
    with pytest.raises(ValueError, match="fields"):
        experiment.load(config(tmp_path, version=1))


@pytest.mark.parametrize("mode", [None, "weighted", "rule_mix_v2", 1, False, []])
def test_invalid_explicit_modes_rejected(tmp_path, mode):
    with pytest.raises(ValueError, match="opponent_schedule"):
        experiment.load(config(tmp_path, mode=mode))


@pytest.mark.parametrize("options", [
    {"rollout_episodes": 3}, {"fitness_episodes": 5}, {"history_size": 0},
    {"fixed_weight": 1}, {"history_weight": 1}, {"current_weight": 1},
])
def test_incompatible_budgets_and_explicit_family_weights_rejected(tmp_path, options):
    with pytest.raises(ValueError):
        experiment.load(config(tmp_path, **options))


def test_generation_injection_changes_only_training_schedules():
    settings = Settings(generations=1, population_size=2, elite_count=1,
                        gradient_candidates=1, rollout_episodes=4, fitness_episodes=4,
                        validation_episodes=3, test_episodes=3)
    model = SimpleNamespace(fingerprint=lambda: "fingerprint")
    state = State(0, (Candidate("a", model), Candidate("z", model)))
    fixed = {name: callback for name, callback in pool().items() if name.startswith("fixed/")}

    def learn(source, version, trials, opponents):
        return Candidate(version, source.model), {
            "episodes": len(trials) * 2, "steps": len(trials) * 2, "optimizer_steps": 1,
        }

    def score(candidates, split, trials, opponents, workers):
        return {candidate.version: {"mean": 0.0, "episodes": len(trials) * 2,
                                    "steps": len(trials) * 2} for candidate in candidates}

    args = dict(learn=learn, score=score, bind=lambda _: lambda: None)
    _, default = generation_step(settings, fixed, state, **args)
    _, explicit_default = generation_step(settings, fixed, state, **args, schedule_fn=schedule)
    _, exact = generation_step(settings, fixed, state, **args, schedule_fn=rule_mix_v1)
    assert default["trials"] == explicit_default["trials"]
    for phase in ("rollout", "fitness"):
        names = [t["opponent"] for t in exact["trials"][phase]]
        assert names.count("fixed/rule") == 2
        assert sum(name.startswith("current/") for name in names) == 2
    for phase, stream in (("validation", Stream.VALIDATION), ("test", Stream.TEST)):
        assert exact["trials"][phase] == default["trials"][phase]
        assert [trial["opponent"] for trial in exact["trials"][phase]] == [
            trial.opponent for trial in held_out(settings.seed, fixed, stream, 3)
        ]
    # Once history exists, its slot is used without changing either paired budget.
    _, later = generation_step(settings, fixed, replace(state, history=(state.population[0],)),
                               **args, schedule_fn=rule_mix_v1)
    assert sum(t["opponent"].startswith("history/")
               for t in later["trials"]["fitness"]) == 1
    assert exact["budget"]["episodes"] == 36


def test_individual_advance_dispatches_opt_in_only(monkeypatch):
    captured = []
    monkeypatch.setattr(training, "generation_step", lambda *a, **k: captured.append(k))
    training.advance(None, None, None, None)
    training.advance(None, None, None, None, opponent_schedule="rule_mix_v1")
    assert captured[0]["schedule_fn"] is schedule
    assert captured[1]["schedule_fn"] is rule_mix_v1


def test_active_schedule_is_recorded_in_resume_metadata(tmp_path, monkeypatch):
    captured = []

    class Captured(Exception):
        pass

    def capture(*args, **kwargs):
        captured.append(kwargs)
        raise Captured

    monkeypatch.setattr(experiment, "run_loop", capture)
    with pytest.raises(Captured):
        experiment.run(config(tmp_path), tmp_path / "never-created")
    assert captured[-1]["metadata"]["opponent_schedule"] == "rule_mix_v1"
    assert captured[-1]["step"].keywords["opponent_schedule"] == "rule_mix_v1"
    with pytest.raises(Captured):
        experiment.run(CONFIG, tmp_path / "also-never-created")
    assert "opponent_schedule" not in captured[-1]["metadata"]
