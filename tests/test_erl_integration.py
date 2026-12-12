import json
from dataclasses import asdict, replace

import pytest

torch = pytest.importorskip("torch")

from gmcs.erl.benchmark import CueDuel, references  # noqa: E402
from gmcs.erl.checkpoint import restore  # noqa: E402
from gmcs.erl.config import Settings  # noqa: E402
from gmcs.erl.experiment import run  # noqa: E402
from gmcs.erl.fitness import evaluate  # noqa: E402
from gmcs.erl.opponents import Stream, fixed_pool, schedule, training_pool  # noqa: E402
from gmcs.erl.trainer import advance, start  # noqa: E402
from gmcs.training import Observation  # noqa: E402

SMALL = Settings(
    generations=3, population_size=3, elite_count=1, gradient_candidates=1,
    epochs=2, rollout_episodes=2, fitness_episodes=3, validation_episodes=2, test_episodes=4,
)


def fingerprints(population):
    return [(member.version, member.model.fingerprint()) for member in population]


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def test_resume_matches_full_run_including_history_plans_and_metrics(tmp_path):
    task = CueDuel()
    config = tmp_path / "params.yaml"
    config.write_text(json.dumps(asdict(SMALL)), encoding="utf-8")
    full, partial = tmp_path / "full", tmp_path / "partial"
    expected = run(config, full, task, references())
    first = run(config, partial, task, references(), until=1)
    assert first.generation == 1
    assert "test" not in read(partial / "generation-1.json")
    assert (partial / "config.yaml").read_bytes() == config.read_bytes()
    assert (partial / "source.zip").is_file()
    (partial / "generation-2.json").write_text("interrupted", encoding="utf-8")
    actual = run(config, partial, task, references(), resume=True)
    assert fingerprints(actual.population) == fingerprints(expected.population)
    assert fingerprints(actual.history) == fingerprints(expected.history)
    assert first.elapsed < actual.elapsed
    for i in range(1, 4):
        left, right = (read(root / f"generation-{i}.json") for root in (full, partial))
        for key in ("elapsed", "seconds"):
            assert left.pop(key) > 0 and right.pop(key) > 0
        assert left == right
        assert ("test" in left) == (i == 3)
        assert left["budget"] == {
            "episodes": 13 + 4 * (i == 3), "steps": 104 + 32 * (i == 3), "optimizer_steps": 2,
        }
    with pytest.raises(ValueError, match="different"):
        run(config, partial, task, {"other": references()["uniform"]}, resume=True)
    config.write_text("version: 1\nseed: 43", encoding="utf-8")
    with pytest.raises(ValueError, match="different"):
        run(config, partial, task, references(), resume=True)


def test_checkpoint_rejects_mismatched_weights(tmp_path):
    config = tmp_path / "config.yaml"
    config.write_text(json.dumps(asdict(SMALL)), encoding="utf-8")
    output = tmp_path / "run"
    run(config, output, CueDuel(), references(), until=1)
    path = output / "generation-1.pt"
    data = torch.load(path, weights_only=True)
    data["population"][0]["weights"]["actor.bias"].add_(1)
    torch.save(data, path)
    with pytest.raises(ValueError, match="fingerprint"):
        restore(path, data["protocol"], SMALL, CueDuel())


def test_paired_self_play_and_evaluation_ignore_order():
    task = CueDuel()
    population = start(task, SMALL).population
    fixed = fixed_pool(references())
    history = population[:1]
    pool = training_pool(fixed, population, history)
    reversed_pool = training_pool(fixed, population[::-1], history)
    trials = schedule(SMALL, pool, Stream.FITNESS, 3, 32)
    assert trials == schedule(SMALL, reversed_pool, Stream.FITNESS, 3, 32)
    assert {t.opponent.split("/")[0] for t in trials} == {"history", "current", "fixed"}
    before = fingerprints(population)
    assert evaluate(task, population, "train", trials, pool, 1) == evaluate(
        task, population[::-1], "train", trials, reversed_pool, 2,
    )
    assert before == fingerprints(population)


def test_holdouts_and_gradient_batches_are_isolated():
    task = CueDuel()
    fixed = fixed_pool(references())
    state = start(task, SMALL)
    seeds = set()
    validation = None
    for generation in range(1, 4):
        original = fingerprints(state.population + state.history)
        successor, metrics = advance(SMALL, task, fixed, state)
        assert fingerprints(state.population + state.history) == original
        if generation > 1:
            assert original[0] in fingerprints(successor.population)
        assert len(metrics["updates"]) == 1
        assert metrics["updates"][0]["version"] in metrics["fitness"]
        for phase, trials in metrics["trials"].items():
            if phase in ("validation", "test"):
                assert all(t["opponent"].startswith("fixed/") for t in trials)
            if phase == "validation" and generation > 1:
                assert trials == validation
                continue
            if phase == "validation":
                validation = trials
            for trial in trials:
                assert trial["seed"] not in seeds
                seeds.add(trial["seed"])
        state = successor


def test_ablations_disable_gradient_evolution_and_self_play_independently():
    task = CueDuel()
    fixed = fixed_pool(references())
    settings = replace(
        SMALL, evolution=False, gradient_candidates=0, current_weight=0, history_weight=0,
        history_size=0,
    )
    state = start(task, settings)
    initial = sorted(fingerprints(state.population))
    for _ in range(2):
        state, metrics = advance(settings, task, fixed, state)
        assert sorted(fingerprints(state.population)) == initial
        assert state.history == ()
        assert metrics["updates"] == metrics["trials"]["rollout"] == []
        assert all(t["opponent"].startswith("fixed/") for t in metrics["trials"]["fitness"])
    evolved, _ = advance(replace(settings, evolution=True), task, fixed, state)
    assert sum(c.version.startswith("gen-") for c in evolved.population) == 2
    learned, _ = advance(replace(settings, gradient_candidates=1), task, fixed, state)
    assert sum(c.version.startswith("ppo-") for c in learned.population) == 1


def test_integrated_run_learns_to_copy_the_cue():
    task = CueDuel()
    settings = Settings(generations=5, test_episodes=32)
    state = start(task, settings)

    def accuracy(model):
        with torch.no_grad():
            logits, _ = model(torch.eye(2), torch.ones((2, 2), dtype=torch.bool))
            return float(logits.softmax(dim=1).diag().mean())

    best_initial = max(accuracy(item.model) for item in state.population)
    for _ in range(settings.generations):
        state, report = advance(settings, task, fixed_pool(references()), state)
    final = accuracy(state.population[0].model)
    assert final > max(0.85, best_initial + 0.1)
    assert report["test"]["mean"] > 0.25


def test_custom_task_keeps_reward_fitness_and_held_out_data_separate():
    class Episode:
        done = False

        def __init__(self, split):
            self.fitness = {"train": -1, "validation": 2, "test": 3}[split]

        def observe(self, player):
            return Observation((float(player),), (False, True, False))

        def step(self, candidate, opponent):
            assert candidate == opponent == 1
            self.done = True
            return 7.0

    class Probe:
        name, inputs, actions = "probe-v1", 1, 3

        def make(self, split, seed):
            return Episode(split)

    task = Probe()
    fixed = fixed_pool({"middle": lambda observation, rng: 1})
    settings = replace(SMALL, generations=1)
    _, report = advance(settings, task, fixed, start(task, settings))
    assert report["updates"][0]["mean_return"] == 7
    assert report["fitness"][report["champion"]]["mean"] == -1
    assert report["validation"]["mean"] == 2
    assert report["test"]["mean"] == 3
    assert report["budget"]["steps"] == report["budget"]["episodes"] == 17


def test_device_override_and_checkpoint_round_trip(tmp_path):
    task = CueDuel()
    config = tmp_path / "input.yaml"
    config.write_text(json.dumps(asdict(SMALL)), encoding="utf-8")
    output = tmp_path / "cuda"
    if not torch.cuda.is_available():
        with pytest.raises(ValueError, match="CUDA unavailable"):
            run(config, output, task, references(), device="cuda")
        assert not output.exists()
        return
    trained = run(config, output, task, references(), device="cuda", until=2)
    loaded = run(config, output, task, references(), device="cuda", until=2, resume=True)
    assert next(loaded.population[0].model.parameters()).is_cuda
    assert fingerprints(trained.population) == fingerprints(loaded.population)
