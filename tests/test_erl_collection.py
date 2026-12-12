from dataclasses import FrozenInstanceError

import numpy as np
import pytest

pytest.importorskip("torch")

from gmcs.erl.benchmark import CueDuel, references  # noqa: E402
from gmcs.erl.collection import Trial, collect  # noqa: E402
from gmcs.erl.model import ActorCritic  # noqa: E402


def test_cue_duel_keeps_views_private_and_scores_simultaneous_actions():
    task = CueDuel()
    episode = task.make("test", 11)
    repeat = task.make("test", 11)
    expected_cues = np.random.default_rng(11).integers(2, size=(8, 2))
    for candidate_cue, opponent_cue in expected_cues:
        candidate, opponent = episode.observe(0), episode.observe(1)
        assert candidate is not opponent
        assert candidate.features == (float(candidate_cue == 0), float(candidate_cue == 1))
        assert opponent.features == (float(opponent_cue == 0), float(opponent_cue == 1))
        assert candidate.mask == opponent.mask == (True, True)
        with pytest.raises(FrozenInstanceError):
            candidate.features = opponent.features
        assert episode.step(int(candidate_cue), 1 - int(opponent_cue)) == 1.0
    assert episode.done
    assert episode.fitness == 1.0
    assert not repeat.done
    assert repeat.observe(0).features[int(expected_cues[0, 0])] == 1.0


def test_training_collection_reproducible_in_parallel_and_keeps_trial_order():
    task = CueDuel()
    model = ActorCritic(task.inputs, task.actions, 4, 97)
    opponents = references()
    trials = (
        Trial(2, "uniform"),
        Trial(1, "always-zero"),
        Trial(3, "always-zero"),
        Trial(2, "uniform"),
    )
    fingerprint = model.fingerprint()
    serial = collect(task, model, "parent", "train", trials, opponents, training=True)
    parallel = collect(
        task, model, "parent", "train", trials, opponents, workers=3, training=True,
    )
    assert serial == parallel
    assert parallel[0] == parallel[-1]
    assert parallel[0].trajectory is not parallel[-1].trajectory
    assert model.fingerprint() == fingerprint
    for result in parallel:
        assert result.steps == 8
        trajectory = result.trajectory
        assert trajectory is not None
        assert (trajectory.version, trajectory.fingerprint, trajectory.split) == (
            "parent", fingerprint, "train",
        )
        assert result.fitness == sum(step.reward for step in trajectory.steps) / 8


def test_opponent_draws_cannot_advance_candidate_policy_rng():
    task = CueDuel()
    model = ActorCritic(task.inputs, task.actions, 4, 17)

    def consume_draws(observation, rng):
        rng.random(100)
        return 0

    opponents = {**references(), "consume-draws": consume_draws}
    fixed, drawing = collect(
        task, model, "parent", "train",
        (Trial(3, "always-zero"), Trial(3, "consume-draws")), opponents,
        workers=2, training=True,
    )
    assert fixed == drawing


@pytest.mark.parametrize("split", ["validation", "test"])
def test_held_out_collection_returns_fitness_without_experience(split):
    task = CueDuel()
    model = ActorCritic(task.inputs, task.actions, 4, 12)
    trials = (Trial(3, "uniform"),)
    result, = collect(task, model, "parent", split, trials, references())
    assert result.trajectory is None
    assert result.steps == 8
    assert -1 <= result.fitness <= 1
    with pytest.raises(ValueError, match="train split"):
        collect(task, model, "parent", split, trials, references(), training=True)
