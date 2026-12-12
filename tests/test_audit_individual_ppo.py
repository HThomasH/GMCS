"""Independent return, gradient, PPO replay and isolation checks on small synthetic batches."""

import importlib.util
import json
import sys
from collections import defaultdict
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from gmcs.erl.checkpoint import State  # noqa: E402
from gmcs.erl.config import Settings  # noqa: E402
from gmcs.erl.model import ActorCritic  # noqa: E402
from gmcs.erl.opponents import Stream, derive, fixed_pool, training_pool  # noqa: E402
from gmcs.erl.population import Candidate  # noqa: E402
from gmcs.erl.ppo import Step, Trajectory, update  # noqa: E402
from gmcs.individual.experiment import load  # noqa: E402
from gmcs.individual.matches import Match, references  # noqa: E402
from gmcs.individual.opponents import rule_mix_v1  # noqa: E402
from gmcs.individual.training import initial, summarize  # noqa: E402
from gmcs.training import Observation  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("ppo_audit", ROOT / "scripts/audit_individual_ppo.py")
audit = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = audit
SPEC.loader.exec_module(audit)


@pytest.fixture(autouse=True)
def restore_torch_threads():
    previous = torch.get_num_threads()
    try:
        yield
    finally:
        torch.set_num_threads(previous)


def trajectory(model, rewards=(0.125, -0.125), tail=(0.125,), version="behavior"):
    rng = np.random.default_rng(42)
    steps = []
    for i, reward in enumerate(rewards):
        features = tuple(0.1 * (i + 1) for _ in range(model.encoder.in_features))
        mask = tuple(j == 0 or i != 0 for j in range(model.actor.out_features))
        obs = Observation(features, mask)
        action, log_prob, value = model.act(obs, rng)
        steps.append(Step(obs, action, log_prob, value, reward))
    return Trajectory(version, model.fingerprint(), "train", tuple(steps), tail)


def test_independent_returns_include_entire_post_destruction_tail():
    model = ActorCritic(2, 3, 4, 42)
    sample = trajectory(model, rewards=(0.125, 0.25), tail=(0.5, -0.125))
    returns, tail = audit.independent_returns(sample)
    np.testing.assert_array_equal(returns, [0.75, 0.625])
    assert tail == 0.375
    no_tail, _ = audit.independent_returns(replace(sample, tail_rewards=()))
    np.testing.assert_array_equal(returns - no_tail, [tail, tail])


def test_head_replay_statistics_hidden_export_and_original_isolation():
    torch.set_num_threads(1)
    model = ActorCritic(2, 3, 4, 42)
    before = model.fingerprint()
    samples = [trajectory(model), trajectory(model, rewards=(0.0, 0.0), tail=(0.0,))]
    updated, report, arrays = audit.audit_head(model, samples, Settings(gamma=1, epochs=2))
    assert model.fingerprint() == before
    assert updated.fingerprint() != before
    assert len(report["epochs_before_optimizer_step"]) == 2
    assert report["forced_choice_fraction"] == 0.5
    assert report["nonzero_return_fraction"] == 0.25
    assert report["trajectories_with_tail"] == 2
    assert report["trajectories_with_nonzero_tail_sum"] == 1
    assert report["nonzero_advantage_given_zero_return"] > 0
    assert report["full_distribution_kl"] >= 0
    assert report["nonnegative_sample_kl"] >= 0
    assert np.isfinite(report["entropy_before"]["mean"])
    assert report["zero_predictor_mse"] == pytest.approx(np.mean(arrays["targets"]**2))
    assert arrays["hidden"].shape == (4, 4)
    reconstructed = arrays["hidden"] @ arrays["critic_weight"].T + arrays["critic_bias"]
    np.testing.assert_allclose(reconstructed, arrays["rollout_values"][:, None], atol=1e-7)
    assert all(parameter.grad is None for parameter in model.parameters())
    assert all(parameter.grad is None for parameter in updated.parameters()) is False


def test_encoder_gradient_balance_matches_separate_backpropagation():
    model = ActorCritic(2, 3, 4, 42)
    batch = audit.tensors(model, [trajectory(model)])
    result = audit.encoder_gradient_balance(model, batch)
    vectors = []
    for objective in ("actor", "critic"):
        copy = deepcopy(model)
        logits, values = copy(batch["features"], batch["masks"])
        log_prob = logits.log_softmax(-1).gather(1, batch["actions"][:, None]).squeeze(1)
        loss = (-(log_prob-batch["old_log_probs"]).exp()
                * (batch["targets"]-batch["values"])).mean()
        if objective == "critic":
            loss = 0.5 * (values-batch["targets"]).square().mean()
        loss.backward()
        vectors.append(torch.cat([p.grad.flatten() for p in copy.encoder.parameters()]).double())
    actor, critic = vectors
    assert result["actor_gradient_norm"] == pytest.approx(float(actor.norm()))
    assert result["half_mse_critic_gradient_norm"] == pytest.approx(float(critic.norm()))
    cosine = float(torch.dot(actor, critic)/(actor.norm()*critic.norm()))
    assert result["cosine"] == pytest.approx(cosine)
    assert all(parameter.grad is None for parameter in model.parameters())


def test_constant_targets_have_no_defined_explained_variance():
    result = audit.value_errors(np.zeros(3), np.ones(3))
    assert result == {"mae": 1, "mse": 1, "rmse": 1, "explained_variance": None}


def test_behavior_mismatch_rejected():
    model = ActorCritic(2, 3, 4, 42)
    sample = trajectory(model)
    changed = replace(sample.steps[0], value=123)
    with pytest.raises(ValueError, match="critic"):
        audit.audit_head(model, [replace(sample, steps=(changed, *sample.steps[1:]))], Settings())


def test_summary_and_tail_validation_reject_corruption():
    model = ActorCritic(2, 3, 4, 42)
    sample = trajectory(model, rewards=(0.125,), tail=(0.125,))
    match = Match("fixed/rule", 0, None, audit.MAP_SHA256, 0.25, (0.125, 0.125),
                  {"idle": 1}, {("tank", "goal", 0): sample})
    summary = summarize([match])
    assert audit.verify_matches([match], summary) == summary
    with pytest.raises(ValueError, match="scores, counters"):
        audit.verify_matches([match], {**summary, "nonzero_rewards": 99})
    broken = replace(match, trajectories={0: replace(sample, tail_rewards=(0.0,))})
    with pytest.raises(ValueError, match="tail"):
        audit.verify_matches([broken], summary)


def test_full_audit_replays_synthetic_batch_and_writes_only_new_artifacts(tmp_path, monkeypatch):
    experiment = load(ROOT / "configs" / "individual_fixed.yaml")
    settings = replace(experiment.settings, population_size=4, rollout_episodes=4, epochs=2)
    experiment = replace(experiment, settings=settings)
    original = initial(settings, experiment.architecture)
    # The seed-42 allocation picks init-0 for the original first-generation update.
    source = original.population[0]
    pool = training_pool(fixed_pool(references()), original.population, (),
                         bind=lambda roster: roster.agent)
    trials = rule_mix_v1(settings, pool, Stream.ROLLOUT, 1, 4)
    matches, batches = [], defaultdict(list)
    for trial in trials:
        for side in (0, 1):
            trajectories = {}
            for kind, model in source.model.types.items():
                for name, head in model.named_children():
                    sample = trajectory(head, rewards=(0.125,), tail=(0.125,),
                                        version=f"{source.version}/{kind}/{name}")
                    trajectories[kind, name, 0] = sample
                    batches[kind, name].append(sample)
            matches.append(Match(trial.opponent, side, None, audit.MAP_SHA256,
                                 0.25, (0.125, 0.125), {"idle": 1}, trajectories))
    updated = deepcopy(source.model)
    losses = {}
    for (kind, name), samples in sorted(batches.items()):
        head = getattr(updated.types[kind], name)
        losses[f"{kind}/{name}"] = {
            **update(head, samples[0].version, samples, learning_rate=settings.learning_rate,
                     epochs=2, gamma=1, clip=settings.clip), "samples": 8, "trajectories": 8,
        }
    version = "ppo-1-0"
    report = {"generation": 1, "updates": [{**summarize(matches), "source": source.version,
               "version": version, "losses": losses}], "opponent_versions": sorted(pool),
              "trials": {"rollout": [asdict_trial(t) for t in trials]},
              "fingerprints": {version: updated.fingerprint()}, "champion": version}
    states = {0: original, 1: State(1, (Candidate(version, updated),))}
    monkeypatch.setattr(audit, "load_inputs", lambda _: (experiment, {}, states, report, {}))
    monkeypatch.setattr(audit, "collect", lambda *a, **k: matches if k["training"] else None)
    result = audit.audit(tmp_path / "pilot", tmp_path / "output")
    assert result["audit"]["g1_fingerprint_matches"]
    assert result["audit"]["optimizer_steps_on_original_weights"] == 0
    saved = np.load(tmp_path / "output" / "head-samples.npz")
    for kind in ("tank", "ship", "drone"):
        for name in ("goal", "execution"):
            assert f"{kind}_{name}_hidden" in saved.files
            assert f"{kind}_{name}_critic_weight" in saved.files
    assert json.loads((tmp_path / "output" / "audit.json").read_text())["rollout"]["episodes"] == 8
    assert derive(42, Stream.ALLOCATION, 1) == 5210630351582386828
    with pytest.raises(FileExistsError):
        audit.audit(tmp_path / "pilot", tmp_path / "output")


def asdict_trial(trial):
    return {"seed": trial.seed, "opponent": trial.opponent}


def test_output_cannot_overlap_pilot(tmp_path):
    with pytest.raises(ValueError, match="separate"):
        audit.audit(tmp_path / "pilot", tmp_path)
