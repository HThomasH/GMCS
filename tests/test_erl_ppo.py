from dataclasses import replace
from math import log

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from gmcs.erl.model import ActorCritic  # noqa: E402
from gmcs.erl.ppo import Step, Trajectory, update  # noqa: E402
from gmcs.training import Observation  # noqa: E402


def test_actor_critic_uses_owned_randomness_and_masks_invalid_actions():
    rng_state = torch.random.get_rng_state()
    model = ActorCritic(2, 3, 4, seed=76)
    same = ActorCritic(2, 3, 4, seed=76)
    other = ActorCritic(2, 3, 4, seed=77)
    assert torch.equal(torch.random.get_rng_state(), rng_state)
    assert model.fingerprint() == same.fingerprint()
    assert model.fingerprint() != other.fingerprint()

    observation = Observation((0.2, 0.3), (False, True, True))
    first = np.random.default_rng(42)
    second = np.random.default_rng(42)
    for _ in range(10):
        action, log_prob, value = model.act(observation, first)
        assert action in (1, 2)
        assert action == same.choose(observation, second)
        assert np.isfinite(log_prob) and np.isfinite(value)
    with pytest.raises(ValueError, match="legal action"):
        model.act(replace(observation, mask=(False, False, False)), first)


def test_ppo_discounted_returns_stop_at_episode_boundaries():
    model = ActorCritic(1, 2, 4, seed=12)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
    fingerprint = model.fingerprint()
    observation = Observation((1.0,), (True, False))
    first = Step(observation, 0, 0.0, 0.0, reward=1.0)
    batch = (
        Trajectory("v1", fingerprint, "train", (first, replace(first, reward=4.0))),
        Trajectory("v1", fingerprint, "train", (replace(first, reward=8.0),)),
    )
    metrics = update(model, "v1", batch, learning_rate=0.01, epochs=1, gamma=0.5, clip=0.2)
    assert metrics["policy_loss"] == pytest.approx(-(3 + 4 + 8) / 3)
    assert metrics["value_loss"] == pytest.approx((3**2 + 4**2 + 8**2) / 3)
    assert model.fingerprint() != fingerprint
    with pytest.raises(ValueError, match="version and weights"):
        update(model, "v1", batch, learning_rate=0.01, epochs=1, gamma=0.5, clip=0.2)


def test_ppo_rejects_mixed_provenance_and_invalid_steps_before_modifying_model():
    model = ActorCritic(1, 2, 4, seed=12)
    fingerprint = model.fingerprint()
    observation = Observation((1.0,), (True, False))
    step = Step(observation, 0, 0.0, 0.0, reward=1.0)
    train = Trajectory("v1", fingerprint, "train", (step,))
    for invalid, message in (
        (replace(train, split="test"), "training trajectories"),
        (replace(train, version="v0"), "version and weights"),
        (replace(train, steps=()), "at least one step"),
        (replace(train, steps=(replace(step, action=1),)), "masked"),
        (replace(train, steps=(replace(step, reward=float("nan")),)), "must be finite"),
    ):
        with pytest.raises(ValueError, match=message):
            update(
                model, "v1", (train, invalid),
                learning_rate=0.01, epochs=2, gamma=0.5, clip=0.2,
            )
        assert model.fingerprint() == fingerprint


def test_ppo_updates_the_actor_and_resets_adam_between_batches():
    model = ActorCritic(1, 3, 4, seed=39)
    observation = Observation((1.0,), (True, False, True))
    rng = np.random.default_rng(38)
    settings = dict(learning_rate=0.01, epochs=2, gamma=0.5, clip=0.2)

    def batch(version):
        action, log_prob, value = model.act(observation, rng)
        step = Step(observation, action, log_prob, value, reward=2.0)
        return (Trajectory(version, model.fingerprint(), "train", (step,)),)

    actor_before = model.actor.weight.detach().clone()
    update(model, "v1", batch("v1"), **settings)
    assert torch.equal(model.actor.weight[1], actor_before[1])
    assert not torch.equal(model.actor.weight[0], actor_before[0])

    restored = ActorCritic(1, 3, 4, seed=40)
    restored.load_state_dict(model.state_dict())
    fresh_batch = batch("v2")
    update(model, "v2", fresh_batch, **settings)
    update(restored, "v2", fresh_batch, **settings)
    assert model.fingerprint() == restored.fingerprint()


def zero_model(*, critic_value=0.0):
    model = ActorCritic(1, 2, 2, seed=12)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
        model.critic.bias.fill_(critic_value)
    return model


@pytest.mark.parametrize("ratio,reward,expected_policy", [
    (1.5, 3.0, -2.4),  # Positive advantage clips a beneficial probability increase.
    (1.5, -1.0, 3.0),  # Negative advantage keeps the harmful increase unclipped.
    (0.6, 3.0, -1.2),  # Positive advantage keeps the harmful decrease unclipped.
    (0.6, -1.0, 1.6),  # Negative advantage clips a beneficial probability decrease.
])
def test_ppo_analytic_clipping_signs_and_weighted_losses(ratio, reward, expected_policy):
    model = zero_model(critic_value=0.25)
    observation = Observation((1.0,), (True, True))
    # Current probability is 0.5. Synthetic behavior probabilities are 1/3
    # or 5/6. Behavior value 1 gives advantages +2 and -2 respectively.
    behavior_probability = 0.5 / ratio
    step = Step(observation, 0, log(behavior_probability), 1.0, reward)
    batch = (Trajectory("v1", model.fingerprint(), "train", (step,)),)
    metrics = update(model, "v1", batch, learning_rate=0.01, epochs=1,
                     gamma=1.0, clip=0.2)
    expected_value = (0.25 - reward) ** 2
    assert metrics["policy_loss"] == pytest.approx(expected_policy)
    assert metrics["value_loss"] == pytest.approx(expected_value)
    assert metrics["loss"] == pytest.approx(expected_policy + 0.5 * expected_value)


@pytest.mark.parametrize("reward", [2.0, -2.0])
@pytest.mark.parametrize("forced", [False, True])
def test_ppo_actor_logit_direction_and_forced_mask(reward, forced):
    model = zero_model()
    observation = Observation((1.0,), (True, not forced))
    step = Step(observation, 0, 0.0 if forced else log(0.5), 0.0, reward)
    batch = (Trajectory("v1", model.fingerprint(), "train", (step,)),)
    before_actor = {name: value.detach().clone() for name, value in model.actor.named_parameters()}
    update(model, "v1", batch, learning_rate=0.01, epochs=1, gamma=1.0, clip=0.2)
    if forced:
        for name, value in model.actor.named_parameters():
            assert torch.equal(value, before_actor[name])
        logits, _ = model(torch.tensor([[1.0]]), torch.tensor([[True, False]]))
        assert logits.softmax(-1).tolist() == [[1.0, 0.0]]
    else:
        assert float(model.actor.bias[0].detach()) * reward > 0
        assert float(model.actor.bias[1].detach()) * reward < 0


@pytest.mark.parametrize("gamma,expected_returns", [
    (1.0, (10.0, 9.0, 24.0)),
    (0.5, (3.25, 4.5, 16.0)),
])
def test_ppo_analytic_tail_returns_and_independent_instance_boundaries(gamma, expected_returns):
    model = zero_model()
    observation = Observation((1.0,), (True, False))
    first = Step(observation, 0, 0.0, 0.0, 1.0)
    fingerprint = model.fingerprint()
    batch = (
        Trajectory("v1", fingerprint, "train", (first, replace(first, reward=2.0)),
                   tail_rewards=(3.0, 4.0)),
        Trajectory("v1", fingerprint, "train", (replace(first, reward=8.0),),
                   tail_rewards=(16.0,)),
    )
    metrics = update(model, "v1", batch, learning_rate=0.01, epochs=1,
                     gamma=gamma, clip=0.2)
    policy_loss = -sum(expected_returns) / 3
    value_loss = sum(value**2 for value in expected_returns) / 3
    assert metrics["policy_loss"] == pytest.approx(policy_loss)
    assert metrics["value_loss"] == pytest.approx(value_loss)
    assert metrics["loss"] == pytest.approx(policy_loss + 0.5 * value_loss)
