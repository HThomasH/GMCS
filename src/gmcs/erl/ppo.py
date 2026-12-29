"""Full-batch PPO updates from fresh, complete training episodes."""

from __future__ import annotations

from collections.abc import Sequence
from copy import deepcopy
from dataclasses import dataclass
from math import isfinite

import numpy as np
import torch

from gmcs.erl.model import ActorCritic
from gmcs.training import Observation


@dataclass(frozen=True, slots=True)
class Step:
    observation: Observation
    action: int
    log_prob: float
    value: float
    reward: float


@dataclass(frozen=True, slots=True)
class Trajectory:
    version: str
    fingerprint: str
    split: str
    steps: tuple[Step, ...]
    # The team can keep earning rewards after this actor's final decision.
    tail_rewards: tuple[float, ...] = ()


@dataclass(frozen=True, slots=True)
class ArrayTrajectory:
    """A trajectory stored as arrays, with one row per step."""

    version: str
    fingerprint: str
    split: str
    features: np.ndarray
    masks: np.ndarray
    actions: np.ndarray
    log_probs: np.ndarray
    values: np.ndarray
    rewards: np.ndarray
    tail_rewards: tuple[float, ...] = ()

    @property
    def steps(self) -> range:
        return range(len(self.actions))


def _stack(trajectories, weight):
    """Join array trajectories into one batch of tensors."""
    def join(name):
        return torch.from_numpy(np.concatenate([getattr(t, name) for t in trajectories])).to(
            weight.device)

    masks, actions = join("masks").bool(), join("actions").long()
    if not masks.gather(1, actions[:, None]).all():
        raise ValueError("PPO step action is masked")
    return (join("features").to(weight.dtype), masks, actions,
            join("log_probs").to(weight.dtype), join("values").to(weight.dtype))


def update(
    model: ActorCritic,
    version: str,
    trajectories: Sequence[Trajectory] | Sequence[ArrayTrajectory],
    *,
    learning_rate: float,
    epochs: int,
    gamma: float,
    clip: float,
) -> dict[str, float]:
    """Fit one behavior-policy batch with a fresh Adam optimizer."""
    if not isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("Learning rate must be finite and positive")
    if type(epochs) is not int or epochs < 1:
        raise ValueError("Epochs must be a positive integer")
    if not 0 <= gamma <= 1 or not 0 < clip < 1:
        raise ValueError("Gamma must be in [0, 1] and clip must be in (0, 1)")
    if not trajectories:
        raise ValueError("Expected at least one training trajectory")

    arrays = isinstance(trajectories[0], ArrayTrajectory)
    fingerprint = model.fingerprint()
    steps: list[Step] = []
    returns: list[float] = []
    for trajectory in trajectories:
        if trajectory.split != "train":
            raise ValueError("PPO accepts only training trajectories")
        if trajectory.version != version or trajectory.fingerprint != fingerprint:
            raise ValueError("PPO trajectories must match the current version and weights")
        if not trajectory.steps:
            raise ValueError("PPO trajectories must contain at least one step")
        episode_returns: list[float] = []
        discounted = 0.0
        for reward in reversed(trajectory.tail_rewards):
            discounted = reward + gamma * discounted
        if arrays:
            for reward in reversed(trajectory.rewards.tolist()):
                discounted = reward + gamma * discounted
                episode_returns.append(discounted)
            returns.extend(reversed(episode_returns))
            continue
        for step in reversed(trajectory.steps):
            mask = step.observation.mask
            if type(step.action) is not int or not 0 <= step.action < len(mask):
                raise ValueError("PPO step action is out of bounds")
            if not mask[step.action]:
                raise ValueError("PPO step action is masked")
            discounted = step.reward + gamma * discounted
            episode_returns.append(discounted)
        steps.extend(trajectory.steps)
        returns.extend(reversed(episode_returns))

    # Commit only after the whole update succeeds.
    candidate = deepcopy(model)
    weight = candidate.encoder.weight
    if arrays:
        features, masks, actions, old_log_probs, old_values = _stack(trajectories, weight)
    else:
        features = weight.new_tensor([step.observation.features for step in steps])
        masks = torch.tensor(
            [step.observation.mask for step in steps], dtype=torch.bool, device=weight.device,
        )
        actions = torch.tensor([step.action for step in steps], device=weight.device)
        old_log_probs = weight.new_tensor([step.log_prob for step in steps])
        old_values = weight.new_tensor([step.value for step in steps])
    targets = weight.new_tensor(returns)
    advantages = targets - old_values
    statistics = (features, old_log_probs, targets, advantages)
    if not all(tensor.isfinite().all() for tensor in statistics):
        raise ValueError("PPO observations and rollout statistics must be finite")
    if (old_log_probs > 0).any():
        raise ValueError("PPO rollout log probabilities must be nonpositive")

    optimizer = torch.optim.Adam(candidate.parameters(), lr=learning_rate)
    for _ in range(epochs):
        optimizer.zero_grad(set_to_none=True)
        logits, values = candidate(features, masks)
        log_probs = logits.log_softmax(dim=-1).gather(1, actions[:, None]).squeeze(1)
        ratios = (log_probs - old_log_probs).exp()
        clipped = ratios.clamp(1 - clip, 1 + clip)
        policy_loss = -torch.minimum(ratios * advantages, clipped * advantages).mean()
        value_loss = (values - targets).square().mean()
        loss = policy_loss + 0.5 * value_loss
        if not loss.isfinite():
            raise FloatingPointError("Nonfinite PPO loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(candidate.parameters(), 0.5, error_if_nonfinite=True)
        optimizer.step()

    if not all(parameter.isfinite().all() for parameter in candidate.parameters()):
        raise FloatingPointError("Nonfinite PPO parameters")
    model.load_state_dict(candidate.state_dict())
    return {
        "policy_loss": float(policy_loss.detach()),
        "value_loss": float(value_loss.detach()),
        "loss": float(loss.detach()),
    }
