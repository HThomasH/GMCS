"""PPO for networks with lists. The simulator library computes the gradient."""

from collections.abc import Sequence

import numpy as np
import torch

from gmcs.individual.policy import ListActorCritic
from gmcs.simulator import Choices, gradient


def returns(rewards: Sequence[float], gamma: float) -> np.ndarray:
    """The discounted reward of a team from each tick to the end of the match."""
    result, total = np.empty(len(rewards)), 0.0
    for tick in range(len(rewards) - 1, -1, -1):
        total = result[tick] = rewards[tick] + gamma * total
    return result


def fit(model: ListActorCritic, batch: Sequence[tuple[Choices, Sequence[float]]], *,
        learning_rate: float, epochs: int, gamma: float, clip: float) -> dict[str, float]:
    """Update a network from the choices and rewards of fresh matches.

    This is the full-batch update of gmcs.erl.ppo: same loss, fresh Adam and gradient clipping.
    A unit chooses at every tick of its life, and the reward is that of its team. Its return
    is thus that of the team from the same tick, also after its own destruction.
    """
    weights = torch.nn.Parameter(torch.from_numpy(model.flat()))
    values, slope = weights.detach().numpy(), np.empty(weights.numel(), np.float32)
    weights.grad = torch.from_numpy(slope)
    choices = Choices.join([made for made, _ in batch])
    target = np.concatenate([returns(rewards, gamma)[made.tick] for made, rewards in batch])
    target = target.astype(np.float32)
    advantage, count = target - choices.value, len(choices)
    optimizer = torch.optim.Adam([weights], lr=learning_rate)
    for _ in range(epochs):
        slope[:] = 0
        losses = np.divide(gradient(values, choices, advantage, target, clip=clip,
                                    scale=1 / count, into=slope), count)
        if not np.isfinite(losses).all():
            raise FloatingPointError("Nonfinite PPO loss")
        torch.nn.utils.clip_grad_norm_([weights], 0.5, error_if_nonfinite=True)
        optimizer.step()
    if not np.isfinite(values).all():
        raise FloatingPointError("Nonfinite PPO parameters")
    model.set_flat(values)
    policy_loss, value_loss = map(float, losses)
    return {"policy_loss": policy_loss, "value_loss": value_loss,
            "loss": policy_loss + 0.5 * value_loss}
