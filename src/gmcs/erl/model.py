"""Masked actor-critic for fixed-size, authorized episode observations."""

from __future__ import annotations

from hashlib import sha256
from typing import TYPE_CHECKING

import torch
from torch import Tensor, nn

from gmcs.training import Observation

if TYPE_CHECKING:
    from numpy.random import Generator


class _OwnedLinear(nn.Linear):
    def reset_parameters(self) -> None:
        # ActorCritic initializes each layer using its own generator.
        pass


class ActorCritic(nn.Module):
    def __init__(self, inputs: int, actions: int, hidden: int, seed: int) -> None:
        super().__init__()
        if min(inputs, actions, hidden) < 1:
            raise ValueError("Actor-critic dimensions must be positive")
        self.encoder = _OwnedLinear(inputs, hidden, device="cpu", dtype=torch.float32)
        self.actor = _OwnedLinear(hidden, actions, device="cpu", dtype=torch.float32)
        self.critic = _OwnedLinear(hidden, 1, device="cpu", dtype=torch.float32)
        generator = torch.Generator(device="cpu").manual_seed(seed)
        for layer in (self.encoder, self.actor, self.critic):
            nn.init.xavier_uniform_(layer.weight, generator=generator)
            nn.init.zeros_(layer.bias)

    def forward(self, features: Tensor, mask: Tensor) -> tuple[Tensor, Tensor]:
        if features.shape[-1] != self.encoder.in_features:
            raise ValueError("Observation has the wrong number of features")
        if mask.dtype != torch.bool or mask.shape != (
            *features.shape[:-1], self.actor.out_features,
        ):
            raise ValueError("Action mask has the wrong shape or dtype")
        if not mask.any(dim=-1).all():
            raise ValueError("Each observation must have a legal action")
        hidden = self.encoder(features).tanh()
        logits = self.actor(hidden).masked_fill(~mask, -torch.inf)
        return logits, self.critic(hidden).squeeze(-1)

    @torch.no_grad()
    def act(self, observation: Observation, rng: Generator) -> tuple[int, float, float]:
        weight = self.encoder.weight
        features = weight.new_tensor(observation.features)
        mask = torch.tensor(observation.mask, dtype=torch.bool, device=weight.device)
        logits, value = self(features, mask)
        log_probabilities = logits.log_softmax(dim=-1)
        probabilities = log_probabilities.exp().cpu().double().numpy()
        probabilities /= probabilities.sum()
        action = int(rng.choice(len(probabilities), p=probabilities))
        return action, float(log_probabilities[action]), float(value)

    def choose(self, observation: Observation, rng: Generator) -> int:
        """Bound callable implementing the observation-based Policy protocol."""
        return self.act(observation, rng)[0]

    def fingerprint(self) -> str:
        """Hash the ordered parameter shapes, dtypes and contents."""
        digest = sha256()
        for parameter in self.parameters():
            digest.update(f"{parameter.dtype}:{tuple(parameter.shape)}:".encode())
            digest.update(parameter.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
        return digest.hexdigest()
