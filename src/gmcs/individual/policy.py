"""Networks of a team: one independent set of parameters per unit type."""

from dataclasses import dataclass
from hashlib import sha256
from random import Random

import numpy as np
import torch
from torch import Tensor, nn

from gmcs.erl.model import ActorCritic
from gmcs.simulator import ALLY, ENEMY, FIXED, OWN, Brain, Choices, shape
from gmcs.units import UnitType

KINDS = tuple(kind.value for kind in UnitType)
# Numbers the inputs and actions of a network. Checkpoints and profiles record it.
# Schema 2 has one slot per possible enemy and ally. Schema 3 reads lists of any length, so
# the same network plays with any team size.
SLOTS, LISTS = 2, 3


@dataclass(frozen=True)
class Architecture:
    capacity: int
    goal_hidden: int
    execution_hidden: int
    # The goal head is a frozen leftover of the first experiments. It never plays, but the
    # fingerprint of every checkpoint covers it.
    train_goals: bool = False
    train_execution: bool = True
    train_types: tuple[str, ...] = KINDS
    policy_schema: int = SLOTS
    execution_mode: str = "command"
    # Probability the initial policy spreads over every legal choice around its rule.
    rule_exploration: float = 0.05
    # Longest time a tactical_maneuvers choice lasts.
    maneuver_ticks: int = 0
    # Scripted policy the networks follow at first.
    base_policy: str = "tactical"
    # Units one command network decides for: its whole team (centralized) or one
    # (independent).
    command: str = ""

    def __post_init__(self):
        if self.execution_mode not in ("tactical_maneuvers", "command"):
            raise ValueError("execution_mode must be tactical_maneuvers or command")
        if self.train_goals is not False or type(self.train_execution) is not bool:
            raise ValueError("train_goals must be false and train_execution a boolean")
        if type(self.policy_schema) is not int or self.policy_schema not in (SLOTS, LISTS):
            raise ValueError(f"policy_schema must be {SLOTS} or {LISTS}")
        if self.policy_schema == LISTS and (
            self.execution_mode != "command" or self.execution_hidden % 2
        ):
            raise ValueError("policy_schema 3 requires command execution and an even hidden size")
        if type(self.rule_exploration) not in (int, float) or not 0 < self.rule_exploration < 1:
            raise ValueError("rule_exploration must be in (0, 1)")
        if type(self.maneuver_ticks) is not int or (
            (self.maneuver_ticks > 0) != (self.execution_mode == "tactical_maneuvers")
        ):
            raise ValueError("maneuver_ticks must be positive and requires tactical_maneuvers")
        if self.base_policy not in ("tactical", "squad"):
            raise ValueError("base_policy must be tactical or squad")
        if self.command not in (
            ("centralized", "independent") if self.execution_mode == "command" else ("",)
        ):
            raise ValueError("command must be centralized or independent and requires "
                             "command execution")
        for size in (self.capacity, self.goal_hidden, self.execution_hidden):
            if type(size) is not int or size < 1:
                raise ValueError("Policy dimensions must be positive integers")
        if not set(self.train_types) <= set(KINDS) or len(set(self.train_types)) != len(
            self.train_types
        ):
            raise ValueError("Expected distinct unit types")


class ResidualActorCritic(ActorCritic):
    """Learn corrections to prior logits appended to each observation.

    Zero output layers make the initial policy equal to the prior and the
    initial value estimate zero. The encoder keeps its seeded weights.
    """

    def __init__(self, inputs: int, actions: int, hidden: int, seed: int) -> None:
        super().__init__(inputs, actions, hidden, seed)
        nn.init.zeros_(self.actor.weight)
        nn.init.zeros_(self.critic.weight)

    def forward(self, features: Tensor, mask: Tensor) -> tuple[Tensor, Tensor]:
        inputs = self.encoder.in_features
        if features.shape[-1] != inputs + self.actor.out_features:
            raise ValueError("Expected an observation followed by one prior logit per action")
        corrections, values = super().forward(features[..., :inputs], mask)
        return corrections + features[..., inputs:], values


class ListActorCritic(nn.Module):
    """The network of network.c: its own state, then lists of enemies and allies.

    Every enemy goes through the same weights, and so does every ally. Zero output layers make
    the initial policy equal to the prior and the initial value estimate zero.
    """

    def __init__(self, hidden: int, seed: int) -> None:
        super().__init__()
        entry = hidden // 2
        generator = torch.Generator(device="cpu").manual_seed(seed)
        # The order of the layers is that of the weights in network.c.
        for name, inputs, outputs in (
            ("enemy", ENEMY, entry), ("ally", ALLY, entry), ("state", OWN + 4 * entry, hidden),
            ("orders", hidden, FIXED), ("query", hidden, entry), ("critic", hidden, 1),
        ):
            layer = nn.utils.skip_init(nn.Linear, inputs, outputs, dtype=torch.float32)
            nn.init.zeros_(layer.bias)
            if name in ("enemy", "ally", "state"):
                nn.init.xavier_uniform_(layer.weight, generator=generator)
            else:
                nn.init.zeros_(layer.weight)
            self.add_module(name, layer)

    fingerprint = ActorCritic.fingerprint

    def flat(self) -> np.ndarray:
        """A copy of the weights in one array, each matrix with one row per input."""
        return np.concatenate([
            part.detach().cpu().numpy().ravel()
            for layer in self.children() for part in (layer.weight.T, layer.bias)
        ])

    @torch.no_grad()
    def set_flat(self, weights: np.ndarray) -> None:
        start = 0
        for layer in self.children():
            for part in (layer.weight.T, layer.bias):
                values = weights[start:start + part.numel()].reshape(part.shape)
                part.copy_(torch.from_numpy(np.ascontiguousarray(values)))
                start += part.numel()
        if start != len(weights):
            raise ValueError("Expected the weights of the same network")

    def _pool(self, layer, entries: Tensor, counts: Tensor):
        """Encode a list and keep its mean and its maximum, or zeros without entries."""
        rows = torch.repeat_interleave(torch.arange(len(counts)), counts)
        encoded = layer(entries).tanh()
        empty = encoded.new_zeros(len(counts), encoded.shape[1])
        mean = empty.index_add(0, rows, encoded) / counts.clamp(min=1)[:, None]
        index = rows[:, None].expand_as(encoded)
        return encoded, rows, mean, empty.scatter_reduce(
            0, index, encoded, "amax", include_self=False)

    def forward(self, choices: Choices) -> tuple[Tensor, Tensor]:
        """Log probabilities and values, with one column per order: fixed ones, then enemies."""
        own, enemy, ally, favor = (torch.from_numpy(a) for a in (
            choices.own, choices.enemy, choices.ally, choices.favor))
        enemies, allies = (torch.from_numpy(a.astype(np.int64)) for a in (
            choices.enemy_count, choices.ally_count))
        targets, rows, *seen = self._pool(self.enemy, enemy, enemies)
        _, _, *friends = self._pool(self.ally, ally, allies)
        state = self.state(torch.cat((own, *seen, *friends), 1)).tanh()
        fixed = self.orders(state) + torch.nn.functional.pad(favor[:, None], (0, FIXED - 1))
        fixed = fixed.masked_fill(torch.from_numpy(choices.legal) == 0, -torch.inf)
        starts = enemies.cumsum(0) - enemies
        columns = torch.arange(len(rows)) - starts[rows]
        engage = fixed.new_full((len(own), int(enemies.max())), -torch.inf).index_put(
            (rows, columns), (self.query(state)[rows] * targets).sum(1))
        logits = torch.cat((fixed, engage), 1)
        return logits.log_softmax(-1), self.critic(state).squeeze(-1)


class UnitModel(nn.Module):
    """One unit type's parameters. No observation or per-unit state lives here."""

    @property
    def trained(self) -> bool:
        return any(parameter.requires_grad for parameter in self.execution.parameters())

    def __init__(self, spec: Architecture, kind: str, rng: Random, frozen: Random):
        super().__init__()
        self.kind = kind
        self.spec = spec
        if spec.policy_schema == LISTS:
            train = spec.train_execution and kind in spec.train_types
            seed, shared_seed = rng.getrandbits(63), frozen.getrandbits(63)
            self.execution = ListActorCritic(
                spec.execution_hidden, seed if train else shared_seed).requires_grad_(train)
            return
        for name, build, inputs, outputs, hidden in (
            ("goal", ActorCritic, 75 + 10 * spec.capacity, 11 + spec.capacity, spec.goal_hidden),
            ("execution", ResidualActorCritic, *shape(spec.execution_mode, spec.capacity),
             spec.execution_hidden),
        ):
            train = name == "execution" and spec.train_execution and kind in spec.train_types
            seed, shared_seed = rng.getrandbits(63), frozen.getrandbits(63)
            head = build(inputs, outputs, hidden, seed if train else shared_seed)
            self.add_module(name, head.requires_grad_(train))


class Roster(nn.Module):
    """The networks of a team, trained and selected together."""

    def __init__(self, spec: Architecture, seed: int, frozen_seed: int):
        super().__init__()
        rng, frozen = Random(seed), Random(frozen_seed)
        self.spec = spec
        self.types = nn.ModuleDict({kind: UnitModel(spec, kind, rng, frozen) for kind in KINDS})

    def fingerprint(self) -> str:
        digest = sha256()
        for model in self.types.values():
            for head in model.children():
                digest.update(head.fingerprint().encode())
        return digest.hexdigest()

    def brain(self, kind: UnitType) -> Brain:
        """Copy one type's current weights for the simulator."""
        spec, head = self.spec, self.types[UnitType(kind).value].execution
        if spec.policy_schema == LISTS:
            return Brain(spec.command, spec.base_policy, "lists", (head.flat(),),
                         spec.rule_exploration)
        weights = (head.encoder.weight.T, head.encoder.bias, head.actor.weight, head.actor.bias,
                   head.critic.weight, head.critic.bias)
        return Brain(
            spec.command or spec.execution_mode, spec.base_policy, spec.execution_mode,
            tuple(w.detach().cpu().contiguous().numpy().astype(np.float32, copy=True)
                  for w in weights),
            spec.rule_exploration, spec.maneuver_ticks,
        )
