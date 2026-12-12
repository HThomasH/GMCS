"""Reconstruct the seed-42 G1 rollout and audit PPO on disposable CPU copies."""

import argparse
import json
from collections import defaultdict
from copy import deepcopy
from dataclasses import asdict, replace
from hashlib import sha256
from math import fsum, isclose
from pathlib import Path
from random import Random
from time import perf_counter

import numpy as np
import torch

from gmcs.erl.checkpoint import load_state
from gmcs.erl.collection import Trial
from gmcs.erl.opponents import Stream, derive, fixed_pool, training_pool
from gmcs.erl.ppo import update
from gmcs.individual.experiment import load
from gmcs.individual.matches import collect, references
from gmcs.individual.opponents import rule_mix_v1
from gmcs.individual.policy import Roster
from gmcs.individual.training import summarize
from gmcs.provenance import environment
from gmcs.yaml_io import load_yaml

MAP_SHA256 = "53c0b282e592b60d2b5284c4ba2252806c69e443d9760f07d9bfcd153ace37e3"


def file_hash(path):
    return sha256(path.read_bytes()).hexdigest()


def load_inputs(pilot):
    directory = pilot / "seed-42" / "run"
    raw = load_yaml(directory / "config.yaml")
    for key, name in (("game_config", "game.yaml"), ("unit_config", "units.yaml"),
                      ("training_map", "training_map.yaml")):
        if (directory / raw[key]).resolve() != (directory / name).resolve():
            raise ValueError("Use only the pilot's archived YAML inputs")
    experiment = load(directory / "config.yaml")
    protocol = json.loads((directory / "manifest.json").read_text())["protocol"]
    hashes = {name: file_hash(path) for name, path in experiment.inputs.items()}
    architecture = {**asdict(experiment.architecture),
                    "train_types": list(experiment.architecture.train_types)}
    if (hashes != protocol["inputs_sha256"] or protocol["settings"] != asdict(experiment.settings)
            or protocol["architecture"] != architecture
            or protocol["task"] != "gmcs-individual-v2" or protocol["game_revision"] != 9):
        raise ValueError("Archived configuration and manifest disagree")
    settings = experiment.settings
    if (settings.seed != 42 or settings.device != "cpu" or settings.gamma != 1
            or settings.epochs != 2 or settings.gradient_candidates != 1
            or settings.rollout_episodes != 4 or experiment.opponent_schedule != "rule_mix_v1"
            or protocol["opponent_schedule"] != "rule_mix_v1"):
        raise ValueError("Expected the seed-42 pilot with gamma=1 and two PPO epochs")
    terrain = experiment.scenario.training_map
    if (sha256(terrain.cells.tobytes()).hexdigest() != MAP_SHA256
            or protocol["training_map"]["sha256"] != MAP_SHA256):
        raise ValueError("Expected the approved fixed training map")
    package_hash = sha256()
    root = Path(__file__).resolve().parents[1] / "src" / "gmcs"
    for path in sorted(root.rglob("*.py")):
        package_hash.update(path.relative_to(root).as_posix().encode())
        package_hash.update(path.read_bytes())
    if package_hash.hexdigest() != protocol["package_digest"]:
        raise ValueError("Source differs from pilot implementation")
    states = {}
    for generation in (0, 1):
        path = directory / f"generation-{generation}.pt"
        states[generation] = load_state(
            path, protocol, settings, lambda: Roster(experiment.architecture, 0, settings.seed),
        )
        if states[generation].generation != generation:
            raise ValueError("Unexpected checkpoint generation")
        hashes[path.name] = file_hash(path)
    report_path = directory / "generation-1.json"
    report = json.loads(report_path.read_text())
    hashes.update({"generation-1.json": file_hash(report_path),
                   "manifest.json": file_hash(directory / "manifest.json")})
    return experiment, protocol, states, report, hashes


def independent_returns(trajectory):
    """Direct suffix sums, independent of PPO's reverse discounted recurrence."""
    tail = fsum(trajectory.tail_rewards)
    rewards = [step.reward for step in trajectory.steps]
    return np.asarray([fsum(rewards[i:]) + tail for i in range(len(rewards))]), tail


def statistics(values):
    values = np.asarray(values, dtype=np.float64)
    return {"mean": float(values.mean()), "std": float(values.std()),
            "min": float(values.min()), "max": float(values.max())}


def value_errors(targets, values):
    error = np.asarray(values) - targets
    variance = float(np.var(targets))
    return {"mae": float(np.abs(error).mean()), "mse": float(np.mean(error**2)),
            "rmse": float(np.sqrt(np.mean(error**2))),
            "explained_variance": float(1 - np.var(error) / variance) if variance > 0 else None}


def tensors(model, trajectories):
    steps = [step for trajectory in trajectories for step in trajectory.steps]
    targets = np.concatenate([independent_returns(t)[0] for t in trajectories])
    weight = model.encoder.weight
    return {
        "features": weight.new_tensor([step.observation.features for step in steps]),
        "masks": torch.tensor([step.observation.mask for step in steps], dtype=torch.bool),
        "actions": torch.tensor([step.action for step in steps]),
        "old_log_probs": weight.new_tensor([step.log_prob for step in steps]),
        "values": weight.new_tensor([step.value for step in steps]),
        "targets": weight.new_tensor(targets),
    }


def distributions(model, batch):
    with torch.no_grad():
        logits, values = model(batch["features"], batch["masks"])
        logs = logits.log_softmax(-1)
        entropy = -(logs.exp() * logs.masked_fill(~batch["masks"], 0)).sum(-1)
        selected = logs.gather(1, batch["actions"][:, None]).squeeze(1)
    return logs, values, entropy, selected


def replay_independently(model, batch, settings):
    """Rebuild the documented objective and fresh Adam update on a private copy."""
    candidate = deepcopy(model)
    optimizer = torch.optim.Adam(candidate.parameters(), lr=settings.learning_rate)
    advantages = batch["targets"] - batch["values"]
    epochs = []
    for epoch in range(settings.epochs):
        optimizer.zero_grad(set_to_none=True)
        logits, values = candidate(batch["features"], batch["masks"])
        selected = logits.log_softmax(-1).gather(1, batch["actions"][:, None]).squeeze(1)
        ratios = torch.exp(selected - batch["old_log_probs"])
        clipped = torch.clamp(ratios, 1-settings.clip, 1+settings.clip)
        surrogate = torch.minimum(ratios * advantages, clipped * advantages)
        actor = -surrogate.mean()
        critic = torch.mean((values - batch["targets"])**2)
        loss = actor + critic / 2
        loss.backward()
        gradient_norm = torch.nn.utils.clip_grad_norm_(candidate.parameters(), 0.5,
                                                       error_if_nonfinite=True)
        optimizer.step()
        epochs.append({"epoch": epoch + 1, "policy_loss": float(actor.detach()),
                       "value_loss": float(critic.detach()), "loss": float(loss.detach()),
                       "gradient_norm_before_clip": float(gradient_norm)})
    return candidate, epochs


def encoder_gradient_balance(model, batch):
    """Measure separate initial objective gradients on a private copy, without .grad writes."""
    candidate = deepcopy(model)
    logits, values = candidate(batch["features"], batch["masks"])
    selected = logits.log_softmax(-1).gather(1, batch["actions"][:, None]).squeeze(1)
    advantages = batch["targets"] - batch["values"]
    actor = -(torch.exp(selected - batch["old_log_probs"]) * advantages).mean()
    weighted_critic = 0.5 * (values - batch["targets"]).square().mean()
    parameters = tuple(candidate.encoder.parameters())
    actor_grad = torch.autograd.grad(actor, parameters, retain_graph=True)
    critic_grad = torch.autograd.grad(weighted_critic, parameters)
    actor_vector = torch.cat([gradient.flatten() for gradient in actor_grad]).double()
    critic_vector = torch.cat([gradient.flatten() for gradient in critic_grad]).double()
    actor_norm, critic_norm = float(actor_vector.norm()), float(critic_vector.norm())
    return {"actor_gradient_norm": actor_norm, "half_mse_critic_gradient_norm": critic_norm,
            "critic_to_actor_norm_ratio": critic_norm / actor_norm if actor_norm else None,
            "cosine": float(torch.dot(actor_vector, critic_vector)) / (actor_norm * critic_norm)
            if actor_norm and critic_norm else None,
            "scope": "encoder weight and bias; initial batch; before global gradient clipping"}


def audit_head(model, trajectories, settings):
    batch = tensors(model, trajectories)
    targets = batch["targets"].numpy()
    values = batch["values"].numpy()
    advantages = targets - values
    before_logs, before_values, before_entropy, before_selected = distributions(model, batch)
    if not torch.allclose(before_selected, batch["old_log_probs"], atol=2e-6, rtol=2e-6):
        raise ValueError("Rollout log probabilities do not match the behavior policy")
    if not torch.allclose(before_values, batch["values"], atol=2e-6, rtol=2e-6):
        raise ValueError("Rollout values do not match the behavior critic")
    independent, epochs = replay_independently(model, batch, settings)
    library = deepcopy(model)
    losses = update(library, trajectories[0].version, trajectories,
                    learning_rate=settings.learning_rate, epochs=settings.epochs,
                    gamma=settings.gamma, clip=settings.clip)
    # This compares two implementations and independent return constructions.
    if independent.fingerprint() != library.fingerprint():
        raise ValueError("Independent PPO replay differs from the implementation")
    for key, loss in losses.items():
        if epochs[-1][key] != loss:
            raise ValueError("Independent PPO loss differs from the implementation")
    after_logs, after_values, after_entropy, after_selected = distributions(independent, batch)
    log_ratios = (after_selected - batch["old_log_probs"]).numpy()
    ratios = np.exp(log_ratios)
    forced = batch["masks"].sum(-1).numpy() == 1
    zero_targets = np.isclose(targets, 0, atol=1e-12, rtol=0)
    nonzero_advantages = ~np.isclose(advantages, 0, atol=1e-12, rtol=0)
    outside = (ratios < 1-settings.clip) | (ratios > 1+settings.clip)
    full_kl = (before_logs.exp() * (before_logs - after_logs).masked_fill(
        ~batch["masks"], 0)).sum(-1)
    tail_offsets = np.concatenate([np.full(len(t.steps), independent_returns(t)[1])
                                   for t in trajectories])
    report = {
        "samples": len(targets), "trajectories": len(trajectories),
        "targets": statistics(targets), "rollout_values": statistics(values),
        "advantages": statistics(advantages), "value_errors_before": value_errors(targets, values),
        "zero_predictor_mse": float(np.mean(targets**2)),
        "value_errors_after": value_errors(targets, after_values.numpy()),
        "initial_encoder_gradient_balance": encoder_gradient_balance(model, batch),
        "entropy_before": statistics(before_entropy.numpy()),
        "entropy_after": statistics(after_entropy.numpy()),
        "forced_choice_fraction": float(forced.mean()),
        "nonzero_return_fraction": float((~zero_targets).mean()),
        "nonzero_advantage_given_zero_return": float(nonzero_advantages[zero_targets].mean())
        if zero_targets.any() else None,
        "zero_return_nonzero_advantage_fraction": float((zero_targets & nonzero_advantages).mean()),
        "trajectories_with_tail": sum(bool(t.tail_rewards) for t in trajectories),
        "trajectories_with_nonzero_tail_sum": sum(independent_returns(t)[1] != 0
                                                   for t in trajectories),
        "samples_changed_by_tail_fraction": float((tail_offsets != 0).mean()),
        "tail_return_contribution": statistics(tail_offsets),
        "epochs_before_optimizer_step": epochs, "library_losses": losses,
        "fingerprint_before": model.fingerprint(), "fingerprint_after": independent.fingerprint(),
        "log_ratio": statistics(log_ratios), "ratio": statistics(ratios),
        "empirical_sample_kl": float(-log_ratios.mean()),
        "nonnegative_sample_kl": float((ratios - 1 - log_ratios).mean()),
        "full_distribution_kl": float(full_kl.mean()),
        "outside_clip_fraction": float(outside.mean()),
        "outside_clip_fraction_unforced": float(outside[~forced].mean())
        if (~forced).any() else None,
        "advantages_normalized": False,
    }
    arrays = {"targets": targets, "rollout_values": values, "advantages": advantages,
              "after_values": after_values.numpy(), "log_ratios": log_ratios,
              "forced_choices": forced, "tail_return_contributions": tail_offsets}
    with torch.no_grad():
        arrays["hidden"] = torch.tanh(model.encoder(batch["features"])).numpy()
        arrays["critic_weight"] = model.critic.weight.detach().numpy().copy()
        arrays["critic_bias"] = model.critic.bias.detach().numpy().copy()
    return independent, report, arrays


def verify_matches(results, archived):
    summary = summarize(results)
    if summary != {key: archived[key] for key in summary}:
        raise ValueError("Reconstructed rollout scores, counters or maps differ from G1")
    for match in results:
        if (match.layout != MAP_SHA256 or match.map_seed is not None
                or not isclose(fsum(match.rewards), match.score, abs_tol=1e-12)):
            raise ValueError("Reward/score or fixed-map consistency failed")
        for trajectory in match.trajectories.values():
            rewards = tuple(step.reward for step in trajectory.steps) + trajectory.tail_rewards
            if rewards != match.rewards:
                raise ValueError("Actor rewards and post-destruction tail differ from team rewards")
    return summary


def audit(pilot, output):
    pilot, output = Path(pilot).resolve(), Path(output).resolve()
    if output == pilot or output.is_relative_to(pilot) or pilot.is_relative_to(output):
        raise ValueError("Audit output must be separate from the pilot")
    if output.exists():
        raise FileExistsError(output)
    torch.set_num_threads(1)
    start = perf_counter()
    experiment, protocol, states, archived, input_hashes = load_inputs(pilot)
    settings = replace(experiment.settings, device="cpu", workers=1)
    original = states[0]
    pool = training_pool(fixed_pool(references()), original.population, original.history,
                         bind=lambda roster: roster.agent)
    if archived["generation"] != 1 or len(archived["updates"]) != 1:
        raise ValueError("Expected exactly one G1 PPO update")
    recorded = archived["updates"][0]
    slots = list(range(len(original.population)))
    Random(derive(settings.seed, Stream.ALLOCATION, 1)).shuffle(slots)
    source = original.population[slots[0]]
    version = f"ppo-1-{slots[0]}"
    trials = tuple(Trial(**record) for record in archived["trials"]["rollout"])
    if (source.version != recorded["source"] or version != recorded["version"]
            or sorted(pool) != archived["opponent_versions"]
            or trials != rule_mix_v1(settings, pool, Stream.ROLLOUT, 1, 4)):
        raise ValueError("G1 allocation or opponent/trial schedule cannot be reproduced")
    frozen = {item.version: item.model.fingerprint() for item in original.population}
    rollout_start = perf_counter()
    print("Reconstructing 8 seed-42 G1 rollout matches on CPU (one thread).", flush=True)
    results = collect(experiment.scenario, source, "train", trials, pool, 1, training=True)
    rollout_seconds = perf_counter() - rollout_start
    summary = verify_matches(results, recorded)
    batches = defaultdict(list)
    for match in results:
        for (kind, name, _), trajectory in match.trajectories.items():
            batches[kind, name].append(trajectory)
    disposable = deepcopy(source.model)
    heads, arrays = {}, {}
    for (kind, name), trajectories in sorted(batches.items()):
        label = f"{kind}/{name}"
        model = getattr(source.model.types[kind], name)
        updated, report, raw = audit_head(model, trajectories, settings)
        expected = recorded["losses"][label]
        if (report["samples"] != expected["samples"]
                or report["trajectories"] != expected["trajectories"]
                or any(not isclose(report["library_losses"][key], expected[key], abs_tol=1e-7,
                                   rel_tol=1e-7)
                       for key in ("loss", "policy_loss", "value_loss"))):
            raise ValueError(f"G1 recorded loss or sample count differs for {label}")
        getattr(disposable.types[kind], name).load_state_dict(updated.state_dict())
        heads[label] = report
        arrays.update({f"{kind}_{name}_{key}": value for key, value in raw.items()})
    fingerprint = disposable.fingerprint()
    saved = next(item for item in states[1].population if item.version == version)
    if (fingerprint != archived["fingerprints"][version]
            or fingerprint != saved.model.fingerprint()
            or frozen != {item.version: item.model.fingerprint() for item in original.population}):
        raise ValueError("Updated G1 fingerprint or immutable original weights disagree")
    directory = pilot / "seed-42" / "run"
    if input_hashes != {name: file_hash(directory / name) for name in input_hashes}:
        raise ValueError("Pilot inputs changed while auditing")
    result = {
        "version": "individual-ppo-audit-v1", "seed": 42, "generation": 1,
        "source": source.version, "updated_version": version, "fingerprint": fingerprint,
        "original_champion": archived["champion"], "is_champion": archived["champion"] == version,
        "inputs_sha256": input_hashes, "script_sha256": file_hash(Path(__file__)),
        "source_protocol": protocol, "environment": environment("torch"),
        "rollout_seconds": rollout_seconds, "seconds": perf_counter() - start,
        "trials": [asdict(trial) for trial in trials], "rollout": summary, "heads": heads,
        "matches": [{"opponent": match.opponent, "side": match.side, "score": match.score,
                     "trial_seed": trials[i // 2].seed, "rewards": list(match.rewards),
                     "actions": match.actions} for i, match in enumerate(results)],
        "audit": {"rollout_summary_matches": True, "score_reward_identity": True,
                  "trajectory_tails_match_team_rewards": True, "gamma": 1,
                  "independent_return_method": "direct suffix sums plus complete team reward tail",
                  "independent_ppo_matches_library": True, "g1_fingerprint_matches": True,
                  "pilot_files_unchanged": True, "original_weights_unchanged": True,
                  "optimizer_steps_on_disposable_heads": settings.epochs * len(heads),
                  "optimizer_steps_on_original_weights": 0,
                  "torch_threads": torch.get_num_threads(),
                  "loss_timing": "Epoch loss is measured before its optimizer step; ratios after"
                  " replay include both updates. Value loss is MSE; total = policy + 0.5 value.",
                  "sample_kl_note": "Signed sample KL may be negative; full categorical KL given."},
    }
    output.mkdir(parents=True, exist_ok=False)
    (output / "audit.json").write_text(json.dumps(result, indent=2, sort_keys=True,
                                                  allow_nan=False) + "\n", encoding="utf-8")
    np.savez_compressed(output / "head-samples.npz", **arrays)
    print(f"Audit verified; wrote {output / 'audit.json'}", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", type=Path, default=Path("runs/erl-pilot"))
    parser.add_argument("--output", type=Path, default=Path("runs/ppo-audit"))
    args = parser.parse_args()
    audit(args.pilot, args.output)


if __name__ == "__main__":
    main()
