"""Synthetic completed campaigns for the read-only pilot summary utility."""

import json
from copy import deepcopy
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/summarize_individual_pilot.py"
SPEC = spec_from_file_location("pilot_summary", SCRIPT)
summary_module = module_from_spec(SPEC)
SPEC.loader.exec_module(summary_module)


def write(path, data):
    path.write_text(json.dumps(data), encoding="utf-8")


def trials(split, generation):
    names = (
        [
            "fixed/rule",
            "fixed/rule",
            "current/init-0",
            "current/init-1" if generation == 1 else "history/old",
        ]
        if split in ("rollout", "fitness")
        else sorted(summary_module.REFERENCES) * (2 if split == "validation" else 4)
    )
    stream = summary_module.STREAMS[split]
    return [
        {"seed": (stream << 61) + (generation * 100 if stream < 5 else 0) + index, "opponent": name}
        for index, name in enumerate(names)
    ]


def metric(plan, score=0.0, digest=summary_module.TRAINING_HASH):
    return {
        "episodes": len(plan) * 2,
        "steps": len(plan) * 240,
        "scores": [score] * (len(plan) * 2),
        "mean": score,
        "nonzero_rewards": 2,
        "actions": {"attack": 1},
        "maps": [{"seed": None, "sha256": digest} for _ in plan],
        "by_opponent": {trial["opponent"]: score for trial in plan},
    }


@pytest.fixture
def campaign(tmp_path):
    for seed in summary_module.SEEDS:
        root = tmp_path / f"seed-{seed}" / "run"
        root.mkdir(parents=True)
        settings = {
            "seed": seed,
            "generations": 5,
            "population_size": 4,
            "gradient_candidates": 1,
            "rollout_episodes": 4,
            "fitness_episodes": 4,
            "validation_episodes": 6,
            "test_episodes": 12,
            "epochs": 2,
            "elite_count": 1,
        }
        write(
            root / "manifest.json",
            {
                "protocol": {
                    "settings": settings,
                    "opponent_schedule": "rule_mix_v1",
                    "max_steps": 120,
                    "training_map": {"sha256": summary_module.TRAINING_HASH},
                }
            },
        )
        (root / "generation-0.pt").write_bytes(b"not loaded")
        for generation in range(1, 6):
            plans = {
                split: trials(split, generation) for split in ("rollout", "fitness", "validation")
            }
            if generation == 5:
                plans["test"] = trials("test", generation)
            update = {
                **metric(plans["rollout"]),
                "version": f"ppo-{generation}-0",
                "optimizer_steps": 12,
            }
            fitness = {
                name: metric(plans["fitness"])
                for name in (update["version"], "other-1", "other-2", "other-3")
            }
            delta = -0.01 if seed == 44 else 0.02
            report = {
                "generation": generation,
                "trials": plans,
                "updates": [update],
                "fitness": fitness,
                "champion": update["version"],
                "validation": metric(plans["validation"], generation * delta, "b" * 64),
                "seeds": {"rollout": 3 << 61, "fitness": 4 << 61},
                "budget": {
                    "episodes": 76 if generation == 5 else 52,
                    "steps": (76 if generation == 5 else 52) * 120,
                    "optimizer_steps": 12,
                },
                "seconds": 1.0,
                "elapsed": float(generation),
            }
            if generation == 5:
                report["test"] = metric(plans["test"], -0.5, "c" * 64)
            write(root / f"generation-{generation}.json", report)
            (root / f"generation-{generation}.pt").write_bytes(b"not loaded")
    return tmp_path


def change(root, mutate, generation=1, seed=42):
    path = root / f"seed-{seed}/run/generation-{generation}.json"
    data = json.loads(path.read_text())
    mutate(data)
    write(path, data)


def test_complete_campaign_summary_and_read_only(campaign):
    before = {p: p.read_bytes() for p in campaign.rglob("*") if p.is_file()}
    result, rows = summary_module.summarize(campaign)
    assert result["episodes"] == 852
    assert result["positive_seeds"] == 2
    assert result["exploratory_progress"] is True
    assert result["mean_g5_minus_g1"] == pytest.approx(0.04)
    assert result["seeds"][0]["ppo_rewarded_ticks"] == 10
    assert result["seeds"][0]["ppo_total_ticks"] == 4800
    assert result["seeds"][0]["ppo_champion_generations"] == [1, 2, 3, 4, 5]
    assert result["new_ppo_champion_wins"] == 15
    assert result["optimizer_steps"] == 180
    assert result["ppo_rewarded_ticks"] == 30
    assert result["ppo_total_ticks"] == 14400
    assert result["compute_seconds_sum"] == 15
    assert result["campaign_wall_seconds"] is None
    assert result["aggregate"]["validation_g1"]["mean"] == pytest.approx(0.01)
    assert result["aggregate"]["validation_g5"]["mean"] == pytest.approx(0.05)
    assert result["aggregate"]["test_g5"]["mean"] == -0.5
    for metric_summary in result["aggregate"].values():
        assert list(metric_summary["by_opponent"]) == sorted(summary_module.REFERENCES)
    assert len(rows) == 72
    assert before == {p: p.read_bytes() for p in campaign.rglob("*") if p.is_file()}


def test_incomplete_campaign_does_not_read_scores(campaign, monkeypatch):
    (campaign / "seed-44/run/generation-5.pt").unlink()
    monkeypatch.setattr(summary_module, "read", lambda _: pytest.fail("Opened an incomplete run"))
    with pytest.raises(ValueError, match="no scores read"):
        summary_module.summarize(campaign)


@pytest.mark.parametrize(
    "mutation, generation, message",
    [
        (lambda d: d["trials"]["rollout"][0].update(opponent="fixed/random"), 1, "quotas"),
        (lambda d: d["trials"]["fitness"][0].update(seed=3 << 61), 1, "seed stream"),
        (lambda d: d["fitness"][d["champion"]]["scores"].pop(), 1, "two finite"),
        (lambda d: d["validation"]["maps"][0].update(sha256="d" * 64), 2, "maps changed"),
        (lambda d: d["test"]["maps"][0].update(sha256="b" * 64), 5, "maps overlap"),
        (lambda d: d.update(test=deepcopy(d["validation"])), 1, "Unexpected/missing test"),
        (lambda d: d["budget"].update(episodes=51), 1, "match budget"),
        (lambda d: d["updates"][0].update(nonzero_rewards=9999), 1, "reward tick"),
    ],
)
def test_rejects_protocol_violations(campaign, mutation, generation, message):
    change(campaign, mutation, generation)
    with pytest.raises(ValueError, match=message):
        summary_module.summarize(campaign)


def test_positive_mean_alone_is_insufficient(campaign):
    for seed in (43, 44):
        change(
            campaign,
            lambda d: d.update(validation=metric(d["trials"]["validation"], -0.011, "b" * 64)),
            generation=5,
            seed=seed,
        )
    result, _ = summary_module.summarize(campaign)
    assert result["mean_g5_minus_g1"] > 0
    assert result["positive_seeds"] == 1
    assert result["exploratory_progress"] is False


def test_cli_stdout_does_not_write(campaign, capsys):
    summary_module.main(["--output", str(campaign), "--stdout"])
    assert json.loads(capsys.readouterr().out)["episodes"] == 852
    assert not (campaign / "summary.json").exists()


def test_cli_writes_only_campaign_summaries(campaign):
    summary_module.main(["--output", str(campaign)])
    assert json.loads((campaign / "summary.json").read_text())["episodes"] == 852
    assert len((campaign / "results.csv").read_text().splitlines()) == 73


@pytest.mark.parametrize(
    "field,value,message",
    [
        ("schedule", "weighted", "opponent_schedule"),
        ("map", "a" * 64, "Les Trois Passes"),
    ],
)
def test_rejects_wrong_manifest_protocol(campaign, field, value, message):
    path = campaign / "seed-43/run/manifest.json"
    manifest = json.loads(path.read_text())
    if field == "schedule":
        manifest["protocol"]["opponent_schedule"] = value
    else:
        manifest["protocol"]["training_map"]["sha256"] = value
    write(path, manifest)
    with pytest.raises(ValueError, match=message):
        summary_module.summarize(campaign)


def test_rejects_consistently_wrong_optimizer_budget(campaign):
    def mutate(data):
        data["updates"][0]["optimizer_steps"] = 6
        data["budget"]["optimizer_steps"] = 6

    change(campaign, mutate)
    with pytest.raises(ValueError, match="optimizer budget"):
        summary_module.summarize(campaign)


@pytest.mark.parametrize(
    "deltas,positive_count",
    [
        ((1e-14, 1e-14, 1e-14), 0),
        ((2e-12, 2e-12, -2e-12), 2),
    ],
)
def test_positive_tolerance_applies_to_seed_and_average(campaign, deltas, positive_count):
    for seed, delta in zip(summary_module.SEEDS, deltas, strict=True):
        baseline = -0.01 if seed == 44 else 0.02

        def mutate(data, score=baseline + delta):
            data["validation"] = metric(data["trials"]["validation"], score, "b" * 64)

        change(campaign, mutate, generation=5, seed=seed)
    result, _ = summary_module.summarize(campaign)
    assert result["positive_seeds"] == positive_count
    assert result["exploratory_progress"] is False
