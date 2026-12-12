from pathlib import Path

import pytest

from gmcs.erl.config import Settings, load_settings


def test_example_matches_defaults():
    path = Path(__file__).resolve().parents[1] / "configs" / "erl.yaml"
    assert load_settings(path) == Settings()


@pytest.mark.parametrize("line", [
    "version: 2", "seed: true", "workers: 0", "mutation_rate: .nan", "gamma: 1.1",
    "evolution: 1", "unknown: true", "device: automatic", "gradient_candidates: 7",
    "elite_count: 7", "learning_rate: 0", "current_weight: 0\nfixed_weight: 0",
    "history_size: 0", "clip: -1", "test_episodes: 0", "rollout_episodes: 1.5",
])
def test_bad_settings_fail_at_load_time(tmp_path, line):
    path = tmp_path / "input.yaml"
    path.write_text(f"version: 1\n{line}\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_settings(path)
