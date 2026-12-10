"""Smoke and behavior tests runnable under pytest or the standard unittest runner."""

import importlib
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from gmcs.config import DecisionMode, ExperimentConfig, load_config
from gmcs.randomness import make_rng

ROOT = Path(__file__).resolve().parents[1]
MODULES = (
    "contracts", "environment", "rules", "observations", "policies", "rewards",
    "simulation", "training", "evaluation", "visualization", "experiments",
)


class FoundationTests(unittest.TestCase):
    def test_package_imports_headlessly(self):
        before = set(sys.modules)
        for module in MODULES:
            importlib.import_module(f"gmcs.{module}")
        loaded = set(sys.modules) - before
        self.assertFalse(any(name.split(".")[0] in {"torch", "pygame", "matplotlib", "tkinter"}
                             for name in loaded))

    def test_default_config(self):
        self.assertEqual(
            load_config(ROOT / "configs/base.yaml"),
            ExperimentConfig(seed=42, decision_mode=DecisionMode.DECENTRALIZED),
        )

    def test_all_modes(self):
        template = (ROOT / "configs/base.yaml").read_text(encoding="utf-8")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.yaml"
            for mode in DecisionMode:
                with self.subTest(mode=mode):
                    path.write_text(template.replace("decentralized", mode.value), encoding="utf-8")
                    self.assertEqual(load_config(path).decision_mode, mode)

    def test_invalid_yaml_configurations(self):
        template = (ROOT / "configs/base.yaml").read_text(encoding="utf-8")
        cases = [
            "",
            "[]",
            template.replace("42", "true"),
            template.replace("42", "-1"),
            template.replace("42", "18446744073709551616"),
            template.replace("42", "'42'"),
            template.replace("decentralized", "unknown"),
            template.replace("version: 1", "version: 2"),
            template.replace("version: 1", "version: true"),
            template.replace("gameplay: {}", "gameplay: {width: 10}"),
            template.replace("gameplay: {}", "gameplay: null"),
            template + "unknown: 1\n",
            template + "schema_version: 1\n",
            template.replace("  seed: 42\n", ""),
            template.replace("  seed: 42", "  seed: 42\n  seed: 43"),
            "x: [",
            "x: !!python/object/apply:os.system ['echo unsafe']",
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.yaml"
            for invalid in cases:
                with self.subTest(invalid=invalid):
                    path.write_text(invalid, encoding="utf-8")
                    with self.assertRaises(ValueError):
                        load_config(path)

    def test_direct_config_validation(self):
        for seed in (-1, True, 2**64, "42"):
            with self.subTest(seed=seed), self.assertRaises(ValueError):
                ExperimentConfig(seed=seed, decision_mode=DecisionMode.CENTRALIZED)
        with self.assertRaises(ValueError):
            ExperimentConfig(seed=42, decision_mode="centralized")

    def test_rng_repeats_and_is_order_independent(self):
        first = make_rng(42, "scenario/0")
        expected = first.integers(0, 2**32, 20)
        make_rng(42, "policy/0").integers(0, 2**32, 100)
        actual = make_rng(42, "scenario/0").integers(0, 2**32, 20)
        np.testing.assert_array_equal(actual, expected)

    def test_rng_stream_and_seed_separation(self):
        a = make_rng(42, "scenario/0").integers(0, 2**32, 20)
        b = make_rng(42, "scenario/1").integers(0, 2**32, 20)
        c = make_rng(43, "scenario/0").integers(0, 2**32, 20)
        self.assertFalse(np.array_equal(a, b))
        self.assertFalse(np.array_equal(a, c))

    def test_rng_instances_have_independent_state(self):
        a = make_rng(42, "scenario/0")
        b = make_rng(42, "scenario/0")
        a.random(100)
        np.testing.assert_array_equal(b.random(10), make_rng(42, "scenario/0").random(10))

    def test_rng_input_validation(self):
        for seed in (-1, True, 2**64, "42"):
            with self.subTest(seed=seed), self.assertRaises(ValueError):
                make_rng(seed, "scenario")
        for stream in ("", " ", " padded", "padded ", None):
            with self.subTest(stream=stream), self.assertRaises(ValueError):
                make_rng(0, stream)
        self.assertIsInstance(make_rng(2**64 - 1, "scenario"), np.random.Generator)
