"""Verify that each domain component can start independently and headlessly."""

import ast
import subprocess
import sys
import unittest
from pathlib import Path

SOURCE_DIR = Path(__file__).resolve().parents[1] / "src"
COMPONENTS = ("actions", "training", "erl", "individual")

IMPORT_COMPONENT = """
import copy  # CPython 3.11 probes for Jython support before the guard is installed.
import importlib
import sys

source_dir, component = sys.argv[1:]
sys.path.insert(0, source_dir)

class BoundaryGuard:
    def find_spec(self, fullname, path=None, target=None):
        if fullname in {"gmcs", component}:
            return None
        if fullname.split(".", 1)[0] in sys.stdlib_module_names:
            return None
        raise AssertionError(f"{component} attempted to import {fullname}")

sys.meta_path.insert(0, BoundaryGuard())
importlib.import_module(component)
"""


def test_base_dependencies_point_inward() -> None:
    allowed = {
        "actions": set(),
        "timing": set(),
        "training": set(),
        "provenance": set(),
        "yaml_io": {"yaml"},
        "terrain": {"numpy"},
        "terrain_generation": {"numpy", "gmcs.terrain"},
        "units": {"gmcs.terrain"},
        "game_state": {"gmcs.terrain", "gmcs.units"},
        "initialization": {"numpy", "gmcs.game_state", "gmcs.terrain", "gmcs.units"},
        "config": {
            "gmcs.terrain", "gmcs.terrain_generation", "gmcs.timing", "gmcs.units",
            "gmcs.yaml_io",
        },
        "experiments": {"numpy.random", "gmcs.config"},
        "simulator": {
            "numpy", "gmcs.actions", "gmcs.game_state", "gmcs.terrain", "gmcs.units",
        },
        "replay": {"gmcs.actions", "gmcs.simulator", "gmcs.terrain", "gmcs.units"},
        "visualization": {"gmcs.replay"},
        "__main__": {"gmcs.config", "gmcs.experiments"},
        "__init__": set(),
    }
    assert {path.stem for path in (SOURCE_DIR / "gmcs").glob("*.py")} == set(allowed)
    for module, dependencies in allowed.items():
        source = (SOURCE_DIR / "gmcs" / f"{module}.py").read_text(encoding="utf-8")
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, ast.Import):
                imports = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                assert node.level == 0
                imports = [node.module]
            else:
                continue
            for name in imports:
                root = name.split(".")[0]
                assert name in dependencies or root in dependencies | sys.stdlib_module_names


def test_learning_dependencies_are_optional_and_acyclic():
    package = SOURCE_DIR / "gmcs"
    # A module can depend only on earlier layers or the shared public contracts.
    allowed = {"gmcs.training", "gmcs.provenance", "gmcs.yaml_io"}
    order = (
        "__init__", "config", "model", "ppo", "population", "evolution", "collection",
        "benchmark", "opponents", "fitness", "checkpoint", "trainer", "experiment", "__main__",
    )
    assert {path.stem for path in (package / "erl").glob("*.py")} == set(order)
    for path in [*package.glob("*.py"), *(package / "erl" / f"{m}.py" for m in order)]:
        learning = path.parent.name == "erl"
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.ImportFrom):
                assert node.level == 0
                names = [node.module]
            elif isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            else:
                continue
            for name in names:
                if learning:
                    assert not name.startswith("gmcs") or name in allowed
                else:
                    assert not name.startswith(("torch", "gmcs.erl", "gmcs.individual"))
        if learning:
            allowed.add(f"gmcs.erl.{path.stem}")


def test_networks_only_describe_themselves_to_the_simulator():
    """Networks never see a game. Only the simulator gives them their unit's view."""
    path = SOURCE_DIR / "gmcs" / "individual" / "policy.py"
    imports = {(node.module, alias.name)
               for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
               if isinstance(node, ast.ImportFrom) and node.module.startswith("gmcs")
               for alias in node.names}
    assert imports == {
        ("gmcs.erl.model", "ActorCritic"), ("gmcs.units", "UnitType"),
        *(("gmcs.simulator", name) for name in (
            "ALLY", "ENEMY", "FIXED", "OWN", "Brain", "Choices", "shape")),
    }


class ComponentBoundaryTests(unittest.TestCase):
    def test_components_import_in_isolation(self) -> None:
        for component in COMPONENTS:
            with self.subTest(component=component):
                result = subprocess.run(
                    [
                        sys.executable,
                        "-I",
                        "-S",
                        "-B",
                        "-c",
                        IMPORT_COMPONENT,
                        str(SOURCE_DIR),
                        f"gmcs.{component}",
                    ],
                    capture_output=True,
                    text=True,
                    timeout=15,
                    check=False,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
