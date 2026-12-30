"""Verify that each domain component can start independently and headlessly."""

import ast
import subprocess
import sys
import unittest
from pathlib import Path

SOURCE_DIR = Path(__file__).resolve().parents[1] / "src"
COMPONENTS = (
    "observations",
    "policies",
    "training",
    "erl",
    "individual",
)

IMPORT_COMPONENT = """
import copy  # CPython 3.11 probes for Jython support before the guard is installed.
import importlib
import sys

source_dir, component = sys.argv[1:]
sys.path.insert(0, source_dir)

class BoundaryGuard:
    def find_spec(self, fullname, path=None, target=None):
        if fullname in {"gmcs", component, "gmcs.actions", "gmcs.goals",
                        "gmcs.observations", "gmcs.communication"}:
            return None
        if fullname.split(".", 1)[0] in sys.stdlib_module_names:
            return None
        raise AssertionError(f"{component} attempted to import {fullname}")

sys.meta_path.insert(0, BoundaryGuard())
importlib.import_module(component)
"""


def test_state_and_terrain_dependencies_point_inward() -> None:
    allowed = {
        "terrain": {"numpy"},
        "terrain_generation": {"numpy", "gmcs.terrain"},
        "units": {"gmcs.terrain"},
        "game_state": {"gmcs.terrain", "gmcs.units"},
        "initialization": {"gmcs.game_state", "gmcs.terrain", "gmcs.units"},
        "state_io": {"gmcs.game_state", "gmcs.terrain", "gmcs.units"},
        "timing": set(),
        "game_rules": {"gmcs.units"},
        "movement": {
            "numpy", "gmcs.actions", "gmcs.game_state", "gmcs.terrain", "gmcs.timing",
            "gmcs.units",
        },
        "perception": {"gmcs.game_state", "gmcs.terrain", "gmcs.units"},
        "interactions": {
            "gmcs.actions", "gmcs.game_state", "gmcs.perception", "gmcs.timing", "gmcs.units",
        },
        "scoring": {"gmcs.game_state", "gmcs.units"},
        "outcomes": {"gmcs.game_state", "gmcs.scoring", "gmcs.units"},
        "rewards": {"gmcs.game_state", "gmcs.scoring"},
        "evaluation": {
            "gmcs.engine", "gmcs.game_state", "gmcs.interactions", "gmcs.movement",
            "gmcs.perception", "gmcs.scoring", "gmcs.units",
        },
        "engine": {
            "numpy", "gmcs.actions", "gmcs.game_rules", "gmcs.game_state", "gmcs.interactions",
            "gmcs.movement",
            "gmcs.outcomes", "gmcs.terrain", "gmcs.timing", "gmcs.units",
        },
        "actions": set(),
        "goals": set(),
        "observations": {"gmcs.actions", "gmcs.goals"},
        "memory": {"gmcs.observations"},
        "information": {
            "gmcs.actions", "gmcs.game_state", "gmcs.memory", "gmcs.observations",
            "gmcs.perception", "gmcs.units",
        },
        "communication": {"gmcs.goals", "gmcs.observations"},
        "action_masks": {
            "gmcs.actions", "gmcs.game_rules", "gmcs.game_state", "gmcs.interactions",
            "gmcs.movement", "gmcs.observations", "gmcs.units",
        },
        "policies": {"gmcs.actions", "gmcs.communication", "gmcs.goals", "gmcs.observations",
                     "numpy.random"},
        "session": {
            "numpy", "gmcs.action_masks", "gmcs.actions", "gmcs.communication", "gmcs.engine",
            "gmcs.game_state", "gmcs.information", "gmcs.observations", "gmcs.policies",
            "gmcs.units",
        },
        "reference_policies": {
            "gmcs.actions", "gmcs.communication", "gmcs.goals", "gmcs.policies",
            "gmcs.reference_navigation", "gmcs.units", "numpy.random",
        },
        "reference_navigation": {
            "gmcs.actions", "gmcs.goals", "gmcs.movement", "gmcs.observations",
            "gmcs.policies", "gmcs.terrain", "gmcs.units",
        },
        "contact_policy": {
            "numpy.random", "gmcs.actions", "gmcs.perception", "gmcs.policies",
            "gmcs.reference_navigation", "gmcs.terrain", "gmcs.units",
        },
        "tactical_policy": {
            "numpy.random", "gmcs.actions", "gmcs.contact_policy", "gmcs.goals",
            "gmcs.movement", "gmcs.observations", "gmcs.perception", "gmcs.policies",
            "gmcs.reference_navigation", "gmcs.terrain", "gmcs.units",
        },
        "squad_policy": {
            "gmcs.actions", "gmcs.reference_navigation", "gmcs.tactical_policy", "gmcs.units",
        },
        "replay": {
            "gmcs.actions", "gmcs.game_rules", "gmcs.game_state", "gmcs.goals",
            "gmcs.observations", "gmcs.outcomes", "gmcs.scoring", "gmcs.terrain", "gmcs.units",
        },
        "visualization": {"gmcs.replay"},
        "runner": {
            "numpy.random", "gmcs.actions", "gmcs.communication", "gmcs.config",
            "gmcs.evaluation", "gmcs.experiments", "gmcs.game_state", "gmcs.initialization",
            "gmcs.policies", "gmcs.provenance", "gmcs.reference_policies", "gmcs.scoring",
            "gmcs.session", "gmcs.state_io", "gmcs.terrain_generation", "gmcs.units",
        },
        "provenance": set(),
        "yaml_io": {"yaml"},
        "training": set(),
    }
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
    allowed = {"gmcs.training", "gmcs.policies", "gmcs.provenance", "gmcs.yaml_io"}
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


def test_individual_policies_cannot_import_match_or_session_internals():
    package = SOURCE_DIR / "gmcs" / "individual"
    allowed = {
        "gmcs.actions", "gmcs.contact_policy", "gmcs.goals", "gmcs.observations", "gmcs.policies",
        "gmcs.movement", "gmcs.reference_navigation", "gmcs.squad_policy", "gmcs.tactical_policy",
        "gmcs.training",
        "gmcs.erl.model", "gmcs.erl.ppo", "gmcs.individual.encoding", "gmcs.individual.maneuvers",
        "gmcs.individual.command", "gmcs.terrain", "gmcs.units",
    }
    for module in ("command", "encoding", "maneuvers", "policy"):
        for node in ast.walk(ast.parse((package / f"{module}.py").read_text(encoding="utf-8"))):
            if isinstance(node, ast.ImportFrom):
                assert node.level == 0
                assert not node.module.startswith("gmcs") or node.module in allowed
            elif isinstance(node, ast.Import):
                assert all(not a.name.startswith("gmcs") or a.name in allowed for a in node.names)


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
