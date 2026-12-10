"""Verify that each domain component can start independently and headlessly."""

import subprocess
import sys
import unittest
from pathlib import Path

SOURCE_DIR = Path(__file__).resolve().parents[1] / "src"
COMPONENTS = (
    "state",
    "rules",
    "observations",
    "policies",
    "rewards",
    "training",
    "evaluation",
    "visualization",
)

IMPORT_COMPONENT = """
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
