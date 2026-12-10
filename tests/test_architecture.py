"""Guard the documented top-level package dependency boundaries."""

import ast
import importlib.util
import unittest
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[1] / "src/gmcs"
ALLOWED = {
    "config": set(),
    "randomness": set(),
    "contracts": set(),
    "environment": {"contracts"},
    "rules": {"contracts", "environment"},
    "observations": {"contracts", "environment"},
    "policies": {"contracts"},
    "rewards": {"contracts", "environment"},
    "simulation": {"contracts", "environment", "rules", "observations", "rewards"},
    "training": {"contracts", "simulation", "policies", "config", "randomness"},
    "evaluation": {"contracts", "simulation", "policies", "config", "randomness"},
    "visualization": {"contracts"},
}
ALLOWED["experiments"] = set(ALLOWED)


def imported_names(node, package):
    if isinstance(node, ast.Import):
        return [alias.name for alias in node.names]
    if isinstance(node, ast.ImportFrom):
        module = node.module or ""
        if node.level:
            module = importlib.util.resolve_name("." * node.level + module, package)
        if module == "gmcs":
            return [f"gmcs.{alias.name}" for alias in node.names]
        return [module]
    return []


class ArchitectureTests(unittest.TestCase):
    def test_module_boundaries(self):
        self.assertEqual(
            {p.stem for p in PACKAGE.glob("*.py") if p.stem != "__init__"}
            | {p.name for p in PACKAGE.iterdir() if (p / "__init__.py").is_file()},
            set(ALLOWED),
        )
        for path in PACKAGE.rglob("*.py"):
            parts = path.relative_to(PACKAGE).parts
            module = Path(parts[0]).stem
            if module == "__init__":
                module = "<root>"
            package = ".".join(("gmcs", *parts[:-1]))
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                for name in imported_names(node, package):
                    components = name.split(".")
                    with self.subTest(path=path, imported=name):
                        if len(components) > 1 and components[0] == "gmcs":
                            target = components[1]
                            self.assertTrue(
                                target == module or target in ALLOWED.get(module, set()),
                                f"Forbidden dependency: {module} -> {target}",
                            )
                        if module in {
                            "<root>", "contracts", "config", "randomness", "environment",
                            "rules", "observations", "rewards", "simulation",
                        }:
                            self.assertNotIn(components[0], {"torch", "pygame", "matplotlib"})

    def test_documented_dependency_graph_is_acyclic(self):
        def visit(module, active, finished):
            self.assertNotIn(module, active, f"Dependency cycle at {module}")
            if module not in finished:
                for dep in ALLOWED[module]:
                    visit(dep, active | {module}, finished)
                finished.add(module)

        finished = set()
        for module in ALLOWED:
            visit(module, set(), finished)
