"""Enforce the import directions of the runtime and workflow packages.

See docs/work_items/refactor/index.md, section "Dependency rules".
The test parses source files only. It imports no project module, so it runs
without model endpoints, Minecraft, or installed dependencies.
"""
from __future__ import annotations

import ast
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LOCAL_ROOTS = {
    "pm", "workflows", "runtime", "pm_core", "main", "modules", "tests", "dev", "simulation",
    "start_pm", "start_memory_debugger", "start_simulator", "start_optimizer",
}
EVERYTHING_IN_PM = {"records", "llm", "context_render", "memory", "bus", "host", "runs", "app", "console", "paths", "introspection"}
#: Leaf modules that every runtime package may import. They import no other
#: runtime package: ``pm.constants`` holds tunable numbers (A19F engineering
#: rules) and ``pm.utils`` holds the YAML helpers.
LEAF_MODULES = {"constants", "shard_constants", "utils", "vclock"}

#: Runtime package -> runtime packages it may import.
ALLOWED_IN_PM: dict[str, set[str]] = {
    "records": {"records", "paths"},
    "llm": {"llm", "context_render", "records", "paths"},
    "context_render": {"context_render", "records", "paths"},
    "memory": {"memory", "context_render", "records", "llm", "paths"},
    "introspection": {"introspection", "records", "memory", "paths"},
    "bus": {"bus", "paths"},
    "host": {"host", "bus", "memory", "records", "paths"},
    "runs": {"runs", "host", "memory", "llm", "records", "bus", "paths"},
    # The maintainer's inspection tools read a checkpoint or captured evidence
    # and draw it. They need no bus, host, run, app, or console code, and they
    # never import a workflow: they read a workflow prompt file as data, by path.
    # ``introspection`` supplies the shared serialized-record formatter.
    "tools": {"tools", "context_render", "memory", "records", "paths", "introspection"},
    # Only the launcher starts the inspector, so only ``app`` may import it.
    "app": EVERYTHING_IN_PM | {"tools"},
    "console": EVERYTHING_IN_PM,
}

#: Known violations that later refactor phases remove. Do not add entries.
#: Each entry is (file, imported module).
KNOWN_VIOLATIONS: set[tuple[str, str]] = set()

# The compiler uses these existing contracts at the handoff's three ownership
# boundaries. Keep the rest of context_render under its original package rule.
# In particular, selection and presentation cannot acquire a live store or session.
COMPILER_BOUNDARY_IMPORTS: dict[str, frozenset[str]] = {  # pm-lint: allow PM004 -- allowed contract imports by module path
    "pm/context_render/compiler/contracts.py": frozenset({
        "pm.llm.generation", "pm.memory.dependencies", "pm.memory.reconsolidation.cluster_artifact"}),
    "pm/context_render/compiler/step_contracts.py": frozenset({"pm.llm.generation"}),
    "pm/context_render/compiler/plan.py": frozenset({
        "pm.llm.generation", "pm.memory.dependencies", "pm.memory.temporal_context"}),
    "pm/context_render/compiler/records.py": frozenset({"pm.memory.dependencies"}),
    "pm/context_render/compiler/preparation.py": frozenset({
        "pm.llm.compiler_assessment", "pm.memory.reconsolidation.cluster_artifact"}),
    "pm/context_render/compiler_trace.py": frozenset({
        "pm.llm.chat_protocol", "pm.llm.compiler_exchange", "pm.llm.completion"}),
}


def imports(path: Path):
    """Yield (line, module) for every absolute import in a file, nested ones included."""
    tree = ast.parse(path.read_text(encoding="utf-8-sig"))
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            yield node.lineno, node.module
        elif isinstance(node, ast.Import):
            for alias in node.names:
                yield node.lineno, alias.name


def python_files(folder: str):
    return sorted(p for p in (ROOT / folder).rglob("*.py") if "__pycache__" not in p.parts)


class RuntimeDependencyTests(unittest.TestCase):
    def test_native_operations_use_the_operating_system_boundary(self) -> None:
        boundary = ROOT / "pm/utils/operating_system.py"
        problems: list[str] = []
        paths = (python_files("pm") + python_files("simulation") + python_files("workflows")
                 + python_files("dev") + python_files("tests") + python_files("test_data")
                 + sorted(ROOT.glob("*.py")))
        for path in paths:
            if path == boundary:
                continue
            relative = path.relative_to(ROOT).as_posix()
            tree = ast.parse(path.read_text(encoding="utf-8-sig"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for imported in node.names:
                        if imported.name.split(".")[0] in {"ctypes", "msvcrt", "fcntl"}:
                            problems.append(f"{relative}:{node.lineno} imports native API {imported.name}")
                elif isinstance(node, ast.ImportFrom) and node.module:
                    if node.module.split(".")[0] in {"ctypes", "msvcrt", "fcntl"}:
                        problems.append(f"{relative}:{node.lineno} imports native API {node.module}")
                elif isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
                    if node.value.id == "os" or (node.value.id == "sys" and node.attr == "platform"):
                        problems.append(f"{relative}:{node.lineno} accesses {node.value.id}.{node.attr}")
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                    function = node.func
                    if not isinstance(function.value, ast.Name):
                        continue
                    native_call = (function.value.id == "subprocess" and function.attr in {"Popen", "run", "check_output"})
                    native_call = native_call or (function.value.id == "signal" and function.attr == "signal")
                    native_call = native_call or (function.value.id == "asyncio" and function.attr == "create_subprocess_exec")
                    if native_call:
                        problems.append(f"{relative}:{node.lineno} calls {function.value.id}.{function.attr}")
        self.assertEqual(problems, [])

    def test_runtime_packages_import_only_allowed_runtime_packages(self):
        problems = []
        for path in python_files("pm"):
            relative = path.relative_to(ROOT).as_posix()
            parts = path.relative_to(ROOT / "pm").parts
            name = parts[0].removesuffix(".py")
            package = name if len(parts) > 1 or name in LEAF_MODULES else None
            for line, module in imports(path):
                head = module.split(".")
                if head[0] != "pm" or len(head) < 2 or package is None:
                    continue
                if package in LEAF_MODULES:
                    problems.append(f"{relative}:{line} leaf module pm.{package} imports {module}")
                elif (head[1] not in ALLOWED_IN_PM.get(package, EVERYTHING_IN_PM) | LEAF_MODULES
                      and module not in COMPILER_BOUNDARY_IMPORTS.get(relative, frozenset())):
                    problems.append(f"{relative}:{line} pm.{package} imports {module}")
        self.assertEqual(problems, [])

    def test_pure_compiler_transforms_have_no_io_dependencies(self) -> None:
        compiler = ROOT / "pm/context_render/compiler"
        transforms = ("plan", "ranking", "graph", "eligibility", "pools", "presentation")
        for name in transforms:
            for line, module in imports(compiler / f"{name}.py"):
                package = module.split(".")[0]
                self.assertNotIn(package, {"httpx", "requests", "sqlite3", "subprocess", "socket", "threading"},
                                 f"{name}:{line} imports {module} into pure selection or rendering.")

    def test_runtime_never_imports_workflows_or_development_code(self):
        problems = []
        for path in python_files("pm"):
            relative = path.relative_to(ROOT).as_posix()
            for line, module in imports(path):
                if module.split(".")[0] in LOCAL_ROOTS - {"pm"} and (relative, module) not in KNOWN_VIOLATIONS:
                    problems.append(f"{relative}:{line} imports {module}")
        self.assertEqual(problems, [])

    def test_known_violations_still_exist(self):
        """Remove an allowlist entry as soon as its import is gone."""
        found = {(path.relative_to(ROOT).as_posix(), module)
                 for path in python_files("pm") for _, module in imports(path)}
        self.assertEqual(KNOWN_VIOLATIONS - found, set())


#: Workflow libraries have no manifest; several workflows share them.
LIBRARIES = {"public_speech", "minecraft_body", "entity_context"}
#: Libraries may build on accepted cognition state.
LIBRARY_MAY_IMPORT = LIBRARIES | {"main_cognition"}
#: Known library -> task-workflow imports. Do not add entries.
KNOWN_LIBRARY_COUPLINGS = {
    ("workflows/public_speech/reply_recovery.py", "workflows.minecraft_project.acceptance"),
    ("workflows/public_speech/reply_recovery.py", "workflows.minecraft.specialist_session"),
}


class WorkflowDependencyTests(unittest.TestCase):
    def test_libraries_import_no_task_workflow(self):
        problems, found = [], set()
        for library in sorted(LIBRARIES):
            for path in python_files(f"workflows/{library}"):
                relative = path.relative_to(ROOT).as_posix()
                for line, module in imports(path):
                    head = module.split(".")
                    if head[0] != "workflows" or len(head) < 2 or head[1] in LIBRARY_MAY_IMPORT:
                        continue
                    found.add((relative, module))
                    if (relative, module) not in KNOWN_LIBRARY_COUPLINGS:
                        problems.append(f"{relative}:{line} imports {module}")
        self.assertEqual(problems, [])
        self.assertEqual(KNOWN_LIBRARY_COUPLINGS - found, set())

    def test_only_entry_points_import_the_assembly(self):
        problems = []
        for path in python_files("workflows") + python_files("pm"):
            for line, module in imports(path):
                if module == "workflows.companion":
                    problems.append(f"{path.relative_to(ROOT).as_posix()}:{line}")
        self.assertEqual(problems, [])

    def test_workflows_never_import_tests_or_development_code(self):
        problems = []
        for path in python_files("workflows"):
            if "tests" in path.relative_to(ROOT / "workflows").parts:
                continue
            for line, module in imports(path):
                if module.split(".")[0] in {"tests", "dev"}:
                    problems.append(f"{path.relative_to(ROOT).as_posix()}:{line} imports {module}")
        self.assertEqual(problems, [])


if __name__ == "__main__":
    unittest.main()
