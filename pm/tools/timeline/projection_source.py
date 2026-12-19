"""Inspect archived Python selectors and renderer returns for a compiled projection."""
from __future__ import annotations

import ast
from difflib import unified_diff
from hashlib import sha256
from pathlib import PurePosixPath
import sqlite3
from typing import Literal

from pydantic import BaseModel
import yaml

from pm.context_render.compiler_trace import RenderObservation, SourceFileReceipt, TraceStore
from pm.context_render.provenance import REPOSITORY, RuleReturn, current_source


class ProjectionSymbol(BaseModel):
    symbol: str
    kind: Literal["recipe declaration", "selector", "selected branch", "observed renderer"]
    condition: str = ""
    line: int
    end_line: int
    code: str


class ProjectionFile(BaseModel):
    path: str
    digest: str
    origin: Literal["captured", "working copy"]
    commit: str
    state: str
    symbols: list[ProjectionSymbol]


class ProjectionSource(BaseModel):
    projection: str | None
    build: str
    observation: int | None
    files: list[ProjectionFile]
    warning: str

    def diff_text(self, other: ProjectionSource) -> list[str]:
        shared = {(file.path, part.symbol, part.code) for file in other.files for part in file.symbols
                  if part.kind == "selector"}
        lines: list[str] = []
        for file in self.files:
            for part in file.symbols:
                if part.kind == "selector" and (file.path, part.symbol, part.code) in shared:
                    continue
                lines.append(f"# {file.path} · {part.symbol} · {part.kind} {part.condition}".rstrip())
                lines.extend(part.code.splitlines())
        return lines


class ProjectionComparison(BaseModel):
    before: ProjectionSource
    after: ProjectionSource
    lines: list[str]

    @classmethod
    def compare(cls, before: ProjectionSource, after: ProjectionSource) -> ProjectionComparison:
        lines = unified_diff(before.diff_text(after), after.diff_text(before),
                             fromfile=before.projection or "Default projection",
                             tofile=after.projection or "Default projection", lineterm="")
        return cls(before=before, after=after, lines=list(lines))


def projection_reference(node: ast.AST) -> bool:
    return ((isinstance(node, ast.Name) and node.id == "projection") or
            (isinstance(node, ast.Attribute) and node.attr == "projection"))


def recipe_declarations(source: str, projection: str | None) -> list[ProjectionSymbol]:
    if projection is None:
        return []
    loader = yaml.CSafeLoader(source)
    try:
        root = loader.get_single_node()
    finally:
        loader.dispose()
    if not isinstance(root, yaml.MappingNode):
        return []
    result: list[ProjectionSymbol] = []
    for key, value in root.value:
        if (isinstance(key, yaml.ScalarNode) and key.value == "projection"
                and isinstance(value, yaml.ScalarNode) and value.value == projection):
            start = key.start_mark
            end = value.end_mark
            result.append(ProjectionSymbol(symbol="projection", kind="recipe declaration",
                line=start.line + 1, end_line=end.line + 1, code=source[start.index:end.index]))
    return result


class SelectorBranches:
    def __init__(self, source: str, symbol: str, projection: str | None) -> None:
        self.source = source
        self.lines = source.splitlines()
        self.symbol = symbol
        self.projection = projection
        self.flags: dict[str, bool] = {}  # pm-lint: allow PM004 -- Boolean selector variables indexed by their Python names
        self.parts: list[ProjectionSymbol] = []

    def depends_on_projection(self, expression: ast.expr) -> bool:
        return any(projection_reference(node) or (isinstance(node, ast.Name) and node.id in self.flags)
                   for node in ast.walk(expression))

    def truth(self, expression: ast.expr) -> bool | None:
        if isinstance(expression, ast.Name):
            return self.flags.get(expression.id)
        if isinstance(expression, ast.Compare) and len(expression.ops) == 1 and projection_reference(expression.left):
            value = expression.comparators[0]
            if isinstance(value, ast.Constant) and (isinstance(value.value, str) or value.value is None):
                if isinstance(expression.ops[0], (ast.Eq, ast.Is)):
                    return self.projection == value.value
                if isinstance(expression.ops[0], (ast.NotEq, ast.IsNot)):
                    return self.projection != value.value
        if isinstance(expression, ast.UnaryOp) and isinstance(expression.op, ast.Not):
            operand = self.truth(expression.operand)
            return None if operand is None else not operand
        if isinstance(expression, ast.BoolOp):
            values = [self.truth(term) for term in expression.values]
            if isinstance(expression.op, ast.And):
                return False if False in values else None if None in values else True
            return True if True in values else None if None in values else False
        return None

    def read(self, function: ast.FunctionDef | ast.AsyncFunctionDef) -> list[ProjectionSymbol]:
        # Only unconditional, single-assignment flags can stand in for the projection.
        assigned = [target.id for target in ast.walk(function) if isinstance(target, ast.Name) and isinstance(target.ctx, ast.Store)]
        for statement in function.body:
            if isinstance(statement, ast.Assign) and len(statement.targets) == 1 and isinstance(statement.targets[0], ast.Name):
                name = statement.targets[0].id
                known = self.truth(statement.value)
                if known is not None and assigned.count(name) == 1:
                    self.flags[name] = known
        for statement in function.body:
            self.inspect_node(statement)
        return self.parts

    def inspect_node(self, node: ast.AST) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            return
        if isinstance(node, (ast.If, ast.IfExp)) and self.depends_on_projection(node.test):
            known = self.truth(node.test)
            guard = ast.unparse(node.test)
            for positive in (True, False):
                if known is not None and known != positive:
                    continue
                chosen = node.body if positive else node.orelse
                condition = guard if positive else f"else ({guard})"
                if known is None:
                    condition += " · depends on input"
                if isinstance(chosen, list):
                    if not chosen:
                        continue
                    line = chosen[0].lineno
                    end = chosen[-1].end_lineno or chosen[-1].lineno
                    code = "\n".join(self.lines[line-1:end])
                    children = chosen
                else:
                    line = chosen.lineno
                    end = chosen.end_lineno or line
                    code = ast.get_source_segment(self.source, chosen) or ast.unparse(chosen)
                    children = [chosen]
                self.parts.append(ProjectionSymbol(symbol=self.symbol, kind="selected branch", condition=condition,
                                                   line=line, end_line=end, code=code))
                for child in children:
                    self.inspect_node(child)
            return
        for child in ast.iter_child_nodes(node):
            self.inspect_node(child)


def find_symbols(source: str, projection: str | None, witnessed: set[str]) -> list[ProjectionSymbol]:
    result: list[ProjectionSymbol] = []
    lines = source.splitlines()
    tree = ast.parse(source)
    functions: list[tuple[str, ast.FunctionDef | ast.AsyncFunctionDef]] = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            functions.append((node.name, node))
        elif isinstance(node, ast.ClassDef):
            for method in node.body:
                if isinstance(method, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    functions.append((f"{node.name}.{method.name}", method))
    for symbol, function in functions:
        has_selector = any(isinstance(expr, ast.Compare) and projection_reference(expr.left) for expr in ast.walk(function))
        if not has_selector and symbol not in witnessed:
            continue
        line = min((tag.lineno for tag in function.decorator_list), default=function.lineno)
        end = function.end_lineno or function.lineno
        result.append(ProjectionSymbol(symbol=symbol, kind="selector" if has_selector else "observed renderer",
                                       line=line, end_line=end, code="\n".join(lines[line-1:end])))
        if has_selector:
            result.extend(SelectorBranches(source, symbol, projection).read(function))
    return result


class ProjectionInspector:
    def __init__(self, database: sqlite3.Connection, store: TraceStore, tables: set[str]) -> None:
        self.database = database
        self.store = store
        self.tables = tables

    def inspect_build(self, build: str, requested_observation: int = 0) -> ProjectionSource:
        row = None
        if "compiler_build_overviews" in self.tables:
            row = self.database.execute("""SELECT b.prompt_id,o.projection FROM compiler_builds b JOIN
                compiler_build_overviews o USING(build_id) WHERE b.build_id=?""", (build,)).fetchone()
        if row is None:
            spec = self.store.load(build).plan.spec
            prompt_id, projection = spec.prompt_id, spec.projection
        else:
            prompt_id, projection = row
        observation: RenderObservation | None = None
        observation_id: int | None = None
        if "compiler_render_observations" in self.tables:
            row = self.database.execute("""SELECT id,digest FROM compiler_render_observations
                WHERE build_id=? AND (?=0 OR id=?) ORDER BY id DESC LIMIT 1""",
                (build, requested_observation, requested_observation)).fetchone()
            if row:
                observation_id = row[0]
                observation = RenderObservation.model_validate_json(self.store.artifact_body(self.database, row[1]))
        if requested_observation and observation is None:
            raise KeyError(f"No observation {requested_observation} for build {build}.")
        notes: list[str] = []
        returns: dict[str, set[str]] = {}  # pm-lint: allow PM004 -- witnessed symbols indexed by source digest
        if observation:
            revisions = observation.sources
            rule_digests = observation.returns
            if observation.tracing_warning:
                notes.append(observation.tracing_warning)
        else:
            revisions = self.legacy_sources(build)
            rule_digests = []
            if "compiler_rule_returns" in self.tables:
                rule_digests = [record[0] for record in self.database.execute(
                    "SELECT digest FROM compiler_rule_returns WHERE build_id=?", (build,))]
            if revisions:
                notes.append("This archive records sources by build without a per-render observation.")
        for digest in rule_digests:
            witness = RuleReturn.model_validate_json(self.store.artifact_body(self.database, digest))
            returns.setdefault(witness.source_digest, set()).add(witness.site.symbol)
        files: list[ProjectionFile] = []
        declarations: list[ProjectionFile] = []
        for revision in revisions:
            is_recipe = revision.path.endswith((".yaml", ".yml"))
            if not revision.path.endswith(".py") and not is_recipe:
                continue
            body = self.store.artifact_body(self.database, revision.digest)
            if is_recipe:
                symbols = recipe_declarations(body, projection)
            else:
                symbols = find_symbols(body, projection, returns.get(revision.digest, set()))
            if symbols:
                file = ProjectionFile(path=revision.path, digest=revision.digest, origin="captured",
                                      commit=revision.commit_hash, state=revision.state, symbols=symbols)
                if is_recipe:
                    declarations.append(file)
                else:
                    files.append(file)
        if not declarations and projection is not None and prompt_id.isidentifier():
            directory = REPOSITORY / "workflows" / prompt_id
            recorded_paths = {revision.path for revision in revisions}
            for candidate in sorted(directory.glob("*.yaml")):
                path = candidate.relative_to(REPOSITORY).as_posix()
                if path in recorded_paths:
                    continue
                current = current_source(path)
                if current is None:
                    continue
                symbols = recipe_declarations(current, projection)
                if symbols:
                    declarations.append(ProjectionFile(path=path, digest=sha256(current.encode()).hexdigest(),
                                        origin="working copy", commit="", state="current checkout", symbols=symbols))
            if declarations:
                notes.append("A matching YAML declaration was found only in the current checkout.")
        selectors = [part for file in files for part in file.symbols if part.kind == "selector"]
        if not selectors:
            path = PurePosixPath("workflows", prompt_id, "projection.py").as_posix()
            if prompt_id.isidentifier() and not any(revision.path == path for revision in revisions):
                current = current_source(path)
                if current is not None:
                    symbols = find_symbols(current, projection, set())
                    if symbols:
                        files.append(ProjectionFile(path=path, digest=sha256(current.encode()).hexdigest(),
                                     origin="working copy", commit="", state="current checkout", symbols=symbols))
                        notes.append("The projection source was unavailable in the capture. The selector shown comes from the current checkout.")
            if not any(part.kind == "selector" for file in files for part in file.symbols):
                notes.append("No projection selector was identified in the available source.")
        return ProjectionSource(projection=projection, build=build, observation=observation_id, files=declarations + files,
                                warning=" ".join(notes))

    def legacy_sources(self, build: str) -> list[SourceFileReceipt]:
        if "compiler_build_sources" not in self.tables:
            return []
        if "compiler_source_versions" in self.tables:
            rows = self.database.execute("""SELECT s.path,s.digest,v.local_path,v.commit_hash,v.state
                FROM compiler_build_sources s LEFT JOIN compiler_source_versions v USING(build_id,path,digest)
                WHERE s.build_id=? ORDER BY s.path,s.digest,v.rowid DESC""", (build,))
        else:
            rows = self.database.execute("""SELECT path,digest,NULL,NULL,NULL FROM compiler_build_sources
                WHERE build_id=? ORDER BY path,digest""", (build,))
        result: list[SourceFileReceipt] = []
        seen: set[tuple[str, str]] = set()
        for path, digest, local, commit, state in rows:
            if (path, digest) not in seen:
                result.append(SourceFileReceipt(path=path, digest=digest, local_path=local or "",
                                                commit_hash=commit or "", state=state or "not recorded"))
                seen.add((path, digest))
        return result
