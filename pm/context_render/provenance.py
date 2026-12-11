"""Source coordinates recorded at an emitting Python expression and resolved against the working repository."""

from __future__ import annotations

import ast
from collections.abc import Callable, Generator
from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import subprocess
import sys
from types import FrameType
from inspect import currentframe, isfunction
from typing import ParamSpec, TypeVar

from pydantic import BaseModel, ConfigDict

REPOSITORY = Path(__file__).resolve().parents[2]
Parameters = ParamSpec("Parameters")
Return = TypeVar("Return")


class CodeSite(BaseModel):
    model_config = ConfigDict(frozen=True)
    path: str
    symbol: str
    line: int

    @classmethod
    def definition(cls, function: Callable[Parameters, Return]) -> CodeSite:  # pm-lint: allow PM003 -- inspect the emitting function's CPython code coordinates
        """Inspect the concrete renderer without wrapping it or changing its call signature."""
        if not isfunction(function):
            raise TypeError("Only a Python function has a renderer source location.")
        code = function.__code__
        return cls(path=Path(code.co_filename).resolve().relative_to(REPOSITORY).as_posix(),
                   symbol=code.co_qualname, line=code.co_firstlineno)

    @classmethod
    def here(cls) -> CodeSite:
        capture = currentframe()
        assert capture is not None and capture.f_back is not None
        frame = capture.f_back
        del capture  # Drop the self-reference before the source frame returns.
        return cls(path=Path(frame.f_code.co_filename).resolve().relative_to(REPOSITORY).as_posix(),
                   symbol=frame.f_code.co_qualname, line=frame.f_lineno)


def render_field(function: Callable[Parameters, Return]) -> Callable[Parameters, Return]:  # pm-lint: allow PM003 -- identity decorator for source inspection
    """Mark a renderer of an individual value. The original Python frame remains visible in the IDE."""
    return function


def render_section(function: Callable[Parameters, Return]) -> Callable[Parameters, Return]:  # pm-lint: allow PM003 -- identity decorator for source inspection
    """Mark a renderer that combines evidence into a larger context section."""
    return function


class RuleReturn(BaseModel):
    model_config = ConfigDict(frozen=True)
    site: CodeSite
    category: str
    text: str
    caller: CodeSite | None
    source_digest: str


class RuleCapture:
    """Observe actual returns of decorated source functions inside one synchronous operation.

    The CPython profile hook is thread-local and scoped to the with-block. No model or
    workflow behavior depends on it. Pre-existing profilers retain ownership of their hooks.
    """

    def __init__(self, files: tuple[Path, ...]) -> None:
        self.rules: dict[tuple[str, str, int], str] = {}  # pm-lint: allow PM004 -- classify source definitions by file, symbol, and first line
        self.digests: dict[str, str] = {}  # pm-lint: allow PM004 -- normalized Python source digests indexed by local path
        self.returns: list[RuleReturn] = []
        self.warning = ""
        for path in files:
            body = path.read_text(encoding="utf-8-sig")
            local_path = str(path.resolve()).casefold()
            self.digests[local_path] = sha256(body.encode()).hexdigest()
            tree = ast.parse(body)
            for node in ast.walk(tree):
                if isinstance(node, ast.FunctionDef):
                    for tag in node.decorator_list:
                        if isinstance(tag, ast.Name) and tag.id in ("render_field", "render_section"):
                            first_line = min(decorator.lineno for decorator in node.decorator_list)
                            self.rules[(local_path, node.name, first_line)] = tag.id

    def observe(self, frame: FrameType, event: str, result: object) -> None:  # pm-lint: allow PM002 -- CPython supplies arbitrary return values to profile hooks
        """Adapter for CPython's profile callback. Only explicitly tagged text results enter the database."""
        if event != "return" or not isinstance(result, str):
            return
        code = frame.f_code
        category = self.rules.get((code.co_filename.casefold(), code.co_name, code.co_firstlineno))
        if category is None:
            return
        site = CodeSite(path=Path(code.co_filename).relative_to(REPOSITORY).as_posix(), symbol=code.co_qualname, line=frame.f_lineno)
        caller = frame.f_back
        parent = None
        if caller and Path(caller.f_code.co_filename).is_relative_to(REPOSITORY):
            parent = CodeSite(path=Path(caller.f_code.co_filename).relative_to(REPOSITORY).as_posix(),
                              symbol=caller.f_code.co_qualname, line=caller.f_lineno)
        self.returns.append(RuleReturn(site=site, category=category, caller=parent, text=result,
                                       source_digest=self.digests[code.co_filename.casefold()]))

    @contextmanager
    def recording(self) -> Generator[None, None, None]:
        if sys.getprofile() is not None:
            self.warning = "Another Python profiler owned this thread. Upstream renderer returns were not captured."
            yield
            return
        sys.setprofile(self.observe)  # pm-lint: allow PM003 -- CPython requires a per-thread profile callback
        try:
            yield
        finally:
            sys.setprofile(None)


@dataclass(frozen=True, slots=True)
class SourceRevision:
    path: str
    local_path: str
    commit: str
    state: str
    body: str


def source_revisions(files: tuple[Path, ...]) -> list[SourceRevision]:
    """Git metadata is optional. The digest covers the normalized source shown in the inspector."""
    paths = [file.resolve().relative_to(REPOSITORY).as_posix() for file in files]
    commit = ""
    dirty: set[str] = set()
    known = False
    tracked: set[str] = set()
    try:
        head = subprocess.run(["git", "rev-parse", "--verify", "HEAD"], cwd=REPOSITORY, capture_output=True, check=False)
        status = subprocess.run(["git", "status", "--porcelain=v1", "--no-renames", "-z", "--untracked-files=all", "--", *paths],
                                cwd=REPOSITORY, capture_output=True, check=False)
        if head.returncode == 0:
            commit = head.stdout.decode("ascii").strip()
            tree = subprocess.run(["git", "ls-tree", "-r", "-z", "--name-only", commit, "--", *paths],
                                  cwd=REPOSITORY, capture_output=True, check=False)
            tracked = {name.decode("utf-8") for name in tree.stdout.split(b"\0") if name}
        if status.returncode == 0:
            dirty = {entry[3:].decode("utf-8") for entry in status.stdout.split(b"\0") if entry}
            known = True
    except FileNotFoundError:
        pass  # The preview still has a captured source when Git is unavailable.
    versions: list[SourceRevision] = []
    for path in paths:
        local = REPOSITORY / path
        revision = commit if path in tracked and known else ""
        state = "committed"
        if not revision:
            state = "unversioned"
        elif path in dirty:
            state = "working tree"
        versions.append(SourceRevision(path, str(local), revision, state, local.read_text(encoding="utf-8-sig")))
    return versions


def current_source(path: str) -> str | None:
    """Only preview repository-owned Python and recipe files. Symlinks may not escape the checkout."""
    relative = Path(path)
    if relative.is_absolute() or ".." in relative.parts or relative.parts[:1] not in (("pm",), ("workflows",)):
        raise ValueError(f"Outside the debugger source roots: {path!r}.")
    local = (REPOSITORY / relative).resolve()
    if not any(local.is_relative_to(REPOSITORY / root) for root in ("pm", "workflows")) or local.suffix not in (".py", ".yaml"):
        raise ValueError(f"Invalid source path {path!r}.")
    return local.read_text(encoding="utf-8-sig") if local.is_file() else None
