"""Inspect a compiled prompt or rebuild its exact wire request without starting inference."""
from __future__ import annotations

import argparse
from difflib import unified_diff
from hashlib import sha256
from pathlib import Path
import sys
from typing import Literal

from pydantic import BaseModel
from pm.context_render.compiler import ResolvedSpec
from pm.context_render.compiler_trace import (AttemptReceipt, BuildListing, BuildTiming, ReplayService, SavedBuild, TraceStore)
from pm.llm.compiler_exchange import HttpAttempt


class InspectionRequest(BaseModel):
    operation: Literal["inspect", "compare", "export-case", "replay"]
    database: Path | None
    case_file: Path | None
    build_id: str | None
    prompt_id: str | None
    against_database: Path | None
    against: str | None
    mode: Literal["exact", "reselect"]
    spec: Path | None
    output: Path | None
    full: bool
    failures: bool


class CapturedAttempt(BaseModel):
    attempt: AttemptReceipt
    posts: tuple[HttpAttempt, ...]


class CaseContents(BaseModel):
    format_version: Literal[1] = 1
    build: SavedBuild
    input_json: str | None
    attempts: tuple[CapturedAttempt, ...]
    child_builds: tuple[SavedBuild, ...] = ()
    timings: tuple[BuildTiming, ...] = ()


class ExportedCase(BaseModel):
    contents: CaseContents
    content_hash: str

    @classmethod
    def seal(cls, contents: CaseContents) -> ExportedCase:
        encoded = contents.model_dump_json().encode("utf-8")  # pm-lint: allow PM007 -- sealed portable case file
        return cls(contents=contents, content_hash=sha256(encoded).hexdigest())

    def checked_contents(self) -> CaseContents:
        # A newer reader may supply additional defaults. Hash exactly the fields
        # present in the sealed file so those defaults do not invalidate old receipts.
        original = self.contents.model_dump_json(exclude_unset=True).encode("utf-8")  # pm-lint: allow PM007 -- reproduce the portable file seal
        if sha256(original).hexdigest() != self.content_hash:
            raise ValueError("The case artifact failed its SHA-256 integrity check.")
        return self.contents


def inspection_request(argv: list[str]) -> InspectionRequest:
    parser = argparse.ArgumentParser(description=__doc__, epilog="Compare frozen estimates with provider usage using calibrate-tokens --db TRACE.sqlite.")
    parser.add_argument("operation", choices=("inspect", "compare", "export-case", "replay"))
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--db", dest="database", type=Path)
    source.add_argument("--case-file", type=Path, help="Rebuild an exported case without accessing a ghost database")
    parser.add_argument("--against-db", dest="against_database", type=Path)
    parser.add_argument("--build-id")
    parser.add_argument("--prompt-id")
    parser.add_argument("--against", help="Second build ID for comparison")
    parser.add_argument("--mode", choices=("exact", "reselect"), default="exact")
    parser.add_argument("--spec", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--failures", action="store_true", help="Inspect captured preparation or fitting failures")
    parser.add_argument("--full", action="store_true", help="Include frozen inputs, exact wire and raw attempts")
    return InspectionRequest.model_validate(parser.parse_args(argv), from_attributes=True)


def inspect_build(store: TraceStore, saved: SavedBuild) -> str:
    prompt = saved.built
    budget = prompt.budget
    lines = [f"{saved.plan.contract.prompt_id}  {prompt.build_id}",
             f"Model {prompt.binding.model_id}  {prompt.binding.endpoint_id}",
             f"Bundle {prompt.binding.bundle_id}  generation {prompt.binding.activation_generation}",
             f"Snapshot {prompt.snapshot_id}  request {saved.request_hash}",
             f"{budget.estimated_tokens}/{budget.input_ceiling} estimated input tokens, "
             f"{budget.mandatory_tokens} mandatory, {budget.reserved_output_tokens} reserved output, "
             f"{budget.protocol_tokens} protocol, {budget.correction_tokens} repair.",
             "", "Decisions (source, key, score, outcome)"]
    for row in prompt.decisions:
        lines.append(f"{row.source:<14} {row.key:<26} {row.score:7.3f}  {row.reason}")
    lines.extend(["", "Field citation grants"])
    for grant in prompt.citations.fields:
        lines.append(f"{grant.field}  {', '.join(target.display for target in grant.targets)}")
    for timing in store.timings(prompt.build_id):
        bound = "unobserved" if timing.binding_seconds is None else f"{timing.binding_seconds:.3f}s"
        lines.append(f"Build timing | binding {bound}, preparation {timing.preparation_seconds:.3f}s, "
                     f"selection {timing.selection_seconds:.3f}s, encoding {timing.encoding_seconds:.3f}s, "
                     f"storage {timing.storage_seconds:.3f}s")
    for attempt in store.chain_attempts(prompt.build_id):
        usage = attempt.usage
        lines.append(f"Attempt {attempt.attempt_id} {attempt.status}, {attempt.elapsed_seconds}s, "
                     f"provider {attempt.provider}, tokens {usage.prompt_tokens if usage else None} in / "
                     f"{usage.completion_tokens if usage else None} out")
        if attempt.diagnostic:
            lines.append(attempt.diagnostic)
    return "\n".join(lines)


def list_builds(builds: tuple[BuildListing, ...]) -> str:
    return "\n".join(f"{row.created_utc}  {row.prompt_id}  {row.build_id}" for row in builds)


def inspection(request: InspectionRequest) -> str:
    if request.case_file is not None:
        archive = ExportedCase.model_validate_json(request.case_file.read_bytes())
        case = archive.checked_contents()
        if request.operation != "replay" or request.mode != "exact":
            raise ValueError("A case file supports exact replay.")
        if request.build_id is not None and request.build_id != case.build.built.build_id:
            raise ValueError("The exported case has a different build ID.")
        rebuilt = ReplayService.rebuild_exact(case.build)
        for child in case.child_builds:
            ReplayService.rebuild_exact(child)
        return f"exact {rebuilt.build_id}\n{rebuilt.rendered.raw_text}"
    if request.database is None:
        raise ValueError("An inspection requires a database or sealed case file.")
    store = TraceStore(request.database, read_only=True)
    if request.failures:
        if request.operation != "inspect":
            raise ValueError("--failures belongs to inspect.")
        return "\n".join(failure.model_dump_json(indent=2) for failure in store.failures(request.prompt_id))  # pm-lint: allow PM007 -- owner failure inspection
    if request.build_id is None:
        if request.operation != "inspect":
            raise ValueError(f"{request.operation} requires --build-id.")
        return list_builds(store.builds(request.prompt_id))
    saved = store.load(request.build_id)
    if request.prompt_id is not None and saved.plan.contract.prompt_id != request.prompt_id:
        raise ValueError("The chosen build has a different prompt ID.")
    if request.operation == "replay":
        service = ReplayService(store)
        if request.mode == "exact":
            rebuilt = service.render_exact(request.build_id)
        else:
            if request.spec is None:
                raise ValueError("Reselection requires a candidate --spec file.")
            rebuilt = service.reselect(request.build_id, ResolvedSpec.load(request.spec))
        return f"{request.mode} {rebuilt.build_id}\n{rebuilt.rendered.raw_text}"
    if request.operation == "compare":
        if request.against is None:
            raise ValueError("Comparison requires --against BUILD_ID.")
        second_store = TraceStore(request.against_database, read_only=True) if request.against_database else store
        second = second_store.load(request.against)
        first_text = inspect_build(store, saved) + "\n" + saved.built.rendered.raw_text
        second_text = inspect_build(second_store, second) + "\n" + second.built.rendered.raw_text
        return "\n".join(unified_diff(first_text.splitlines(), second_text.splitlines(),
                                      request.build_id, request.against, lineterm=""))
    if request.operation == "export-case" or request.full:
        ReplayService(store).render_exact(request.build_id)
        receipts = tuple(CapturedAttempt(attempt=row, posts=store.posts(row.attempt_id))
                         for row in store.chain_attempts(request.build_id))
        child_ids = dict.fromkeys(item.attempt.build_id for item in receipts if item.attempt.build_id != request.build_id)
        children = tuple(store.load(child_id) for child_id in child_ids)
        for child in children:
            ReplayService.rebuild_exact(child)
        contents = CaseContents(build=saved, input_json=store.workflow_input(request.build_id),
                                attempts=receipts, child_builds=children, timings=store.timings(request.build_id))
        return ExportedCase.seal(contents).model_dump_json(indent=2)  # pm-lint: allow PM007 -- owner inspection and sealed local case export
    return inspect_build(store, saved)


def main(argv: list[str]) -> int:
    if argv and argv[0] == "backfill-briefs":
        from dev.tools.compiler_briefs import main as brief_main
        return brief_main(argv[1:])
    if argv and argv[0] == "calibrate-tokens":
        from dev.tools.compiler_token_calibration import main as calibration_main
        return calibration_main(argv[1:])
    from dev.tools.compiler_study import STUDY_COMMANDS
    if argv and argv[0] in STUDY_COMMANDS:
        from dev.tools.compiler_study import main as study_main
        return study_main(argv)
    request = inspection_request(argv)
    output = inspection(request)
    if request.output is None:
        print(output)
    else:
        request.output.write_text(output + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
