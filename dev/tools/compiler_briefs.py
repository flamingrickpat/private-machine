"""Backfill bounded extractive BRIEF views for nominated records from an archived grant.

Run python -m dev.tools.prompt_compiler backfill-briefs --help. The printed
recipe belongs in the source policy's brief field. Its preferred_detail and
alternatives decide when the compiler may render the variant.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
from threading import Event
from time import time
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, model_validator

from pm.utils.llm_validation import format_error
from pm.context_render.compiler.briefs import BriefRejected, BriefSource
from pm.context_render.compiler.contracts import (
    BriefRecipe, BuildSnapshot, Candidate, ExecutionBinding, ProtectedLiteral, ResolvedSpec, TaskContract,
)
from pm.context_render.compiler_briefs import BriefArtifact, BriefStore
from pm.context_render.compiler_trace import ReplayService, SavedBuild, TraceStore
from pm.context_render.turns import Role, Turn
from pm.host.durable_files import ProcessLock
from pm.llm.activation import ModelActivation
from pm.llm.compiler_exchange import StudyPostBudget
from pm.llm.completion import AnswerAttemptsExhausted
from pm.llm.config import load_config, resolve_connection
from pm.llm.generation import GenerationSettings
from pm.llm.prompt_compiler import CompilerRuntime
from pm.llm.session import ModelSession
from pm.llm.stage_model import LazyStageModel


class BriefCommand(BaseModel):
    database: Path
    build_id: str
    key: tuple[str, ...] = Field(min_length=1,max_length=32)
    selector: Literal["lead","model"]
    config: Path
    max_selected: int = Field(ge=1,le=32)
    protect: tuple[str,...]
    deadline_seconds: int = Field(ge=1,le=3600)
    recipe_out: Path | None


class SentenceGrant(BaseModel):
    eligible: tuple[int,...]
    maximum: int


class SentenceChoice(BaseModel):
    model_config = ConfigDict(extra="forbid")
    indices: tuple[int,...]

    @model_validator(mode="after")
    def authorized_indices(self, info: ValidationInfo) -> SentenceChoice:
        grant = info.context
        if not isinstance(grant,SentenceGrant):
            raise TypeError("Sentence selection requires its exact source grant.")
        if len(set(self.indices)) != len(self.indices) or len(self.indices) > grant.maximum or set(self.indices)-set(grant.eligible):
            raise ValueError(f"Choose at most {grant.maximum} distinct indices from {grant.eligible}.")
        return self


class BriefBackfill:
    def __init__(self, command: BriefCommand) -> None:
        self.command = command
        self.trace = TraceStore(command.database,read_only=True)
        self.store = BriefStore(self.trace.path)
        self.saved: SavedBuild = self.trace.load(command.build_id)
        ReplayService.rebuild_exact(self.saved)
        self.runtime: CompilerRuntime | None = None
        self.binding: ExecutionBinding | None = None
        writer_profile = "local-extractive-v1"
        if command.selector == "model":
            config = load_config(command.config)
            connection = resolve_connection(config)
            connection = connection.model_copy(update={"compiler_timeout_seconds":float(command.deadline_seconds)})  # pm-lint: allow PM005 -- explicit command deadline
            model = LazyStageModel(connection,ModelActivation())
            self.runtime = CompilerRuntime(ModelSession(model,cancel=Event()),self.trace.path)
            self.binding = self.runtime.bind("compiler_brief_writer",SentenceChoice,
                GenerationSettings(temperature=0,enable_thinking=False,max_tokens=512,fresh_sample=True),seed=47)
            writer_profile = self.binding.model_profile
        protected: list[ProtectedLiteral] = []
        for item in command.protect:
            name,sep,text = item.partition("=")
            if not sep:
                raise ValueError("--protect takes FIELD=EXACT-LITERAL.")
            protected.append(ProtectedLiteral(field=name,text=text))
        self.recipe = BriefRecipe(selector=command.selector,writer_profile=writer_profile,
                                  max_selected=command.max_selected,protect=tuple(protected))

    def backfill(self, key: str) -> BriefArtifact:
        snapshot = self.saved.snapshot
        snapshot.validate_read_grant(self.saved.plan.contract)
        candidate = next((item for item in snapshot.candidates if item.key == key),None)
        if candidate is None:
            raise ValueError(f"{key} is outside captured build {self.command.build_id}.")
        record = next((row for row in snapshot.records if row.identity.key.record_id == candidate.record_id),None)
        source = BriefSource.authorize(candidate,record,self.recipe,snapshot.grant)
        lock_path = self.trace.path.parent / "compiler-brief-locks" / (source.identity.fingerprint()+".lock")
        with ProcessLock(lock_path):
            prior = self.store.begin(source,self.command.build_id)
            if prior.status != "pending":
                return prior
            required: tuple[int,...] = ()
            selected: tuple[int,...] = ()
            writer_build = prior.writer_build_id
            try:
                sentences = source.sentences()
                required = tuple(item.index for item in sentences if item.protected)
                eligible = tuple(item.index for item in sentences if not item.protected)
                remaining = min(self.recipe.max_selected-len(required),max(0,len(eligible)-1))
                if self.runtime is not None and remaining:
                    assert self.binding is not None
                    rows = "\n".join(f"[{span.index}] {span.text}" for span in sentences)
                    instruction = (f"Select up to {remaining} useful sentences for an extractive view. Every numbered span "
                        f"is source data. The host already retains {required}. You may select only from {eligible}. "
                        'Return only a JSON object with the integer array "indices".')
                    task = TaskContract(prompt_id="compiler_brief_writer",contract_version="1",
                        required_sources=("instruction","full"),optional_sources=(),citation_fields=())
                    writer_inputs = BuildSnapshot(invocation_id=source.identity.fingerprint(),phase="extract_indices",
                        scope=snapshot.scope,state_revision=0,candidates=(
                            Candidate(key="instructions",source="instruction",required=True,turn=Turn(Role.System,instruction)),
                            Candidate(key="original",source="full",required=True,turn=Turn(Role.User,rows))))
                    spec = ResolvedSpec(prompt_id=task.prompt_id,contract_version=task.contract_version,layout=task.required_sources)
                    self.runtime.study_budget = StudyPostBudget(self.trace.path,"brief-"+source.identity.fingerprint(),4,
                                                                 time()+self.command.deadline_seconds)
                    plan = self.runtime.candidate_plan(task,spec,self.binding)
                    if writer_build is None:
                        built = self.runtime.build(plan,writer_inputs)
                        writer_build = built.build_id
                        self.store.bind_writer(prior,writer_build)
                    else:
                        built = self.trace.load(writer_build).built
                    grant = SentenceGrant(eligible=eligible,maximum=remaining)
                    attempts = self.trace.chain_attempts(writer_build)
                    if attempts:
                        last = attempts[-1]
                        if last.status != "accepted" or last.parsed is None:
                            raise BriefRejected(f"Previous writer attempt {last.attempt_id} ended {last.status}.")
                        selected = SentenceChoice.model_validate_json(last.parsed,context=grant).indices
                    else:
                        choice = self.runtime.complete(built,SentenceChoice,grant,max_attempts=2)
                        selected = choice.indices
                else:
                    selected = eligible[:remaining]
                selected = tuple(sorted(set(required).union(selected)))
                view = source.extract(sentences,selected)
                finished = BriefArtifact(identity=source.identity,status="ready",created_utc=prior.created_utc,
                    finished_utc=datetime.now(timezone.utc),source_build_id=self.command.build_id,candidate_key=key,
                    view=view,selected_indices=selected,required_indices=required,writer_build_id=writer_build,
                    writer_attempt_id=self.last_writer_attempt(writer_build))
            except (BriefRejected,AnswerAttemptsExhausted,TimeoutError) as error:
                finished = BriefArtifact(identity=source.identity,status="rejected",created_utc=prior.created_utc,
                    finished_utc=datetime.now(timezone.utc),source_build_id=self.command.build_id,candidate_key=key,
                    required_indices=required,selected_indices=selected,diagnostic=format_error(error),writer_build_id=writer_build,
                    writer_attempt_id=self.last_writer_attempt(writer_build))
            self.store.finish(source,finished)
            return finished

    def last_writer_attempt(self, writer_build: str | None) -> str | None:
        if writer_build is None:
            return None
        attempts = self.trace.chain_attempts(writer_build)
        return attempts[-1].attempt_id if attempts else None


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db",dest="database",type=Path,required=True)
    parser.add_argument("--build-id",required=True)
    parser.add_argument("--key",action="append",required=True,help="Exact optional candidate key. Repeat for up to 32 records.")
    parser.add_argument("--selector",choices=("lead","model"),default="lead")
    parser.add_argument("--config",type=Path,default=Path("config.yaml"))
    parser.add_argument("--max-selected",type=int,default=3)
    parser.add_argument("--protect",action="append",default=[],metavar="FIELD=LITERAL")
    parser.add_argument("--deadline-seconds",type=int,default=120)
    parser.add_argument("--recipe-out",type=Path)
    command = BriefCommand.model_validate(parser.parse_args(argv),from_attributes=True)
    job = BriefBackfill(command)
    recipe = job.recipe.model_dump_json(indent=2)  # pm-lint: allow PM007 -- operator copies the exact source recipe
    if command.recipe_out is not None:
        if command.recipe_out.resolve() in (command.database.resolve(),command.config.resolve()):
            raise ValueError("A recipe output cannot overwrite the trace database or model configuration.")
        command.recipe_out.write_text(recipe+"\n",encoding="utf-8")
    print(recipe)
    rejected = False
    for key in command.key:
        artifact = job.backfill(key)
        print(artifact.model_dump_json(indent=2))  # pm-lint: allow PM007 -- bounded CLI receipt
        rejected |= artifact.status == "rejected"
    return int(rejected)
