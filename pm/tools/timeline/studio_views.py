"""Browser contracts for the selected prompt, its exact text ranges and the source evidence behind a range."""

from pydantic import BaseModel, JsonValue

from pm.context_render.compiler.contracts import AliasMap, CandidateFeatures, RenderSpan, SelectionDecision, TokenReceipt
from pm.context_render.compiler.records import RecordEnvelope
from pm.context_render.compiler_trace import BuildTiming
from pm.context_render.provenance import CodeSite
from pm.llm.compiler_exchange import HttpAttempt
from pm.llm.completion import ProviderTokenUsage


class StudioStatus(BaseModel):
    database: str
    bytes: int
    playground: bool
    live: bool = False
    source: str = ""
    scratch: str = ""
    compiler: bool | None = None
    memory: bool | None = None


class CandidateView(BaseModel):
    key: str
    source: str
    text: str
    record_id: int | None
    revision: str
    time: str | None
    required: bool
    citation_fields: tuple[str, ...]
    record: RecordEnvelope | None
    features: CandidateFeatures | None


class RecordUse(BaseModel):
    build_id: str
    candidate: str
    included: bool


class InspectedRecord(BaseModel):
    record: JsonValue
    uses: list[RecordUse]


class PromptDiff(BaseModel):
    same_input: bool
    lines: list[str]


class ShownEvidence(BaseModel):
    key: str
    source: str
    record_id: int | None
    excerpt: str
    detail: str | None
    rendered_digest: str | None


class ModelAttempt(BaseModel):
    id: str
    build: str
    status: str
    diagnostic: str | None
    response: str | None
    usage: ProviderTokenUsage | None
    seconds: float | None
    posts: tuple[HttpAttempt, ...]


class ReplayCall(BaseModel):
    """One exact request body and its recorded answer within the selected replay."""
    request_body: str
    response: str | None
    status: str
    diagnostic: str | None


class SourceFile(BaseModel):
    path: str
    digest: str


class Version(BaseModel):
    local_path: str
    commit_hash: str
    state: str


class SourcePreview(BaseModel):
    path: str
    local_path: str
    digest: str | None = None
    archived: str | None = None
    current: str | None
    changed: bool
    versions: list[Version]


class SourceHit(BaseModel):
    path: str
    line: int
    code: str


class ObservedRule(BaseModel):
    site: CodeSite
    category: str
    caller: CodeSite | None
    digest: str
    length: int


class OriginalText(BaseModel):
    id: int
    contains: bool


class LiteralInspection(BaseModel):
    spans: list[RenderSpan]
    witnesses: list[ObservedRule]
    warnings: list[str]
    records: list[OriginalText]


class PromptMessage(BaseModel):
    role: str
    text: str
    notes: tuple[str, ...]


class PromptDocument(BaseModel):
    id: str
    observation: int
    parent: str | None
    invocation: str
    prompt: str
    version: str
    model: str
    scope: str
    input: str
    projection: str | None
    budget: TokenReceipt
    spans: tuple[RenderSpan, ...]
    messages: list[PromptMessage]
    decisions: tuple[SelectionDecision, ...]
    aliases: AliasMap
    sources: list[SourceFile]
    hash: str
    timings: tuple[BuildTiming, ...]
    studies: tuple[str, ...] = ()
