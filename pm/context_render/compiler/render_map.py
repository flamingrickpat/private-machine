"""Track emitted message ranges while the renderer groups and frames selected evidence."""

from __future__ import annotations

from dataclasses import dataclass, field

from pm.context_render.compiler.contracts import Candidate, RenderSpan
from pm.context_render.compiler.display_fields import PrintedSource, print_field_group
from pm.context_render.provenance import CodeSite
from pm.context_render.turns import Content, Text


def display_text(content: Content) -> str:
    """One Unicode scalar per attachment keeps exact offsets stable without decoding media."""
    return "".join(part.text if isinstance(part, Text) else "\ufffc" for part in content.parts)


@dataclass(slots=True)
class RenderMap:
    plain_rule: CodeSite | None
    spans: list[RenderSpan] = field(default_factory=list[RenderSpan])
    by_source: dict[str, list[RenderSpan]] = field(default_factory=dict[str, list[RenderSpan]])  # pm-lint: allow PM004 -- spans indexed by declared source slot

    def source(self, name: str, candidates: tuple[Candidate, ...], printed: PrintedSource, heading: str,
               first_message: int, aliases: bool, site: CodeSite) -> None:
        local: list[RenderSpan] = []
        if heading:
            local.append(RenderSpan(message=0, start=0, end=len(heading), rule="source heading", source=name, site=site))
        cursor = 0
        for index, (turn, count) in enumerate(zip(printed.turns, printed.row_counts, strict=True)):
            members = candidates[cursor:cursor + count]
            cursor += count
            keys = tuple(member.key for member in members)
            first = members[0]
            position = index + int(bool(heading))
            body = display_text(turn.content)
            start = 0
            rendered_fields = first.display_fields is not None
            if aliases and not rendered_fields and (first.record_id is not None or first.claim_id is not None):
                start = body.index("] ") + 2 if body.startswith("[") else body.index("\n") + 1
                local.append(RenderSpan(message=position, start=0, end=start, source=name, keys=keys,
                                        rule="local citation reference", site=site))
            rule = CodeSite.definition(print_field_group) if rendered_fields else self.plain_rule
            assert rule is not None
            local.append(RenderSpan(message=position, start=start, end=len(body), source=name, keys=keys, rule=rule.symbol, site=rule))
        self.by_source[name] = local
        self.place_source(name, first_message)

    def place_source(self, name: str, first_message: int) -> None:
        for span in self.by_source.get(name, ()):
            self.spans.append(span.model_copy(update={"message": first_message + span.message}))  # pm-lint: allow PM005 -- position a frozen span in the final message list

    def embed_turn(self, name: str, index: int, message: int, prefix: Content) -> None:
        if self.plain_rule is None:
            return
        offset = len(display_text(prefix))
        for span in self.by_source[name]:
            if span.message == index:
                self.spans.append(span.model_copy(update={"message": message, "start": offset + span.start,  # pm-lint: allow PM005 -- offset a frozen span inside a frame
                                                          "end": offset + span.end}))

    def literal(self, message: int, start: int, end: int, source_name: str, rule: str, site: CodeSite) -> None:
        self.spans.append(RenderSpan(message=message, start=start, end=end, source=source_name, rule=rule, site=site))
