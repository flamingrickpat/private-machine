"""Compile field-specific grants into the JSON Schema actually sent to a provider.

Only this boundary traverses foreign JSON Schema objects. Reference expansion
is local to a field use, so two fields using one shared Pydantic definition
can authorize different records. The same schema validates the actual reply.
"""
from __future__ import annotations

from copy import deepcopy

from jsonschema import Draft202012Validator
from jsonschema.exceptions import ValidationError as JsonSchemaViolation
from jsonschema.validators import validate
from pydantic import BaseModel, JsonValue, TypeAdapter

from pm.context_render.compiler.citation_paths import CitationPath, CitationSegment, PathKind
from pm.llm.generation import ResponseFormat, ResponseSchema
from pm.llm.structured import JsonOutputError


class UnsatisfiableCitation(ValueError):
    """A required field has no permissible value under the displayed grant."""


class WireSchema:
    """A private copy of one Pydantic output schema, specialized before transport."""

    def __init__(self, schema: type[BaseModel]) -> None:
        self.body: dict[str, JsonValue] = TypeAdapter(dict[str, JsonValue]).validate_python(schema.model_json_schema())  # pm-lint: allow PM004 -- JSON Schema at the provider boundary

    def restrict(self, path: CitationPath, displayed: tuple[str, ...]) -> None:
        """Narrow a typed path without rewriting siblings, examples or arbitrary text."""
        narrowed = self.narrow(self.body, path.segments, displayed, may_be_absent=False)
        if not isinstance(narrowed, dict):
            raise UnsatisfiableCitation(f"Output root cannot satisfy {path.grant}.")
        self.body = narrowed

    def branch_shape(self, branch: JsonValue) -> JsonValue:
        if isinstance(branch, dict) and "$ref" in branch:
            reference = branch["$ref"]
            definitions = self.body.get("$defs")
            if isinstance(reference, str) and reference.startswith("#/$defs/") and isinstance(definitions, dict):
                return definitions[reference.removeprefix("#/$defs/")]
        return branch

    def distinct_branches(self, first: JsonValue, second: JsonValue) -> bool:
        """Prove that constraining one union arm cannot redirect its values into the other."""
        left, right = self.branch_shape(first), self.branch_shape(second)
        if not isinstance(left, dict) or not isinstance(right, dict):
            return False
        left_type, right_type = left.get("type"), right.get("type")
        if isinstance(left_type, str) and isinstance(right_type, str) and left_type != right_type:
            return {left_type, right_type} != {"number", "integer"}
        if "const" in left and "const" in right:
            return left["const"] != right["const"]
        left_properties, right_properties = left.get("properties"), right.get("properties")
        left_required, right_required = left.get("required"), right.get("required")
        if isinstance(left_properties, dict) and isinstance(right_properties, dict) and isinstance(left_required, list) and isinstance(right_required, list):
            for name in left_required:
                if isinstance(name, str) and name in right_required:
                    first_tag = left_properties.get(name)
                    second_tag = right_properties.get(name)
                    if isinstance(first_tag, dict) and isinstance(second_tag, dict) and "const" in first_tag and "const" in second_tag:
                        if first_tag["const"] != second_tag["const"]:
                            return True
        return False

    def narrow(self, current: JsonValue, segments: tuple[CitationSegment, ...], aliases: tuple[str, ...],
               *, may_be_absent: bool) -> JsonValue:
        if not isinstance(current, dict):
            raise ValueError(f"Citation path requires a typed schema at {segments}.")
        node = current.copy()
        if "$ref" in node:
            ref = node.pop("$ref")
            if not isinstance(ref, str) or not ref.startswith("#/$defs/"):
                raise ValueError(f"Unsupported non-local schema reference {ref}.")
            definitions = self.body.get("$defs")
            if not isinstance(definitions, dict):
                raise ValueError(f"Missing definitions for {ref}.")
            target = definitions[ref.removeprefix("#/$defs/")]
            if not isinstance(target, dict):
                raise ValueError(f"Invalid Schema definition for {ref}.")
            expanded = deepcopy(target)
            expanded.update(node)
            node = expanded
        union = "oneOf" if "oneOf" in node else "anyOf"
        variants = node.get(union)
        if isinstance(variants, list):
            branches = list(variants)
            nonnull = [index for index, variant in enumerate(branches) if variant != {"type": "null"}]
            if segments and segments[0].kind is PathKind.Branch:
                selected = segments[0].branch
                if selected is None or selected not in nonnull:
                    raise ValueError(f"Citation path names unavailable union branch {selected}.")
                for other in nonnull:
                    if other != selected and not self.distinct_branches(branches[selected], branches[other]):
                        raise ValueError(f"Citation branch {selected} overlaps branch {other}; use an explicit discriminator.")
                remaining = segments[1:]
            elif len(nonnull) == 1:
                selected = nonnull[0]
                remaining = segments
            else:
                raise ValueError(f"Citation path needs an explicit branch at {segments}.")
            branches[selected] = self.narrow(branches[selected], remaining, aliases,
                may_be_absent=may_be_absent or len(branches) > 1)
            node[union] = branches
            return node

        if not segments:
            scalar = node.get("type")
            if scalar not in ("integer", "string"):
                raise ValueError(f"Citation target must be an integer or string, got {scalar!r}.")
            values: list[JsonValue] = []
            for alias in aliases:
                if scalar == "integer":
                    if alias.isdecimal():
                        values.append(int(alias))
                else:
                    values.append(alias)
            existing = node.get("enum")
            if isinstance(existing, list):
                values = [value for value in values if value in existing]
            permitted: list[JsonValue] = []
            for value in values:
                try:
                    validate(value, node, cls=Draft202012Validator)
                except JsonSchemaViolation:
                    continue  # The workflow schema can impose const, range or pattern constraints.
                permitted.append(value)
            if not permitted:
                if may_be_absent:
                    return False
                raise UnsatisfiableCitation("No displayed reference can satisfy this required citation.")
            node["enum"] = permitted
            return node

        segment = segments[0]
        remaining = segments[1:]
        if segment.kind is PathKind.Field:
            properties = node.get("properties")
            name = segment.name
            if not isinstance(properties, dict) or name is None or name not in properties:
                raise ValueError(f"No declared output property {name!r} in citation path.")
            required = node.get("required", [])
            local = properties.copy()
            local[name] = self.narrow(local[name], remaining, aliases,
                may_be_absent=may_be_absent or isinstance(required, list) and name not in required)
            node["properties"] = local
        elif segment.kind is PathKind.Items:
            if node.get("type") != "array":
                raise ValueError("An items citation segment requires a JSON array.")
            node["items"] = self.narrow(node["items"], remaining, aliases, may_be_absent=may_be_absent or not node.get("minItems"))
        elif segment.kind is PathKind.Keys or segment.kind is PathKind.Values:
            if node.get("type") != "object" or "properties" in node:
                raise ValueError("A map citation segment requires a typed JSON map.")
            member = "propertyNames" if segment.kind is PathKind.Keys else "additionalProperties"
            if segment.kind is PathKind.Keys and member not in node:
                node[member] = {"type": "string"}
            node[member] = self.narrow(node[member], remaining, aliases, may_be_absent=may_be_absent or not node.get("minProperties"))
        else:
            raise ValueError("A branch citation segment requires an actual union at this position.")
        return node

    def response_format(self, name: str) -> ResponseFormat:
        Draft202012Validator.check_schema(self.body)
        schema = ResponseSchema(name=name, strict=True, schema_body=self.body)
        return ResponseFormat(type="json_schema", json_schema=schema)


def validate_wire_output(raw: str, response_format: ResponseFormat) -> None:
    schema = response_format.json_schema
    if schema is not None:
        decoder: TypeAdapter[JsonValue] = TypeAdapter(JsonValue)
        payload = decoder.validate_json(raw)
        try:
            validate(payload, schema.schema_body, cls=Draft202012Validator)
        except JsonSchemaViolation as error:
            # The library exception also renders the whole schema and submitted object.
            # Keep its location and violation; the trace already stores the original reply.
            location = error.json_path
            if len(location) > 200:
                location = location[:199] + "…"
            message = error.message
            if len(message) > 400:
                message = message[:399] + "…"
            raise JsonOutputError(f"{location}: {message}") from None
