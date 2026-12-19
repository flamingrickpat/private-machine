"""One exception formatter for a Python 3.11+ app using Pydantic v2.

Call install() once at process startup for uncaught main/thread exceptions.
Call format_error(exc) wherever the application already catches an exception
for a UI or model. ErrorFormatter plugs into stdlib logging handlers.

Use validation_report(exc).text() for a terminal or a retry message.
Use dataclasses.asdict(report) for structured diagnostics. Locations are
Pydantic locations and can contain union branch labels. The received field
is a display preview. Use the original response if you need to revalidate.
"""

import json
import logging
import re
import sys
import threading
import traceback
from collections.abc import Callable
from dataclasses import dataclass
from types import TracebackType

from pydantic import ValidationError

Location = tuple[str | int, ...]


def _clip(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[:limit - 1] + "…"


def _location_text(location: Location) -> str:
    parts = ["$"]
    for part in location:
        if isinstance(part, int):
            parts.append(f"[{part}]")
        elif re.fullmatch(r"[a-zA-Z_][a-zA-Z0-9_]*", part):
            parts.append("." + part)
        else:
            parts.append("[" + json.dumps(part) + "]")
    return "".join(parts)


def _preview(value: object) -> str:
    if isinstance(value, dict):
        return f"<object with {len(value)} keys>"
    if isinstance(value, list):
        return f"<array with {len(value)} items>"
    if isinstance(value, str):
        # Clip before serializing to avoid copying an entire long completion.
        return json.dumps(_clip(value, 80), ensure_ascii=False)
    if value is None or isinstance(value, (bool, float)):
        return json.dumps(value)
    if isinstance(value, int):
        # Python can refuse decimal conversion for very large integers.
        return str(value) if value.bit_length() <= 512 else "<large integer>"
    return f"<{type(value).__name__}>"


@dataclass(frozen=True)
class Issue:
    location: Location
    code: str
    message: str
    received: str | None


@dataclass(frozen=True)
class ValidationReport:
    total: int
    issues: tuple[Issue, ...]

    def text(self) -> str:
        lines = []
        for issue in self.issues:
            location = _clip(_location_text(issue.location), 200)
            received = "" if issue.received is None else f" (got {issue.received})"
            lines.append(f"{location} — {issue.message}{received}")
        omitted = self.total - len(self.issues)
        if omitted:
            lines.append(f"… {omitted} more validation issue(s) omitted.")
        return "\n".join(lines)


_REPAIRS = {
    "missing": "Add this required field.",
    "extra_forbidden": "Remove this unrecognized field.",
    "int_type": "Use a JSON integer.",
    "int_parsing": "Use a JSON integer.",
    "int_from_float": "Use a whole number.",
    "bool_type": "Use true or false.",
    "bool_parsing": "Use true or false.",
    "list_type": "Use a JSON array.",
    "dict_type": "Use a JSON object.",
    "string_type": "Use a JSON string.",
}


def validation_report(
    exc: ValidationError,
    *,
    limit: int = 8,
    redact: Callable[[Location], bool] | None = None,
) -> ValidationReport:
    """Redact both message and value at matching error locations.

    A validator that handles private data should also keep it out of its own
    messages and dynamic keys. A parent-level error has the parent's location.
    """
    if limit < 1:
        raise ValueError("limit must be at least one")
    errors = exc.errors(include_url=False, include_context=False)
    issues = []
    for error in errors[:limit]:
        loc, code = error["loc"], error["type"]
        message = _REPAIRS.get(code, error["msg"])
        if redact is not None and redact(loc):
            message, received = "Validation failed for this private field.", "<redacted>"
        elif code == "missing":
            received = "<absent>"
        elif code == "json_invalid" or "input" not in error:
            received = None
        else:
            received = _preview(error["input"])
        message = _clip(" ".join(message.splitlines()), 400)
        issues.append(Issue(loc, code, message, received))
    return ValidationReport(len(errors), tuple(issues))


def _render(
    exc: BaseException,
    tb: TracebackType | None,
    full: bool,
    ancestors: frozenset[int],
) -> str:
    if id(exc) in ancestors:
        return "[exception chain repeats]"
    if len(ancestors) >= 20:
        return "[deeper exception chain omitted]"
    ancestors = ancestors | {id(exc)}
    parts = []
    if full and tb is not None:
        parts.append("Traceback (most recent call last):\n" + "".join(traceback.format_tb(tb)).rstrip())
    if isinstance(exc, ValidationError):
        parts.append(f"{exc.title} validation failed:\n{validation_report(exc).text()}")
        parts.extend(str(note) for note in getattr(exc, "__notes__", ()))
    else:
        # Preserves SyntaxError carets, OSError details, exception notes, and
        # the standard fallback when an exception's __str__ itself fails.
        parts.append("".join(traceback.format_exception_only(type(exc), exc)).rstrip())

    if isinstance(exc, BaseExceptionGroup):
        for index, child in enumerate(exc.exceptions[:8], start=1):
            child_text = _render(child, child.__traceback__, full, ancestors)
            parts.append(f"  [{index}] " + child_text.replace("\n", "\n      "))
        if len(exc.exceptions) > 8:
            parts.append(f"  … {len(exc.exceptions) - 8} more grouped exceptions.")
    message = "\n".join(parts)
    cause = exc.__cause__
    relation = "Caused:"
    if cause is None and not exc.__suppress_context__:
        cause = exc.__context__
        relation = "While handling that error:"
    if cause is not None:
        earlier = _render(cause, cause.__traceback__, full, ancestors)
        if full or earlier not in message:
            return f"{earlier}\n{relation}\n{message}"
    return message


def readable_diagnostic(text: str) -> str:
    """Drop Pydantic's help-link footer when reusing an archived or third-party diagnostic."""
    return re.sub(r"(?m)^[ \t]*For further information visit https://errors\.pydantic\.dev/[^\r\n]*\r?\n?", "", text).rstrip()


def format_error(exc: BaseException, *, full: bool = False) -> str:
    """Render bounded model feedback, or retain full stacks for runtime diagnostics."""
    message = readable_diagnostic(_render(exc, exc.__traceback__, full, frozenset()))
    if full or len(message) <= 8192:
        return message
    return message[:4096] + "\n… intermediate diagnostic omitted …\n" + message[-4096:]


class ErrorFormatter(logging.Formatter):
    """Use as the formatter on a stdlib logging handler handling exc_info."""

    def format(self, record: logging.LogRecord) -> str:
        # A previous handler can cache its own exception rendering on this shared record.
        previous = record.exc_text
        if record.exc_info is None:
            return super().format(record)
        try:
            record.exc_text = None
            return super().format(record)
        finally:
            record.exc_text = previous

    def formatException(self, exc_info: tuple[type[BaseException], BaseException, TracebackType | None]
                        | tuple[None, None, None]) -> str:
        _, exc, tb = exc_info
        if exc is None:
            return super().formatException(exc_info)
        return _render(exc, tb, True, frozenset())


def _main_hook(exc_type: type[BaseException], exc: BaseException, tb: TracebackType | None) -> None:
    if not isinstance(exc, Exception):
        sys.__excepthook__(exc_type, exc, tb)
        return
    print(_render(exc, tb, True, frozenset()), file=sys.stderr)


def _thread_hook(args: threading.ExceptHookArgs) -> None:
    if not isinstance(args.exc_value, Exception):
        threading.__excepthook__(args)
        return
    label = args.thread.name if args.thread is not None else "<unknown>"
    print(f"Thread {label}:\n" + _render(args.exc_value, args.exc_traceback, True, frozenset()), file=sys.stderr)


def install() -> None:
    """Use this renderer for uncaught exceptions in main and threading.Thread."""
    sys.excepthook = _main_hook
    threading.excepthook = _thread_hook
