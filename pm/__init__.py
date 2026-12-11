"""private-machine runtime: APIs and entry points.

This package never imports ``workflows``. Companion behavior lives there.
"""
from pm.utils.llm_validation import install as _install_error_formatter
from pm.utils.operating_system import OperatingSystem as _OperatingSystem

# Dependencies may stringify validation errors themselves in MCP and agent sessions.
_OperatingSystem.environment["PYDANTIC_ERRORS_INCLUDE_URL"] = "0"
_install_error_formatter()
