"""JSON envelopes, error codes, and stdout discipline.

With ``--json`` the executor writes exactly one JSON object to stdout. Every
other byte (progress, child output, warnings) goes to stderr and/or a log
file, so machine callers can pipe stdout straight into a parser.
"""

from __future__ import annotations

import json
import sys
from typing import Any

EXIT_OK = 0
EXIT_INTERNAL = 1
EXIT_USAGE = 2
EXIT_NOT_SET_UP = 3
EXIT_GENERATION_FAILED = 4
EXIT_BUSY = 5
EXIT_TIMEOUT = 6
EXIT_INVALID_OUTPUT = 7

EXIT_FOR_CODE = {
    "OK": EXIT_OK,
    "INTERNAL": EXIT_INTERNAL,
    "USAGE": EXIT_USAGE,
    "NOT_SET_UP": EXIT_NOT_SET_UP,
    "GENERATION_FAILED": EXIT_GENERATION_FAILED,
    "SETUP_FAILED": EXIT_GENERATION_FAILED,
    "BUSY": EXIT_BUSY,
    "TIMEOUT": EXIT_TIMEOUT,
    "INVALID_OUTPUT": EXIT_INVALID_OUTPUT,
}


class ExecutorError(Exception):
    """An expected failure that maps to a stable code and exit status."""

    def __init__(self, code: str, message: str, hint: str | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.hint = hint

    @property
    def exit_code(self) -> int:
        return EXIT_FOR_CODE.get(self.code, EXIT_INTERNAL)

    def as_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"code": self.code, "message": self.message}
        if self.hint:
            payload["hint"] = self.hint
        return payload


def usage(message: str, hint: str | None = None) -> ExecutorError:
    return ExecutorError("USAGE", message, hint)


def not_set_up(model_id: str, hint: str | None = None) -> ExecutorError:
    return ExecutorError(
        "NOT_SET_UP",
        f"model {model_id} is not installed",
        hint or f"run ./executor setup --model {model_id}",
    )


def write_json(payload: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(payload, indent=2, sort_keys=False) + "\n")
    sys.stdout.flush()


def success(command: str, run_id: str | None = None, **fields: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {"ok": True}
    if run_id:
        payload["id"] = run_id
    payload["command"] = command
    payload.update(fields)
    return payload


def failure(command: str, error: ExecutorError, run_id: str | None = None) -> dict[str, Any]:
    payload: dict[str, Any] = {"ok": False}
    if run_id:
        payload["id"] = run_id
    payload["command"] = command
    payload["error"] = error.as_dict()
    return payload


def emit(command: str, payload: dict[str, Any], json_mode: bool) -> int:
    """Emit a final payload and return the exit code."""
    if json_mode:
        write_json(payload)
    return EXIT_OK if payload.get("ok") else EXIT_FOR_CODE.get(
        str(payload.get("error", {}).get("code", "INTERNAL")), EXIT_INTERNAL
    )
