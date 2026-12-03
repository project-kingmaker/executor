"""Tests for `executor.jsonio` — JSON contracts and exit codes."""

from __future__ import annotations

import io
import json
import sys
from contextlib import redirect_stdout
from unittest.mock import patch

import pytest

from executor import jsonio


class TestExitCodes:
    def test_ok(self) -> None:
        assert jsonio.EXIT_OK == 0

    def test_mapping(self) -> None:
        assert jsonio.EXIT_FOR_CODE["OK"] == 0
        assert jsonio.EXIT_FOR_CODE["BUSY"] == 5
        assert jsonio.EXIT_FOR_CODE["TIMEOUT"] == 6
        assert jsonio.EXIT_FOR_CODE["INVALID_OUTPUT"] == 7

    def test_unknown_code(self) -> None:
        assert jsonio.EXIT_FOR_CODE.get("FAKE", 1) == 1


class TestExecutorError:
    def test_exit_code(self) -> None:
        err = jsonio.ExecutorError("BUSY", "lock held")
        assert err.exit_code == 5

    def test_as_dict(self) -> None:
        err = jsonio.ExecutorError("GENERATION_FAILED", "exit 1", "try again")
        d = err.as_dict()
        assert d["code"] == "GENERATION_FAILED"
        assert d["message"] == "exit 1"
        assert d["hint"] == "try again"

    def test_as_dict_no_hint(self) -> None:
        err = jsonio.ExecutorError("NOT_SET_UP", "missing")
        assert "hint" not in err.as_dict()


class TestUsage:
    def test_basic(self) -> None:
        err = jsonio.usage("bad arg")
        assert err.code == "USAGE"
        assert err.exit_code == 2

    def test_with_hint(self) -> None:
        err = jsonio.usage("bad", "fix it")
        assert err.hint == "fix it"


class TestNotSetUp:
    def test_basic(self) -> None:
        err = jsonio.not_set_up("foo")
        assert err.code == "NOT_SET_UP"


class TestEmit:
    def test_success_json(self) -> None:
        payload = jsonio.success("generate", "r1", kind="audio")
        code = jsonio.emit("generate", payload, json_mode=True)
        assert code == 0

    def test_failure_json(self) -> None:
        err = jsonio.not_set_up("foo")
        payload = jsonio.failure("generate", err, "r1")
        code = jsonio.emit("generate", payload, json_mode=True)
        assert code == 3  # NOT_SET_UP
