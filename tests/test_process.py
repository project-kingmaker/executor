"""Tests for `executor.process` — subprocess helpers."""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

import pytest

from executor import process
from executor.jsonio import ExecutorError


class TestWhich:
    def test_known_binary(self) -> None:
        assert process.which("python3") is not None
        assert process.which("git") is not None

    def test_unknown(self) -> None:
        assert process.which("nonexistent-binary-xyz") is None


class TestRequire:
    def test_existing(self) -> None:
        path = process.require("python3")
        assert Path(path).exists()

    def test_missing_raises(self) -> None:
        with pytest.raises(ExecutorError, match="required program not found"):
            process.require("nonexistent-binary-xyz")


class TestRun:
    def test_echo(self, tmp_path: Path) -> None:
        from executor.logging import Log
        log = Log()
        result = process.run(["python3", "-c", "print('hello')"], log)
        assert result.returncode == 0

    def test_nonzero_exit(self, tmp_path: Path) -> None:
        from executor.logging import Log
        log = Log()
        result = process.run(["python3", "-c", "import sys; sys.exit(42)"], log)
        assert result.returncode == 42

    def test_timeout_raises(self) -> None:
        from executor.logging import Log
        log = Log()
        with pytest.raises(ExecutorError, match="generation exceeded"):
            process.run(["python3", "-c", "import time; time.sleep(30)"], log, timeout=0.5)


class TestCapture:
    def test_echo(self) -> None:
        code, out, err = process.capture(
            ["python3", "-c", "import sys; print('stdout'); print('stderr', file=sys.stderr)"],
        )
        assert code == 0
        assert "stdout" in out
        assert "stderr" in err

    def test_missing_binary_raises(self) -> None:
        with pytest.raises(ExecutorError, match="command not found"):
            process.capture(["nonexistent-binary-xyz"])

    def test_timeout_raises(self) -> None:
        with pytest.raises(ExecutorError, match="timed out"):
            process.capture(["python3", "-c", "import time; time.sleep(30)"], timeout=0.5)


class TestDescribeFailure:
    def test_nonzero(self) -> None:
        r = process.Result(["cmd"], 1, 1.0)
        msg = process.describe_failure(r)
        assert "exit code 1" in msg

    def test_signal(self) -> None:
        r = process.Result(["cmd"], -9, 1.0, timed_out=False)
        msg = process.describe_failure(r)
        assert "SIGKILL" in msg

    def test_with_tail(self) -> None:
        r = process.Result(["cmd"], 1, 1.0)
        msg = process.describe_failure(r, tail="error details")
        assert "error details" in msg
