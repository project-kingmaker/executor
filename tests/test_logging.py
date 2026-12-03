"""Tests for `executor.logging` — logging interface."""

from __future__ import annotations

import io
import os
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import pytest

from executor import logging as log_mod


class TestLogBasic:
    def test_info(self) -> None:
        log = log_mod.Log()
        log.info("hello")  # should not raise

    def test_warn(self) -> None:
        log = log_mod.Log()
        log.warn("warning msg")  # should not raise

    def test_error(self) -> None:
        log = log_mod.Log()
        log.error("error msg")  # should not raise

    def test_detail(self) -> None:
        log = log_mod.Log()
        log.detail("detail msg")  # should not raise

    def test_child(self) -> None:
        log = log_mod.Log()
        log.child("child line")  # should not raise

    def test_child_no_newline(self) -> None:
        log = log_mod.Log()
        log.child("no newline")  # should not raise

    def test_context_manager(self) -> None:
        with log_mod.Log() as log:
            log.info("inside context")


class TestNullLog:
    def test_no_output(self) -> None:
        log = log_mod.NullLog()
        log.info("should be silent")
        log.warn("should be silent")


class TestLogToFile:
    def test_file_written(self, tmp_path: Path) -> None:
        log_file = tmp_path / "test.log"
        with log_mod.Log(path=log_file) as log:
            log.info("test message")
        assert log_file.exists()
        content = log_file.read_text(encoding="utf-8")
        assert "executor" in content
        assert "test message" in content

    def test_append_mode(self, tmp_path: Path) -> None:
        log_file = tmp_path / "append.log"
        with log_mod.Log(path=log_file) as log:
            log.info("first")
        with log_mod.Log(path=log_file) as log:
            log.info("second")
        content = log_file.read_text(encoding="utf-8")
        assert content.count("first") == 1
        assert content.count("second") == 1
