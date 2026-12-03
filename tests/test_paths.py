"""Tests for `executor.paths`."""

from __future__ import annotations

import os
import re
import tempfile
from pathlib import Path

import pytest

from executor import paths


class TestRepoRoot:
    def test_inside_repo(self) -> None:
        root = paths.repo_root()
        assert root.name == "executor"
        assert (root / "src" / "executor").is_dir()


class TestHome:
    def test_default(self) -> None:
        # Make sure EXECUTOR_HOME is not set
        old = os.environ.pop("EXECUTOR_HOME", None)
        try:
            assert paths.home() == paths.repo_root() / ".executor"
        finally:
            if old is not None:
                os.environ["EXECUTOR_HOME"] = old

    def test_env_override(self) -> None:
        old = os.environ.get("EXECUTOR_HOME")
        try:
            os.environ["EXECUTOR_HOME"] = "/tmp/executor-test-home"
            assert paths.home() == Path("/tmp/executor-test-home").resolve()
        finally:
            if old is not None:
                os.environ["EXECUTOR_HOME"] = old
            else:
                os.environ.pop("EXECUTOR_HOME", None)


class TestTempOutput:
    def test_no_braces(self) -> None:
        final = Path("/tmp/test-gen_123.wav")
        temp = paths.temp_output(final)
        assert "{" not in temp.name and "}" not in temp.name

    def test_same_parent(self) -> None:
        temp = paths.temp_output(Path("/out/file.mp4"))
        assert temp.parent == Path("/out")

    def test_unique(self) -> None:
        t1 = paths.temp_output(Path("/out/file.mp4"))
        t2 = paths.temp_output(Path("/out/file.mp4"))
        assert t1 != t2

    def test_hidden_prefix(self) -> None:
        temp = paths.temp_output(Path("/out/file.mp4"))
        assert temp.name.startswith(".file.executor-")

    def test_same_filesystem_as_parent(self) -> None:
        temp = paths.temp_output(Path("/tmp/test.mp4"))
        assert temp.parent == Path("/tmp")


class TestSafeName:
    def test_alphanum(self) -> None:
        assert paths.safe_name("flux2-klein-4b-comic") == "flux2-klein-4b-comic"

    def test_spaces(self) -> None:
        assert paths.safe_name("hello world") == "hello-world"

    def test_special_chars(self) -> None:
        assert paths.safe_name("test@#$foo!") == "test---foo"

    def test_empty(self) -> None:
        assert paths.safe_name("") == "model"


class TestNewRunId:
    def test_format(self) -> None:
        run_id = paths.new_run_id("gen")
        match = re.match(r"^gen_\d{8}T\d{6}_[0-9a-f]{6}$", run_id)
        assert match


class TestEnsureLayout:
    def test_creates_dirs(self) -> None:
        old = os.environ.get("EXECUTOR_HOME")
        with tempfile.TemporaryDirectory() as td:
            os.environ["EXECUTOR_HOME"] = td
            try:
                paths.ensure_layout()
                # Note: when EXECUTOR_HOME is set, home() returns that dir itself
                for expected in ["logs", "run", "outputs", "tmp", "cache", "vendor", "venvs", "models"]:
                    assert (Path(td) / expected).is_dir()
            finally:
                if old:
                    os.environ["EXECUTOR_HOME"] = old
                else:
                    os.environ.pop("EXECUTOR_HOME", None)


class TestRelpath:
    def test_inside_repo(self) -> None:
        repo = paths.repo_root()
        r = paths.relpath(repo / "src" / "executor" / "cli.py")
        assert r == "src/executor/cli.py"

    def test_outside_repo(self) -> None:
        r = paths.relpath(Path("/tmp/something"))
        assert r == "/tmp/something"
