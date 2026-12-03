"""Tests for `executor.state` — install state persistence."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import pytest

from executor import manifests, paths, registry, state
from executor.jsonio import ExecutorError


@pytest.fixture()
def tmp_home(tmp_path: Path) -> Path:
    """Set EXECUTOR_HOME for the duration of the test."""
    old = os.environ.get("EXECUTOR_HOME")
    os.environ["EXECUTOR_HOME"] = str(tmp_path)
    try:
        yield tmp_path
    finally:
        if old:
            os.environ["EXECUTOR_HOME"] = old
        else:
            os.environ.pop("EXECUTOR_HOME", None)


class TestLoad:
    def test_empty(self, tmp_home: Path) -> None:
        d = state.load()
        assert d == {"schema": 1, "models": {}}

    def test_invalid_schema(self, tmp_home: Path) -> None:
        p = paths.state_file()
        p.write_text('{"schema": 99}', encoding="utf-8")
        with pytest.raises(ExecutorError, match="unsupported state schema"):
            state.load()

    def test_corrupt_json(self, tmp_home: Path) -> None:
        p = paths.state_file()
        p.write_bytes(b"{bad json")
        with pytest.raises(ExecutorError, match="cannot read"):
            state.load()

    def test_valid_state(self, tmp_home: Path) -> None:
        p = paths.state_file()
        p.write_text(json.dumps({"schema": 1, "models": {"foo": {"installed": True}}}), encoding="utf-8")
        d = state.load()
        assert d["models"]["foo"]["installed"] is True


class TestRecordClear:
    def test_record_and_get(self, tmp_home: Path) -> None:
        spec = registry.resolve("audio")
        model_dir = tmp_home / "models" / spec.model_dir_name
        state.record(spec.id, {"installed": True, "kind": spec.kind, "paths": {"model": str(model_dir)}})
        entry = state.get(spec.id)
        assert entry["installed"] is True

    def test_clear(self, tmp_home: Path) -> None:
        spec = registry.resolve("image")
        model_dir = tmp_home / "models" / spec.model_dir_name
        state.record(spec.id, {"installed": True, "paths": {"model": str(model_dir)}})
        state.clear(spec.id)
        entry = state.get(spec.id)
        assert entry == {}


class TestIsInstalled:
    def test_not_installed(self, tmp_home: Path) -> None:
        spec = registry.resolve("audio")
        assert not state.is_installed(spec)

    def test_installed(self, tmp_home: Path) -> None:
        spec = registry.resolve("audio")
        model_dir = tmp_home / "models" / spec.model_dir_name
        model_dir.mkdir(parents=True)
        state.record(spec.id, {"installed": True, "paths": {"model": str(model_dir)}})
        assert state.is_installed(spec)

    def test_model_dir_missing(self, tmp_home: Path) -> None:
        """Even if state says installed, missing model dir means not really."""
        spec = registry.resolve("audio")
        state.record(spec.id, {"installed": True, "paths": {"model": "/nonexistent/path"}})
        assert not state.is_installed(spec)


class TestMarkInstalled:
    def test_records_revision(self, tmp_home: Path) -> None:
        spec = registry.resolve("audio")
        model_dir = tmp_home / "models" / spec.model_dir_name
        model_dir.mkdir(parents=True)
        state.mark_installed(spec, model_dir)
        entry = state.get(spec.id)
        assert entry["revision"] == spec.revision
        assert entry["installed"] is True
