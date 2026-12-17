"""Tests for `executor.setup` — disk preflight and helpers."""

from __future__ import annotations

import os
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from executor import manifests, paths, registry, state, setup
from executor.jsonio import ExecutorError


class TestHumanBytes:
    def test_bytes(self) -> None:
        assert setup.human_bytes(999) == "999.0 B"

    def test_kilobytes(self) -> None:
        assert setup.human_bytes(1024) == "1.0 KB"

    def test_megabytes(self) -> None:
        assert setup.human_bytes(1048576) == "1.0 MB"

    def test_gigabytes(self) -> None:
        assert setup.human_bytes(1073741824) == "1.1 GB"

    def test_terabytes(self) -> None:
        assert setup.human_bytes(1099511627776) == "1.1 TB"


class TestReplaceWithLink:
    def test_new_link(self, tmp_path: Path) -> None:
        link = tmp_path / "link"
        target = tmp_path / "target"
        target.touch()
        setup.replace_with_link(link, target)
        assert link.is_symlink()
        assert link.resolve() == target

    def test_existing_same_link(self, tmp_path: Path) -> None:
        link = tmp_path / "link"
        target = tmp_path / "target"
        target.touch()
        link.symlink_to(target)
        setup.replace_with_link(link, target)  # should not raise

    def test_replaces_file(self, tmp_path: Path) -> None:
        link = tmp_path / "link"
        target = tmp_path / "target"
        link.touch()  # create as file
        setup.replace_with_link(link, target)
        assert link.is_symlink()


class TestPreflight:
    def test_no_models_needed(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """When all models are installed, preflight passes."""
        monkeypatch.setenv("EXECUTOR_HOME", str(tmp_path / "home"))
        for spec in registry.all_specs():
            model_dir = tmp_path / "models" / spec.model_dir_name
            model_dir.mkdir(parents=True)
            state.record(spec.id, {"installed": True, "kind": spec.kind, "paths": {"model": str(model_dir)}})
        setup.preflight([], force=False, log=MagicMock())  # no models to install


class TestRequireFile:
    def test_existing(self, tmp_path: Path) -> None:
        p = tmp_path / "exists"
        p.write_bytes(b"data")
        setup.require_file(p)  # should not raise

    def test_missing(self, tmp_path: Path) -> None:
        p = tmp_path / "missing"
        with pytest.raises(ExecutorError, match="missing or truncated"):
            setup.require_file(p)

    def test_truncated(self, tmp_path: Path) -> None:
        p = tmp_path / "small"
        p.write_bytes(b"x")  # less than 500 bytes
        with pytest.raises(ExecutorError, match="missing or truncated"):
            setup.require_file(p, minimum=500)
