"""Tests for `executor.lock` — file locking."""

from __future__ import annotations

import multiprocessing
import os
import time
from pathlib import Path

import pytest

from executor import lock, paths
from executor.jsonio import ExecutorError


@pytest.fixture()
def lock_files(tmp_dir: Path) -> tuple[Path, Path]:
    """Create temp lock files under tmp_dir."""
    mp = multiprocessing.Manager()
    lock_path = tmp_dir / "test.lock"
    meta_path = tmp_dir / "test.lock.json"
    return lock_path, meta_path


class TestFileLock:
    def test_acquire_release(self, tmp_path: Path) -> None:
        lock_path = tmp_path / "test.lock"
        meta_path = tmp_path / "test.lock.json"
        with lock.FileLock(lock_path, meta_path, wait_seconds=0.1) as fl:
            pass

    def test_wait_and_timeout(self, tmp_path: Path) -> None:
        lock_path = tmp_path / "test.lock"
        meta_path = tmp_path / "test.lock.json"
        with lock.FileLock(lock_path, meta_path, wait_seconds=0.1) as outer:
            short_lock = lock.FileLock(lock_path, meta_path, wait_seconds=0.05)
            with pytest.raises(ExecutorError, match="another MLX job holds the lock"):
                short_lock.acquire()

    def test_meta_written(self, tmp_path: Path) -> None:
        lock_path = tmp_path / "test.lock"
        meta_path = tmp_path / "test.lock.json"
        with lock.FileLock(lock_path, meta_path, wait_seconds=0.1, meta={"kind": "test"}) as fl:
            import json
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            assert meta["kind"] == "test"
            assert "started_at" in meta

    def test_is_held_true(self, tmp_path: Path) -> None:
        lock_path = tmp_path / "test.lock"
        meta_path = tmp_path / "test.lock.json"
        assert not lock.is_held(lock_path)
        with lock.FileLock(lock_path, meta_path, wait_seconds=0.1):
            assert lock.is_held(lock_path)
        assert not lock.is_held(lock_path)


class TestReadMeta:
    def test_empty_file(self, tmp_path: Path) -> None:
        meta_path = tmp_path / "meta.json"
        meta_path.touch()
        assert lock.read_meta(meta_path) == {}

    def test_valid_json(self, tmp_path: Path) -> None:
        meta_path = tmp_path / "meta.json"
        meta_path.write_text('{"pid": 123, "kind": "test"}', encoding="utf-8")
        assert lock.read_meta(meta_path)["pid"] == 123

    def test_invalid_json(self, tmp_path: Path) -> None:
        meta_path = tmp_path / "meta.json"
        meta_path.write_text("not json", encoding="utf-8")
        assert lock.read_meta(meta_path) == {}


class TestSetupLock:
    def test_returns_lock(self) -> None:
        with lock.setup_lock(wait_seconds=0.1):
            pass


class TestMlxLock:
    def test_returns_lock(self) -> None:
        with lock.mlx_lock(0.1, "audio", "test", "run1"):
            pass
