"""Cross-process file locks.

One global lock (``.executor/run/mlx.lock``) serializes every MLX workload —
audio, image, and video all contend for the same Metal device. Setup uses a
separate lock so it can download without blocking a generation.
"""

from __future__ import annotations

import errno
import fcntl
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .jsonio import ExecutorError


class FileLock:
    def __init__(
        self,
        path: Path,
        meta_path: Path,
        wait_seconds: float,
        meta: dict[str, Any] | None = None,
        poll_seconds: float = 0.25,
    ) -> None:
        self.path = path
        self.meta_path = meta_path
        self.wait_seconds = wait_seconds
        self.meta = {"pid": os.getpid(), **(meta or {})}
        self.poll_seconds = poll_seconds
        self._fd: int | None = None

    def _try_acquire(self) -> bool:
        fd = os.open(self.path, os.O_RDWR | os.O_CREAT, 0o644)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            os.close(fd)
            if exc.errno in (errno.EACCES, errno.EAGAIN):
                return False
            raise
        self._fd = fd
        return True

    def _write_meta(self, payload: dict[str, Any]) -> None:
        tmp = self.meta_path.with_suffix(self.meta_path.suffix + ".tmp")
        tmp.parent.mkdir(parents=True, exist_ok=True)
        tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, self.meta_path)

    def acquire(self) -> "FileLock":
        deadline = time.monotonic() + max(0.0, self.wait_seconds)
        while True:
            if self._try_acquire():
                now = datetime.now(timezone.utc).isoformat()
                self._write_meta({**self.meta, "started_at": now})
                return self
            if time.monotonic() >= deadline:
                holder = read_meta(self.meta_path)
                detail = ""
                if holder:
                    detail = (
                        f" (held by pid {holder.get('pid')} "
                        f"{holder.get('kind', '')} {holder.get('model', '')})"
                    )
                raise ExecutorError(
                    "BUSY",
                    f"another MLX job holds the lock{detail}",
                    "wait for it to finish, raise --lock-timeout, or pass --no-wait to fail fast",
                )
            time.sleep(self.poll_seconds)

    def release(self) -> None:
        if self._fd is None:
            return
        try:
            self._write_meta(
                {
                    "pid": os.getpid(),
                    "released_at": datetime.now(timezone.utc).isoformat(),
                    "held": False,
                }
            )
        except OSError:
            pass
        try:
            fcntl.flock(self._fd, fcntl.LOCK_UN)
        finally:
            os.close(self._fd)
            self._fd = None

    def __enter__(self) -> "FileLock":
        return self.acquire()

    def __exit__(self, *_exc: object) -> None:
        self.release()


def read_meta(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def is_held(path: Path) -> bool:
    """True when some process currently holds an exclusive lock on ``path``."""
    if not path.exists():
        return False
    try:
        fd = os.open(path, os.O_RDWR)
    except OSError:
        return False
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        return True
    else:
        fcntl.flock(fd, fcntl.LOCK_UN)
        return False
    finally:
        os.close(fd)


def mlx_lock(wait_seconds: float, kind: str, model_id: str, run_id: str) -> FileLock:
    from . import paths

    paths.ensure_layout()
    return FileLock(
        paths.mlx_lock_path(),
        paths.mlx_lock_meta_path(),
        wait_seconds,
        {"kind": kind, "model": model_id, "run_id": run_id},
    )


def setup_lock(wait_seconds: float = 3600.0) -> FileLock:
    from . import paths

    paths.ensure_layout()
    return FileLock(
        paths.setup_lock_path(),
        paths.setup_lock_meta_path(),
        wait_seconds,
        {"kind": "setup"},
    )
