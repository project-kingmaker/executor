"""Logging: human progress to stderr, everything also to a per-run log file."""

from __future__ import annotations

import sys
import threading
from datetime import datetime, timezone
from pathlib import Path


class Log:
    def __init__(self, verbose: bool = True, path: Path | None = None) -> None:
        self.verbose = verbose
        self.path = path
        self._handle = None
        self._lock = threading.Lock()
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            self._handle = open(path, "a", encoding="utf-8", buffering=1)

    def close(self) -> None:
        if self._handle is not None:
            self._handle.close()
            self._handle = None

    def __enter__(self) -> "Log":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def _write(self, level: str, message: str) -> None:
        line = f"[{level}] {message}"
        with self._lock:
            if self.verbose:
                sys.stderr.write(line + "\n")
                sys.stderr.flush()
            if self._handle is not None:
                stamp = datetime.now(timezone.utc).strftime("%H:%M:%S")
                self._handle.write(f"{stamp} {line}\n")

    def info(self, message: str) -> None:
        self._write("executor", message)

    def warn(self, message: str) -> None:
        self._write("warning", message)

    def error(self, message: str) -> None:
        self._write("error", message)

    def detail(self, message: str) -> None:
        self._write("detail", message)

    def child(self, line: str) -> None:
        """Relay one line of child output."""
        with self._lock:
            if self.verbose:
                sys.stderr.write(line if line.endswith("\n") else line + "\n")
                sys.stderr.flush()
            if self._handle is not None:
                self._handle.write(line if line.endswith("\n") else line + "\n")


class NullLog(Log):
    def __init__(self) -> None:
        super().__init__(verbose=False, path=None)
