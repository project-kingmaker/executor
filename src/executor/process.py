"""Subprocess execution with streaming output, process-group timeouts, and capture."""

from __future__ import annotations

import os
import shutil
import signal
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

from .jsonio import ExecutorError
from .logging import Log

KILL_GRACE_SECONDS = 10.0


@dataclass
class Result:
    argv: Sequence[str]
    returncode: int
    duration_seconds: float
    timed_out: bool = False

    @property
    def ok(self) -> bool:
        return self.returncode == 0 and not self.timed_out


def which(name: str) -> str | None:
    return shutil.which(name)


def require(name: str, hint: str | None = None) -> str:
    found = which(name)
    if found is None:
        raise ExecutorError("USAGE", f"required program not found: {name}", hint or f"install {name}")
    return found


def _kill_group(pid: int, sig: int) -> None:
    try:
        os.killpg(pid, sig)
    except ProcessLookupError:
        pass
    except OSError:
        try:
            os.kill(pid, sig)
        except OSError:
            pass


def run(
    argv: Sequence[str],
    log: Log,
    *,
    env: Mapping[str, str] | None = None,
    cwd: Path | None = None,
    timeout: float | None = None,
) -> Result:
    """Run a child, relaying combined output through ``log``.

    The child gets its own process group so a timeout kills helpers too.
    Raises ``ExecutorError("TIMEOUT")`` after SIGTERM/SIGKILL escalation.
    """
    child_env = dict(os.environ)
    child_env.setdefault("PYTHONUNBUFFERED", "1")
    if env:
        child_env.update(env)

    started = time.monotonic()
    try:
        proc = subprocess.Popen(
            list(argv),
            cwd=str(cwd) if cwd else None,
            env=child_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            errors="replace",
            start_new_session=True,
        )
    except FileNotFoundError as exc:
        raise ExecutorError("GENERATION_FAILED", f"command not found: {argv[0]}", str(exc)) from exc

    timed_out = threading.Event()
    stop_watchdog = threading.Event()

    def watchdog() -> None:
        if timeout is None:
            return
        if stop_watchdog.wait(timeout):
            return
        timed_out.set()
        log.error(f"timeout after {timeout:.0f}s; terminating process group")
        _kill_group(proc.pid, signal.SIGTERM)
        if stop_watchdog.wait(KILL_GRACE_SECONDS):
            return
        log.error("child ignored SIGTERM; sending SIGKILL")
        _kill_group(proc.pid, signal.SIGKILL)

    thread = threading.Thread(target=watchdog, name="executor-watchdog", daemon=True)
    thread.start()

    assert proc.stdout is not None
    try:
        for line in proc.stdout:
            log.child(line.rstrip("\n"))
    finally:
        proc.stdout.close()
        returncode = proc.wait()
        stop_watchdog.set()
        thread.join(timeout=1.0)

    duration = time.monotonic() - started
    if timed_out.is_set():
        raise ExecutorError(
            "TIMEOUT",
            f"generation exceeded {timeout:.0f}s and was killed",
            "raise --timeout or lower --frames/--seconds",
        )
    return Result(tuple(argv), returncode, duration, False)


def run_inherit(
    argv: Sequence[str],
    *,
    env: Mapping[str, str] | None = None,
    cwd: Path | None = None,
) -> int:
    """Run a child attached to the caller's streams (used for upstream help)."""
    child_env = dict(os.environ)
    child_env.setdefault("PYTHONUNBUFFERED", "1")
    if env:
        child_env.update(env)
    try:
        return subprocess.call(
            list(argv),
            cwd=str(cwd) if cwd else None,
            env=child_env,
        )
    except FileNotFoundError as exc:
        raise ExecutorError("GENERATION_FAILED", f"command not found: {argv[0]}", str(exc)) from exc


def capture(
    argv: Sequence[str],
    *,
    timeout: float = 30.0,
    env: Mapping[str, str] | None = None,
    cwd: Path | None = None,
) -> tuple[int, str, str]:
    """Run a short command and capture its streams (used for ffprobe/uv checks)."""
    child_env = dict(os.environ)
    if env:
        child_env.update(env)
    try:
        proc = subprocess.run(
            list(argv),
            cwd=str(cwd) if cwd else None,
            env=child_env,
            capture_output=True,
            text=True,
            timeout=timeout,
            errors="replace",
        )
    except FileNotFoundError as exc:
        raise ExecutorError("INTERNAL", f"command not found: {argv[0]}", str(exc)) from exc
    except subprocess.TimeoutExpired as exc:
        raise ExecutorError("TIMEOUT", f"command timed out after {timeout:.0f}s: {argv[0]}") from exc
    return proc.returncode, proc.stdout or "", proc.stderr or ""


def describe_failure(result: Result, tail: str = "") -> str:
    if result.returncode < 0:
        try:
            name = signal.Signals(-result.returncode).name
        except ValueError:
            name = str(-result.returncode)
        message = f"generation killed by signal {name}"
    else:
        message = f"generation failed with exit code {result.returncode}"
    tail = tail.strip()
    if tail:
        message += f": {tail}"
    return message
