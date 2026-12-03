"""Fast end-to-end smoke checks used by setup and doctor."""

from __future__ import annotations

import secrets
from pathlib import Path
from typing import Any

from . import paths, publish, runners
from .jsonio import ExecutorError
from .lock import mlx_lock
from .logging import Log
from .process import describe_failure, run
from .registry import ModelSpec

SMOKE_ARGS = {
    "audio": (["--seconds", "3", "--steps", "4"], 900),
    "image": (["--steps", "2", "--width", "512", "--height", "512"], 1200),
    "video": (["-f", "9", "-H", "256", "-W", "256", "--no-audio"], 5400),
}

SMOKE_PROMPT = "smoke test, simple clean composition"


def run_smoke(spec: ModelSpec, log: Log) -> dict[str, Any]:
    forwarded, timeout = SMOKE_ARGS[spec.kind]
    run_id = paths.new_run_id("smoke")
    final = paths.tmp_dir() / f"{run_id}{spec.default_ext}"
    temp = paths.temp_output(final)
    runspec = runners.build(spec, SMOKE_PROMPT, secrets.randbelow(2**31), temp, forwarded)
    log.info(f"smoke test: {spec.kind} ({timeout}s budget)")
    try:
        with mlx_lock(spec.lock_timeout, spec.kind, spec.id, run_id):
            result = run(runspec.argv, log, env=runspec.env, cwd=runspec.cwd, timeout=timeout)
        if result.returncode != 0:
            raise ExecutorError("SETUP_FAILED", f"smoke test failed: {describe_failure(result)}")
        meta = publish.validate(temp, spec)
        publish.publish(temp, final)
        final.unlink()
        log.info(f"smoke test passed: {spec.kind}")
        return {"kind": spec.kind, "status": "ok", "output": meta}
    finally:
        publish.discard(temp)
        publish.discard(final)


def smoke_all(specs: list[ModelSpec], log: Log) -> dict[str, Any]:
    results: dict[str, Any] = {}
    for spec in specs:
        results[spec.id] = run_smoke(spec, log)
    return results
