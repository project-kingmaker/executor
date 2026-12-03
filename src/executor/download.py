"""Hugging Face downloads via a pinned, repo-local tools venv.

The helper script runs under ``.executor/venvs/tools`` so the executor never
depends on a global ``hf`` CLI or the user's site-packages.
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Sequence

from . import paths
from .jsonio import ExecutorError
from .logging import Log
from .process import run
from .setup import venvs

HELPER = Path(__file__).with_name("_hf_download.py")


def _ensure_tools(log: Log) -> Path:
    return venvs.ensure_tools_venv(log)


def _invoke(
    log: Log,
    *,
    repo: str,
    revision: str,
    local_dir: Path,
    files: Sequence[str] = (),
    allow: Sequence[str] = (),
) -> dict[str, object]:
    python = _ensure_tools(log)
    local_dir.mkdir(parents=True, exist_ok=True)
    result_path = paths.tmp_dir() / f"download-{os.getpid()}-{abs(hash((repo, revision, str(local_dir))))}.json"
    argv = [
        str(python),
        str(HELPER),
        "--repo",
        repo,
        "--revision",
        revision,
        "--local-dir",
        str(local_dir),
        "--result",
        str(result_path),
    ]
    for name in files:
        argv.extend(["--file", name])
    for pattern in allow:
        argv.extend(["--allow", pattern])
    log.detail(f"download {repo}@{revision[:12]} -> {paths.relpath(local_dir)}")
    run(argv, log)
    try:
        payload = json.loads(result_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ExecutorError(
            "SETUP_FAILED",
            f"download helper produced no result for {repo}",
            "re-run setup; check your network and HF authentication",
        ) from exc
    finally:
        result_path.unlink(missing_ok=True)
    return payload


def download_file(repo: str, revision: str, filename: str, destination: Path, log: Log) -> Path:
    """Download one pinned file and place it at ``destination``."""
    cache = paths.cache_dir() / "downloads" / repo.replace("/", "--")
    _invoke(log, repo=repo, revision=revision, local_dir=cache, files=[filename])
    source = cache / filename
    if not source.exists():
        raise ExecutorError("SETUP_FAILED", f"download missing after fetch: {filename}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        destination.unlink()
    try:
        os.replace(source, destination)
    except OSError:
        shutil.move(str(source), str(destination))
    return destination


def download_files(
    repo: str,
    revision: str,
    filenames: Sequence[str],
    local_dir: Path,
    log: Log,
) -> Path:
    _invoke(log, repo=repo, revision=revision, local_dir=local_dir, files=list(filenames))
    return local_dir


def download_repo(
    repo: str,
    revision: str,
    local_dir: Path,
    log: Log,
    allow: Sequence[str] = (),
) -> Path:
    _invoke(log, repo=repo, revision=revision, local_dir=local_dir, allow=list(allow))
    return local_dir


def check_size(path: Path, expected: int, label: str | None = None) -> None:
    actual = path.stat().st_size if path.exists() else -1
    if actual != expected:
        raise ExecutorError(
            "SETUP_FAILED",
            f"{label or path.name} has {actual} bytes, expected {expected}",
            f"delete {path} and re-run setup",
        )
