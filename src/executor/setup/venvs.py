"""Venv creation, pinned installs, and pinned git clones."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Sequence

from .. import paths
from ..jsonio import ExecutorError
from ..logging import Log
from ..process import capture, require, run, which


def _uv() -> str:
    return require(
        "uv",
        "install uv (brew install uv) — setup needs it to build isolated venvs",
    )


def python_in(venv: Path) -> Path:
    return venv / "bin" / "python"


def ensure_venv(venv: Path, python: str, log: Log, *, force: bool = False) -> Path:
    target = python_in(venv)
    if target.exists() and not force:
        return target
    if force and venv.exists():
        shutil.rmtree(venv)
    venv.parent.mkdir(parents=True, exist_ok=True)
    log.info(f"creating venv {paths.relpath(venv)} (Python {python})")
    run([_uv(), "venv", "--python", python, str(venv)], log)
    if not target.exists():
        raise ExecutorError("SETUP_FAILED", f"venv creation failed: {venv}")
    return target


def pip_install(venv: Path, packages: Sequence[str], log: Log) -> None:
    python = python_in(venv)
    log.info(f"installing {len(packages)} package spec(s) into {paths.relpath(venv)}")
    run([_uv(), "pip", "install", "--python", str(python), *packages], log)


def pip_install_requirements(venv: Path, requirements: Path, log: Log) -> None:
    python = python_in(venv)
    log.info(f"installing {paths.relpath(requirements)} into {paths.relpath(venv)}")
    run([_uv(), "pip", "install", "--python", str(python), "-r", str(requirements)], log)


def ensure_tools_venv(log: Log) -> Path:
    venv = paths.venv_dir("tools")
    python = ensure_venv(venv, "3.12", log)
    code, _out, _err = capture([str(python), "-c", "import huggingface_hub"])
    if code != 0:
        pip_install(venv, ["huggingface_hub>=0.20,<2"], log)
    return python_in(venv)


def uv_sync(project: Path, environment: Path, log: Log) -> None:
    """Sync a uv workspace into a venv outside the project tree."""
    environment.parent.mkdir(parents=True, exist_ok=True)
    log.info(f"uv sync --frozen in {paths.relpath(project)} -> {paths.relpath(environment)}")
    run(
        [_uv(), "sync", "--frozen", "--no-dev", "--quiet"],
        log,
        cwd=project,
        env={"UV_PROJECT_ENVIRONMENT": str(environment)},
    )


def clone_pinned(url: str, revision: str, destination: Path, log: Log) -> Path:
    """Clone ``url`` and check out exactly ``revision``."""
    if destination.exists():
        code, out, _err = capture(["git", "-C", str(destination), "rev-parse", "HEAD"])
        if code == 0 and out.strip() == revision:
            log.detail(f"vendor already at {revision[:12]}: {paths.relpath(destination)}")
            return destination
        if not (destination / ".git").exists():
            raise ExecutorError(
                "SETUP_FAILED",
                f"{destination} exists but is not a git checkout",
                f"remove {destination} and re-run setup",
            )
        log.warn(f"checking out pinned revision in {paths.relpath(destination)}")
    else:
        require("git", "install git")
        destination.parent.mkdir(parents=True, exist_ok=True)
        log.info(f"cloning {url} -> {paths.relpath(destination)}")
        run(["git", "clone", "--quiet", url, str(destination)], log)

    run(["git", "-C", str(destination), "checkout", "--quiet", "--detach", revision], log)
    code, out, _err = capture(["git", "-C", str(destination), "rev-parse", "HEAD"])
    if code != 0 or out.strip() != revision:
        raise ExecutorError(
            "SETUP_FAILED",
            f"could not check out {revision} in {destination}",
            f"remove {destination} and re-run setup",
        )
    return destination


def capture_import(python: Path, module: str) -> tuple[int, str, str]:
    return capture([str(python), "-c", f"import {module}"])


def stamp_path(venv: Path) -> Path:
    return venv / ".executor-stamp"


def stamp_matches(venv: Path, value: str) -> bool:
    path = stamp_path(venv)
    try:
        return path.read_text(encoding="utf-8").strip() == value
    except OSError:
        return False


def write_stamp(venv: Path, value: str) -> None:
    stamp_path(venv).write_text(value + "\n", encoding="utf-8")


def binary(venv: Path, name: str) -> Path:
    path = venv / "bin" / name
    if not path.exists():
        raise ExecutorError(
            "SETUP_FAILED",
            f"expected {name} in {paths.relpath(venv)}, but it is missing",
            "re-run setup with --force",
        )
    return path


def have_tool(name: str) -> bool:
    return which(name) is not None
