"""Filesystem layout for all repo-local executor state."""

from __future__ import annotations

import os
import secrets
import time
from pathlib import Path

TMP_TOKEN_BYTES = 6


def repo_root() -> Path:
    """Return the checkout root that holds this package (``.../src/executor``)."""
    return Path(__file__).resolve().parents[2]


def home() -> Path:
    """Return the ``.executor`` data root.

    ``EXECUTOR_HOME`` overrides the location; tests use it to stay out of the
    real checkout.
    """
    override = os.environ.get("EXECUTOR_HOME")
    if override:
        return Path(override).expanduser().resolve()
    return repo_root() / ".executor"


def state_file() -> Path:
    return home() / "state.json"


def run_dir() -> Path:
    return home() / "run"


def logs_dir() -> Path:
    return home() / "logs"


def outputs_dir() -> Path:
    return home() / "outputs"


def tmp_dir() -> Path:
    return home() / "tmp"


def cache_dir() -> Path:
    return home() / "cache"


def vendor_dir() -> Path:
    return home() / "vendor"


def venvs_dir() -> Path:
    return home() / "venvs"


def models_dir() -> Path:
    return home() / "models"


def mlx_lock_path() -> Path:
    return run_dir() / "mlx.lock"


def mlx_lock_meta_path() -> Path:
    return run_dir() / "mlx.lock.json"


def setup_lock_path() -> Path:
    return run_dir() / "setup.lock"


def setup_lock_meta_path() -> Path:
    return run_dir() / "setup.lock.json"


def model_dir(model_id: str) -> Path:
    return models_dir() / model_id


def venv_dir(name: str) -> Path:
    return venvs_dir() / name


def vendor_path(name: str) -> Path:
    return vendor_dir() / name


def ensure_layout() -> None:
    for path in (
        home(),
        run_dir(),
        logs_dir(),
        outputs_dir(),
        tmp_dir(),
        cache_dir(),
        vendor_dir(),
        venvs_dir(),
        models_dir(),
    ):
        path.mkdir(parents=True, exist_ok=True)


def new_run_id(prefix: str) -> str:
    stamp = time.strftime("%Y%m%dT%H%M%S", time.gmtime())
    return f"{prefix}_{stamp}_{secrets.token_hex(3)}"


def safe_name(value: str) -> str:
    """Make a string safe for a filename component."""
    keep = []
    for char in value:
        if char.isalnum() or char in "._-":
            keep.append(char)
        else:
            keep.append("-")
    return "".join(keep).strip("-") or "model"


def temp_output(final: Path) -> Path:
    """A unique sibling temp path, on the same filesystem as ``final``.

    Braces are deliberately absent: mflux formats ``--output`` with
    ``str.format(seed=...)`` and would choke on them.
    """
    token = secrets.token_hex(TMP_TOKEN_BYTES)
    return final.parent / f".{final.stem}.executor-{token}{final.suffix}"


def relpath(path: Path) -> str:
    """Render a path relative to the checkout when it lives inside it."""
    try:
        return str(path.resolve().relative_to(repo_root()))
    except ValueError:
        return str(path)
