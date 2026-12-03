"""Persistent install state for each model."""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from . import paths
from .jsonio import ExecutorError
from .registry import ModelSpec

SCHEMA = 1


def _empty() -> dict[str, Any]:
    return {"schema": SCHEMA, "models": {}}


def load() -> dict[str, Any]:
    path = paths.state_file()
    if not path.exists():
        return _empty()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ExecutorError(
            "INTERNAL",
            f"cannot read {path}: {exc}",
            "delete the file to reset install state, then re-run setup",
        ) from exc
    if not isinstance(data, dict) or data.get("schema") != SCHEMA:
        raise ExecutorError(
            "INTERNAL",
            f"unsupported state schema in {path}",
            "delete the file to reset install state, then re-run setup",
        )
    data.setdefault("models", {})
    return data


def save(data: dict[str, Any]) -> None:
    path = paths.state_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".json.tmp")
    temp.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temp, path)


def get(model_id: str) -> dict[str, Any]:
    return dict(load().get("models", {}).get(model_id, {}))


def record(model_id: str, entry: dict[str, Any]) -> None:
    data = load()
    data.setdefault("models", {})[model_id] = entry
    save(data)


def clear(model_id: str) -> None:
    data = load()
    models = data.setdefault("models", {})
    if model_id in models:
        del models[model_id]
        save(data)


def installed_entry(spec: ModelSpec) -> dict[str, Any]:
    entry = get(spec.id)
    if not entry.get("installed"):
        return {}
    model_path = Path(entry.get("paths", {}).get("model", paths.model_dir(spec.model_dir_name)))
    if not model_path.exists():
        return {}
    return entry


def is_installed(spec: ModelSpec) -> bool:
    return bool(installed_entry(spec))


def mark_installed(spec: ModelSpec, model_path: Path, extra_paths: dict[str, str] | None = None) -> None:
    entry = {
        "installed": True,
        "kind": spec.kind,
        "revision": spec.revision,
        "repo": spec.repo,
        "verified_at": datetime.now(timezone.utc).isoformat(),
        "paths": {"model": str(model_path), **(extra_paths or {})},
    }
    record(spec.id, entry)
