"""Health checks for the local install."""

from __future__ import annotations

import os
import platform
import shutil
import sys
from pathlib import Path
from typing import Any

from . import manifests, paths, state
from .lock import is_held, read_meta
from .process import capture, which
from .registry import ModelSpec
from .setup import audio as audio_setup
from .setup import image as image_setup
from .setup import venvs
from .setup import video as video_setup


def _check(name: str, status: str, detail: str = "") -> dict[str, str]:
    return {"check": name, "status": status, "detail": detail}


def _git_revision(path: Path) -> str | None:
    if not (path / ".git").exists():
        return None
    code, out, _err = capture(["git", "-C", str(path), "rev-parse", "HEAD"])
    return out.strip() if code == 0 else None


def _model_checks(spec: ModelSpec) -> tuple[str, list[dict[str, str]]]:
    checks: list[dict[str, str]] = []
    entry = state.get(spec.id)
    status = "ok"
    if not entry.get("installed"):
        checks.append(_check("install state", "fail", "not installed"))
        return "fail", checks
    checks.append(_check("install state", "ok", entry.get("verified_at", "")))
    if entry.get("revision") != spec.revision:
        checks.append(_check("revision", "warn", f"state {entry.get('revision')} != pinned {spec.revision}"))
        status = "warn"

    model_dir = Path(entry.get("paths", {}).get("model", paths.model_dir(spec.model_dir_name)))
    if model_dir.exists():
        checks.append(_check("model directory", "ok", str(model_dir)))
    else:
        checks.append(_check("model directory", "fail", f"missing {model_dir}"))
        return "fail", checks

    if spec.kind == "audio":
        status = _check_audio(spec, model_dir, checks, status)
    elif spec.kind == "image":
        status = _check_image(spec, model_dir, checks, status)
    elif spec.kind == "video":
        status = _check_video(spec, model_dir, checks, status)
    return status, checks


def _check_audio(spec: ModelSpec, model_dir: Path, checks: list, status: str) -> str:
    for relative, (_hf, expected) in manifests.AUDIO_WEIGHTS.items():
        path = model_dir / Path(relative).name
        actual = path.stat().st_size if path.exists() else -1
        if actual == expected:
            checks.append(_check(path.name, "ok", f"{actual / 1e6:.0f} MB"))
        else:
            checks.append(_check(path.name, "fail", f"{actual} bytes, expected {expected}"))
            status = "fail"
    fused = model_dir / "dit_fused_f16.npz"
    actual = fused.stat().st_size if fused.exists() else -1
    if actual == manifests.AUDIO_FUSED_BYTES:
        checks.append(_check("fused checkpoint", "ok", f"{actual / 1e9:.2f} GB"))
    else:
        checks.append(_check("fused checkpoint", "fail", f"{actual} bytes, expected {manifests.AUDIO_FUSED_BYTES}"))
        status = "fail"

    vendor = paths.vendor_path(audio_setup.AUDIO_VENDOR)
    revision = _git_revision(vendor)
    if revision == manifests.AUDIO_CODE_REVISION:
        checks.append(_check("runtime checkout", "ok", revision[:12]))
    else:
        checks.append(_check("runtime checkout", "fail", f"{revision} != {manifests.AUDIO_CODE_REVISION[:12]}"))
        status = "fail"

    python = paths.venv_dir("audio") / "bin" / "python"
    if python.exists():
        code, _out, _err = venvs.capture_import(python, "mlx")
        if code == 0:
            checks.append(_check("audio venv", "ok", str(python)))
        else:
            checks.append(_check("audio venv", "fail", "cannot import mlx"))
            status = "fail"
    else:
        checks.append(_check("audio venv", "fail", "missing"))
        status = "fail"
    return status


def _check_image(spec: ModelSpec, model_dir: Path, checks: list, status: str) -> str:
    missing = image_setup._missing_files(model_dir)
    if missing:
        checks.append(_check("checkpoint files", "fail", f"{len(missing)} missing/truncated"))
        status = "fail"
    else:
        total = sum(path.stat().st_size for path in model_dir.rglob("*") if path.is_file())
        checks.append(_check("checkpoint files", "ok", f"{total / 1e9:.2f} GB"))
    binary = paths.venv_dir("mflux") / "bin" / "mflux-generate-flux2"
    if binary.exists():
        checks.append(_check("mflux venv", "ok", str(binary)))
    else:
        checks.append(_check("mflux venv", "fail", "mflux-generate-flux2 missing"))
        status = "fail"
    return status


def _check_video(spec: ModelSpec, model_dir: Path, checks: list, status: str) -> str:
    for name, artifact in manifests.VIDEO_ARTIFACTS.items():
        path = model_dir / name
        if video_setup.artifact_ok(path, artifact):
            checks.append(_check(name, "ok", f"{int(artifact['bytes']) / 1e9:.2f} GB"))
        else:
            checks.append(_check(name, "fail", "missing or failed manifest verification"))
            status = "fail"
    if (model_dir / "split_model.json").exists():
        checks.append(_check("split_model.json", "ok"))
    else:
        checks.append(_check("split_model.json", "fail", "missing"))
        status = "fail"

    vendor = paths.vendor_path(video_setup.LTX_VENDOR)
    revision = _git_revision(vendor)
    if revision == manifests.LTX_CODE_REVISION:
        checks.append(_check("runtime checkout", "ok", revision[:12]))
    else:
        checks.append(_check("runtime checkout", "fail", f"{revision} != {manifests.LTX_CODE_REVISION[:12]}"))
        status = "fail"

    binary = paths.venv_dir("ltx") / "bin" / "ltx-2-mlx"
    if binary.exists():
        checks.append(_check("ltx venv", "ok", str(binary)))
    else:
        checks.append(_check("ltx venv", "fail", "ltx-2-mlx missing"))
        status = "fail"

    gemma = paths.model_dir(video_setup.GEMMA_DIR_NAME)
    if (gemma / "config.json").exists() and any(gemma.glob("*.safetensors")):
        checks.append(_check("gemma encoder", "ok", str(gemma)))
    else:
        checks.append(_check("gemma encoder", "fail", f"incomplete {gemma}"))
        status = "fail"

    return status


def environment_checks() -> list[dict[str, str]]:
    checks: list[dict[str, str]] = []
    checks.append(
        _check(
            "platform",
            "ok" if sys.platform == "darwin" and platform.machine() == "arm64" else "fail",
            f"{sys.platform}/{platform.machine()}",
        )
    )
    checks.append(_check("python", "ok" if sys.version_info >= (3, 11) else "fail", platform.python_version()))
    for tool in ("uv", "git", "ffmpeg", "ffprobe"):
        found = which(tool)
        checks.append(_check(tool, "ok" if found else "warn", found or "not found"))
    usage = shutil.disk_usage(paths.home())
    checks.append(_check("free disk", "ok" if usage.free > 10_000_000_000 else "warn", f"{usage.free / 1e9:.1f} GB"))
    return checks


def lock_checks() -> list[dict[str, str]]:
    held = is_held(paths.mlx_lock_path())
    meta = read_meta(paths.mlx_lock_meta_path())
    if held:
        detail = f"pid {meta.get('pid')} {meta.get('kind', '')} {meta.get('model', '')}".strip()
        return [_check("mlx lock", "warn", f"held: {detail}")]
    return [_check("mlx lock", "ok", "free")]


def report(specs: list[ModelSpec]) -> dict[str, Any]:
    paths.ensure_layout()
    env = environment_checks()
    locks = lock_checks()
    models: dict[str, Any] = {}
    overall = "ok"
    for spec in specs:
        status, checks = _model_checks(spec)
        models[spec.id] = {"kind": spec.kind, "status": status, "checks": checks}
        if status == "fail":
            overall = "fail"
        elif status == "warn" and overall == "ok":
            overall = "warn"
    for check in env + locks:
        if check["status"] == "fail":
            overall = "fail"
    return {"ok": True, "command": "doctor", "status": overall, "environment": env, "locks": locks, "models": models}
