"""Setup dispatch, disk preflight, and shared helpers."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Callable, Iterable

from .. import manifests, paths
from ..jsonio import ExecutorError
from ..logging import Log
from ..registry import ModelSpec

# Free space each kind needs while setup runs, in bytes. Video is the sum of
# the 29.4 GB source checkpoint and the ~24 GB extracted pack, which coexist
# until verification succeeds.
REQUIRED_FREE = {
    "audio": 4_500_000_000,
    "image": 11_000_000_000,
    "video": 56_000_000_000,
}


def preflight(specs: Iterable[ModelSpec], force: bool, log: Log) -> None:
    from .. import state

    needed = 0
    for spec in specs:
        if not force and state.is_installed(spec):
            continue
        needed += REQUIRED_FREE.get(spec.kind, 10_000_000_000)
    if needed == 0:
        return
    free = shutil.disk_usage(paths.home()).free
    log.detail(f"disk preflight: {free / 1e9:.1f} GB free, {needed / 1e9:.1f} GB required")
    if free < needed:
        raise ExecutorError(
            "SETUP_FAILED",
            f"insufficient disk space: {free / 1e9:.1f} GB free, need ~{needed / 1e9:.1f} GB",
            "free up space or install models one at a time with --model",
        )


def _setup_audio(spec: ModelSpec, force: bool, log: Log) -> Path:
    from . import audio

    return audio.setup(spec, force, log)


def _setup_image(spec: ModelSpec, force: bool, log: Log) -> Path:
    from . import image

    return image.setup(spec, force, log)


def _setup_video(spec: ModelSpec, force: bool, log: Log) -> Path:
    from . import video

    return video.setup(spec, force, log)


_HANDLERS: dict[str, Callable[[ModelSpec, bool, Log], Path]] = {
    "audio": _setup_audio,
    "image": _setup_image,
    "video": _setup_video,
}


def install(spec: ModelSpec, force: bool, log: Log) -> Path:
    log.info(f"setting up {spec.kind}: {spec.id}")
    handler = _HANDLERS[spec.kind]
    return handler(spec, force, log)


def replace_with_link(link: Path, target: Path) -> None:
    """Point ``link`` at ``target`` idempotently."""
    link.parent.mkdir(parents=True, exist_ok=True)
    if link.is_symlink():
        if link.resolve() == target.resolve():
            return
        link.unlink()
    elif link.exists():
        link.unlink()
    link.symlink_to(target)


def require_file(path: Path, minimum: int = 1) -> None:
    size = path.stat().st_size if path.exists() else -1
    if size < minimum:
        raise ExecutorError(
            "SETUP_FAILED",
            f"missing or truncated file: {path} ({size} bytes)",
            "re-run setup; it resumes incomplete downloads",
        )


def human_bytes(value: int) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(value) < 1000 or unit == "TB":
            return f"{value:.1f} {unit}"
        value /= 1000
    return f"{value:.1f} TB"


__all__ = [
    "install",
    "preflight",
    "replace_with_link",
    "require_file",
    "human_bytes",
    "manifests",
]
