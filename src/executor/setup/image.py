"""FLUX.2 klein 4B with the fused comic-illustration LoRA."""

from __future__ import annotations

from pathlib import Path

from .. import download, manifests, paths
from ..jsonio import ExecutorError
from ..logging import Log
from ..registry import ModelSpec
from . import venvs


def setup(spec: ModelSpec, force: bool, log: Log) -> Path:
    venv = paths.venv_dir("mflux")
    python = venvs.ensure_venv(venv, "3.12", log, force=force)
    binary = venv / "bin" / "mflux-generate-flux2"

    stamp = f"mflux-{manifests.MFLUX_VERSION}"
    if force or not binary.exists() or not venvs.stamp_matches(venv, stamp):
        venvs.pip_install(venv, [f"mflux=={manifests.MFLUX_VERSION}"], log)
        venvs.write_stamp(venv, stamp)
    if not binary.exists():
        raise ExecutorError(
            "SETUP_FAILED",
            f"mflux installed without mflux-generate-flux2 in {venv}",
            "re-run setup with --force",
        )

    model_dir = paths.model_dir(spec.model_dir_name)
    model_dir.mkdir(parents=True, exist_ok=True)

    missing = _missing_files(model_dir)
    if force or missing:
        if missing:
            log.detail(f"image model: {len(missing)} file(s) missing or truncated")
        download.download_repo(spec.repo, spec.revision, model_dir, log)

    still_missing = _missing_files(model_dir)
    if still_missing:
        raise ExecutorError(
            "SETUP_FAILED",
            "image checkpoint is incomplete: " + ", ".join(still_missing[:4]),
            "re-run setup; downloads resume from the Hugging Face cache",
        )
    log.detail(f"image model ready: {sum(p.stat().st_size for p in model_dir.rglob('*') if p.is_file()) / 1e9:.2f} GB")
    return model_dir


def _missing_files(model_dir: Path) -> list[str]:
    missing: list[str] = []
    for relative, expected in manifests.IMAGE_FILES.items():
        path = model_dir / relative
        if not path.exists() or path.stat().st_size != expected:
            missing.append(relative)
    return missing


def runtime(spec: ModelSpec) -> tuple[Path, Path]:
    binary = paths.venv_dir("mflux") / "bin" / "mflux-generate-flux2"
    model_dir = paths.model_dir(spec.model_dir_name)
    if not binary.exists() or not model_dir.exists():
        raise ExecutorError("NOT_SET_UP", "image runtime is incomplete", "run ./executor setup --model image")
    return binary, model_dir
