"""Stable Audio 3 MLX + fused lofi-jazz checkpoint.

Fused-minimal: no base ``sm-music`` DiT and no encoder. The runtime needs
T5Gemma, the SAME-S decoder, and the fused DiT.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

from .. import download, manifests, paths, safetensors
from ..jsonio import ExecutorError
from ..logging import Log
from ..registry import ModelSpec
from . import venvs
from . import replace_with_link, require_file

AUDIO_VENDOR = "stable-audio-3"


def vendor_mlx() -> Path:
    return paths.vendor_path(AUDIO_VENDOR) / "optimized" / "mlx"


def weights_dir(model_dir: Path) -> Path:
    return model_dir


def setup(spec: ModelSpec, force: bool, log: Log) -> Path:
    vendor = paths.vendor_path(AUDIO_VENDOR)
    venvs.clone_pinned(manifests.AUDIO_CODE_REPO, manifests.AUDIO_CODE_REVISION, vendor, log)

    mlx_dir = vendor_mlx()
    if not (mlx_dir / "scripts" / "sa3_mlx.py").exists():
        raise ExecutorError(
            "SETUP_FAILED",
            f"stable-audio-3 checkout is missing {mlx_dir / 'scripts' / 'sa3_mlx.py'}",
            "re-run setup with --force",
        )

    venv = paths.venv_dir("audio")
    venvs.ensure_venv(venv, "3.11", log, force=force)
    requirements = mlx_dir / "requirements.txt"
    if not requirements.exists():
        raise ExecutorError("SETUP_FAILED", f"missing {requirements}")
    stamp = hashlib.sha256(requirements.read_bytes()).hexdigest()[:16] + "-py311"
    if force or not venvs.stamp_matches(venv, stamp):
        venvs.pip_install_requirements(venv, requirements, log)
        venvs.write_stamp(venv, stamp)

    model_dir = paths.model_dir(spec.model_dir_name)
    model_dir.mkdir(parents=True, exist_ok=True)

    for local_rel, (hf_name, expected) in manifests.AUDIO_WEIGHTS.items():
        destination = model_dir / Path(local_rel).name
        if not (destination.exists() and destination.stat().st_size == expected):
            download.download_file(
                manifests.AUDIO_WEIGHTS_REPO,
                manifests.AUDIO_WEIGHTS_REVISION,
                hf_name,
                destination,
                log,
            )
        download.check_size(destination, expected)

    fused = model_dir / "dit_fused_f16.npz"
    if not (fused.exists() and fused.stat().st_size == manifests.AUDIO_FUSED_BYTES):
        download.download_file(
            spec.repo,
            spec.revision,
            manifests.AUDIO_FUSED_FILE,
            fused,
            log,
        )
    download.check_size(fused, manifests.AUDIO_FUSED_BYTES, "fused audio checkpoint")

    names = safetensors.npz_names(fused)
    if len(names) != manifests.AUDIO_FUSED_TENSORS:
        raise ExecutorError(
            "SETUP_FAILED",
            f"fused audio checkpoint has {len(names)} tensors, expected {manifests.AUDIO_FUSED_TENSORS}",
            "delete the checkpoint and re-run setup",
        )
    log.detail(f"audio checkpoint: {len(names)} tensors, {fused.stat().st_size / 1e9:.2f} GB")

    # The runtime resolves weights relative to the vendored project; symlink
    # the model-dir copies into place so there is exactly one copy on disk.
    runtime_weights = mlx_dir / "models" / "mlx"
    runtime_weights.mkdir(parents=True, exist_ok=True)
    replace_with_link(runtime_weights / "t5gemma_f16.npz", model_dir / "t5gemma_f16.npz")
    replace_with_link(runtime_weights / "same_s_decoder_f32.npz", model_dir / "same_s_decoder_f32.npz")
    replace_with_link(runtime_weights / "dit_fused_f16.npz", fused)

    require_file(model_dir / "t5gemma_f16.npz")
    require_file(model_dir / "same_s_decoder_f32.npz")

    return model_dir


def runtime(spec: ModelSpec) -> tuple[Path, Path, Path]:
    """Return ``(python, wrapper_script, cwd)`` for the audio runner."""
    vendor = paths.vendor_path(AUDIO_VENDOR)
    mlx_dir = vendor_mlx()
    python = paths.venv_dir("audio") / "bin" / "python"
    wrapper = Path(__file__).resolve().parents[1] / "sa3_fused.py"
    if not python.exists() or not (mlx_dir / "scripts" / "sa3_mlx.py").exists():
        raise ExecutorError("NOT_SET_UP", "audio runtime is incomplete", "run ./executor setup --model audio")
    return python, wrapper, mlx_dir
