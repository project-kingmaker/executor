"""LTX-2.3 distilled q4 with the fused comic LoRA.

The upstream repo ships a single 29.4 GB training checkpoint. Only its
``transformer.*`` subset is the inference DiT; the remaining inference
components are embedded too. Setup downloads it once, extracts the subset,
verifies every artifact against a pinned manifest, then deletes the source.
"""

from __future__ import annotations

import json
from pathlib import Path

from .. import download, manifests, paths, safetensors
from ..jsonio import ExecutorError
from ..logging import Log
from ..registry import ModelSpec
from . import venvs
from . import require_file

LTX_VENDOR = "ltx-2-mlx"
GEMMA_DIR_NAME = "gemma-3-12b-it-4bit"


def setup(spec: ModelSpec, force: bool, log: Log) -> Path:
    vendor = paths.vendor_path(LTX_VENDOR)
    venvs.clone_pinned(manifests.LTX_CODE_REPO, manifests.LTX_CODE_REVISION, vendor, log)

    venv = paths.venv_dir("ltx")
    binary = venv / "bin" / "ltx-2-mlx"
    stamp = f"ltx-{manifests.LTX_CODE_REVISION[:12]}"
    if force or not binary.exists() or not venvs.stamp_matches(venv, stamp):
        venvs.uv_sync(vendor, venv, log)
        venvs.write_stamp(venv, stamp)
    if not binary.exists():
        raise ExecutorError(
            "SETUP_FAILED",
            f"ltx-2-mlx was not installed into {venv}",
            "re-run setup with --force",
        )

    model_dir = paths.model_dir(spec.model_dir_name)
    model_dir.mkdir(parents=True, exist_ok=True)
    gemma_dir = paths.model_dir(GEMMA_DIR_NAME)

    _download_configs(model_dir, log)
    _download_gemma(gemma_dir, log)

    pending = {
        name: artifact
        for name, artifact in manifests.VIDEO_ARTIFACTS.items()
        if not artifact_ok(model_dir / name, artifact)
    }
    if pending:
        source = _ensure_source(spec, log)
        _extract(source, model_dir, pending, log)
        _trim_pack_manifest(model_dir, log)
        _delete_source(source, log)
    else:
        log.detail("video artifacts verified; skipping extraction")

    for name, artifact in manifests.VIDEO_ARTIFACTS.items():
        safetensors.verify(
            model_dir / name,
            expected_count=artifact["tensors"],
            expected_bytes=artifact["bytes"],
            expected_sha256=artifact["manifest_sha256"],
        )
    require_file(gemma_dir / "config.json")
    return model_dir


def _artifact_path(model_dir: Path, name: str) -> Path:
    return model_dir / name


def artifact_ok(path: Path, artifact: dict[str, object]) -> bool:
    if not path.exists():
        return False
    try:
        info = safetensors.verify(
            path,
            expected_count=int(artifact["tensors"]),
            expected_bytes=int(artifact["bytes"]),
            expected_sha256=str(artifact["manifest_sha256"]),
        )
    except ExecutorError:
        return False
    return int(info["data_bytes"]) + _header_bytes(path) == path.stat().st_size


def _header_bytes(path: Path) -> int:
    header = safetensors.read_header(path)
    return header.data_start


def _download_configs(model_dir: Path, log: Log) -> None:
    wanted = [name for name in manifests.VIDEO_BASE_CONFIGS if not (model_dir / name).exists()]
    if not wanted:
        return
    download.download_files(
        manifests.LTX_BASE_REPO,
        manifests.LTX_BASE_REVISION,
        wanted,
        model_dir,
        log,
    )


def _download_gemma(gemma_dir: Path, log: Log) -> None:
    marker = gemma_dir / "config.json"
    if marker.exists() and any(gemma_dir.glob("*.safetensors")):
        return
    log.info("downloading Gemma 3 12B 4-bit text encoder")
    download.download_repo(
        manifests.LTX_GEMMA_REPO,
        manifests.LTX_GEMMA_REVISION,
        gemma_dir,
        log,
    )
    require_file(marker)


def _ensure_source(spec: ModelSpec, log: Log) -> Path:
    source = paths.cache_dir() / "ltx-fused" / manifests.VIDEO_FUSED_FILE
    if source.exists() and source.stat().st_size == manifests.VIDEO_FUSED_BYTES:
        log.detail(f"fused checkpoint already downloaded: {paths.relpath(source)}")
        return source
    log.info(f"downloading fused video checkpoint (~{manifests.VIDEO_FUSED_BYTES / 1e9:.1f} GB)")
    download.download_file(
        spec.repo,
        spec.revision,
        manifests.VIDEO_FUSED_FILE,
        source,
        log,
    )
    download.check_size(source, manifests.VIDEO_FUSED_BYTES, "fused video checkpoint")
    return source


def _extract(
    source: Path,
    model_dir: Path,
    pending: dict[str, dict[str, object]],
    log: Log,
) -> None:
    total = sum(int(artifact["bytes"]) for artifact in pending.values())
    log.info(f"extracting {len(pending)} artifact(s), {total / 1e9:.1f} GB")
    for name, artifact in pending.items():
        destination = _artifact_path(model_dir, name)
        log.info(f"  extracting {name} ({int(artifact['bytes']) / 1e9:.2f} GB)")
        result = safetensors.extract_subset(source, destination, [str(artifact["prefix"])])
        if result.count != int(artifact["tensors"]):
            raise ExecutorError(
                "SETUP_FAILED",
                f"{name}: extracted {result.count} tensors, expected {artifact['tensors']}",
            )
        if result.data_bytes != int(artifact["bytes"]):
            raise ExecutorError(
                "SETUP_FAILED",
                f"{name}: extracted {result.data_bytes} bytes, expected {artifact['bytes']}",
            )
        if result.manifest_sha256 != str(artifact["manifest_sha256"]):
            raise ExecutorError(
                "SETUP_FAILED",
                f"{name}: manifest {result.manifest_sha256[:16]}… did not match",
                "delete the artifact and re-run setup",
            )


def _trim_pack_manifest(model_dir: Path, log: Log) -> None:
    """Keep split_model.json honest about the packed subset."""
    path = model_dir / "split_model.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ExecutorError("SETUP_FAILED", f"cannot read {path}: {exc}") from exc
    components = [
        name.removesuffix(".safetensors")
        for name in manifests.VIDEO_ARTIFACTS
        if name != "transformer.safetensors"
    ]
    data["components"] = components
    data["transformer_variants"] = ["distilled"]
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    log.detail("trimmed split_model.json to the extracted components")


def _delete_source(source: Path, log: Log) -> None:
    try:
        source.unlink()
    except OSError as exc:
        log.warn(f"could not delete {source}: {exc}")
        return
    parent = source.parent
    try:
        parent.rmdir()
    except OSError:
        pass
    log.detail(f"deleted fused source checkpoint ({manifests.VIDEO_FUSED_BYTES / 1e9:.1f} GB reclaimed)")


def runtime(spec: ModelSpec) -> tuple[Path, Path, Path]:
    """Return ``(binary, model_dir, gemma_dir)`` for the video runner."""
    binary = paths.venv_dir("ltx") / "bin" / "ltx-2-mlx"
    model_dir = paths.model_dir(spec.model_dir_name)
    gemma_dir = paths.model_dir(GEMMA_DIR_NAME)
    if not binary.exists() or not model_dir.exists():
        raise ExecutorError("NOT_SET_UP", "video runtime is incomplete", "run ./executor setup --model video")
    if not (gemma_dir / "config.json").exists():
        raise ExecutorError("NOT_SET_UP", "video text encoder is missing", "run ./executor setup --model video")
    return binary, model_dir, gemma_dir
