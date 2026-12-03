"""Per-kind command construction."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

from ..jsonio import ExecutorError
from ..registry import ModelSpec

COMMON_RESERVED = {
    "--model",
    "-m",
    "--prompt",
    "-p",
    "--prompt-file",
    "--seed",
    "-s",
    "--out",
    "-o",
    "--output",
    # executor-owned
    "--json",
    "--no-wait",
    "--lock-timeout",
    "--timeout",
    "--dry-run",
    "--quiet",
}

KIND_RESERVED = {
    "audio": {"--dit", "--out"},
    "image": {"--base-model", "--output"},
    "video": {"--output", "--one-stage", "--two-stage", "--two-stages-hq", "--dfr"},
}

MODES = {
    "video": {
        "--distilled": "the fused checkpoint is distilled; --distilled is already injected",
    }
}


@dataclass
class RunSpec:
    argv: list[str]
    env: dict[str, str] = field(default_factory=dict)
    cwd: Path | None = None


def _flag_name(token: str) -> str | None:
    if not token.startswith("-") or token == "-":
        return None
    if token.startswith("--"):
        return token.split("=", 1)[0]
    return token


def check_forwarded(spec: ModelSpec, forwarded: Sequence[str]) -> None:
    reserved = COMMON_RESERVED | KIND_RESERVED.get(spec.kind, set())
    for token in forwarded:
        name = _flag_name(token)
        if name is None:
            continue
        if name in reserved:
            value = token.split("=", 1)[1] if "=" in token and token.startswith("--") else ""
            hint = "the executor owns this flag; use its own option instead"
            if name == "--model":
                hint = "choose the model with ./executor generate --model <id>"
            elif name in ("--prompt", "-p"):
                hint = "pass the prompt with --prompt or --prompt-file"
            elif name in ("--out", "-o", "--output"):
                hint = "pass --out <path> to the executor"
            elif name == "--seed":
                hint = "pass --seed to the executor"
            raise ExecutorError("USAGE", f"{spec.kind} does not accept forwarded {name}{value}", hint)


def build(
    spec: ModelSpec,
    prompt: str,
    seed: int,
    temp_output: Path,
    forwarded: Sequence[str],
) -> RunSpec:
    check_forwarded(spec, forwarded)
    if spec.kind == "audio":
        from . import audio

        return audio.build(spec, prompt, seed, temp_output, forwarded)
    if spec.kind == "image":
        from . import image

        return image.build(spec, prompt, seed, temp_output, forwarded)
    if spec.kind == "video":
        from . import video

        return video.build(spec, prompt, seed, temp_output, forwarded)
    raise ExecutorError("USAGE", f"unsupported kind: {spec.kind}")


def build_for_dry_run(
    spec: ModelSpec,
    prompt: str,
    seed: int,
    temp_output: Path,
    forwarded: Sequence[str],
) -> RunSpec:
    """Build the argv without checking the runtime (for --dry-run)."""
    check_forwarded(spec, forwarded)
    if spec.kind == "audio":
        from .. import paths

        return RunSpec(
            [
                str(paths.venv_dir("audio") / "bin" / "python"),
                str(paths.repo_root() / "src" / "executor" / "sa3_fused.py"),
                *spec.defaults,
                "--prompt", prompt,
                "--seed", str(seed),
                *forwarded,
                "--out", str(temp_output),
            ],
            {"PYTHONPATH": str(paths.vendor_path("stable-audio-3") / "optimized" / "mlx" / "scripts")},
            paths.vendor_path("stable-audio-3") / "optimized" / "mlx",
        )
    if spec.kind == "image":
        from .. import paths

        model_dir = paths.model_dir(spec.model_dir_name)
        return RunSpec(
            [
                str(paths.venv_dir("mflux") / "bin" / "mflux-generate-flux2"),
                "--model", str(model_dir),
                *spec.defaults,
                "--prompt", prompt,
                "--seed", str(seed),
                *forwarded,
                "--output", str(temp_output),
            ],
            {},
            Path.cwd(),
        )
    if spec.kind == "video":
        from .. import paths
        from ..setup import video as video_setup
        from . import video

        model_dir = paths.model_dir(spec.model_dir_name)
        gemma_dir = paths.model_dir(video_setup.GEMMA_DIR_NAME)
        return RunSpec(
            [
                str(paths.venv_dir("ltx") / "bin" / "ltx-2-mlx"),
                "generate",
                "--gemma", str(gemma_dir),
                "--model", str(model_dir),
                *spec.defaults,
                "--prompt", prompt,
                "--seed", str(seed),
                *forwarded,
                "--output", str(temp_output),
            ],
            {"LTX2_COMPUTE_DTYPE": video.COMPUTE_DTYPE},
            Path.cwd(),
        )
    raise ExecutorError("USAGE", f"unsupported kind: {spec.kind}")


def help_argv(spec: ModelSpec) -> RunSpec:
    if spec.kind == "audio":
        from ..setup import audio

        python, wrapper, cwd = audio.runtime(spec)
        return RunSpec([str(python), str(wrapper), "--help"], _audio_env(cwd), cwd)
    if spec.kind == "image":
        from ..setup import image

        binary, _model_dir = image.runtime(spec)
        return RunSpec([str(binary), "--help"])
    from ..setup import video

    binary, _model_dir, _gemma = video.runtime(spec)
    return RunSpec([str(binary), "generate", "--help"], dict())


def _audio_env(cwd: Path) -> dict[str, str]:
    scripts = cwd / "scripts"
    return {"PYTHONPATH": str(scripts)}
