"""ltx-2-mlx distilled runner."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

from ..process import which
from ..registry import ModelSpec
from ..setup import video as video_setup
from . import RunSpec

COMPUTE_DTYPE = "float16"


def build(spec: ModelSpec, prompt: str, seed: int, temp_output: Path, forwarded: Sequence[str]) -> RunSpec:
    binary, model_dir, gemma_dir = video_setup.runtime(spec)
    argv = [
        str(binary),
        "generate",
        "--gemma",
        str(gemma_dir),
        "--model",
        str(model_dir),
        *spec.defaults,
        "--prompt",
        prompt,
        "--seed",
        str(seed),
        *forwarded,
        "--output",
        str(temp_output),
    ]
    if which("caffeinate"):
        argv = ["caffeinate", "-i", *argv]
    return RunSpec(argv, {"LTX2_COMPUTE_DTYPE": COMPUTE_DTYPE}, Path.cwd())
