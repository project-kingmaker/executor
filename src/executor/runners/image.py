"""mflux FLUX.2 runner."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

from ..registry import ModelSpec
from ..setup import image as image_setup
from . import RunSpec


def build(spec: ModelSpec, prompt: str, seed: int, temp_output: Path, forwarded: Sequence[str]) -> RunSpec:
    binary, model_dir = image_setup.runtime(spec)
    argv = [
        str(binary),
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
    return RunSpec(argv, {}, Path.cwd())
