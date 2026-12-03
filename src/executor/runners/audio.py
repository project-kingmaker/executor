"""Stable Audio 3 MLX runner."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

from ..registry import ModelSpec
from ..setup import audio as audio_setup
from . import RunSpec, _audio_env


def build(spec: ModelSpec, prompt: str, seed: int, temp_output: Path, forwarded: Sequence[str]) -> RunSpec:
    python, wrapper, cwd = audio_setup.runtime(spec)
    argv = [
        str(python),
        str(wrapper),
        *spec.defaults,
        "--prompt",
        prompt,
        "--seed",
        str(seed),
        *forwarded,
        "--out",
        str(temp_output),
    ]
    return RunSpec(argv, _audio_env(cwd), cwd)
