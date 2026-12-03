"""Tests for `executor.runners` — argv construction."""

from __future__ import annotations

import os
from pathlib import Path
from unittest.mock import patch

import pytest

from executor import manifests, paths, registry, runners


@pytest.fixture()
def tmp_home(tmp_path: Path):
    old = os.environ.get("EXECUTOR_HOME")
    os.environ["EXECUTOR_HOME"] = str(tmp_path)
    try:
        yield tmp_path
    finally:
        if old:
            os.environ["EXECUTOR_HOME"] = old
        else:
            os.environ.pop("EXECUTOR_HOME", None)


def test_build_for_dry_run_audio(tmp_home: Path) -> None:
    spec = registry.resolve("audio")
    temp = paths.temp_output(paths.outputs_dir() / "test.wav")
    runspec = runners.build_for_dry_run(spec, "lofi jazz", 42, temp, ["--steps", "8"])
    assert "lofi jazz" in runspec.argv
    assert "--out" in runspec.argv
    assert "fused" in runspec.argv
    assert "--steps" in runspec.argv
    assert "8" in runspec.argv


def test_build_for_dry_run_image(tmp_home: Path) -> None:
    spec = registry.resolve("image")
    temp = paths.temp_output(paths.outputs_dir() / "test.png")
    runspec = runners.build_for_dry_run(spec, "comic test", 42, temp, ["--guidance", "2.0"])
    assert "--model" in runspec.argv
    assert "comic test" in runspec.argv
    assert "flux2-klein" in str(runspec.argv)


def test_build_for_dry_run_video(tmp_home: Path) -> None:
    spec = registry.resolve("video")
    temp = paths.temp_output(paths.outputs_dir() / "test.mp4")
    runspec = runners.build_for_dry_run(spec, "test video", 42, temp, ["-f", "49", "--no-audio"])
    assert "generate" in runspec.argv
    assert "-f" in runspec.argv
    assert "49" in runspec.argv
    assert "--no-audio" in runspec.argv
    assert "LTX2_COMPUTE_DTYPE" in runspec.env


def test_forwarded_rejected(tmp_home: Path) -> None:
    """Reserved flags should be rejected by check_forwarded."""
    spec = registry.resolve("audio")  # audio
    with pytest.raises(Exception, match="does not accept forwarded"):
        runners.check_forwarded(spec, ["--model", "other"])

    with pytest.raises(Exception, match="does not accept forwarded"):
        runners.check_forwarded(spec, ["--prompt", "hello"])

    with pytest.raises(Exception, match="does not accept forwarded"):
        runners.check_forwarded(spec, ["--json"])


def test_forwarded_allowed(tmp_home: Path) -> None:
    """Unrecognized flags should be accepted."""
    spec = registry.resolve("audio")  # audio
    runners.check_forwarded(spec, ["--custom-flag", "value"])


def test_forwarded_seed_rejected(tmp_home: Path) -> None:
    """--seed is executor-owned."""
    spec = registry.resolve("audio")  # audio
    with pytest.raises(Exception, match="does not accept forwarded"):
        runners.check_forwarded(spec, ["--seed", "42"])


def test_video_reserved_flags(tmp_home: Path) -> None:
    """Video-specific reserved flags should be rejected."""
    spec = registry.resolve("video")  # video
    with pytest.raises(Exception, match="does not accept forwarded"):
        runners.check_forwarded(spec, ["--one-stage"])
