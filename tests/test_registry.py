"""Tests for `executor.registry` — name resolution."""

from __future__ import annotations

import pytest

from executor import registry
from executor.jsonio import ExecutorError


class TestResolve:
    def test_canonical_id(self) -> None:
        spec = registry.resolve("stable-audio-3-small-music-lofi-jazz-fused")
        assert spec.id == "stable-audio-3-small-music-lofi-jazz-fused"
        assert spec.kind == "audio"

    def test_alias(self) -> None:
        assert registry.resolve("lofi-jazz-fused").id == "stable-audio-3-small-music-lofi-jazz-fused"
        assert registry.resolve("audio").id == "stable-audio-3-small-music-lofi-jazz-fused"
        assert registry.resolve("comic-fused-2x").id == "flux2-klein-4b-comic-fused-2x"
        assert registry.resolve("image").id == "flux2-klein-4b-comic-fused-2x"
        assert registry.resolve("video").id == "ltx-2.3-mlx-q4-comic-lora-fused-1.5x"
        assert registry.resolve("ltx-2.3-comic-fused-1.5x").id == "ltx-2.3-mlx-q4-comic-lora-fused-1.5x"
        assert registry.resolve("comic-fused-1.5x").id == "ltx-2.3-mlx-q4-comic-lora-fused-1.5x"

    def test_basename_strips_owner_prefix(self) -> None:
        """Resolving `itslenoid/<basename>` falls back to basename."""
        assert registry.resolve("itslenoid/flux2-klein-4b-comic-fused-2x").id == "flux2-klein-4b-comic-fused-2x"
        assert registry.resolve("itslenoid/stable-audio-3-small-music-lofi-jazz-fused").id == "stable-audio-3-small-music-lofi-jazz-fused"
        assert registry.resolve("itslenoid/ltx-2.3-mlx-q4-comic-lora-fused-1.5x").id == "ltx-2.3-mlx-q4-comic-lora-fused-1.5x"

    def test_case_insensitive(self) -> None:
        assert registry.resolve("AUDIO").id == "stable-audio-3-small-music-lofi-jazz-fused"
        assert registry.resolve("Image").id == "flux2-klein-4b-comic-fused-2x"
        assert registry.resolve("Video").id == "ltx-2.3-mlx-q4-comic-lora-fused-1.5x"

    def test_whitespace_stripped(self) -> None:
        assert registry.resolve("  audio  ").id == "stable-audio-3-small-music-lofi-jazz-fused"

    def test_slash_trimmed(self) -> None:
        assert registry.resolve("video/").id == "ltx-2.3-mlx-q4-comic-lora-fused-1.5x"

    def test_empty_name(self) -> None:
        with pytest.raises(ExecutorError, match="model name is empty"):
            registry.resolve("")

    def test_unknown(self) -> None:
        with pytest.raises(ExecutorError, match="unknown model"):
            registry.resolve("nonexistent-model")

    def test_all_rejected_for_resolve(self) -> None:
        with pytest.raises(ExecutorError, match="'all' is only valid"):
            registry.resolve("all")


class TestResolveMany:
    def test_single(self) -> None:
        assert len(registry.resolve_many(["audio"])) == 1

    def test_duplicate(self) -> None:
        result = registry.resolve_many(["audio", "audio"])
        assert len(result) == 1

    def test_mixed(self) -> None:
        result = registry.resolve_many(["audio", "image", "lofi-jazz-fused"])
        assert len(result) == 2  # audio deduped

    def test_all(self) -> None:
        result = registry.resolve_many(["all"])
        assert len(result) == 3
        kinds = {s.kind for s in result}
        assert kinds == {"audio", "image", "video"}


class TestAllSpecs:
    def test_count(self) -> None:
        assert len(registry.all_specs()) == 3

    def test_no_dupes(self) -> None:
        ids = [s.id for s in registry.all_specs()]
        assert len(ids) == len(set(ids))


class TestSpecForKind:
    def test_valid(self) -> None:
        assert registry.spec_for_kind("audio").id == "stable-audio-3-small-music-lofi-jazz-fused"
        assert registry.spec_for_kind("image").id == "flux2-klein-4b-comic-fused-2x"
        assert registry.spec_for_kind("video").id == "ltx-2.3-mlx-q4-comic-lora-fused-1.5x"

    def test_invalid(self) -> None:
        with pytest.raises(ExecutorError, match="unknown model kind"):
            registry.spec_for_kind("text")
