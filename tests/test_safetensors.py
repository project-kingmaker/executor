"""Tests for `executor.safetensors` — header parsing, extraction, manifest hash."""

from __future__ import annotations

import json
import os
import shutil
import struct
import tempfile
import zipfile
from pathlib import Path
from unittest.mock import patch

import pytest

from executor import manifests, paths, registry, safetensors
from executor.jsonio import ExecutorError


class TestReadHeader:
    def test_empty_file_raises(self):
        with tempfile.NamedTemporaryFile(suffix=".safetensors", delete=False) as f:
            path = Path(f.name)
        try:
            with pytest.raises(ExecutorError, match="not a safetensors file"):
                safetensors.read_header(path)
        finally:
            path.unlink()

    def test_truncated_header_raises(self):
        with tempfile.NamedTemporaryFile(suffix=".safetensors", delete=False) as f:
            path = Path(f.name)
            f.write(b"\x00\x00\x00\x00\x00\x00\x00\x00")  # header len 0
        try:
            with pytest.raises(ExecutorError, match="corrupt"):
                safetensors.read_header(path)
        finally:
            path.unlink()

    def test_valid_single_tensor(self) -> None:
        """Write a minimal valid safetensors file with one tensor."""
        with tempfile.NamedTemporaryFile(suffix=".safetensors", delete=False) as f:
            path = Path(f.name)
            arr = b"\x00\x00" * 10  # 10 x F16
            data_start = 100  # header will be padded to ~100 bytes
            hdr = {"t1": {"dtype": "F16", "shape": [10], "data_offsets": [0, 20]}}
            raw = json.dumps(hdr, separators=(",", ":")).encode()
            padded = raw + b" " * ((8 - len(raw) % 8) % 8)
            f.write(struct.pack("<Q", len(padded)))
            f.write(padded)
            f.write(arr)
            f.flush()
            size = f.tell()

        # Verify that the file is valid (no truncation error)
        header = safetensors.read_header(path)
        assert "t1" in header.tensors
        assert header.tensors["t1"].shape == (10,)
        assert header.tensors["t1"].nbytes == 20

        path.unlink()


class TestManifestHash:
    def test_deterministic(self) -> None:
        t1 = safetensors.TensorInfo("F16", (2, 3), 0, 12)
        t2 = safetensors.TensorInfo("F32", (4,), 12, 28)
        hdr = {"a": t1, "b": t2}
        h1 = safetensors.manifest_sha256(hdr)
        h2 = safetensors.manifest_sha256({"b": t2, "a": t1})  # reversed order
        assert h1 == h2

    def test_different_torch_raises(self) -> None:
        """Changing tensor count should produce different hash."""
        t1 = safetensors.TensorInfo("F16", (2, 3), 0, 12)
        h1 = safetensors.manifest_sha256({"a": t1})
        t2 = safetensors.TensorInfo("F16", (2, 3), 0, 12)
        h2 = safetensors.manifest_sha256({"a": t1, "b": t2})
        assert h1 != h2


class TestSelect:
    def test_prefix_match(self) -> None:
        t1 = safetensors.TensorInfo("F16", (2,), 0, 4)
        t2 = safetensors.TensorInfo("F32", (4,), 4, 20)
        header = safetensors.Header(
            tensors={"a.b.c": t1, "a.b.d": t2, "x.y.z": safetensors.TensorInfo("F16", (1,), 20, 22)},
            metadata={},
            data_start=100,
            header_len=50,
        )
        selected = safetensors.select(header, ["a.b"])
        assert len(selected) == 2
        assert "a.b.c" in selected
        assert "a.b.d" in selected

    def test_no_match(self) -> None:
        t1 = safetensors.TensorInfo("F16", (2,), 0, 4)
        header = safetensors.Header(
            tensors={"a.b": t1},
            metadata={},
            data_start=50,
            header_len=20,
        )
        selected = safetensors.select(header, ["x.y"])
        assert len(selected) == 0


class TestNpzNames:
    def test_npz_names_from_real_checkpoint(self) -> None:
        """The real LoRA fused checkpoint has 441 tensors."""
        fused = Path.home() / ".cache" / "huggingface" / "hub" / "models--itslenoid--stable-audio-3-small-music-lofi-jazz-fused" / "blobs" / "dit_sm-music-lofi-jazz-fused.npz"
        if not fused.exists():
            pytest.skip("fused audio checkpoint not cached")
        names = safetensors.npz_names(fused)
        assert len(names) == 441
        assert names[0].startswith("cond.")


class TestVerify:
    def test_real_video_artifacts(self) -> None:
        """Verify the base LTX-2.3 artifacts match the expected hashes."""
        base = Path.home() / ".cache" / "huggingface" / "hub" / "models--dgrauet--ltx-2.3-mlx-q4" / "snapshots" / "latest"
        if not base.exists():
            pytest.skip("LTX-2.3 base not cached")
        for name, artifact in manifests.VIDEO_ARTIFACTS.items():
            # Map local file names
            mapping = {
                "transformer.safetensors": "transformer-distilled.safetensors",
                "connector.safetensors": "connector.safetensors",
                "vae_decoder.safetensors": "vae_decoder.safetensors",
                "vae_encoder.safetensors": "vae_encoder.safetensors",
                "audio_vae.safetensors": "audio_vae.safetensors",
                "vocoder.safetensors": "vocoder.safetensors",
                "spatial_upscaler_x2_v1_1.safetensors": "spatial_upscaler_x2_v1_1.safetensors",
            }
            real_path = base / mapping[name]
            if not real_path.exists():
                pytest.skip(f"{real_path.name} not cached")
            result = safetensors.verify(
                real_path,
                expected_count=artifact["tensors"],
                expected_bytes=artifact["bytes"],
                expected_sha256=artifact["manifest_sha256"],
            )
            assert result["tensors"] == artifact["tensors"]
            assert result["data_bytes"] == artifact["bytes"]
            assert result["manifest_sha256"] == artifact["manifest_sha256"]
