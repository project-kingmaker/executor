"""Tests for `executor.publish` — output validation."""

from __future__ import annotations

import json
import os
import struct
import tempfile
import wave
from pathlib import Path
from unittest.mock import patch

import pytest

from executor import publish, registry, safetensors
from executor.jsonio import ExecutorError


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


class TestWavValidation:
    def test_valid_wav(self, tmp_path: Path) -> None:
        wav_path = tmp_path / "test.wav"
        with wave.open(str(wav_path), "wb") as wf:
            wf.setnchannels(2)
            wf.setsampwidth(2)
            wf.setframerate(44100)
            wf.writeframes(os.urandom(44100 * 2 * 2))  # 44100 frames = 1s at 44100 Hz, 2ch
        meta = publish.probe_wav(wav_path)
        assert meta["format"] == "wav"
        assert meta["sample_rate"] == 44100
        assert meta["channels"] == 2
        assert meta["duration_seconds"] == 1.0

    def test_empty_file_raises(self, tmp_path: Path) -> None:
        p = tmp_path / "empty.wav"
        p.write_bytes(b"")
        with pytest.raises(ExecutorError, match="not a readable WAV"):
            publish.probe_wav(p)


class TestImageValidation:
    def test_valid_png(self, tmp_path: Path) -> None:
        width, height = 512, 256
        p = tmp_path / "test.png"
        with open(p, "wb") as f:
            f.write(b"\x89PNG\r\n\x1a\n")
            # IHDR
            ihdr_payload = struct.pack(">II", width, height) + struct.pack(">BBB", 8, 2, 0)
            ihdr_crc = struct.pack(">I", 0)  # placeholder CRC
            f.write(struct.pack(">I", len(ihdr_payload)))
            f.write(b"IHDR")
            f.write(ihdr_payload)
            f.write(ihdr_crc)
            # IDAT (minimal compressed data, placeholder)
            f.write(struct.pack(">I", 1))
            f.write(b"ID")
            f.write(struct.pack(">I", 0))
            # IEND
            f.write(struct.pack(">I", 0))
            f.write(b"IEND")
            f.write(b"\xae\x42\x60\x82")
        meta = publish.probe_image(p)
        assert meta["format"] == "png"
        assert meta["width"] == width
        assert meta["height"] == height

    def test_invalid_png(self, tmp_path: Path) -> None:
        p = tmp_path / "bad.png"
        p.write_bytes(b"not a png")
        with pytest.raises(ExecutorError, match="not a readable PNG"):
            publish.probe_image(p)

    def test_valid_jpeg(self, tmp_path: Path) -> None:
        p = tmp_path / "test.jpeg"
        with open(p, "wb") as f:
            f.write(b"\xff\xd8")  # SOI marker
            # SOF0 marker directly (skip APP0 to keep it simple)
            f.write(b"\xff\xc0")  # SOF0
            f.write(struct.pack(">H", 11))  # length (includes 2-byte length field): 1 precision + 2 height + 2 width + 1 component count + 3 component data = 9, + 2 = 11
            f.write(struct.pack(">B", 8))  # 8-bit precision
            f.write(struct.pack(">HH", 240, 320))  # height, width
            f.write(struct.pack(">B", 1))  # 1 component (grayscale)
            f.write(b"\x01\x11\x00")  # component 1: Y, 1x1 sampling, quant table 0
            f.write(b"\xff\xd9")  # EOI
        meta = publish.probe_image(p)
        assert meta["format"] == "jpeg"
        assert meta["width"] == 320
        assert meta["height"] == 240

    def test_valid_webp(self, tmp_path: Path) -> None:
        """VP8X WebP with 100x50 — dimensions at bytes 21-26 (relative 1-6 in chunk_data)."""
        p = tmp_path / "test.webp"
        with open(p, "wb") as f:
            f.write(b"RIFF")
            # Total file = 30 bytes, so file_size - 8 = 22
            f.write(struct.pack("<I", 22))
            f.write(b"WEBP")
            f.write(b"VP8X")
            f.write(struct.pack("<I", 10))  # chunk data: flags(1) + width(3) + height(3) + padding(3)
            f.write(b"\x00")  # flags
            # Dimensions at bytes 21-26 (relative 1-6 in chunk_data)
            f.write(bytes([99, 0, 0]))  # width 100 (LE)
            f.write(bytes([49, 0, 0]))  # height 50 (LE)
            f.write(b"\x00\x00\x00")  # padding to fill chunk_data
        meta = publish.probe_image(p)
        assert meta["format"] == "webp"
        assert meta["width"] == 100
        assert meta["height"] == 50


class TestVideoValidation:
    def test_empty_mp4(self, tmp_path: Path) -> None:
        p = tmp_path / "bad.mp4"
        # MP4 layout: 4-byte file_size (little-endian) + "ftyp" + padding
        p.write_bytes(struct.pack("<I", 100) + b"ftyp" + b"\x00" * 92)  # 100 bytes (< 1024)
        with patch("executor.publish.which", return_value=None):
            with pytest.raises(ExecutorError, match="empty MP4 file"):
                publish.probe_video(p)

    def test_no_ffprobe(self, tmp_path: Path) -> None:
        p = tmp_path / "test.mp4"
        p.write_bytes(struct.pack("<I", 2000) + b"ftyp" + b"\x00" * 1992)  # >= 1024 bytes
        with patch("executor.publish.which", return_value=None):
            meta = publish.probe_video(p)
            assert meta["format"] == "mp4"


class TestResolveOutput:
    def test_absolute(self) -> None:
        spec = registry.resolve("audio")
        out = publish.resolve_output(spec, "/tmp/out.wav", "run1")
        assert out.name == "out.wav"

    def test_relative(self, tmp_home: Path) -> None:
        spec = registry.resolve("audio")
        out = publish.resolve_output(spec, "out.wav", "run1")
        # Relative paths are made relative to repo_root, not EXECUTOR_HOME
        assert "out.wav" in str(out)

    def test_wrong_ext(self, tmp_home: Path) -> None:
        spec = registry.resolve("audio")
        with pytest.raises(ExecutorError, match="must end with"):
            publish.resolve_output(spec, "out.txt", "run1")

    def test_directory(self, tmp_home: Path) -> None:
        spec = registry.resolve("audio")
        d = tmp_home / ".executor" / "outputs" / "adir"
        d.mkdir(parents=True)
        # The wrong-extension check fires first since "adir" has no valid extension
        with pytest.raises(ExecutorError):
            publish.resolve_output(spec, str(d), "run1")


class TestValidate:
    def test_empty_file(self, tmp_home: Path) -> None:
        p = tmp_home / ".executor" / "outputs" / "out.wav"
        p.parent.mkdir(parents=True)
        p.touch()
        spec = registry.resolve("audio")
        with pytest.raises(ExecutorError, match="empty file"):
            publish.validate(p, spec)

    def test_missing_file(self, tmp_home: Path) -> None:
        p = tmp_home / ".executor" / "outputs" / "missing.wav"
        spec = registry.resolve("audio")
        with pytest.raises(ExecutorError, match="produced no output"):
            publish.validate(p, spec)


class TestPublishDiscard:
    def test_publish(self, tmp_path: Path) -> None:
        src = tmp_path / "temp.wav"
        dst = tmp_path / "final.wav"
        src.write_bytes(b"fake wav data")
        publish.publish(src, dst)
        assert dst.exists()
        assert not src.exists()

    def test_discard(self, tmp_path: Path) -> None:
        p = tmp_path / "to_delete.wav"
        p.touch()
        publish.discard(p)
        assert not p.exists()

    def test_discard_nonexistent(self, tmp_path: Path) -> None:
        publish.discard(tmp_path / "nowhere.wav")  # should not raise
