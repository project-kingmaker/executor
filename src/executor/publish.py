"""Output validation and atomic publishing."""

from __future__ import annotations

import json
import os
import struct
import wave
from pathlib import Path
from typing import Any

from . import paths
from .jsonio import ExecutorError
from .process import capture, which
from .registry import ModelSpec


class InvalidOutput(ExecutorError):
    def __init__(self, message: str) -> None:
        super().__init__("INVALID_OUTPUT", message)


def default_output(spec: ModelSpec, run_id: str) -> Path:
    return paths.outputs_dir() / f"{run_id}{spec.default_ext}"


def resolve_output(spec: ModelSpec, requested: str | None, run_id: str) -> Path:
    if not requested:
        return default_output(spec, run_id)
    final = Path(requested).expanduser()
    if not final.is_absolute():
        final = paths.repo_root() / final
    final = final.resolve(strict=False)
    if final.suffix.lower() not in spec.output_exts:
        raise ExecutorError(
            "USAGE",
            f"{spec.kind} output must end with one of {', '.join(spec.output_exts)}",
            f"pass --out something{spec.default_ext}",
        )
    if final.is_dir():
        raise ExecutorError("USAGE", f"output path is a directory: {final}")
    return final


def publish(temp: Path, final: Path) -> None:
    final.parent.mkdir(parents=True, exist_ok=True)
    os.replace(temp, final)


def discard(temp: Path) -> None:
    try:
        temp.unlink()
    except OSError:
        pass


# --- validators --------------------------------------------------------------


def probe_wav(path: Path) -> dict[str, Any]:
    try:
        with wave.open(str(path), "rb") as handle:
            channels = handle.getnchannels()
            sample_rate = handle.getframerate()
            frames = handle.getnframes()
    except (wave.Error, EOFError) as exc:
        raise InvalidOutput(f"not a readable WAV file: {path}") from exc
    if frames <= 0 or sample_rate <= 0 or channels <= 0:
        raise InvalidOutput(f"empty WAV file: {path}")
    return {
        "format": "wav",
        "duration_seconds": round(frames / sample_rate, 3),
        "sample_rate": sample_rate,
        "channels": channels,
    }


def _png_size(path: Path) -> tuple[int, int]:
    with open(path, "rb") as handle:
        head = handle.read(24)
    if len(head) < 24 or head[:8] != b"\x89PNG\r\n\x1a\n" or head[12:16] != b"IHDR":
        raise InvalidOutput(f"not a readable PNG file: {path}")
    width, height = struct.unpack(">II", head[16:24])
    return width, height


def _jpeg_size(path: Path) -> tuple[int, int]:
    sof = {0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF}
    with open(path, "rb") as handle:
        if handle.read(2) != b"\xff\xd8":
            raise InvalidOutput(f"not a readable JPEG file: {path}")
        while True:
            marker = handle.read(2)
            if len(marker) < 2:
                break
            if marker[0] != 0xFF:
                break
            code = marker[1]
            if code in (0xD8, 0xD9) or 0xD0 <= code <= 0xD7:
                continue
            length_raw = handle.read(2)
            if len(length_raw) < 2:
                break
            (length,) = struct.unpack(">H", length_raw)
            if length < 2:
                break
            if code in sof:
                payload = handle.read(5)
                if len(payload) < 5:
                    break
                height, width = struct.unpack(">HH", payload[1:5])
                return width, height
            handle.seek(length - 2, os.SEEK_CUR)
    raise InvalidOutput(f"JPEG dimensions not found: {path}")


def _webp_size(path: Path) -> tuple[int, int]:
    with open(path, "rb") as handle:
        head = handle.read(30)
    if len(head) < 16 or head[:4] != b"RIFF" or head[8:12] != b"WEBP":
        raise InvalidOutput(f"not a readable WebP file: {path}")
    chunk = head[12:16]
    if chunk == b"VP8X":
        # VP8X ChunkData: flags(1) + FirstWidth(3) + FirstHeight(3) at relative offsets 0, 1, 4
        # → file bytes 20–29
        width = 1 + int.from_bytes(head[21:24], "little")
        height = 1 + int.from_bytes(head[24:27], "little")
        return width, height
    if chunk == b"VP8L":
        bits = head[21:25]
        if len(bits) < 4:
            raise InvalidOutput(f"truncated WebP file: {path}")
        b0, b1, b2, b3 = bits
        width = 1 + (b0 | ((b1 & 0x3F) << 8))
        height = 1 + ((b1 >> 6) | (b2 << 2) | ((b3 & 0x0F) << 10))
        return width, height
    if chunk == b"VP8 ":
        if head[23:26] != b"\x9d\x01\x2a":
            raise InvalidOutput(f"unsupported WebP bitstream: {path}")
        width = int.from_bytes(head[26:28], "little") & 0x3FFF
        height = int.from_bytes(head[28:30], "little") & 0x3FFF
        return width, height
    raise InvalidOutput(f"unsupported WebP chunk {chunk!r}: {path}")


def probe_image(path: Path) -> dict[str, Any]:
    suffix = path.suffix.lower()
    if suffix == ".png":
        width, height = _png_size(path)
        fmt = "png"
    elif suffix in (".jpg", ".jpeg"):
        width, height = _jpeg_size(path)
        fmt = "jpeg"
    elif suffix == ".webp":
        width, height = _webp_size(path)
        fmt = "webp"
    else:
        raise InvalidOutput(f"unsupported image extension: {path.suffix}")
    if width <= 0 or height <= 0:
        raise InvalidOutput(f"invalid image dimensions in {path}")
    return {"format": fmt, "width": width, "height": height}


def _ffprobe(path: Path) -> dict[str, Any] | None:
    if which("ffprobe") is None:
        return None
    code, out, err = capture(
        [
            "ffprobe",
            "-v",
            "error",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            str(path),
        ],
        timeout=60,
    )
    if code != 0:
        raise InvalidOutput(f"ffprobe cannot read {path}: {err.strip() or 'unknown error'}")
    try:
        return json.loads(out)
    except ValueError as exc:
        raise InvalidOutput(f"ffprobe returned invalid JSON for {path}") from exc


def probe_video(path: Path) -> dict[str, Any]:
    data = _ffprobe(path)
    if data is None:
        with open(path, "rb") as handle:
            head = handle.read(64)
        if len(head) < 16 or head[4:8] != b"ftyp":
            raise InvalidOutput(f"not a readable MP4 file: {path}")
        if path.stat().st_size < 1024:
            raise InvalidOutput(f"empty MP4 file: {path}")
        return {"format": "mp4", "duration_seconds": None, "has_audio": None, "width": None, "height": None}

    streams = data.get("streams") or []
    video = next((stream for stream in streams if stream.get("codec_type") == "video"), None)
    if video is None:
        raise InvalidOutput(f"MP4 has no video stream: {path}")
    has_audio = any(stream.get("codec_type") == "audio" for stream in streams)

    duration = None
    for candidate in (data.get("format", {}).get("duration"), video.get("duration")):
        try:
            duration = float(candidate) if candidate is not None else None
        except (TypeError, ValueError):
            duration = None
        if duration:
            break
    if duration is not None and duration <= 0:
        raise InvalidOutput(f"MP4 has zero duration: {path}")

    return {
        "format": "mp4",
        "width": video.get("width"),
        "height": video.get("height"),
        "duration_seconds": round(duration, 3) if duration else None,
        "has_audio": has_audio,
    }


def validate(path: Path, spec: ModelSpec) -> dict[str, Any]:
    if not path.exists():
        raise InvalidOutput(f"generation produced no output at {path}")
    if path.stat().st_size == 0:
        raise InvalidOutput(f"generation produced an empty file at {path}")
    if spec.kind == "audio":
        return probe_wav(path)
    if spec.kind == "image":
        return probe_image(path)
    if spec.kind == "video":
        return probe_video(path)
    raise InvalidOutput(f"cannot validate kind {spec.kind}")
