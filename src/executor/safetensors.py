"""Minimal, streaming safetensors reader/writer.

Only the standard library is used. The extractor rewrites a subset of a
safetensors file into a new file whose tensor data is packed contiguously in
header order (MLX assumes that layout), then verifies a manifest hash of
name/dtype/shape tuples.

Note: the payload is *not* 8-byte aligned per tensor. MLX reads offsets
correctly with an unaligned but contiguous payload; inserting padding without
declaring it corrupts the values. Prefer contiguity over alignment.
"""

from __future__ import annotations

import hashlib
import json
import mmap
import os
import struct
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping

from .jsonio import ExecutorError

MAX_HEADER_BYTES = 512 * 1024 * 1024
COPY_CHUNK = 64 * 1024 * 1024


@dataclass(frozen=True)
class TensorInfo:
    dtype: str
    shape: tuple[int, ...]
    begin: int
    end: int

    @property
    def nbytes(self) -> int:
        return self.end - self.begin


@dataclass
class Header:
    tensors: dict[str, TensorInfo]
    metadata: dict[str, str]
    data_start: int
    header_len: int


@dataclass
class Extraction:
    path: Path
    count: int
    data_bytes: int
    manifest_sha256: str


def read_header(path: Path) -> Header:
    size = path.stat().st_size
    with open(path, "rb") as handle:
        prefix = handle.read(8)
        if len(prefix) != 8:
            raise ExecutorError("INVALID_OUTPUT", f"not a safetensors file: {path}")
        (header_len,) = struct.unpack("<Q", prefix)
        if header_len <= 0 or header_len > MAX_HEADER_BYTES or 8 + header_len > size:
            raise ExecutorError("INVALID_OUTPUT", f"corrupt safetensors header in {path}")
        raw = handle.read(header_len)
    try:
        parsed = json.loads(raw)
    except ValueError as exc:
        raise ExecutorError("INVALID_OUTPUT", f"invalid safetensors JSON in {path}: {exc}") from exc

    metadata = dict(parsed.pop("__metadata__", {}) or {})
    tensors: dict[str, TensorInfo] = {}
    for key, entry in parsed.items():
        try:
            dtype = entry["dtype"]
            shape = tuple(int(dim) for dim in entry["shape"])
            begin, end = (int(value) for value in entry["data_offsets"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ExecutorError("INVALID_OUTPUT", f"malformed tensor entry {key!r} in {path}") from exc
        if begin < 0 or end < begin:
            raise ExecutorError("INVALID_OUTPUT", f"bad offsets for {key!r} in {path}")
        tensors[key] = TensorInfo(dtype, shape, begin, end)

    # Offsets are relative to the end of the header and typically packed
    # contiguously, so the payload size is the largest end offset — not the
    # sum of the ends.
    data_bytes = max((info.end for info in tensors.values()), default=0)
    if 8 + header_len + data_bytes > size:
        raise ExecutorError("INVALID_OUTPUT", f"truncated tensor data in {path}")
    return Header(tensors, metadata, 8 + header_len, header_len)


def manifest_sha256(tensors: Mapping[str, TensorInfo]) -> str:
    """Hash of sorted (name, dtype, shape) tuples — byte-layout independent."""
    items = sorted((name, info.dtype, list(info.shape)) for name, info in tensors.items())
    canonical = json.dumps(items, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def select(header: Header, prefixes: Iterable[str]) -> dict[str, TensorInfo]:
    wanted = tuple(prefixes)
    return {
        name: info
        for name, info in header.tensors.items()
        if any(name.startswith(prefix) for prefix in wanted)
    }


def _build_header(selected: dict[str, TensorInfo]) -> tuple[bytes, dict[str, TensorInfo]]:
    """Return the JSON header bytes and selected tensors with new offsets."""
    ordered = {name: selected[name] for name in sorted(selected)}
    rebuilt: dict[str, TensorInfo] = {}
    offset = 0
    entries: dict[str, dict[str, object]] = {}
    for name, info in ordered.items():
        rebuilt[name] = TensorInfo(info.dtype, info.shape, offset, offset + info.nbytes)
        entries[name] = {
            "dtype": info.dtype,
            "shape": list(info.shape),
            "data_offsets": [offset, offset + info.nbytes],
        }
        offset += info.nbytes

    raw = json.dumps(entries, separators=(",", ":")).encode("utf-8")
    padded = raw + b" " * ((8 - len(raw) % 8) % 8)
    return padded, rebuilt


def _copy_range(src: mmap.mmap, dst, begin: int, end: int) -> None:
    position = begin
    while position < end:
        step = min(COPY_CHUNK, end - position)
        dst.write(src[position : position + step])
        position += step


def extract_subset(
    source: Path,
    destination: Path,
    prefixes: Iterable[str],
) -> Extraction:
    """Write the tensors matching ``prefixes`` to ``destination`` atomically."""
    header = read_header(source)
    selected = select(header, prefixes)
    if not selected:
        raise ExecutorError(
            "INVALID_OUTPUT",
            f"no tensors matching {', '.join(prefixes)} in {source}",
        )

    payload, rebuilt = _build_header(selected)
    destination.parent.mkdir(parents=True, exist_ok=True)
    handle, temp_name = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".tmp", dir=str(destination.parent)
    )
    temp_path = Path(temp_name)
    try:
        with os.fdopen(handle, "wb") as out, open(source, "rb") as src_handle:
            out.write(struct.pack("<Q", len(payload)))
            out.write(payload)
            with mmap.mmap(src_handle.fileno(), 0, access=mmap.ACCESS_READ) as src:
                data_start = header.data_start
                for name, info in rebuilt.items():
                    original = header.tensors[name]
                    _copy_range(
                        src,
                        out,
                        data_start + original.begin,
                        data_start + original.end,
                    )
            out.flush()
            os.fsync(out.fileno())
        os.replace(temp_path, destination)
    except BaseException:
        try:
            os.unlink(temp_path)
        except OSError:
            pass
        raise

    data_bytes = sum(info.nbytes for info in rebuilt.values())
    return Extraction(destination, len(rebuilt), data_bytes, manifest_sha256(rebuilt))


def verify(
    path: Path,
    *,
    expected_count: int | None = None,
    expected_bytes: int | None = None,
    expected_sha256: str | None = None,
) -> dict[str, object]:
    header = read_header(path)
    count = len(header.tensors)
    data_bytes = sum(info.nbytes for info in header.tensors.values())
    sha = manifest_sha256(header.tensors)
    problems: list[str] = []
    if expected_count is not None and count != expected_count:
        problems.append(f"tensor count {count} != {expected_count}")
    if expected_bytes is not None and data_bytes != expected_bytes:
        problems.append(f"data bytes {data_bytes} != {expected_bytes}")
    if expected_sha256 is not None and sha != expected_sha256:
        problems.append(f"manifest {sha[:16]}… != {expected_sha256[:16]}…")
    if problems:
        raise ExecutorError(
            "INVALID_OUTPUT",
            f"artifact verification failed for {path}: " + "; ".join(problems),
        )
    return {"tensors": count, "data_bytes": data_bytes, "manifest_sha256": sha}


def npz_names(path: Path) -> list[str]:
    """List the arrays in an ``.npz`` without decompressing them."""
    try:
        with zipfile.ZipFile(path) as archive:
            names = [name for name in archive.namelist() if name.endswith(".npy")]
    except (OSError, zipfile.BadZipFile) as exc:
        raise ExecutorError("INVALID_OUTPUT", f"not a valid .npz file: {path}") from exc
    return sorted(name[:-4] for name in names)
