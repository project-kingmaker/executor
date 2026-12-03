"""Pinned model registry and name resolution."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Literal

from .jsonio import ExecutorError

Kind = Literal["audio", "image", "video"]


@dataclass(frozen=True)
class ModelSpec:
    id: str
    kind: Kind
    repo: str
    revision: str
    aliases: tuple[str, ...]
    defaults: tuple[str, ...]
    output_exts: tuple[str, ...]
    default_ext: str
    timeout: int
    lock_timeout: int
    title: str
    license: str
    trigger: str | None
    sample_prompt: str

    @property
    def model_dir_name(self) -> str:
        return self.id


AUDIO = ModelSpec(
    id="stable-audio-3-small-music-lofi-jazz-fused",
    kind="audio",
    repo="itslenoid/stable-audio-3-small-music-lofi-jazz-fused",
    revision="db869de484ee82d5c6c7269c01bd1c0af4450c80",
    aliases=("lofi-jazz-fused", "audio"),
    defaults=(
        "--dit",
        "fused",
        "--decoder",
        "same-s",
        "--seconds",
        "45",
        "--steps",
        "16",
        "--cfg",
        "3.0",
    ),
    output_exts=(".wav",),
    default_ext=".wav",
    timeout=1800,
    lock_timeout=900,
    title="Stable Audio 3 small music, lofi-jazz LoRA fused",
    license="Stability AI Community License",
    trigger=None,
    sample_prompt=(
        "late-night lofi jazz trio, warm Rhodes chords, brushed drums, upright bass, "
        "soft vinyl crackle, unhurried groove"
    ),
)

IMAGE = ModelSpec(
    id="flux2-klein-4b-comic-fused-2x",
    kind="image",
    repo="itslenoid/flux2-klein-4b-comic-fused-2x",
    revision="892d937e67118659e32e4b861a21047ebf4334eb",
    aliases=("comic-fused-2x", "image"),
    defaults=(
        "--base-model",
        "flux2-klein-base-4b",
        "--steps",
        "30",
        "--guidance",
        "1.0",
        "--width",
        "1024",
        "--height",
        "1024",
        "--low-ram",
    ),
    output_exts=(".png", ".jpg", ".jpeg", ".webp"),
    default_ext=".png",
    timeout=3600,
    lock_timeout=900,
    title="FLUX.2 klein 4B, comic-illustration LoRA fused at 2x",
    license="Apache-2.0",
    trigger=None,
    sample_prompt=(
        "COMIC, a lone detective under a flickering streetlamp in heavy rain, "
        "bold ink lines, high-contrast shadows, halftone texture, dynamic angle"
    ),
)

VIDEO = ModelSpec(
    id="ltx-2.3-mlx-q4-comic-lora-fused-1.5x",
    kind="video",
    repo="itslenoid/ltx-2.3-mlx-q4-comic-lora-fused-1.5x",
    revision="ce936755d565a65df7dd33b7ddadf9fabee0a11a",
    aliases=("ltx-2.3-comic-fused-1.5x", "comic-fused-1.5x", "video"),
    defaults=(
        "--distilled",
        "-H",
        "480",
        "-W",
        "704",
        "-f",
        "25",
        "--frame-rate",
        "25",
        "--low-ram",
    ),
    output_exts=(".mp4",),
    default_ext=".mp4",
    timeout=7200,
    lock_timeout=3600,
    title="LTX-2.3 22B distilled q4, comic LoRA fused at 1.5x",
    license="LTX-2 Community License",
    trigger="COMIC",
    sample_prompt=(
        "COMIC, a lone detective under a flickering streetlamp in heavy rain, "
        "bold ink lines, dynamic camera pan, cinematic noir framing"
    ),
)

MODELS: tuple[ModelSpec, ...] = (AUDIO, IMAGE, VIDEO)

_BY_ID = {spec.id: spec for spec in MODELS}
_BY_KIND = {spec.kind: spec for spec in MODELS}
_BY_ALIAS: dict[str, ModelSpec] = {}
for _spec in MODELS:
    for _alias in _spec.aliases:
        _BY_ALIAS.setdefault(_alias.lower(), _spec)
_BY_ALIAS.update({spec.id.lower(): spec for spec in MODELS})


def normalize(name: str) -> str:
    return name.strip().lower().rstrip("/")


def _suggest(name: str) -> str:
    wanted = normalize(name)
    candidates = [spec.id for spec in MODELS] + [alias for spec in MODELS for alias in spec.aliases]
    close = [cand for cand in candidates if wanted in cand.lower() or cand.lower() in wanted]
    if close:
        return f"did you mean {', '.join(close[:3])}?"
    return "run ./executor models to list installed models"


def resolve(name: str) -> ModelSpec:
    """Resolve a canonical id, alias, kind shortcut, or ``owner/name``."""
    if not name or not name.strip():
        raise ExecutorError("USAGE", "model name is empty", _suggest(""))
    key = normalize(name)
    if key == "all":
        raise ExecutorError("USAGE", "'all' is only valid for setup/doctor", "pass a concrete model id")
    if key in _BY_KIND:
        return _BY_KIND[key]
    if key in _BY_ALIAS:
        return _BY_ALIAS[key]
    if "/" in key:
        basename = key.rsplit("/", 1)[-1]
        if basename in _BY_ALIAS:
            return _BY_ALIAS[basename]
        key = basename
    if key in _BY_ALIAS:
        return _BY_ALIAS[key]
    raise ExecutorError("USAGE", f"unknown model: {name}", _suggest(name))


def resolve_many(names: Iterable[str]) -> list[ModelSpec]:
    resolved: list[ModelSpec] = []
    seen: set[str] = set()
    for name in names:
        if normalize(name) == "all":
            batch = list(MODELS)
        else:
            batch = [resolve(name)]
        for spec in batch:
            if spec.id not in seen:
                seen.add(spec.id)
                resolved.append(spec)
    return resolved


def all_specs() -> tuple[ModelSpec, ...]:
    return MODELS


def spec_for_kind(kind: str) -> ModelSpec:
    try:
        return _BY_KIND[kind]  # type: ignore[index]
    except KeyError as exc:
        raise ExecutorError("USAGE", f"unknown model kind: {kind}") from exc
