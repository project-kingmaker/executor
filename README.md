# executor

**Local audio, image, and video generation on Apple Silicon — behind one command.**

[![Apple Silicon](https://img.shields.io/badge/Apple%20Silicon-arm64-black?logo=apple)](https://developer.apple.com/metal/)
[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![MLX](https://img.shields.io/badge/Powered%20by-MLX-orange)](https://github.com/ml-explore/mlx)
[![Zero Global Install](https://img.shields.io/badge/Install-Repo--Local-brightgreen)](#notes)

`executor` provisions and runs three curated Apple Silicon generative models — **lofi-jazz audio**, **comic-style images**, and **audio-enabled video** — with zero global installs, no `PATH` changes, and a single unified CLI.

## Why executor?

- **Three modalities, one interface:** Generate `.wav` music, `.png` illustrations, and `.mp4` video clips using the same `./executor generate` command.
- **100% local on Apple Silicon:** Runs natively on Metal via MLX with automatic `--low-ram` tuning so even 16 GB Macs can render video.
- **Zero-pollution setup:** Everything — virtual environments, pinned model weights, logs, and locks — lives inside `.executor/`. Delete the folder and it's gone.
- **Built for both humans and pipelines:** Clean terminal progress by default, or pass `--json` for structured single-object output and deterministic exit codes.

## How it works

```mermaid
flowchart LR
    CLI["./executor"] --> Setup["setup\n(provision & verify)"]
    CLI --> Gen["generate\n(--model audio | image | video)"]
    Setup --> Store[(".executor/\nvenvs · models · logs")]
    Gen --> Lock["MLX File Lock\n(.executor/run/mlx.lock)"]
    Lock --> Audio["Audio\nStable Audio 3"]
    Lock --> Image["Image\nmflux (Flux2 Klein)"]
    Lock --> Video["Video\nLTX-2.3 MLX"]
```

## Quick start

```bash
# 1. Provision everything (downloads ~44 GB total)
./executor setup

# 2. Generate an audio clip
./executor generate --model audio -p "late-night lofi jazz" --out jazz.wav

# 3. Generate an image
./executor generate --model image -p "COMIC, rainy neon alley" --out panel.png --json

# 4. Generate a video clip
./executor generate --model video -p "COMIC, detective in the rain" -f 49 --out clip.mp4
```

## Prerequisites

| Requirement | Minimum |
|---|---|
| OS | macOS (Apple Silicon, arm64) |
| Python | 3.11 or newer |
| Disk (all three models) | ~39 GB steady state, ~65–70 GB peak during setup |
| Memory (video) | 16 GB recommended; `--low-ram` is injected automatically |

## Commands

```
./executor setup    [--model <id> ...] [--force] [--no-smoke] [--json]
./executor generate --model <id> [options] [--] [upstream options...]
./executor models   [--json]
./executor info     --model <id> [--json]
./executor doctor   [--model <id> ...] [--smoke] [--json]
```

### `setup`

Downloads and provisions one or more models.

| Flag | Meaning |
|---|---|
| bare | provision all three models |
| `--model <id>` | provision only the specified model (repeated allowed) |
| `--force` | rebuild venvs and re-verify assets |
| `--no-smoke` | skip the smoke test after download |
| `--json` | emit progress as JSON on stdout |

Model ids, aliases, or kind shortcuts (`audio`, `image`, `video`) are all accepted.

### `generate`

Runs the selected model.

| Flag | Meaning |
|---|---|
| `--model, -m` | model id, alias, or kind shortcut (**required**) |
| `--prompt, -p` | prompt text |
| `--prompt-file` | read prompt from a file |
| `--seed, -s` | explicit seed (default: random 31-bit) |
| `--out, -o` | final output path (extension chosen per kind) |
| `--json` | one JSON object on stdout; logs go to stderr |
| `--no-wait` | fail immediately if the MLX lock is held by another job |
| `--lock-timeout` | seconds to wait for the lock (default: 900 audio/image, 3600 video) |
| `--timeout` | seconds before the child is killed (default: 1800 audio, 3600 image, 7200 video) |
| `--dry-run` | print the resolved command without running it |
| `--quiet` | suppress progress on stderr (logs still written) |
| `--` | stop parsing; remaining flags are forwarded verbatim to the model |

Unrecognized flags are forwarded to the underlying runtime. Model defaults are inserted first, so forwarded flags (e.g. `--steps 20`, `-f 49`) override them naturally.

#### `--` passthrough

Everything after `--` is forwarded verbatim. Reserved-flag checks still apply:

```bash
# Upstream model help
./executor generate --model video -- --help

# Custom dimensions + silent clip
./executor generate --model video -p "..." -- -H 720 -W 1280 -f 49 --no-audio
```

## Model reference

| Kind | Canonical id | Aliases | Runtime | Defaults |
|---|---|---|---|---|
| audio | `stable-audio-3-small-music-lofi-jazz-fused` | `lofi-jazz-fused`, `audio` | Stable Audio 3 fused-minimal | `--seconds 45 --steps 16 --cfg 3.0 --dit fused --decoder same-s` |
| image | `flux2-klein-4b-comic-fused-2x` | `comic-fused-2x`, `image` | mflux 0.24.0 | `--steps 30 --guidance 1.0 --width 1024 --height 1024 --low-ram` |
| video | `ltx-2.3-mlx-q4-comic-lora-fused-1.5x` | `ltx-2.3-comic-fused-1.5x`, `comic-fused-1.5x`, `video` | LTX-2.3 MLX distilled | `--distilled -H 480 -W 704 -f 25 --frame-rate 25 --low-ram` |

Kind shortcuts (`audio`, `image`, `video`) resolve when exactly one model of that kind is registered. Hugging Face repo names with the owner prefix stripped also work (e.g. `itslenoid/ltx-2.3-mlx-q4-comic-lora-fused-1.5x` resolves by basename).

### Video notes

- The video model uses a **comic-illustration LoRA fused at 1.5×**. Use `COMIC` as a trigger word.
- Audio generation is **enabled by default**. Add `--no-audio` for silent clips.
- The pipeline uses `--low-ram` which streams transformer blocks from disk — essential for 16 GB machines.
- Default resolution: 704×480, 25 frames, 25 fps. Override freely.
- Text encoder: **Gemma 3 12B** (4-bit) at `.executor/models/gemma-3-12b-it-4bit`.

## JSON output

With `--json`, stdout contains exactly one JSON object. All progress, logs, and child output go to stderr and `.executor/logs/`.

**Success:**

```json
{
  "ok": true,
  "id": "gen_20261203T120000_a1b2c3",
  "command": "generate",
  "kind": "video",
  "model": "ltx-2.3-mlx-q4-comic-lora-fused-1.5x",
  "output": "/abs/clip.mp4",
  "seed": 42,
  "width": 704,
  "height": 480,
  "frames": 25,
  "frame_rate": 25,
  "duration_seconds": 1.0,
  "has_audio": true,
  "format": "mp4",
  "elapsed_seconds": 412.3,
  "forwarded_args": ["-f", "49", "-H", "720"],
  "log": "/abs/.executor/logs/generate-gen_20261203T120000_a1b2c3.log"
}
```

Audio replaces video-specific fields with `duration_seconds`, `sample_rate`, `channels`. Image uses `width`, `height`, `format`.

**Error:**

```json
{
  "ok": false,
  "id": "gen_…",
  "error": {
    "code": "NOT_SET_UP",
    "message": "model video is not installed",
    "hint": "run ./executor setup --model video"
  }
}
```

## Locking and concurrency

All MLX work is serialized by a file lock at `.executor/run/mlx.lock`. Audio, image, and video never run concurrently because they contend for the same Metal device.

## Diagnostics

```bash
./executor models                          # list all models and status
./executor info --model video --json       # detailed model info
./executor doctor                          # system + model health
./executor doctor --smoke                  # + real generation smoke tests
```

## Disk usage

| Component | Steady state | Network download |
|---|---:|---:|
| audio | ~3.5 GB | ~2.4 GB |
| image | ~10 GB | ~8.6 GB |
| video | ~25.5 GB | ~32.8 GB |
| **total** | **~39 GB** | **~44 GB** |

Peak during video setup reaches ~53 GB temporarily (the 29.4 GB source and extracted pack coexist). The source is deleted after verification.

## Error codes

| Exit code | Meaning |
|---:|---|
| 0 | success |
| 2 | usage error |
| 3 | model not set up |
| 4 | generation failed |
| 5 | lock busy / timeout |
| 6 | generation timeout |
| 7 | invalid output |

## Notes

- **No global install.** The `./executor` shim sets `PYTHONPATH` and execs Python. Nothing touches PATH.
- **Stdlib only.** The executor uses zero third-party dependencies. All MLX runtimes live in isolated venvs under `.executor/venvs/`.
- **Pinned and reproducible.** Code repos, model weights, and text encoders are pinned to exact revisions.
