# executor — design

A repo-local CLI (`./executor`) that provisions and runs three Apple Silicon
generative models with one command surface:

| Kind | Model |
|---|---|
| audio | `itslenoid/stable-audio-3-small-music-lofi-jazz-fused` |
| image | `itslenoid/flux2-klein-4b-comic-fused-2x` |
| video | `itslenoid/ltx-2.3-mlx-q4-comic-lora-fused-1.5x` |

Everything lives under `.executor/` inside this repo. There is no global
install, no PATH modification, and no reliance on the user's global `mflux`,
`ltx-2-mlx`, or Python packages.

## Goals

- `./executor setup` provisions everything; `--model` provisions one model.
- `./executor generate --model <id>` runs the selected model and forwards
  arbitrary model-specific arguments.
- Machine callers get a clean `--json` contract: stdout is one JSON object,
  logs go to stderr and `.executor/logs/`.
- All MLX work is serialized by a file lock. Audio, image, and video never run
  concurrently because they contend for the same Metal device.
- Generated artifacts are written to a temp file, validated, then atomically
  published.
- Setup is pinned and reproducible: upstream repos, model repos, and text
  encoders are all pinned to exact revisions/commits.

## Non-goals

- No global CLI installation.
- No web UI or server.
- No training, fine-tuning, or LoRA fusion. The CLI consumes pre-fused
  checkpoints.
- No Windows/Linux support. macOS arm64 only.

## CLI surface

```
./executor setup    [--model <id> ...] [--force] [--no-smoke] [--json]
./executor generate --model <id> [common flags] [--] [model flags...]
./executor models   [--json]
./executor info     --model <id> [--json]
./executor doctor   [--model <id> ...] [--smoke] [--json]
```

### `setup`

- Bare `./executor setup` provisions all three models.
- `--model` may be repeated and accepts canonical ids, aliases, or kind
  shortcuts (`audio`, `image`, `video`), plus `all`.
- Idempotent. Existing verified assets are reused. `--force` rebuilds
  venvs/vendor trees and re-verifies, but does not delete valid multi-GB
  weights just to re-download them.
- Downloads are resumable and pinned by revision.
- Setup is serialized by a separate `.executor/run/setup.lock` so two setups
  cannot race. It does not hold the generation lock while downloading.
- Smoke tests run unless `--no-smoke`. The video smoke test also takes the
  generation lock, so it never overlaps a real generation.

### `generate`

Required: `--model <id>`.

Common flags handled by the executor:

| Flag | Meaning |
|---|---|
| `--model`, `-m` | registry id or alias |
| `--prompt`, `-p` | prompt text |
| `--prompt-file` | read prompt from a file |
| `--seed`, `-s` | explicit seed; random 31-bit seed if omitted |
| `--out`, `-o` | final output path; kind-specific extension |
| `--json` | one JSON object on stdout |
| `--no-wait` | fail immediately if the MLX lock is held |
| `--lock-timeout` | seconds to wait for the lock |
| `--timeout` | seconds before the child is killed |
| `--dry-run` | print/emit the resolved command without running it |
| `--` | stop parsing executor flags; remaining args are forwarded verbatim |

Unrecognized flags are forwarded verbatim to the underlying runtime. Model
defaults are inserted first and forwarded args come after, so a later
`--steps 20` or `-f 49` overrides a default naturally.

Reserved passthrough flags (usage error if forwarded): `--model/-m`,
`--prompt/-p`, `--prompt-file`, `--seed/-s`, `--out/-o`, `--output`.

If forwarding includes `-h/--help`, the executor runs the upstream command
with inherited stdio so the real help is shown. With `--json`, this is a usage
error because it would break stdout purity.

`--out` is translated per kind:

| Kind | Upstream flag | Extensions |
|---|---|---|
| audio | `--out` | `.wav` |
| image | `--output` | `.png`, `.jpg`, `.jpeg`, `.webp` |
| video | `--output` | `.mp4` |

If `--out` is omitted, the executor chooses
`.executor/outputs/<timestamp>-<id>.<ext>`.

### `models` / `info` / `doctor`

- `models` lists ids, aliases, kinds, defaults, revisions, and per-model setup
  status.
- `info --model <id>` prints revisions, install paths, defaults, license,
  trigger words, and a sample command.
- `doctor` checks platform, Python/uv/git/ffmpeg/ffprobe, venvs, pinned
  revisions, artifact sizes, safetensors manifests, Gemma, lock state, and free
  disk. `--smoke` adds real generation checks.

## Model registry

| Canonical id | Kind | Runtime | Defaults |
|---|---|---|---|
| `stable-audio-3-small-music-lofi-jazz-fused` | audio | vendored `stable-audio-3` + `sa3_fused.py` wrapper | `--seconds 45 --steps 16 --cfg 3.0 --dit fused --decoder same-s` |
| `flux2-klein-4b-comic-fused-2x` | image | repo-local `mflux 0.24.0` venv | `--steps 30 --guidance 1.0 --width 1024 --height 1024 --low-ram` |
| `ltx-2.3-mlx-q4-comic-lora-fused-1.5x` | video | vendored `ltx-2-mlx` venv | `--distilled -H 480 -W 704 -f 25 --frame-rate 25 --low-ram` |

Aliases:

| Canonical id | Aliases |
|---|---|
| `stable-audio-3-small-music-lofi-jazz-fused` | `lofi-jazz-fused`, `audio` |
| `flux2-klein-4b-comic-fused-2x` | `comic-fused-2x`, `image` |
| `ltx-2.3-mlx-q4-comic-lora-fused-1.5x` | `ltx-2.3-comic-fused-1.5x`, `comic-fused-1.5x`, `video` |

Canonical ids are the Hugging Face repo basenames. Resolution tries an exact
id, then an alias, then a kind shortcut; if the name still has an `owner/`
prefix, the prefix is stripped and the basename is retried. So
`itslenoid/flux2-klein-4b-comic-fused-2x` resolves without per-owner aliases,
and because the canonical id is the basename, `--model <id>` and the model's
repo name are interchangeable for the canonical form. Kind shortcuts resolve
only when exactly one model of that kind exists.

### Pinned sources

| Source | Revision |
|---|---|
| `Stability-AI/stable-audio-3` (code) | `4007b6f2987bcb760626c2b4ae3e3541753984e9` |
| `stabilityai/stable-audio-3-optimized` (weights) | `30cb2644da54bfa63275d1bc7f1fa67fc718680f` |
| audio fused checkpoint | `db869de484ee82d5c6c7269c01bd1c0af4450c80` |
| image fused checkpoint | `892d937e67118659e32e4b861a21047ebf4334eb` |
| `dgrauet/ltx-2-mlx` (code) | `fb838fbdde30b8f93b6bdf27099528946181c524` |
| `dgrauet/ltx-2.3-mlx-q4` (base pack/configs) | `f306259444116d71927188af2fbbf7fdc1a8089a` |
| video fused checkpoint | `ce936755d565a65df7dd33b7ddadf9fabee0a11a` |
| `mlx-community/gemma-3-12b-it-4bit` | `86cc6a8dedbc456dd0e4af01a9d09f396f77e558` |

## Repository layout

```
executor                         # executable shim, repo-local only
DESIGN.md
README.md
.gitignore                       # ignores .executor/
pyproject.toml                   # dev/test tooling only
src/executor/
  __init__.py
  __main__.py
  cli.py                         # argparse + dispatch
  registry.py                    # model specs and aliases
  paths.py                       # .executor/ paths, ids, temp names
  state.py                       # state.json read/write
  jsonio.py                      # envelopes, error codes, stdout discipline
  logging.py                     # stderr + per-run log files
  lock.py                        # global MLX flock + setup flock
  process.py                     # subprocess, streaming, timeout, caffeinate
  publish.py                     # temp file, validation, atomic rename
  safetensors.py                 # header parse, subset extraction, manifest hash
  setup/
    __init__.py
    audio.py
    image.py
    video.py
    venvs.py
  runners/
    audio.py
    image.py
    video.py
  sa3_fused.py                   # audio wrapper registering DIT_CHOICES["fused"]
  doctor.py
  manifests.py                   # pinned sizes, revisions, manifest hashes
tests/
  test_registry.py
  test_cli_passthrough.py
  test_commands.py
  test_safetensors.py
  test_publish.py
  test_lock.py
  test_timeout.py
  test_json.py
  test_state.py
```

The `executor` shim only locates its own directory, adds `src` to
`PYTHONPATH`, and execs `python3 -m executor "$@"`. It requires Python 3.11+.
The executor package itself uses only the standard library.

Runtime data:

```
.executor/
  state.json
  run/
    mlx.lock
    mlx.lock.json
    setup.lock
  logs/
    setup-<id>.log
    generate-<id>.log
  outputs/
  tmp/
  cache/
    hf/                          # HF metadata/download cache
    ltx-fused/                   # temporary 29.4 GB source during video setup
    ltx-base-config/             # tiny base config files
  vendor/
    stable-audio-3/              # pinned clone
    ltx-2-mlx/                   # pinned clone
  venvs/
    audio/
    mflux/
    ltx/
  models/
    stable-audio-3-small-music-lofi-jazz-fused/
    flux2-klein-4b-comic-fused-2x/
    ltx-2.3-mlx-q4-comic-lora-fused-1.5x/
    gemma-3-12b-it-4bit/
```

## State

`.executor/state.json` is per-model and versioned:

```json
{
  "schema": 1,
  "models": {
    "ltx-2.3-mlx-q4-comic-lora-fused-1.5x": {
      "installed": true,
      "revision": "ce936755d565a65df7dd33b7ddadf9fabee0a11a",
      "paths": {
        "model": "/abs/.executor/models/ltx-2.3-mlx-q4-comic-lora-fused-1.5x",
        "gemma": "/abs/.executor/models/gemma-3-12b-it-4bit",
        "venv": "/abs/.executor/venvs/ltx",
        "vendor": "/abs/.executor/vendor/ltx-2-mlx"
      },
      "verified_at": "2026-12-03T12:00:00Z"
    }
  }
}
```

`generate` checks only the selected model. A missing model exits `3` with a
`NOT_SET_UP` error and a setup hint.

## Setup

### Audio

Fused-minimal: no base `sm-music` DiT or encoder.

1. Clone `Stability-AI/stable-audio-3` at the pinned commit.
2. Create a Python 3.11 venv and install the repo's inference dependencies.
3. Download the optimized weights subset:
   - `MLX/t5gemma_f16.npz` — 567,443,068 B
   - `MLX/same_s_decoder_f32.npz` — 218,090,820 B
4. Download the fused checkpoint — 1,632,167,138 B.
5. Verify the fused checkpoint has the 441 tensor names expected by
   `MLX/dit_sm-music_f16.npz`.
6. Smoke-test a 3-second generation.

Audio is wired through `src/executor/sa3_fused.py`, which imports the vendored
`sa3_mlx`, registers `DIT_CHOICES["fused"]`, and calls `main()`. Upstream code
is not patched.

### Image

1. Create `.executor/venvs/mflux` with Python 3.12 and install
   `mflux==0.24.0` (matches the checkpoint's `mflux_model.json`).
2. Download `itslenoid/flux2-klein-4b-comic-fused-2x` at the pinned revision
   (~8.57 GB).
3. Expose the snapshot at a stable path under `.executor/models/`.
4. Verify required files and sizes:
   `text_encoder/{0,1}.safetensors`, `transformer/{0,1}.safetensors`,
   `vae/0.safetensors`, tokenizer files.
5. Smoke-test a 512×512, 2-step image and validate dimensions.

The runner invokes the repo-local `mflux-generate-flux2`, not the global
`mflux`.

### Video

The video repo contains a single 29.4 GB `transformer.safetensors`. It is a
full training checkpoint:

| Prefix | Size | Fate |
|---|---:|---|
| `transformer.*` | 11.32 GB | extracted as the fused distilled transformer |
| `diffusion_model.*` | 7.60 GB | unused training state, discarded |
| `connector.*`, `vae_*`, `audio_vae.*`, `vocoder.*`, upscaler | ~9.2 GB | extracted as the base components |

The `transformer.*` manifest exactly matches
`dgrauet/ltx-2.3-mlx-q4/transformer-distilled.safetensors`:

- 7,450 tensors
- 11,320,998,400 data bytes
- identical names, shapes, dtypes
- manifest SHA-256
  `fe24ba73d086dd69b0b19c0f741ac521eab695a8b2066bed92da9e6959b63ec8`

So the checkpoint is a drop-in for the **distilled** pipeline. `--one-stage`
and `--two-stage` are not supported by the assembled pack and are rejected.

Steps:

1. Clone `dgrauet/ltx-2-mlx` at the pinned commit.
2. Create `.executor/venvs/ltx` with Python 3.12 and `uv sync --frozen`
   (inference deps only, not trainer/HDR extras).
3. Download the fused checkpoint at the pinned revision to
   `.executor/cache/ltx-fused/` (~29.4 GB).
4. Download only the tiny base configs from `dgrauet/ltx-2.3-mlx-q4`:
   `config.json`, `embedded_config.json`, `quantize_config.json`,
   `split_model.json`, `spatial_upscaler_x2_v1_1_config.json`, `LICENSE`.
5. Download `mlx-community/gemma-3-12b-it-4bit` (~3.4 GB) to
   `.executor/models/gemma-3-12b-it-4bit/`.
6. Extract the inference subset from the fused file with a streaming
   safetensors copy (no full-file materialization):

   | Output file | Tensors | Bytes | Manifest SHA-256 |
   |---|---:|---:|---|
   | `transformer.safetensors` | 7,450 | 11,320,998,400 | `fe24ba73d086dd69b0b19c0f741ac521eab695a8b2066bed92da9e6959b63ec8` |
   | `connector.safetensors` | 262 | 6,344,455,168 | `b2ad59aa2254b628c12da450706204d306ecf73d6f70cd99795f13096805db31` |
   | `vae_decoder.safetensors` | 86 | 814,338,656 | `1105934cc6f9f357f60fc2648416511bd8933059e312ec808e547a450e2ace97` |
   | `vae_encoder.safetensors` | 86 | 637,874,306 | `1805a4909185332e548c4b18edc638f74aae09c9b65177030976500ba6cdba28` |
   | `audio_vae.safetensors` | 102 | 106,496,804 | `4049b413fcbfd06fd1c373240e2febf16c0347f159f27a58eeace5ffc32fd799` |
   | `vocoder.safetensors` | 1,227 | 258,170,064 | `d4cab37180e9bf776b08d54b0c53f46ba031cd3439c20a8ae342d5932156749b` |
   | `spatial_upscaler_x2_v1_1.safetensors` | 72 | 995,735,808 | `9cf5e39e78b21998258e861d4ea9d1c1d4b3ba274a30904f7b229025025b9f8c` |

   The extractor:
   - parses the source header
   - selects keys by prefix (keeping the prefix, e.g. `transformer.`)
   - builds a new header with 8-byte-aligned offsets
   - copies each tensor's bytes directly from the source data section
   - pads the JSON header to a multiple of 8
   - verifies the resulting manifest hash before publishing

7. Copy/symlink the base configs and `LICENSE` into the pack.
8. Delete the 29.4 GB source and its download cache only after every extracted
   file verifies. This reduces steady-state video usage from ~53 GB to ~24 GB.
9. Smoke-test: `9` frames, `256×256`, `--distilled`, validate with `ffprobe`.

Network cost: ~32.8 GB (29.4 fused + 3.4 Gemma + tiny configs).
Steady-state video model: ~24 GB.
Peak during video setup: ~53 GB.

## Command construction

### Audio

```
.executor/vendor/stable-audio-3/.venv/bin/python src/executor/sa3_fused.py \
  --dit fused --decoder same-s --seconds 45 --steps 16 --cfg 3.0 \
  --prompt "…" --seed 42 \
  <forwarded args> \
  --out <temp>.wav
```

Output: `.wav`, validated with the standard `wave` module.

### Image

```
.executor/venvs/mflux/bin/mflux-generate-flux2 \
  --model .executor/models/flux2-klein-4b-comic-fused-2x \
  --steps 30 --guidance 1.0 --width 1024 --height 1024 --low-ram \
  --prompt "…" --seed 42 \
  <forwarded args> \
  --output <temp>.png
```

Output: image file, validated with Pillow (dimensions, decodability).

### Video

```
caffeinate -i .executor/venvs/ltx/bin/ltx-2-mlx generate \
  --distilled \
  --gemma <abs>/.executor/models/gemma-3-12b-it-4bit \
  --model <abs>/.executor/models/ltx-2.3-comic-fused-1.5x \
  -H 480 -W 704 -f 25 --frame-rate 25 --low-ram \
  --prompt "…" --seed 42 \
  <forwarded args> \
  --output <temp>.mp4
```

Environment:

- `LTX2_COMPUTE_DTYPE=float16`
- `PYTHONUNBUFFERED=1`

macOS `caffeinate -i` wraps the child to prevent idle sleep during long
generations. It is a no-op if unavailable.

Video output is validated with `ffprobe`:

- a video stream exists
- duration > 0
- dimensions are readable
- audio presence is recorded in the JSON envelope

## Passthrough rules

Forwarded args are appended after model defaults. Long and short forms are
both accepted for upstream flags.

Executors reserve and reject:

- `--model`, `-m`
- `--prompt`, `-p`
- `--prompt-file`
- `--seed`, `-s`
- `--out`, `-o`
- `--output`

Video additionally rejects pipeline-mode flags that cannot work with the
single fused distilled checkpoint:

- `--one-stage`
- `--two-stage`
- `--two-stages-hq`
- `--dfr`

`--distilled` is allowed and idempotent. `--gemma` is allowed and overrides the
executor's local 4B default. `--low-ram` is injected and duplicate-safe.

`--` stops executor parsing; everything after it is forwarded. Reserved-flag
checks still apply so a forwarded `--model` cannot silently break the runner.

## Locking, timeouts, publishing

One global lock serializes all MLX work:

```
.executor/run/mlx.lock
```

- `flock(LOCK_EX)`.
- Metadata in `.executor/run/mlx.lock.json`: pid, kind, model, started_at.
- Default wait: 900 s (audio/image), 3600 s (video).
- `--no-wait` -> exit `5` with `BUSY`.
- Released on normal exit, error, timeout, and SIGINT/SIGTERM.

Timeouts:

| Kind | Default |
|---|---:|
| audio | 1800 s |
| image | 3600 s |
| video | 7200 s |

On timeout: SIGTERM the child process group, wait, SIGKILL if needed, remove
the temp output, exit `6`.

Publishing:

1. Create a unique temp file in the destination directory (same filesystem).
2. Run the child with the temp path.
3. Validate the temp file by kind.
4. `os.replace(temp, final)`.
5. Remove the temp on any failure.

Temp names avoid `{`/`}` because mflux formats `--output` with `str.format`.

## JSON contract

`--json` always emits exactly one JSON object on stdout. All logs, progress,
and child output go to stderr and `.executor/logs/generate-<id>.log`.

Success:

```json
{
  "ok": true,
  "id": "gen_…",
  "command": "generate",
  "kind": "video",
  "model": "ltx-2.3-mlx-q4-comic-lora-fused-1.5x",
  "model_repo": "itslenoid/ltx-2.3-mlx-q4-comic-lora-fused-1.5x",
  "model_revision": "ce936755d565a65df7dd33b7ddadf9fabee0a11a",
  "output": "/abs/detective.mp4",
  "seed": 42,
  "width": 704,
  "height": 480,
  "frames": 25,
  "frame_rate": 25,
  "duration_seconds": 1.0,
  "has_audio": true,
  "format": "mp4",
  "elapsed_seconds": 412.3,
  "forwarded_args": ["-f", "25", "-H", "480", "-W", "704"],
  "log": "/abs/.executor/logs/generate-….log"
}
```

Audio replaces the video fields with `duration_seconds`, `sample_rate`,
`channels`. Image uses `width`, `height`, `format`.

Failure:

```json
{
  "ok": false,
  "id": "gen_…",
  "command": "generate",
  "error": {
    "code": "NOT_SET_UP",
    "message": "model ltx-2.3-mlx-q4-comic-lora-fused-1.5x is not installed",
    "hint": "run ./executor setup --model video"
  }
}
```

Exit codes:

| Code | Meaning |
|---:|---|
| 0 | success |
| 2 | usage error |
| 3 | model not set up |
| 4 | generation failed |
| 5 | lock busy / lock timeout |
| 6 | generation timeout |
| 7 | invalid output |

`--dry-run` emits the resolved command and env without taking the lock:

```json
{
  "ok": true,
  "dry_run": true,
  "kind": "video",
  "command_argv": ["..."],
  "env": {"LTX2_COMPUTE_DTYPE": "float16"},
  "output": "/abs/out.mp4"
}
```

## Error handling

- Setup failures identify the failing step, URL/revision, and log path.
- Missing/corrupt assets are detected by size and safetensors header checks.
- A child non-zero exit maps to `GENERATION_FAILED` with the last N log lines
  in the message.
- A child killed by a signal maps to `GENERATION_FAILED` with the signal.
- A missing `ffmpeg`/`ffprobe` is reported by `doctor` and at video setup.
- Disk preflight: setup refuses to start when free space is below the estimate
  for the requested models.

## Testing and verification

Unit tests (no model weights):

- model resolution, aliases, kind shortcuts
- passthrough parsing: defaults order, `--flag=value`, short flags, `--`,
  reserved flags, `--help`
- command builders for audio/image/video
- safetensors header parsing, subset extraction, manifest hashing
- atomic publish and cleanup on validation failure
- WAV/PNG/MP4 validation, including mocked `ffprobe`
- lock serialization and `--no-wait` busy path
- timeout kill and temp cleanup
- JSON stdout purity and error envelopes
- state read/write and `NOT_SET_UP`
- doctor status aggregation

Real verification:

1. `./executor setup` (all three) or `./executor setup --model video`.
2. `./executor doctor --json`.
3. Audio: 45-second lofi-jazz clip.
4. Image: 1024×1024 comic panel.
5. Video: 25-frame 480×704 `COMIC` clip; inspect with `ffprobe`.
6. Concurrent audio+video calls to confirm the global lock serializes.
7. `--json` piped to `jq` with stderr discarded.
8. `--dry-run`, `--no-audio`, `-f 49`, `-H 720 -W 1280`.

## Disk and time estimates

| Component | Steady state | Network |
|---|---:|---:|
| audio models + venv | ~3.5 GB | ~2.4 GB |
| image model + venv | ~10 GB | ~8.6 GB |
| video models + venv | ~25.5 GB | ~32.8 GB |
| **total** | **~39 GB** | **~44 GB** |

Peak disk during video setup is ~53 GB for the video model alone because the
29.4 GB source and the ~24 GB extracted pack coexist temporarily. With all
three installed, peak is roughly 65–70 GB. The current machine has ~120 GB
free.

## Defaults

- Video audio generation: **on** (upstream default). `--no-audio` is forwarded
  for silent clips. The LoRA was trained with `generate_audio: false`, so the
  audio branch is base LTX-2.3, not comic-tuned.
- Video trigger word: examples use `COMIC` (the fused model card's spelling);
  the family README also uses `COMICS`.
- Video dimensions/frames/fps match the training setup: `704×480`, 25 frames,
  25 fps.
- `--low-ram` is always injected for video. The machine has 16 GB unified
  memory and the runtime streams transformer blocks from disk.
- Seeds are explicit and recorded in the JSON envelope.
