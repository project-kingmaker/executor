"""Command-line interface: setup, generate, models, info, doctor."""

from __future__ import annotations

import secrets
import shlex
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

from . import doctor as doctor_mod
from . import paths, publish, registry, runners, smoke, state
from .jsonio import (
    ExecutorError,
    EXIT_OK,
    failure,
    not_set_up,
    success,
    usage,
    write_json,
)
from .lock import mlx_lock, setup_lock
from .logging import Log
from .process import describe_failure, run, run_inherit
from .setup import install, preflight
from .setup import audio as audio_setup
from .setup import image as image_setup
from .setup import video as video_setup

MAIN_HELP = """\
executor — repo-local runner for fused audio, image, and video models

usage:
  ./executor setup    [--model <id> ...] [--force] [--no-smoke] [--json]
  ./executor generate --model <id> [options] [--] [upstream options...]
  ./executor models   [--json]
  ./executor info     --model <id> [--json]
  ./executor doctor   [--model <id> ...] [--smoke] [--json]

models:
  audio   stable-audio-3-small-music-lofi-jazz-fused
  image   flux2-klein-4b-comic-fused-2x
  video   ltx-2.3-mlx-q4-comic-lora-fused-1.5x

kind shortcuts (audio, image, video) and aliases are accepted anywhere a
model id is. Run './executor generate --help' for generation flags.
"""

GENERATE_HELP = """\
usage: ./executor generate --model <id> [executor options] [--] [upstream options...]

executor options:
  --model, -m <id>      model id, alias, or kind shortcut (required)
  --prompt, -p <text>   prompt text
  --prompt-file <path>  read the prompt from a file
  --seed, -s <int>      entropy seed (default: random 31-bit)
  --out, -o <path>      final output path (kind-specific extension)
  --json                emit one JSON object on stdout
  --no-wait             fail immediately if another MLX job holds the lock
  --lock-timeout <s>    seconds to wait for the lock
  --timeout <s>         seconds before the child is killed
  --dry-run             print the resolved command without running it
  --quiet               suppress progress on stderr (logs still written)
  --                    stop parsing; remaining options go to the model

Unrecognized options are forwarded verbatim to the underlying runtime.
Model defaults are inserted first, so a forwarded --steps or -f wins.

examples:
  ./executor generate --model audio -p "late-night lofi jazz" --out jazz.wav
  ./executor generate --model image -p "COMIC, rainy neon alley" --out panel.png --json
  ./executor generate --model video -p "COMIC, detective in the rain" -f 49 --out clip.mp4
  ./executor generate --model video -p "..." -- --help    # upstream help
"""


# --- small parsing helpers ---------------------------------------------------


def _json_requested(argv: Sequence[str]) -> bool:
    for token in argv:
        if token == "--":
            break
        if token == "--json":
            return True
    return False


def _take_value(args: Sequence[str], index: int, flag: str) -> tuple[str, int]:
    if index + 1 >= len(args):
        raise usage(f"{flag} needs a value")
    return args[index + 1], index + 2


def _unknown(flag: str, command: str) -> ExecutorError:
    return usage(f"unknown option for {command}: {flag}", f"run ./executor {command} --help")


@dataclass
class SetupOptions:
    models: list[str] = field(default_factory=list)
    force: bool = False
    no_smoke: bool = False
    json: bool = False


def _parse_setup(args: Sequence[str]) -> SetupOptions:
    opts = SetupOptions()
    index = 0
    while index < len(args):
        token = args[index]
        name, _, inline = token.partition("=")
        if name in ("--model", "-m"):
            value, index = (inline, index + 1) if inline else _take_value(args, index, name)
            opts.models.append(value)
        elif token == "--force":
            opts.force = True
            index += 1
        elif token == "--no-smoke":
            opts.no_smoke = True
            index += 1
        elif token == "--json":
            opts.json = True
            index += 1
        else:
            raise _unknown(token, "setup")
    if not opts.models:
        opts.models = ["all"]
    return opts


@dataclass
class GenerateOptions:
    model: str | None = None
    prompt: str | None = None
    prompt_file: str | None = None
    seed: int | None = None
    out: str | None = None
    json: bool = False
    no_wait: bool = False
    lock_timeout: float | None = None
    timeout: float | None = None
    dry_run: bool = False
    quiet: bool = False
    show_help: bool = False
    forwarded: list[str] = field(default_factory=list)


_VALUE_FLAGS = {
    "--model": "model",
    "-m": "model",
    "--prompt": "prompt",
    "-p": "prompt",
    "--prompt-file": "prompt_file",
    "--seed": "seed",
    "-s": "seed",
    "--out": "out",
    "-o": "out",
    "--lock-timeout": "lock_timeout",
    "--timeout": "timeout",
}

_BOOL_FLAGS = {
    "--json": "json",
    "--no-wait": "no_wait",
    "--dry-run": "dry_run",
    "--quiet": "quiet",
}


def _parse_generate(args: Sequence[str]) -> GenerateOptions:
    opts = GenerateOptions()
    if args and args[0] in ("-h", "--help"):
        opts.show_help = True
        return opts

    index = 0
    while index < len(args):
        token = args[index]
        if token == "--":
            opts.forwarded.extend(args[index + 1 :])
            break
        if token.startswith("--"):
            name, has_inline, inline = token.partition("=")
            if name in _VALUE_FLAGS:
                if has_inline:
                    value, index = inline, index + 1
                else:
                    value, index = _take_value(args, index, name)
                _assign_generate(opts, _VALUE_FLAGS[name], value)
                continue
            if token in _BOOL_FLAGS:
                setattr(opts, _BOOL_FLAGS[token], True)
                index += 1
                continue
            opts.forwarded.append(token)
            index += 1
            continue
        if token.startswith("-") and token != "-":
            if token in _VALUE_FLAGS:
                value, index = _take_value(args, index, token)
                _assign_generate(opts, _VALUE_FLAGS[token], value)
                continue
            opts.forwarded.append(token)
            index += 1
            continue
        opts.forwarded.append(token)
        index += 1
    return opts


def _assign_generate(opts: GenerateOptions, field_name: str, raw: str) -> None:
    if field_name == "seed":
        try:
            opts.seed = int(raw)
        except ValueError as exc:
            raise usage(f"--seed expects an integer, got {raw!r}") from exc
    elif field_name in ("lock_timeout", "timeout"):
        try:
            setattr(opts, field_name, float(raw))
        except ValueError as exc:
            raise usage(f"--{field_name.replace('_', '-')} expects seconds, got {raw!r}") from exc
    else:
        setattr(opts, field_name, raw)


# --- setup -------------------------------------------------------------------


def _extra_paths(spec: registry.ModelSpec, model_dir: Path) -> dict[str, str]:
    if spec.kind == "audio":
        return {
            "vendor": str(paths.vendor_path(audio_setup.AUDIO_VENDOR)),
            "venv": str(paths.venv_dir("audio")),
        }
    if spec.kind == "image":
        return {"venv": str(paths.venv_dir("mflux"))}
    return {
        "vendor": str(paths.vendor_path(video_setup.LTX_VENDOR)),
        "venv": str(paths.venv_dir("ltx")),
        "gemma": str(paths.model_dir(video_setup.GEMMA_DIR_NAME)),
    }


def cmd_setup(args: Sequence[str]) -> int:
    opts = _parse_setup(args)
    specs = registry.resolve_many(opts.models)
    paths.ensure_layout()
    run_id = paths.new_run_id("setup")
    log_path = paths.logs_dir() / f"setup-{run_id}.log"
    results: dict[str, Any] = {}

    with Log(path=log_path) as log:
        log.info(f"setup {', '.join(spec.id for spec in specs)}")
        preflight(specs, opts.force, log)
        with setup_lock():
            for spec in specs:
                model_dir = install(spec, opts.force, log)
                state.mark_installed(spec, model_dir, _extra_paths(spec, model_dir))
                results[spec.id] = {
                    "kind": spec.kind,
                    "status": "installed",
                    "path": str(model_dir),
                }
            if not opts.no_smoke:
                for spec in specs:
                    results[spec.id]["smoke"] = smoke.run_smoke(spec, log)

    payload = success("setup", run_id, log=str(log_path), models=results)
    if opts.json:
        write_json(payload)
    else:
        print(f"setup complete ({len(results)} model(s))")
        for model_id, info in results.items():
            print(f"  {info['kind']:5s} {model_id}  {info['path']}")
        print(f"  log: {log_path}")
    return EXIT_OK


# --- generate ----------------------------------------------------------------


def _read_prompt(opts: GenerateOptions) -> str:
    if opts.prompt is not None and opts.prompt_file is not None:
        raise usage("use either --prompt or --prompt-file, not both")
    if opts.prompt_file is not None:
        try:
            text = Path(opts.prompt_file).expanduser().read_text(encoding="utf-8")
        except OSError as exc:
            raise usage(f"cannot read --prompt-file {opts.prompt_file}: {exc}") from exc
        prompt = text.strip()
    elif opts.prompt is not None:
        prompt = opts.prompt.strip()
    else:
        raise usage("a prompt is required", "pass --prompt or --prompt-file")
    if not prompt:
        raise usage("the prompt is empty")
    return prompt


def _last_value(tokens: Sequence[str], *names: str) -> str | None:
    value: str | None = None
    index = 0
    while index < len(tokens):
        token = tokens[index]
        if token in names:
            if index + 1 < len(tokens):
                value = tokens[index + 1]
                index += 2
                continue
        elif token.startswith("--") and "=" in token:
            name, inline = token.split("=", 1)
            if name in names:
                value = inline
        index += 1
    return value


def _video_shape(spec: registry.ModelSpec, forwarded: Sequence[str]) -> dict[str, Any]:
    tokens = [*spec.defaults, *forwarded]
    frames = _last_value(tokens, "-f", "--frames")
    frame_rate = _last_value(tokens, "--frame-rate")
    return {
        "frames": int(frames) if frames and frames.isdigit() else None,
        "frame_rate": float(frame_rate) if frame_rate else None,
    }


def cmd_generate(args: Sequence[str]) -> int:
    opts = _parse_generate(args)
    if opts.show_help:
        sys.stdout.write(GENERATE_HELP)
        return EXIT_OK
    if opts.model is None:
        raise usage("--model is required", "e.g. --model video")

    spec = registry.resolve(opts.model)
    prompt = _read_prompt(opts)
    seed = opts.seed if opts.seed is not None else secrets.randbelow(2**31)

    if any(token in ("-h", "--help") for token in opts.forwarded):
        if opts.json:
            raise usage("upstream --help cannot be combined with --json", "drop --json to see upstream help")
        runspec = runners.help_argv(spec)
        return run_inherit(runspec.argv, env=runspec.env, cwd=runspec.cwd)

    paths.ensure_layout()
    run_id = paths.new_run_id("gen")
    final = publish.resolve_output(spec, opts.out, run_id)
    temp = paths.temp_output(final)
    if opts.dry_run:
        runspec = runners.build_for_dry_run(spec, prompt, seed, temp, opts.forwarded)
    else:
        runspec = runners.build(spec, prompt, seed, temp, opts.forwarded)
    log_path = paths.logs_dir() / f"generate-{spec.kind}-{run_id}.log"

    if opts.dry_run:
        payload = success(
            "generate",
            run_id,
            dry_run=True,
            kind=spec.kind,
            model=spec.id,
            model_repo=spec.repo,
            model_revision=spec.revision,
            command_argv=runspec.argv,
            env=runspec.env,
            cwd=str(runspec.cwd) if runspec.cwd else None,
            output=str(final),
            seed=seed,
            forwarded_args=list(opts.forwarded),
        )
        if opts.json:
            write_json(payload)
        else:
            print(shlex.join(runspec.argv))
        return EXIT_OK

    if not state.is_installed(spec):
        publish.discard(temp)
        raise not_set_up(spec.id, f"run ./executor setup --model {spec.kind}")

    lock_wait = 0.0 if opts.no_wait else (opts.lock_timeout if opts.lock_timeout is not None else spec.lock_timeout)
    timeout = opts.timeout if opts.timeout is not None else spec.timeout
    started = time.monotonic()

    try:
        with Log(verbose=not opts.quiet, path=log_path) as log:
            log.info(f"{spec.kind} generation {run_id} (model {spec.id})")
            log.detail("command: " + shlex.join(runspec.argv))
            with mlx_lock(lock_wait, spec.kind, spec.id, run_id):
                result = run(runspec.argv, log, env=runspec.env, cwd=runspec.cwd, timeout=timeout)
            if result.returncode != 0:
                raise ExecutorError("GENERATION_FAILED", describe_failure(result))
            meta = publish.validate(temp, spec)
            publish.publish(temp, final)
            log.info(f"wrote {final}")
    except ExecutorError as err:
        publish.discard(temp)
        if opts.json:
            write_json(failure("generate", err, run_id))
        else:
            sys.stderr.write(f"error: {err.message}\n")
            if err.hint:
                sys.stderr.write(f"hint: {err.hint}\n")
        return err.exit_code
    except BaseException:
        publish.discard(temp)
        raise

    elapsed = round(time.monotonic() - started, 2)
    payload = success(
        "generate",
        run_id,
        kind=spec.kind,
        model=spec.id,
        model_repo=spec.repo,
        model_revision=spec.revision,
        output=str(final),
        seed=seed,
        elapsed_seconds=elapsed,
        forwarded_args=list(opts.forwarded),
        log=str(log_path),
        **meta,
    )
    if spec.kind == "video":
        payload.update(_video_shape(spec, opts.forwarded))
    if opts.json:
        write_json(payload)
    else:
        print(f"output: {final}")
        print(f"seed: {seed}")
        if payload.get("duration_seconds") is not None:
            print(f"duration: {payload['duration_seconds']}s")
        if payload.get("width"):
            print(f"size: {payload['width']}x{payload['height']}")
        print(f"elapsed: {elapsed}s")
        print(f"log: {log_path}")
    return EXIT_OK


# --- models / info -----------------------------------------------------------


def cmd_models(args: Sequence[str]) -> int:
    json_mode = False
    for token in args:
        if token == "--json":
            json_mode = True
        else:
            raise _unknown(token, "models")

    rows = []
    for spec in registry.all_specs():
        installed = state.is_installed(spec)
        rows.append(
            {
                "id": spec.id,
                "kind": spec.kind,
                "installed": installed,
                "repo": spec.repo,
                "revision": spec.revision,
                "aliases": list(spec.aliases),
                "defaults": list(spec.defaults),
                "path": str(paths.model_dir(spec.model_dir_name)),
            }
        )
    if json_mode:
        write_json(success("models", models=rows))
    else:
        for row in rows:
            status = "installed" if row["installed"] else "missing"
            print(f"{row['kind']:5s}  {row['id']}  [{status}]")
    return EXIT_OK


def _sample_command(spec: registry.ModelSpec) -> str:
    return (
        f"./executor generate --model {spec.id} "
        f"--prompt {shlex.quote(spec.sample_prompt)} --out sample{spec.default_ext}"
    )


def cmd_info(args: Sequence[str]) -> int:
    json_mode = False
    model: str | None = None
    index = 0
    while index < len(args):
        token = args[index]
        name, _, inline = token.partition("=")
        if name in ("--model", "-m"):
            value, index = (inline, index + 1) if inline else _take_value(args, index, name)
            model = value
        elif token == "--json":
            json_mode = True
            index += 1
        else:
            raise _unknown(token, "info")
    if model is None:
        raise usage("--model is required", "e.g. ./executor info --model video")

    spec = registry.resolve(model)
    entry = state.get(spec.id)
    payload = success(
        "info",
        **{
            "id": spec.id,
            "kind": spec.kind,
            "title": spec.title,
            "repo": spec.repo,
            "revision": spec.revision,
            "installed": state.is_installed(spec),
            "aliases": list(spec.aliases),
            "defaults": list(spec.defaults),
            "output_extensions": list(spec.output_exts),
            "timeout": spec.timeout,
            "lock_timeout": spec.lock_timeout,
            "license": spec.license,
            "trigger": spec.trigger,
            "sample_prompt": spec.sample_prompt,
            "sample_command": _sample_command(spec),
            "paths": entry.get("paths", {"model": str(paths.model_dir(spec.model_dir_name))}),
            "verified_at": entry.get("verified_at"),
        },
    )
    if json_mode:
        write_json(payload)
    else:
        for key in (
            "id",
            "kind",
            "title",
            "repo",
            "revision",
            "installed",
            "license",
            "trigger",
            "sample_command",
        ):
            print(f"{key:16s} {payload.get(key)}")
        print(f"{'aliases':16s} {', '.join(spec.aliases)}")
        print(f"{'defaults':16s} {shlex.join(spec.defaults)}")
        print(f"{'paths':16s}")
        for name, value in payload["paths"].items():
            print(f"  {name}: {value}")
    return EXIT_OK


# --- doctor ------------------------------------------------------------------


def cmd_doctor(args: Sequence[str]) -> int:
    json_mode = False
    smoke_flag = False
    models: list[str] = []
    index = 0
    while index < len(args):
        token = args[index]
        if token == "--json":
            json_mode = True
            index += 1
        elif token == "--smoke":
            smoke_flag = True
            index += 1
        elif token in ("--model", "-m"):
            value, index = _take_value(args, index, token)
            models.append(value)
        elif token.startswith("--model="):
            models.append(token.split("=", 1)[1])
            index += 1
        else:
            raise _unknown(token, "doctor")
    specs = registry.resolve_many(models or ["all"])
    payload = doctor_mod.report(specs)

    if smoke_flag:
        results: dict[str, Any] = {}
        with Log(path=paths.logs_dir() / f"doctor-{paths.new_run_id('smoke')}.log") as log:
            for spec in specs:
                if not state.is_installed(spec):
                    results[spec.id] = {"status": "skipped", "reason": "not installed"}
                    continue
                results[spec.id] = smoke.run_smoke(spec, log)
        payload["smoke"] = results

    if json_mode:
        write_json(payload)
    else:
        print(f"status: {payload['status']}")
        for check in payload["environment"]:
            print(f"  {check['status']:4s} {check['check']:16s} {check['detail']}")
        for check in payload["locks"]:
            print(f"  {check['status']:4s} {check['check']:16s} {check['detail']}")
        for model_id, info in payload["models"].items():
            print(f"\n{info['kind']:5s} {model_id}  [{info['status']}]")
            for check in info["checks"]:
                print(f"  {check['status']:4s} {check['check']:22s} {check['detail']}")
        for model_id, result in payload.get("smoke", {}).items():
            print(f"\nsmoke {model_id}: {result.get('status')}")
    return EXIT_OK


# --- dispatch ----------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] in ("-h", "--help", "help"):
        sys.stdout.write(MAIN_HELP)
        return EXIT_OK
    if args[0] in ("-V", "--version", "version"):
        from . import __version__

        print(f"executor {__version__}")
        return EXIT_OK

    command, rest = args[0], args[1:]
    json_mode = _json_requested(rest)
    handlers = {
        "setup": cmd_setup,
        "generate": cmd_generate,
        "models": cmd_models,
        "info": cmd_info,
        "doctor": cmd_doctor,
    }
    handler = handlers.get(command)
    if handler is None:
        err = usage(f"unknown command: {command}", "run ./executor --help")
        if json_mode:
            write_json(failure(command, err))
        else:
            sys.stderr.write(f"error: {err.message}\nhint: {err.hint}\n")
        return err.exit_code

    try:
        return handler(rest)
    except ExecutorError as err:
        if json_mode:
            write_json(failure(command, err))
        else:
            sys.stderr.write(f"error: {err.message}\n")
            if err.hint:
                sys.stderr.write(f"hint: {err.hint}\n")
        return err.exit_code
    except KeyboardInterrupt:
        sys.stderr.write("interrupted\n")
        return 130
    except Exception as exc:  # noqa: BLE001 - last-resort envelope
        err = ExecutorError("INTERNAL", f"{type(exc).__name__}: {exc}")
        if json_mode:
            write_json(failure(command, err))
        else:
            sys.stderr.write(f"error: {err.message}\n")
        return err.exit_code


if __name__ == "__main__":
    sys.exit(main())
