"""Tests for `executor.cli` — command-line argument parsing."""

from __future__ import annotations

import pytest

from executor import cli, jsonio


class TestParseSetup:
    def test_empty_is_all(self) -> None:
        opts = cli._parse_setup([])
        assert opts.models == ["all"]
        assert not opts.force
        assert not opts.no_smoke

    def test_model_repeated(self) -> None:
        opts = cli._parse_setup(["--model", "audio", "--model", "image"])
        assert "audio" in opts.models
        assert "image" in opts.models

    def test_force(self) -> None:
        opts = cli._parse_setup(["--force"])
        assert opts.force

    def test_no_smoke(self) -> None:
        opts = cli._parse_setup(["--no-smoke"])
        assert opts.no_smoke

    def test_json(self) -> None:
        opts = cli._parse_setup(["--json"])
        assert opts.json

    def test_unknown_option(self) -> None:
        with pytest.raises(Exception, match="unknown option"):
            cli._parse_setup(["--bogus"])


class TestParseGenerate:
    def test_empty(self) -> None:
        opts = cli._parse_generate([])
        assert opts.model is None

    def test_model_short(self) -> None:
        opts = cli._parse_generate(["-m", "audio"])
        assert opts.model == "audio"

    def test_model_long(self) -> None:
        opts = cli._parse_generate(["--model", "video"])
        assert opts.model == "video"

    def test_model_inline(self) -> None:
        opts = cli._parse_generate(["--model=audio"])
        assert opts.model == "audio"

    def test_prompt(self) -> None:
        opts = cli._parse_generate(["-p", "hello world"])
        assert opts.prompt == "hello world"

    def test_prompt_long(self) -> None:
        opts = cli._parse_generate(["--prompt", "hello"])
        assert opts.prompt == "hello"

    def test_seed(self) -> None:
        opts = cli._parse_generate(["--seed", "42"])
        assert opts.seed == 42

    def test_out(self) -> None:
        opts = cli._parse_generate(["-o", "out.wav"])
        assert opts.out == "out.wav"

    def test_json_flag(self) -> None:
        opts = cli._parse_generate(["--json"])
        assert opts.json

    def test_dry_run(self) -> None:
        opts = cli._parse_generate(["--dry-run"])
        assert opts.dry_run

    def test_no_wait(self) -> None:
        opts = cli._parse_generate(["--no-wait"])
        assert opts.no_wait

    def test_quiet(self) -> None:
        opts = cli._parse_generate(["--quiet"])
        assert opts.quiet

    def test_lock_timeout(self) -> None:
        opts = cli._parse_generate(["--lock-timeout", "120"])
        assert opts.lock_timeout == 120.0

    def test_timeout(self) -> None:
        opts = cli._parse_generate(["--timeout", "60"])
        assert opts.timeout == 60.0

    def test_help(self) -> None:
        opts = cli._parse_generate(["--help"])
        assert opts.show_help

    def test_double_dash(self) -> None:
        opts = cli._parse_generate(["--model", "video", "--", "-f", "25"])
        assert opts.model == "video"
        assert opts.forwarded == ["-f", "25"]

    def test_help_with_doubledash(self) -> None:
        opts = cli._parse_generate(["-h"])
        assert opts.show_help


class TestJsonRequested:
    def test_present(self) -> None:
        assert cli._json_requested(["--model", "audio", "--json"]) is True

    def test_not_present(self) -> None:
        assert cli._json_requested(["--model", "audio"]) is False

    def test_after_double_dash(self) -> None:
        assert cli._json_requested(["--", "--json"]) is False


class TestLastValue:
    def test_last_value(self) -> None:
        assert cli._last_value(["-f", "9", "-f", "25"], "-f") == "25"

    def test_inline_value(self) -> None:
        assert cli._last_value(["--seed=42"], "--seed") == "42"

    def test_not_found(self) -> None:
        assert cli._last_value(["--help"], "-f") is None
