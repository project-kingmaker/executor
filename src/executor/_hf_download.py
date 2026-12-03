"""Download helper executed inside the repo-local tools venv."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# The helper lives under src/executor/ which lands on sys.path[0] (or later),
# shadowing stdlib modules (logging, json, etc.) that huggingface_hub and its
# dependencies import internally.  Remove the script's parent and any relative
# "." entries so only stdlib + venv site-packages remain.
_script_parent = str(Path(__file__).resolve().parent)
sys.path[:] = [p for p in sys.path if p != "" and str(Path(p).resolve()) != _script_parent]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Pinned Hugging Face downloader")
    parser.add_argument("--repo", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--local-dir", required=True)
    parser.add_argument("--result", required=True)
    parser.add_argument("--file", action="append", default=[])
    parser.add_argument("--allow", action="append", default=[])
    args = parser.parse_args(argv)

    from huggingface_hub import hf_hub_download, snapshot_download

    local_dir = Path(args.local_dir)
    local_dir.mkdir(parents=True, exist_ok=True)
    downloaded: list[str] = []
    root = local_dir

    if args.file:
        for filename in args.file:
            path = hf_hub_download(
                repo_id=args.repo,
                filename=filename,
                revision=args.revision,
                local_dir=str(local_dir),
            )
            downloaded.append(str(path))
    else:
        root = Path(
            snapshot_download(
                repo_id=args.repo,
                revision=args.revision,
                local_dir=str(local_dir),
                allow_patterns=args.allow or None,
            )
        )
        downloaded.append(str(root))

    payload = {"root": str(root), "files": downloaded}
    Path(args.result).write_text(json.dumps(payload), encoding="utf-8")
    print(f"downloaded {len(downloaded)} path(s) from {args.repo}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
