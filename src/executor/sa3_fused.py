"""Register the fused lofi-jazz DiT with the vendored Stable Audio 3 runtime.

Run with the repo-local audio venv and ``PYTHONPATH`` pointing at the
vendored ``optimized/mlx/scripts`` directory. Upstream code is never patched.
"""

from __future__ import annotations

import sys

FUSED_DIT = {
    "loader": "models.defs.dit_mlx",
    "ckpt": "models/mlx/dit_fused_f16.npz",
    "default_decoder": "same-s",
}


def main() -> int:
    try:
        import sa3_mlx
    except ImportError as exc:  # pragma: no cover - depends on installed vendor tree
        sys.stderr.write(
            "executor: cannot import the vendored sa3_mlx runtime "
            f"({exc}); run ./executor setup --model audio\n"
        )
        return 3

    sa3_mlx.DIT_CHOICES["fused"] = FUSED_DIT
    sa3_mlx.main()
    return 0


if __name__ == "__main__":
    sys.exit(main())
