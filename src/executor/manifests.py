"""Pinned upstream sources and expected artifact manifests.

Everything here is a contract: setup downloads these revisions and verifies
the listed sizes and safetensors manifests before marking a model installed.
"""

from __future__ import annotations

# --- code and weight repositories -------------------------------------------

AUDIO_CODE_REPO = "https://github.com/Stability-AI/stable-audio-3.git"
AUDIO_CODE_REVISION = "4007b6f2987bcb760626c2b4ae3e3541753984e9"
AUDIO_WEIGHTS_REPO = "stabilityai/stable-audio-3-optimized"
AUDIO_WEIGHTS_REVISION = "30cb2644da54bfa63275d1bc7f1fa67fc718680f"

LTX_CODE_REPO = "https://github.com/dgrauet/ltx-2-mlx.git"
LTX_CODE_REVISION = "fb838fbdde30b8f93b6bdf27099528946181c524"
LTX_BASE_REPO = "dgrauet/ltx-2.3-mlx-q4"
LTX_BASE_REVISION = "f306259444116d71927188af2fbbf7fdc1a8089a"
LTX_GEMMA_REPO = "mlx-community/gemma-3-12b-it-4bit"
LTX_GEMMA_REVISION = "86cc6a8dedbc456dd0e4af01a9d09f396f77e558"

MFLUX_VERSION = "0.24.0"

# --- audio -------------------------------------------------------------------

AUDIO_WEIGHTS = {
    # local relative path under vendor/stable-audio-3/optimized/mlx/
    "models/mlx/t5gemma_f16.npz": ("MLX/t5gemma_f16.npz", 567_443_068),
    "models/mlx/same_s_decoder_f32.npz": ("MLX/same_s_decoder_f32.npz", 218_090_820),
}
AUDIO_FUSED_FILE = "dit_sm-music-lofi-jazz-fused.npz"
AUDIO_FUSED_LOCAL = "models/mlx/dit_fused_f16.npz"
AUDIO_FUSED_BYTES = 1_632_167_138
AUDIO_FUSED_TENSORS = 441

# --- image -------------------------------------------------------------------

IMAGE_FILES = {
    "text_encoder/0.safetensors": 2_145_931_311,
    "text_encoder/1.safetensors": 2_128_222_146,
    "text_encoder/model.safetensors.index.json": 51_332,
    "transformer/0.safetensors": 2_142_058_104,
    "transformer/1.safetensors": 1_975_761_704,
    "transformer/model.safetensors.index.json": 26_908,
    "vae/0.safetensors": 166_156_496,
    "vae/model.safetensors.index.json": 17_547,
    "tokenizer/tokenizer.json": 11_422_650,
    "tokenizer/tokenizer_config.json": 692,
    "tokenizer/chat_template.jinja": 4_168,
    "mflux_model.json": 662,
}

# --- video -------------------------------------------------------------------

# Extracted tensors, keyed by output filename. Prefixes are kept so the
# assembled pack looks exactly like the upstream base pack.
VIDEO_ARTIFACTS = {
    "transformer.safetensors": {
        "prefix": "transformer.",
        "tensors": 7_450,
        "bytes": 11_320_998_400,
        "manifest_sha256": "fe24ba73d086dd69b0b19c0f741ac521eab695a8b2066bed92da9e6959b63ec8",
    },
    "connector.safetensors": {
        "prefix": "connector.",
        "tensors": 262,
        "bytes": 6_344_455_168,
        "manifest_sha256": "b2ad59aa2254b628c12da450706204d306ecf73d6f70cd99795f13096805db31",
    },
    "vae_decoder.safetensors": {
        "prefix": "vae_decoder.",
        "tensors": 86,
        "bytes": 814_338_656,
        "manifest_sha256": "1105934cc6f9f357f60fc2648416511bd8933059e312ec808e547a450e2ace97",
    },
    "vae_encoder.safetensors": {
        "prefix": "vae_encoder.",
        "tensors": 86,
        "bytes": 637_874_306,
        "manifest_sha256": "1805a4909185332e548c4b18edc638f74aae09c9b65177030976500ba6cdba28",
    },
    "audio_vae.safetensors": {
        "prefix": "audio_vae.",
        "tensors": 102,
        "bytes": 106_496_804,
        "manifest_sha256": "4049b413fcbfd06fd1c373240e2febf16c0347f159f27a58eeace5ffc32fd799",
    },
    "vocoder.safetensors": {
        "prefix": "vocoder.",
        "tensors": 1_227,
        "bytes": 258_170_064,
        "manifest_sha256": "d4cab37180e9bf776b08d54b0c53f46ba031cd3439c20a8ae342d5932156749b",
    },
    "spatial_upscaler_x2_v1_1.safetensors": {
        "prefix": "spatial_upscaler_x2_v1_1.",
        "tensors": 72,
        "bytes": 995_735_808,
        "manifest_sha256": "9cf5e39e78b21998258e861d4ea9d1c1d4b3ba274a30904f7b229025025b9f8c",
    },
}

# The one file in the fused repo. It is a full training checkpoint.
VIDEO_FUSED_FILE = "transformer.safetensors"
VIDEO_FUSED_BYTES = 29_436_874_135

VIDEO_BASE_CONFIGS = (
    "config.json",
    "embedded_config.json",
    "quantize_config.json",
    "split_model.json",
    "spatial_upscaler_x2_v1_1_config.json",
    "LICENSE",
)

# --- setup cost estimates ----------------------------------------------------

DISK_ESTIMATES = {
    # kind -> (download bytes, steady-state bytes)
    "audio": (2_417_701_026, 3_500_000_000),
    "image": (8_568_400_000, 10_000_000_000),
    "video": (32_800_000_000, 25_500_000_000),
}
