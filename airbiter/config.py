"""Central configuration.

Model selection is intentionally a code constant: edit ``SELECTED_MODEL`` (or set
``AIRBITER_MODEL`` in the environment) to change which GGUF is loaded.
"""

from __future__ import annotations

import os
from pathlib import Path

from platformdirs import user_data_dir

APP_NAME = "Airbiter"
APP_AUTHOR = "Airbiter"

_REPO_ROOT = Path(__file__).resolve().parents[1]


def _default_models_dir() -> Path:
    """Prefer <repo>/models, falling back to the sibling ../models checkout."""
    for candidate in (_REPO_ROOT / "models", _REPO_ROOT.parent / "models"):
        if candidate.is_dir():
            return candidate
    return _REPO_ROOT.parent / "models"


MODELS_DIR = Path(os.environ.get("AIRBITER_MODELS_DIR", _default_models_dir()))

# ---------------------------------------------------------------------------
# Model selection
# ---------------------------------------------------------------------------
# Each entry needs a model GGUF and a matching mmproj (vision projector) file.
# ``label`` is only used for display. Paths are relative to MODELS_DIR.
MODELS: dict[str, dict[str, str]] = {
    "qwen3.8-27b": {
        "label": "Qwen3.8-27B (UD-Q2_K_XL)",
        "model": "qwen3.8-27b/Qwen3.8-27B-UD-Q2_K_XL.gguf",
        "mmproj": "qwen3.8-27b/mmproj-F16.gguf",
    },
    "bonsai-27b": {
        # The Ternary-Bonsai-*-Q2_*.gguf quants are not loadable by the
        # llama.cpp build shipped with nobodywho 5.0.0; the Q1 quant works.
        "label": "Bonsai-27B (Q1_0)",
        "model": "bonsai-27b/Bonsai-27B-Q1_0.gguf",
        "mmproj": "bonsai-27b/Bonsai-27B-mmproj-Q8_0.gguf",
    },
}

SELECTED_MODEL: str = os.environ.get("AIRBITER_MODEL", "qwen3.8-27b")

# ---------------------------------------------------------------------------
# Context / inference
# ---------------------------------------------------------------------------
# The whole rulebook has to fit here. The qwen35 architecture only keeps a KV
# cache on every `full_attention_interval`-th layer (16 of 64 layers with 4 KV
# heads at 256 head dim), i.e. roughly 64 KiB per token at f16:
#   32k -> ~2 GiB, 64k -> ~4 GiB, 128k -> ~8 GiB, 160k -> ~10 GiB
N_CTX: int = int(os.environ.get("AIRBITER_N_CTX", 131072))
N_THREADS: int | None = None
# Headroom kept free for the model's reply (including reasoning).
RESERVED_FOR_REPLY: int = 4096

# Enable the model's explicit reasoning channel where supported.
ENABLE_REASONING: bool = os.environ.get("AIRBITER_REASONING", "1") == "1"

# ---------------------------------------------------------------------------
# Rulebook image preprocessing
# ---------------------------------------------------------------------------
# Images are downscaled so their longest side is at most MAX_IMAGE_DIM.
# Cost is about ceil(w/32) * ceil(h/32) tokens for the qwen3vl projector.
MAX_IMAGE_DIM: int = 768
MIN_IMAGE_DIM: int = 64
MIN_IMAGE_AREA: int = 16_000
MAX_IMAGES_PER_GAME: int = 400
# An image covering more than this fraction of the page is treated as a
# background/watermark and skipped.
BACKGROUND_COVERAGE: float = 0.85
# Pages with less extractable text than this are sent through OCR.
OCR_MIN_CHARS: int = 80
OCR_DPI: int = 200


def data_dir() -> Path:
    """Return the per-user application data directory, creating it if needed."""
    path = Path(os.environ.get("AIRBITER_DATA_DIR", user_data_dir(APP_NAME, APP_AUTHOR)))
    path.mkdir(parents=True, exist_ok=True)
    return path


def game_dir(game_id: int) -> Path:
    path = data_dir() / "games" / str(game_id)
    path.mkdir(parents=True, exist_ok=True)
    return path


def selected_model_spec() -> dict[str, str]:
    try:
        spec = MODELS[SELECTED_MODEL]
    except KeyError:
        raise SystemExit(
            f"Unknown AIRBITER_MODEL={SELECTED_MODEL!r}. "
            f"Known models: {', '.join(MODELS)}"
        ) from None
    return {
        "key": SELECTED_MODEL,
        "label": spec["label"],
        "model": str(MODELS_DIR / spec["model"]),
        "mmproj": str(MODELS_DIR / spec["mmproj"]),
    }


def context_budget() -> int:
    """Tokens available for prompt content, keeping reply headroom free."""
    return max(0, N_CTX - RESERVED_FOR_REPLY)
