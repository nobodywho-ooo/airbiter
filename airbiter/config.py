"""Central configuration.

Model selection is intentionally a code constant: edit ``SELECTED_MODEL`` (or set
``AIRBITER_MODEL`` in the environment) to change which GGUF is loaded.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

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
#
# ``draft`` is optional: a compatible MTP draft-heads GGUF used for
# multi-token-prediction (speculative) decoding. For models whose GGUF bundles
# MTP layers (``*.nextn_predict_layers``, e.g. Qwen3.5/Qwen3.8) point it at the
# model file itself; nobodywho loads it only once. Models without draft heads
# leave it out and simply run without MTP.
MODELS: dict[str, dict[str, str]] = {
    "qwen3.8-27b": {
        "label": "Qwen3.8-27B (UD-Q2_K_XL)",
        "model": "qwen3.8-27b/Qwen3.8-27B-UD-Q2_K_XL.gguf",
        "mmproj": "qwen3.8-27b/mmproj-F16.gguf",
        # Bundles MTP layers (qwen35.nextn_predict_layers).
        "draft": "qwen3.8-27b/Qwen3.8-27B-UD-Q2_K_XL.gguf",
    },
    "bonsai-27b": {
        # The Ternary-Bonsai-*-Q2_*.gguf quants are not loadable by the
        # llama.cpp build shipped with nobodywho 5.0.0; the Q1 quant works.
        # No bundled MTP layers, so no ``draft``. Bonsai-27B-dspark-Q4_1.gguf
        # is a separate DFlash/DSpark draft model, not MTP draft heads, and the
        # pinned llama.cpp (arch "dflash") does not even recognise its
        # "dspark" architecture. nobodywho only exposes MTP speculative
        # decoding, so the dspark file cannot be used here.
        "label": "Bonsai-27B (Q1_0)",
        "model": "bonsai-27b/Bonsai-27B-Q1_0.gguf",
        "mmproj": "bonsai-27b/Bonsai-27B-mmproj-Q8_0.gguf",
    },
    "qwen4-35b-a3b": {
        # ~42 GB of weights, so this only runs on a much larger machine; it
        # will OOM on a 24 GB Mac before the context is even allocated.
        "label": "Qwen4-35B-A3B (Q4_K_M)",
        "model": "qwen4/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf",
        "mmproj": "qwen4/mmproj-Qwen4-35B-A3B-Q8_0.gguf",
        # Separate MTP draft heads (qwen4exp.nextn_predict_layers).
        "draft": "qwen4/mtp-Qwen4-35B-A3B-Q8_0.gguf",
    },
    "gemma-4-12b": {
        # Sliding-window attention with only 8 of 48 global layers (1 KV head
        # each): ~16 KiB/token, about 4x cheaper than qwen35, so it fits large
        # rulebooks comfortably on a 24 GB Mac.
        "label": "Gemma-4-12B (Q4_K_M)",
        "model": "gemma-4-12b/gemma-4-12b-it-Q4_K_M.gguf",
        "mmproj": "gemma-4-12b/mmproj-BF16.gguf",
        # Separate MTP draft heads (gemma4-assistant.nextn_predict_layers).
        "draft": "gemma-4-12b/mtp-gemma-4-12b-it.gguf",
    },
    "gemma-4-26b-a4b": {
        # 26B MoE with ~4B active. SWA: 5 of 30 global layers (2 KV heads
        # each): ~20 KiB/token.
        "label": "Gemma-4-26B-A4B (UD-Q2_K_XL)",
        "model": "gemma-4-26b-a4b/gemma-4-26B-A4B-it-UD-Q2_K_XL.gguf",
        "mmproj": "gemma-4-26b-a4b/mmproj-BF16.gguf",
        "draft": "gemma-4-26b-a4b/mtp-gemma-4-26B-A4B-it.gguf",
    },
}

SELECTED_MODEL: str = os.environ.get("AIRBITER_MODEL", "qwen3.8-27b")

# ---------------------------------------------------------------------------
# Context / inference
# ---------------------------------------------------------------------------
# The whole rulebook has to fit in the context window. The qwen35 architecture
# only keeps a KV cache on every `full_attention_interval`-th layer (16 of 64
# layers with 4 KV heads at 256 head dim), i.e. roughly 64 KiB per token at
# f16:  32k -> ~2 GiB, 64k -> ~4 GiB, 128k -> ~8 GiB, 160k -> ~10 GiB
#
# By default each chat is sized automatically from its rulebook:
#   rulebook tokens + CONVERSATION_BUDGET + RESERVED_FOR_REPLY, rounded up,
#   clamped to [N_CTX_MIN, min(model.max_ctx, N_CTX_MAX)].
# Set AIRBITER_N_CTX to an integer for a fixed window, or to `max` to always
# use the model's full trained context (can be very memory hungry).
def _parse_n_ctx_env() -> int | str | None:
    raw = os.environ.get("AIRBITER_N_CTX")
    if raw is None or raw.strip().lower() in ("", "auto"):
        return None
    if raw.strip().lower() == "max":
        return "max"
    try:
        return int(raw)
    except ValueError:
        raise SystemExit(
            f"AIRBITER_N_CTX must be an integer, 'auto' or 'max' (got {raw!r})"
        ) from None


N_CTX_OVERRIDE: int | str | None = _parse_n_ctx_env()
N_CTX_MIN: int = 8192
# Optional ceiling on the automatically chosen window (unset by default, so
# auto-sizing can reach the model's maximum). Set AIRBITER_N_CTX_MAX to cap it.
DEFAULT_N_CTX_MAX: int | None = None
N_CTX_MAX: int | None = (
    int(os.environ["AIRBITER_N_CTX_MAX"])
    if "AIRBITER_N_CTX_MAX" in os.environ
    else DEFAULT_N_CTX_MAX
)
# Room left for the conversation itself and for the model's reply (including
# reasoning).
CONVERSATION_BUDGET: int = 8192
RESERVED_FOR_REPLY: int = 4096

# Exactly one Chat (and therefore one KV cache) is kept alive at a time: a
# Chat is sized for a whole rulebook, so a second live context is what runs the
# machine out of RAM. Chats of the same PDF still share the prefilled rulebook.
N_THREADS: int | None = None

# Default for the model's explicit reasoning (thinking) channel where
# supported. This is only the startup default: the UI toggle can turn thinking
# on or off at runtime (see Service.set_thinking).
ENABLE_REASONING: bool = os.environ.get("AIRBITER_REASONING", "1") == "1"

# ---------------------------------------------------------------------------
# MTP (multi-token prediction) speculative decoding
# ---------------------------------------------------------------------------
# When the selected model has draft heads (see ``draft`` above), MTP lets the
# model propose several tokens per step and verify them in one pass. It is OFF
# by default: nobodywho sizes the draft context like the target's, so MTP
# roughly doubles the KV cache (not the "~5% VRAM" of the draft weights alone)
# and readily runs a large rulebook out of GPU memory. Enable with AIRBITER_MTP=1
# on machines that can spare it.
ENABLE_MTP: bool = os.environ.get("AIRBITER_MTP", "0") == "1"
# Max draft tokens proposed per speculative step (llama.cpp n_max).
MTP_K_MAX: int = int(os.environ.get("AIRBITER_MTP_K_MAX", "3"))
# Minimum draft-token probability the drafter will propose (llama.cpp p_min).
MTP_P_MIN: float = float(os.environ.get("AIRBITER_MTP_P_MIN", "0.0"))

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


def selected_model_spec(key: str | None = None) -> dict[str, str | None]:
    key = key or SELECTED_MODEL
    try:
        spec = MODELS[key]
    except KeyError:
        raise SystemExit(
            f"Unknown model {key!r}. Known models: {', '.join(MODELS)}"
        ) from None
    draft = spec.get("draft")
    return {
        "key": key,
        "label": spec["label"],
        "model": str(MODELS_DIR / spec["model"]),
        "mmproj": str(MODELS_DIR / spec["mmproj"]),
        "draft": str(MODELS_DIR / draft) if draft else None,
    }


def model_catalog() -> list[dict[str, Any]]:
    """The selectable models, for the per-rulebook preferences UI."""
    return [
        {
            "key": key,
            "label": spec["label"],
            "has_draft": bool(spec.get("draft")),
        }
        for key, spec in MODELS.items()
    ]
