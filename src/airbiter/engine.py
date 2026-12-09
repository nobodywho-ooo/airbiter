"""Local inference: one shared ``Model``, one ``Chat`` per open conversation.

The whole rulebook is injected as the first user message. Inference goes through
``Chat.complete()`` with the full message list, which keeps the underlying KV
cache warm across turns (unlike the stateless OpenAI-compatible API, which
allocates a fresh context per request).
"""

from __future__ import annotations

import logging
import math
from typing import Any

from . import config
from .prompts import NO_RULEBOOK, RULEBOOK_ACK, SYSTEM_PROMPT

log = logging.getLogger(__name__)


def estimate_tokens(parts: list[dict[str, Any]]) -> tuple[int, int, int]:
    """Rough token estimate: (total, text, image).

    Text is approximated at ~4 characters per token. Images use the qwen3vl
    projector geometry (patch 16 x merge 2 => 32 px per token per axis), which
    matches measurements to within a few percent.
    """
    text_tokens = 0
    image_tokens = 0
    for part in parts:
        kind = part.get("type")
        if kind == "text":
            text_tokens += max(1, len(part.get("text", "")) // 4)
        elif kind == "image":
            try:
                from PIL import Image

                with Image.open(part["path"]) as image:
                    width, height = image.size
                image_tokens += math.ceil(width / 32) * math.ceil(height / 32)
            except Exception:
                image_tokens += 400
    return text_tokens + image_tokens, text_tokens, image_tokens


def build_history(
    system_prompt: str,
    rulebook_parts: list[dict[str, Any]] | None,
    messages: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Assemble the full conversation passed to ``Chat.complete``."""
    content = rulebook_parts or [{"type": "text", "text": NO_RULEBOOK}]
    history: list[dict[str, Any]] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": content},
        {"role": "assistant", "content": RULEBOOK_ACK},
    ]
    for message in messages:
        history.append({"role": message["role"], "content": message["content"]})
    return history


class Engine:
    """Owns the single loaded model and hands out chat contexts."""

    def __init__(self) -> None:
        self.spec = config.selected_model_spec()
        self.model = None

    @property
    def label(self) -> str:
        return self.spec["label"]

    def load(self) -> "Engine":
        from nobodywho import Model

        log.info("Loading model: %s", self.spec["model"])
        self.model = Model(
            self.spec["model"],
            projection_model_path=self.spec["mmproj"],
            use_gpu_if_available=True,
        )
        return self

    def new_chat(self, system_prompt: str = SYSTEM_PROMPT, n_ctx: int | None = None):
        from nobodywho import Chat, ContextShiftOptions

        variables = {"enable_thinking": True} if config.ENABLE_REASONING else {}
        return Chat(
            self.model,
            n_ctx=n_ctx or config.N_CTX,
            system_prompt=system_prompt,
            template_variables=variables,
            # Never silently evict the rulebook to make room.
            context_shift=ContextShiftOptions(enabled=False),
            n_threads=config.N_THREADS,
        )
