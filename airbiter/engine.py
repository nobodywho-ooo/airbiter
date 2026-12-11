"""Local inference: one shared ``Model`` and one live ``Chat`` at a time.

The whole rulebook is injected as the first user message. Inference goes through
``Chat.complete()`` with the full message list, which keeps the underlying KV
cache warm across turns (unlike the stateless OpenAI-compatible API, which
allocates a fresh context per request).
"""

from __future__ import annotations

import gc
import logging
import math
from typing import Any

from . import config
from .prompts import NO_RULEBOOK, RULEBOOK_ACK, SYSTEM_PROMPT

log = logging.getLogger(__name__)


def _round_up(value: int, multiple: int) -> int:
    return ((value + multiple - 1) // multiple) * multiple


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


def visible_parts(parts: list[dict[str, Any]] | None, images: bool = True) -> list[dict[str, Any]]:
    """Content parts to send, optionally dropping figures and diagrams."""
    parts = parts or []
    if images:
        return parts
    return [part for part in parts if part.get("type") == "text"]


def rulebook_text(parts: list[dict[str, Any]] | None) -> str:
    """The rulebook's plain text, for when it goes into the system prompt."""
    chunks = [
        part.get("text", "")
        for part in (parts or [])
        if part.get("type") == "text"
    ]
    text = "\n\n".join(chunk for chunk in chunks if chunk)
    return text or NO_RULEBOOK


def build_history(
    system_prompt: str,
    rulebook_parts: list[dict[str, Any]] | None,
    messages: list[dict[str, Any]],
    rulebook_in_system: bool = False,
) -> list[dict[str, Any]]:
    """Assemble the full conversation passed to ``Chat.complete``.

    By default the rulebook is the first user message: media is not allowed in a
    system message, and keeping the book out of the system region makes it easy
    to swap. When the rulebook is text-only it can instead be folded into the
    system prompt, which frees the first user turn.
    """
    if rulebook_in_system:
        history: list[dict[str, Any]] = [
            {
                "role": "system",
                "content": f"{system_prompt}\n\n{rulebook_text(rulebook_parts)}",
            }
        ]
    else:
        content = rulebook_parts or [{"type": "text", "text": NO_RULEBOOK}]
        history = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": content},
            {"role": "assistant", "content": RULEBOOK_ACK},
        ]
    for message in messages:
        history.append({"role": message["role"], "content": message["content"]})
    return history


class Engine:
    """Owns the single loaded model and creates chat contexts on demand.

    The service keeps only one of those chats alive at a time. The model itself
    can be swapped (the per-rulebook preferences pick a model), which drops the
    previously loaded weights before building the new ones.
    """

    def __init__(self) -> None:
        self.spec = config.selected_model_spec()
        self.model = None
        self._mtp = False

    @property
    def label(self) -> str:
        return self.spec["label"]

    @property
    def model_key(self) -> str | None:
        return self.spec.get("key")

    @property
    def mtp_enabled(self) -> bool:
        """Whether the loaded model has MTP draft heads available."""
        return self._mtp

    def load(self, key: str | None = None, mtp: bool | None = None) -> "Engine":
        from nobodywho import Model

        spec = config.selected_model_spec(key)
        use_mtp = config.ENABLE_MTP if mtp is None else bool(mtp)
        # The draft heads are only loaded when MTP is actually wanted; loading
        # them costs VRAM even when no chat opts in.
        draft = spec["draft"] if (use_mtp and spec.get("draft")) else None
        # Drop the previous weights before building the new ones so two models
        # never sit in GPU memory at the same time.
        self.model = None
        gc.collect()
        log.info(
            "Loading model: %s%s",
            spec["model"],
            f" (MTP draft: {draft})" if draft else "",
        )
        self.model = Model(
            spec["model"],
            projection_model_path=spec["mmproj"],
            draft_model_path=draft,
            use_gpu_if_available=True,
        )
        self.spec = spec
        self._mtp = bool(draft)
        return self

    def resolve_n_ctx(self, rulebook_tokens: int = 0) -> int:
        """Choose a context window for a chat with this rulebook.

        Follows ``AIRBITER_N_CTX`` when set (an integer, or ``max`` for the
        model's full trained context); otherwise sizes from the rulebook and
        clamps to ``[N_CTX_MIN, min(model.max_ctx, N_CTX_MAX)]``.
        """
        override = config.N_CTX_OVERRIDE
        if isinstance(override, int):
            return max(config.N_CTX_MIN, override)

        max_ctx = self.model.max_ctx
        if override == "max":
            return max_ctx

        cap = max_ctx if config.N_CTX_MAX is None else min(max_ctx, config.N_CTX_MAX)
        needed = rulebook_tokens + config.CONVERSATION_BUDGET + config.RESERVED_FOR_REPLY
        n_ctx = _round_up(max(needed, config.N_CTX_MIN), 4096)
        return min(n_ctx, cap)

    def new_chat(
        self,
        system_prompt: str = SYSTEM_PROMPT,
        n_ctx: int | None = None,
        thinking: bool | None = None,
        mtp: bool | None = None,
    ):
        from nobodywho import Chat, ContextShiftOptions, MtpConfig

        if n_ctx is None:
            n_ctx = self.resolve_n_ctx(0)
        if thinking is None:
            thinking = config.ENABLE_REASONING
        # MTP can only run if the loaded model actually has draft heads.
        use_mtp = self._mtp if mtp is None else (bool(mtp) and self._mtp)
        # Pass the flag explicitly: the template only disables thinking when it
        # sees the variable set to false, not when it is absent.
        variables = {"enable_thinking": bool(thinking)}
        mtp_config = (
            MtpConfig(k_max=config.MTP_K_MAX, p_min=config.MTP_P_MIN)
            if use_mtp
            else None
        )
        return Chat(
            self.model,
            n_ctx=n_ctx,
            system_prompt=system_prompt,
            template_variables=variables,
            mtp=mtp_config,
            # Never silently evict the rulebook to make room.
            context_shift=ContextShiftOptions(enabled=False),
            n_threads=config.N_THREADS,
        )
