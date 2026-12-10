"""Application service shared by the HTTP layer.

Everything stateful lives here: the loaded model, the live chat contexts, the
one-at-a-time generation lock, and the persistence calls. The web layer only
translates HTTP to method calls.
"""

from __future__ import annotations

import gc
import logging
import threading
from pathlib import Path
from typing import Any, Iterator

from . import config
from .engine import Engine, build_history, estimate_tokens
from .preprocess import extract_content, has_ocr
from .prompts import SYSTEM_PROMPT
from .storage import Store

log = logging.getLogger(__name__)

_OOM_MARKERS = (
    "OutOfMemory",
    "Insufficient Memory",
    "Insufficient memory for context",
    "Decode Error -3",
    "failed decoding",
    # llama.cpp reports a failed Metal/GPU compute as a bare status -3, which
    # the MTP and non-MTP paths wrap without saying "out of memory".
    "status -3",
)

# MTP failures that are really GPU OOM, to give a more specific hint.
_MTP_MARKERS = (
    "MTP speculative",
    "MTP draft",
    "mtp_speculative",
)

_OOM_HINT = (
    "Try a smaller model (AIRBITER_MODEL=gemma-4-12b), a larger machine, or a "
    "smaller rulebook."
)


def explain_error(exc: Exception) -> str:
    """Turn opaque decode/memory failures into something actionable."""
    text = str(exc)
    if not any(marker in text for marker in _OOM_MARKERS):
        return f"{type(exc).__name__}: {text}"

    first_line = text.splitlines()[0]
    if any(marker in text for marker in _MTP_MARKERS):
        return (
            "The model ran out of memory during MTP speculative decoding. MTP "
            "sizes its draft context like the target's, so it roughly doubles "
            "the KV cache; disable it with AIRBITER_MTP=0 (it is off by "
            f"default). {_OOM_HINT} The GPU backend may be left in a broken "
            "state — restart Airbiter if later answers keep failing. "
            f"Details: {first_line}"
        )
    return (
        "The model ran out of memory while reading this rulebook, so this "
        f"book is too large for the model on this machine. {_OOM_HINT} "
        f"Details: {first_line}"
    )


class Service:
    def __init__(self, store: Store | None = None, engine: Engine | None = None):
        self.store = store or Store()
        self.engine = engine or Engine()
        self._model_ready = False
        self._model_error: str | None = None
        self._model_lock = threading.Lock()
        self._chat_lock = threading.Lock()
        # Exactly one live Chat at a time. A Chat owns a KV cache sized for the
        # whole rulebook, so keeping more than one alive is what exhausts RAM;
        # chats of the same PDF still share this single prefilled context.
        self._chat: Any = None
        self._chat_game_id: int | None = None
        self._chat_thinking: bool | None = None
        self._chat_n_ctx: int | None = None
        # Whether the model should use its explicit reasoning (thinking)
        # channel. Runtime-switchable; changing it drops the live Chat so the
        # next answer is rendered with the new template setting.
        self._thinking: bool = config.ENABLE_REASONING
        self._generation_lock = threading.Lock()
        self._active: dict[str, Any] = {}

    # ------------------------------------------------------------------ model
    def load_model(self) -> None:
        with self._model_lock:
            if self._model_ready:
                return
            try:
                self.engine.load()
                self._model_ready = True
                self._model_error = None
                log.info("Model ready: %s", self.engine.label)
            except Exception as exc:  # pragma: no cover - host/model dependent
                self._model_error = f"{type(exc).__name__}: {exc}"
                log.exception("Model failed to load")

    def status(self) -> dict[str, Any]:
        model = self.engine.model
        return {
            "ready": self._model_ready,
            "error": self._model_error,
            "model": self.engine.label,
            "max_ctx": model.max_ctx if model is not None else None,
            "ocr": has_ocr(),
            "thinking": self._thinking,
            "mtp": self.engine.mtp_enabled,
            "default_ctx_max": config.N_CTX_MAX,
        }

    @property
    def model_ready(self) -> bool:
        return self._model_ready

    def resolve_n_ctx(self, rulebook_tokens: int) -> int:
        return self.engine.resolve_n_ctx(rulebook_tokens)

    # ------------------------------------------------------------------ games
    def list_games(self) -> list[dict[str, Any]]:
        return self.store.list_games()

    def start_game(self, name: str, pdf_bytes: bytes) -> tuple[int, Path]:
        """Create the game row and write the uploaded PDF to its data dir."""
        game_id = self.store.add_game(name, "")
        out_dir = config.game_dir(game_id)
        pdf_path = out_dir / "source.pdf"
        pdf_path.write_bytes(pdf_bytes)
        self.store.update_game(game_id, pdf_path=str(pdf_path))
        return game_id, pdf_path

    def preprocess_game(
        self,
        game_id: int,
        name: str,
        pdf_path: str | Path,
        progress=None,
    ) -> dict[str, Any]:
        result = extract_content(pdf_path, config.game_dir(game_id), name, progress=progress)
        total, text_tokens, image_tokens = estimate_tokens(result.parts)
        self.store.update_game(
            game_id,
            status="ready",
            page_count=result.page_count,
            char_count=result.char_count,
            image_count=result.image_count,
            ocr_pages=result.ocr_pages,
            token_count=total,
            content=result.parts,
            error=None,
        )
        return {
            "game_id": game_id,
            "token_count": total,
            "text_tokens": text_tokens,
            "image_tokens": image_tokens,
            "page_count": result.page_count,
            "image_count": result.image_count,
            "ocr_pages": result.ocr_pages,
        }

    def fail_game(self, game_id: int, message: str) -> None:
        self.store.update_game(game_id, status="error", error=message)

    def delete_game(self, game_id: int) -> None:
        self._drop_chat_for(game_id)
        self.store.delete_game(game_id)

    def get_game(self, game_id: int) -> dict[str, Any] | None:
        return self.store.get_game(game_id)

    # ------------------------------------------------------------------ chats
    def list_chats(self, game_id: int) -> list[dict[str, Any]]:
        return self.store.list_chats(game_id)

    def add_chat(self, game_id: int, title: str = "New chat") -> int:
        return self.store.add_chat(game_id, title)

    def delete_chat(self, chat_id: int) -> None:
        # The live Chat is shared by every conversation of the PDF, so deleting
        # one conversation must not drop it.
        self.store.delete_chat(chat_id)

    def get_messages(self, chat_id: int) -> list[dict[str, Any]]:
        return self.store.get_messages(chat_id)

    def game_for_chat(self, chat_id: int) -> dict[str, Any] | None:
        chat = self.store.get_chat(chat_id)
        if chat is None:
            return None
        return self.store.get_game(chat["game_id"])

    def set_thinking(self, value: bool) -> bool:
        """Turn the model's thinking channel on or off. Returns the new value."""
        value = bool(value)
        with self._chat_lock:
            if value != self._thinking:
                self._thinking = value
                # The template changes, so the prefilled prefix no longer
                # matches; drop the Chat and let the next ask rebuild it.
                self._chat = None
                self._chat_game_id = None
                self._chat_thinking = None
                self._chat_n_ctx = None
        return self._thinking

    def _drop_chat_for(self, game_id: int) -> None:
        """Release the live Chat if it belongs to this PDF."""
        with self._chat_lock:
            if self._chat_game_id == game_id:
                self._chat = None
                self._chat_game_id = None
                self._chat_thinking = None
                self._chat_n_ctx = None

    def _get_chat(self, game_id: int, n_ctx: int, thinking: bool):
        """Return the single live Chat for this PDF, creating it if needed.

        Only one Chat is ever kept alive. The Chat is keyed by game, not by
        conversation, so chats of the same PDF share the prefilled rulebook;
        switching to another PDF (or toggling thinking) replaces the Chat and
        frees its KV cache.
        """
        with self._chat_lock:
            if (
                self._chat is not None
                and self._chat_game_id == game_id
                and self._chat_thinking == thinking
                and self._chat_n_ctx == n_ctx
            ):
                return self._chat
            chat = self.engine.new_chat(SYSTEM_PROMPT, n_ctx=n_ctx, thinking=thinking)
            self._chat = chat
            self._chat_game_id = game_id
            self._chat_thinking = thinking
            self._chat_n_ctx = n_ctx
            return chat

    # ------------------------------------------------------------- generation
    def ask(self, chat_id: int, text: str) -> Iterator[dict[str, Any]]:
        """Yield generation events: token / done / error.

        Runs in the caller's thread. The generation lock keeps the single loaded
        model to one generation at a time.
        """
        if not self._generation_lock.acquire(blocking=False):
            yield {"type": "error", "message": "Another answer is still being generated."}
            return

        message_id: int | None = None
        try:
            if not self._model_ready:
                yield {"type": "error", "message": "The model is still loading."}
                return
            game = self.game_for_chat(chat_id)
            if game is None:
                yield {"type": "error", "message": "Unknown chat."}
                return

            n_ctx = self.engine.resolve_n_ctx(game.get("token_count") or 0)
            try:
                chat = self._get_chat(game["id"], n_ctx, self._thinking)
            except Exception as exc:
                log.warning("Could not create a %s-token context for chat %s: %s", n_ctx, chat_id, exc)
                yield {
                    "type": "error",
                    "message": (
                        f"Could not create a {n_ctx:,}-token context: {exc}. "
                        "Try a smaller AIRBITER_N_CTX / AIRBITER_N_CTX_MAX."
                    ),
                }
                return

            existing = self.store.get_messages(chat_id)
            if not any(message["role"] == "user" for message in existing):
                self.store.rename_chat(chat_id, text[:60].replace("\n", " "))

            message_id = self.store.add_message(chat_id, "user", text)
            messages = self.store.get_messages(chat_id)
            history = build_history(SYSTEM_PROMPT, game.get("parts"), messages)

            self._active = {"chat_id": chat_id, "chat": chat}
            chunks: list[str] = []
            try:
                for token in chat.complete(history):
                    chunks.append(token)
                    yield {"type": "token", "text": token}
            except Exception as exc:
                # Drop the unanswered user turn so the history stays well-formed.
                self.store.delete_messages_from(chat_id, message_id)
                log.exception("Generation failed for chat %s", chat_id)
                yield {"type": "error", "message": explain_error(exc)}
                return
            finally:
                self._active = {}

            answer = "".join(chunks)
            self.store.add_message(chat_id, "assistant", answer)
            used = size = None
            try:
                stats = chat.stats()
                used, size = stats.context_used, stats.context_size
            except Exception:
                pass
            mtp_rate = None
            try:
                mtp_rate = chat.mtp_acceptance_rate()
            except Exception:
                pass
            if mtp_rate is not None:
                log.debug("MTP draft acceptance rate: %.1f%%", mtp_rate * 100)
            yield {
                "type": "done",
                "text": answer,
                "context_used": used,
                "context_size": size,
                "mtp_acceptance_rate": mtp_rate,
            }
        finally:
            self._generation_lock.release()

    def stop(self, chat_id: int) -> None:
        active = self._active
        if active.get("chat_id") == chat_id and active.get("chat") is not None:
            try:
                active["chat"].stop_generation()
            except Exception:
                pass

    def close(self) -> None:
        """Release the model and chats before the interpreter exits.

        llama.cpp's Metal teardown asserts if the model is still alive when the
        process runs its static destructors, so drop it deterministically here.
        """
        active = self._active
        if active.get("chat") is not None:
            try:
                active["chat"].stop_generation()
            except Exception:
                pass
        with self._chat_lock:
            self._chat = None
            self._chat_game_id = None
            self._chat_thinking = None
            self._chat_n_ctx = None
        self.engine.model = None
        try:
            self.store.close()
        except Exception:
            pass
        gc.collect()
