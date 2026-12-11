"""Application service shared by the HTTP layer.

Everything stateful lives here: the loaded model, the live chat context, the
per-rulebook preferences, the context preparation (model load + rulebook
prefill), and the one-at-a-time generation lock. The web layer only translates
HTTP to method calls.
"""

from __future__ import annotations

import gc
import logging
import threading
from pathlib import Path
from typing import Any, Iterator

from . import config
from .engine import Engine, build_history, estimate_tokens, visible_parts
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
    "Try a smaller model for this rulebook (e.g. gemma-4-12b), a larger "
    "machine, or a smaller rulebook."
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
            "the KV cache; turn MTP off in this rulebook's settings. "
            f"{_OOM_HINT} The GPU backend may be left in a broken state — "
            "restart Airbiter if later answers keep failing. "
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
        # The model currently in memory, and the settings it was loaded with.
        # Nothing is loaded at startup; a rulebook's prepare loads its model.
        self._model_ready = False
        self._model_loading = False
        self._model_error: str | None = None
        self._model_key: str | None = None
        self._model_mtp = False
        self._loading_label: str | None = None
        self._model_lock = threading.Lock()
        self._chat_lock = threading.Lock()
        # Exactly one live Chat at a time. A Chat owns a KV cache sized for the
        # whole rulebook, so keeping more than one alive is what exhausts RAM.
        self._chat: Any = None
        self._chat_key: tuple | None = None
        # Which (game, model, mtp, thinking, images) the rulebook is currently
        # prefilled for, so re-opening a rulebook does not prefill it again.
        self._warm_key: tuple | None = None
        # Whether the model should use its explicit reasoning (thinking)
        # channel. Runtime-switchable; changing it drops the live Chat so the
        # next answer is rendered with the new template setting.
        self._thinking: bool = config.ENABLE_REASONING
        self._generation_lock = threading.Lock()
        self._active: dict[str, Any] = {}
        # Context preparation progress, surfaced to the UI.
        self._prepare_lock = threading.Lock()
        self._prepare_seq = 0
        self._prepare: dict[str, Any] = {"game_id": None, "state": "idle", "message": ""}

    # ------------------------------------------------------------------ model
    def _ensure_model(self, model_key: str | None, mtp: bool, raise_on_error: bool = True) -> None:
        """Load ``model_key`` (with draft heads when ``mtp``) if not already live."""
        with self._model_lock:
            if self._model_ready and self._model_key == model_key and self._model_mtp == bool(mtp):
                return
            self._model_ready = False
            self._model_loading = True
            self._model_error = None
            self._loading_label = config.MODELS.get(model_key or "", {}).get("label") or model_key
            self._drop_chat()
            try:
                self.engine.load(model_key, mtp)
                self._model_key = self.engine.model_key or model_key
                self._model_mtp = self.engine.mtp_enabled
                self._model_ready = True
                log.info("Model ready: %s (MTP=%s)", self.engine.label, self._model_mtp)
            except Exception as exc:  # pragma: no cover - host/model dependent
                self._model_error = f"{type(exc).__name__}: {exc}"
                log.exception("Model failed to load")
                if raise_on_error:
                    raise
            finally:
                self._model_loading = False

    def status(self) -> dict[str, Any]:
        model = self.engine.model
        if self._model_ready:
            label = self.engine.label
        elif self._model_loading:
            label = self._loading_label
        else:
            label = None
        return {
            "ready": self._model_ready,
            "loading": self._model_loading,
            "error": self._model_error,
            "model": label,
            "model_key": self._model_key,
            "max_ctx": model.max_ctx if model is not None else None,
            "ocr": has_ocr(),
            "thinking": self._thinking,
            "mtp": self._model_mtp,
            "models": config.model_catalog(),
            "prepare": dict(self._prepare),
        }

    @property
    def model_ready(self) -> bool:
        return self._model_ready

    def resolve_n_ctx(self, rulebook_tokens: int, n_ctx: str | int = "auto") -> int:
        return self.engine.resolve_n_ctx(rulebook_tokens, n_ctx)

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
            text_token_count=text_tokens,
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
        with self._prepare_lock:
            if self._prepare.get("game_id") == game_id:
                # Supersede any in-flight prepare so it cannot report back.
                self._prepare_seq += 1
                self._prepare = {"game_id": None, "state": "idle", "message": ""}
        self.store.delete_game(game_id)

    def get_game(self, game_id: int) -> dict[str, Any] | None:
        return self.store.get_game(game_id)

    # ------------------------------------------------------- preferences
    def _settings_of(self, game: dict[str, Any]) -> dict[str, Any]:
        """The per-rulebook preferences, with defaults for older records."""
        model = game.get("model_key") or config.SELECTED_MODEL
        if model not in config.MODELS:
            model = config.SELECTED_MODEL
        has_draft = bool(config.MODELS[model].get("draft"))
        raw_images = game.get("images")
        images = True if raw_images is None else bool(raw_images)
        try:
            n_ctx = config.normalize_n_ctx(game.get("n_ctx"))
        except ValueError:
            n_ctx = "auto"
        return {
            "model": model,
            "mtp": bool(game.get("mtp")) and has_draft,
            "images": images,
            # A system prompt cannot hold media, so this needs figures off.
            "rulebook_in_system": bool(game.get("rulebook_in_system")) and not images,
            "n_ctx": n_ctx,
        }

    def game_settings(self, game_id: int) -> dict[str, Any] | None:
        game = self.store.get_game(game_id)
        return self._settings_of(game) if game is not None else None

    def open_game(
        self,
        game_id: int,
        model: str | None = None,
        mtp: bool | None = None,
        images: bool | None = None,
        rulebook_in_system: bool | None = None,
        n_ctx: str | int | None = None,
    ) -> dict[str, Any]:
        """Save the selected preferences and start preparing the context.

        Preparing means loading the chosen model (if it is not already live) and
        prefilling the rulebook, so the first question does not have to.
        """
        game = self.store.get_game(game_id)
        if game is None:
            raise ValueError("Unknown rulebook.")
        saved = self._settings_of(game)
        model = model or saved["model"]
        if model not in config.MODELS:
            raise ValueError(f"Unknown model {model!r}.")
        mtp = saved["mtp"] if mtp is None else bool(mtp)
        if not config.MODELS[model].get("draft"):
            mtp = False  # the model has no draft heads to speculate with
        images = saved["images"] if images is None else bool(images)
        in_system = (
            saved["rulebook_in_system"]
            if rulebook_in_system is None
            else bool(rulebook_in_system)
        )
        if images:
            in_system = False  # the system prompt cannot hold figures
        n_ctx = config.normalize_n_ctx(saved["n_ctx"] if n_ctx is None else n_ctx)
        self.store.update_game(
            game_id,
            model_key=model,
            mtp=int(mtp),
            images=int(images),
            rulebook_in_system=int(in_system),
            n_ctx=n_ctx,
        )
        self._start_prepare(game_id, model, mtp, images, in_system, n_ctx)
        return {
            "model": model,
            "mtp": mtp,
            "images": images,
            "rulebook_in_system": in_system,
            "n_ctx": n_ctx,
        }

    # ------------------------------------------------------ context preparation
    def _start_prepare(
        self,
        game_id: int,
        model: str,
        mtp: bool,
        images: bool,
        rulebook_in_system: bool,
        n_ctx: str,
    ) -> None:
        with self._prepare_lock:
            self._prepare_seq += 1
            seq = self._prepare_seq
            self._prepare = {
                "game_id": game_id,
                "state": "loading_model",
                "message": "Loading model…",
            }
        threading.Thread(
            target=self._prepare_worker,
            args=(seq, game_id, model, mtp, images, rulebook_in_system, n_ctx),
            daemon=True,
            name="airbiter-prepare",
        ).start()

    def _set_prepare(self, seq: int, game_id: int, state: str, message: str) -> None:
        with self._prepare_lock:
            if seq != self._prepare_seq:
                return  # a newer request superseded this one
            self._prepare = {"game_id": game_id, "state": state, "message": message}

    def _prepare_worker(
        self,
        seq: int,
        game_id: int,
        model: str,
        mtp: bool,
        images: bool,
        rulebook_in_system: bool,
        n_ctx: str,
    ) -> None:
        try:
            self._ensure_model(model, mtp)
            self._set_prepare(seq, game_id, "prefilling", "Reading the rulebook…")
            game = self.store.get_game(game_id)
            if game is None:
                self._set_prepare(seq, game_id, "error", "Unknown rulebook.")
                return
            n_ctx = self.engine.resolve_n_ctx(self._token_count_for(game, images), n_ctx)
            chat = self._get_chat(
                game_id, n_ctx, self._thinking, images, rulebook_in_system
            )
            self._warm_chat(seq, game_id, chat, game, images, rulebook_in_system)
        except Exception as exc:  # pragma: no cover - host/model dependent
            log.exception("Preparing game %s failed", game_id)
            self._set_prepare(seq, game_id, "error", explain_error(exc))

    def _token_count_for(self, game: dict[str, Any], images: bool) -> int:
        if images:
            return game.get("token_count") or 0
        return game.get("text_token_count") or game.get("token_count") or 0

    def _warm_chat(
        self,
        seq: int,
        game_id: int,
        chat,
        game: dict[str, Any],
        images: bool,
        rulebook_in_system: bool,
    ) -> None:
        """Prefill the rulebook so the first question is fast."""
        key = (
            game_id,
            self._model_key,
            self._model_mtp,
            self._thinking,
            images,
            rulebook_in_system,
        )
        if self._warm_key == key:
            self._set_prepare(seq, game_id, "ready", "Rulebook ready")
            return
        parts = visible_parts(game.get("parts"), images)
        if not parts:
            self._warm_key = key
            self._set_prepare(seq, game_id, "ready", "Rulebook ready")
            return
        # Don't fight a real answer for the model.
        if not self._generation_lock.acquire(blocking=False):
            self._set_prepare(seq, game_id, "ready", "Rulebook ready")
            return
        try:
            # ``complete`` blocks through the prefill; consuming a single token
            # guarantees the prefill really ran, then generation is stopped so
            # the KV cache holds the (reusable) rulebook prefix.
            history = build_history(
                SYSTEM_PROMPT,
                parts,
                [{"role": "user", "content": "Please acknowledge the rulebook."}],
                rulebook_in_system=rulebook_in_system,
            )
            try:
                for _token in chat.complete(history):
                    break
            finally:
                try:
                    chat.stop_generation()
                except Exception:
                    pass
            self._warm_key = key
            self._set_prepare(seq, game_id, "ready", "Rulebook ready")
        except Exception as exc:  # pragma: no cover - host/model dependent
            log.exception("Prefilling game %s failed", game_id)
            self._set_prepare(seq, game_id, "error", explain_error(exc))
        finally:
            self._generation_lock.release()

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
                self._drop_chat_locked()
        self._warm_key = None
        return self._thinking

    def _drop_chat_locked(self) -> None:
        self._chat = None
        self._chat_key = None

    def _drop_chat(self) -> None:
        with self._chat_lock:
            self._drop_chat_locked()
        self._warm_key = None

    def _drop_chat_for(self, game_id: int) -> None:
        with self._chat_lock:
            if self._chat_key is not None and self._chat_key[0] == game_id:
                self._drop_chat_locked()
        if self._warm_key is not None and self._warm_key[0] == game_id:
            self._warm_key = None

    def _get_chat(
        self,
        game_id: int,
        n_ctx: int,
        thinking: bool,
        images: bool,
        rulebook_in_system: bool,
    ):
        """Return the single live Chat for this rulebook, creating it if needed.

        Only one Chat is ever kept alive, keyed by the rulebook (not the
        conversation) plus the settings that change the prefilled prefix:
        model, MTP, thinking, images, system-prompt placement and context size.
        """
        key = (
            game_id,
            self._model_key,
            self._model_mtp,
            thinking,
            images,
            rulebook_in_system,
            n_ctx,
        )
        with self._chat_lock:
            if self._chat is not None and self._chat_key == key:
                return self._chat
            chat = self.engine.new_chat(
                SYSTEM_PROMPT,
                n_ctx=n_ctx,
                thinking=thinking,
                mtp=self._model_mtp,
            )
            self._chat = chat
            self._chat_key = key
            return chat

    # ------------------------------------------------------------- generation
    def ask(self, chat_id: int, text: str) -> Iterator[dict[str, Any]]:
        """Yield generation events: token / done / error.

        Runs in the caller's thread. The generation lock keeps the single loaded
        model to one generation at a time.
        """
        if not self._generation_lock.acquire(blocking=False):
            # A warm-up (not a user answer) may be prefilling; wait for it.
            if self._active:
                yield {"type": "error", "message": "Another answer is still being generated."}
                return
            self._generation_lock.acquire()

        message_id: int | None = None
        try:
            if self._model_error:
                yield {"type": "error", "message": self._model_error}
                return
            if not self._model_ready:
                yield {"type": "error", "message": "The model is still loading."}
                return
            game = self.game_for_chat(chat_id)
            if game is None:
                yield {"type": "error", "message": "Unknown chat."}
                return

            settings = self._settings_of(game)
            try:
                self._ensure_model(settings["model"], settings["mtp"])
            except Exception as exc:
                yield {"type": "error", "message": explain_error(exc)}
                return

            n_ctx = self.engine.resolve_n_ctx(
                self._token_count_for(game, settings["images"]), settings["n_ctx"]
            )
            try:
                chat = self._get_chat(
                    game["id"],
                    n_ctx,
                    self._thinking,
                    settings["images"],
                    settings["rulebook_in_system"],
                )
            except Exception as exc:
                log.warning("Could not create a %s-token context for chat %s: %s", n_ctx, chat_id, exc)
                yield {
                    "type": "error",
                    "message": (
                        f"Could not create a {n_ctx:,}-token context: {exc}. "
                        "Try a smaller context window in this rulebook's settings."
                    ),
                }
                return

            existing = self.store.get_messages(chat_id)
            if not any(message["role"] == "user" for message in existing):
                self.store.rename_chat(chat_id, text[:60].replace("\n", " "))

            message_id = self.store.add_message(chat_id, "user", text)
            messages = self.store.get_messages(chat_id)
            history = build_history(
                SYSTEM_PROMPT,
                visible_parts(game.get("parts"), settings["images"]),
                messages,
                rulebook_in_system=settings["rulebook_in_system"],
            )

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
            self._drop_chat_locked()
        self.engine.model = None
        try:
            self.store.close()
        except Exception:
            pass
        gc.collect()
