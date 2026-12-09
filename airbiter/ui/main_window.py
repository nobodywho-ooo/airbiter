"""Main Qt window: games -> chats -> conversation."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from PySide6.QtCore import Qt
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from .. import config
from ..engine import Engine, build_history, estimate_tokens
from ..preprocess import has_ocr
from ..prompts import SYSTEM_PROMPT
from ..storage import Store
from .chat_view import ChatView
from .workers import GenerationWorker, ModelLoader, PreprocessWorker

log = logging.getLogger(__name__)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Airbiter")
        self.resize(1400, 900)

        self.store = Store()
        self.engine = Engine()

        self._active_game_id: int | None = None
        self._active_chat_id: int | None = None
        self._chat_cache: dict[int, Any] = {}
        self._generation: GenerationWorker | None = None
        self._loader: ModelLoader | None = None
        self._preprocessors: list[PreprocessWorker] = []
        self._model_ready = False

        self._build_ui()
        self._refresh_games()
        self._update_status()
        self._start_model_load()

    # ------------------------------------------------------------------- build
    def _build_ui(self) -> None:
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(self._build_games_panel())
        splitter.addWidget(self._build_chats_panel())
        splitter.addWidget(self._build_conversation_panel())
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 1)
        splitter.setStretchFactor(2, 4)
        splitter.setSizes([280, 280, 840])
        self.setCentralWidget(splitter)

        self.status_label = QLabel()
        self.progress_bar = QProgressBar()
        self.progress_bar.setMaximumWidth(180)
        self.progress_bar.setVisible(False)
        self.statusBar().addPermanentWidget(self.progress_bar)
        self.statusBar().addWidget(self.status_label)

    def _build_games_panel(self) -> QWidget:
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.addWidget(QLabel("<b>Games</b>"))
        self.games_list = QListWidget()
        self.games_list.currentItemChanged.connect(self._on_game_changed)
        layout.addWidget(self.games_list, 1)
        row = QHBoxLayout()
        self.add_game_button = QPushButton("Add PDF…")
        self.add_game_button.clicked.connect(self._add_game)
        self.remove_game_button = QPushButton("Remove")
        self.remove_game_button.clicked.connect(self._remove_game)
        row.addWidget(self.add_game_button)
        row.addWidget(self.remove_game_button)
        layout.addLayout(row)
        return panel

    def _build_chats_panel(self) -> QWidget:
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.addWidget(QLabel("<b>Chats</b>"))
        self.chats_list = QListWidget()
        self.chats_list.currentItemChanged.connect(self._on_chat_changed)
        layout.addWidget(self.chats_list, 1)
        row = QHBoxLayout()
        self.new_chat_button = QPushButton("New chat")
        self.new_chat_button.clicked.connect(lambda: self._new_chat())
        self.delete_chat_button = QPushButton("Delete")
        self.delete_chat_button.clicked.connect(self._delete_chat)
        row.addWidget(self.new_chat_button)
        row.addWidget(self.delete_chat_button)
        layout.addLayout(row)
        return panel

    def _build_conversation_panel(self) -> QWidget:
        panel = QWidget()
        layout = QVBoxLayout(panel)
        self.title_label = QLabel("Select a game to begin")
        self.title_label.setStyleSheet("font-size: 16px; font-weight: 600;")
        layout.addWidget(self.title_label)

        self.chat_view = ChatView()
        layout.addWidget(self.chat_view, 1)

        input_row = QHBoxLayout()
        self.input_edit = QPlainTextEdit()
        self.input_edit.setPlaceholderText(
            "Ask a question about the rules…  (Ctrl/⌘+Enter to send)"
        )
        self.input_edit.setFixedHeight(90)
        input_row.addWidget(self.input_edit, 1)

        buttons = QVBoxLayout()
        self.send_button = QPushButton("Send")
        self.send_button.clicked.connect(self._send)
        self.stop_button = QPushButton("Stop")
        self.stop_button.clicked.connect(self._stop)
        self.stop_button.setEnabled(False)
        buttons.addWidget(self.send_button)
        buttons.addWidget(self.stop_button)
        input_row.addLayout(buttons)
        layout.addLayout(input_row)

        for sequence in ("Ctrl+Return", "Meta+Return", "Ctrl+Enter", "Meta+Enter"):
            QShortcut(QKeySequence(sequence), self.input_edit, activated=self._send)
        return panel

    # ------------------------------------------------------------------ model
    def _start_model_load(self) -> None:
        self.status_label.setText(f"Loading {self.engine.label}…")
        loader = ModelLoader(self.engine, self)
        loader.loaded.connect(self._on_model_loaded)
        loader.failed.connect(self._on_model_failed)
        self._loader = loader
        loader.start()

    def _on_model_loaded(self, _engine: Engine) -> None:
        self._model_ready = True
        self._update_status()
        log.info("Model ready: %s", self.engine.label)

    def _on_model_failed(self, message: str) -> None:
        self._model_ready = False
        self.status_label.setText("Model failed to load")
        QMessageBox.critical(self, "Model failed to load", message)

    def _require_model(self) -> bool:
        if self._model_ready:
            return True
        QMessageBox.information(
            self, "Model still loading", "Please wait for the model to finish loading."
        )
        return False

    # ------------------------------------------------------------------ games
    def _refresh_games(self, select_id: int | None = None) -> None:
        if select_id is None:
            select_id = self._selected_id(self.games_list)
        self.games_list.blockSignals(True)
        self.games_list.clear()
        for game in self.store.list_games():
            label = game["name"]
            if game["status"] == "processing":
                label += "  (processing…)"
            elif game["status"] == "error":
                label += "  (failed)"
            elif game.get("token_count"):
                label += f"  · ~{game['token_count'] // 1000}k tok"
            item = QListWidgetItem(label)
            item.setData(Qt.ItemDataRole.UserRole, game["id"])
            tooltip = [
                f"PDF: {game.get('pdf_path') or ''}",
                f"Pages: {game.get('page_count') or '?'}",
                f"Characters: {game.get('char_count') or '?'}",
                f"Images: {game.get('image_count') or '?'}",
                f"OCR pages: {game.get('ocr_pages') or 0}",
                f"~Tokens: {game.get('token_count') or '?'}",
            ]
            if game.get("error"):
                tooltip.append(f"Error: {game['error']}")
            item.setToolTip("\n".join(tooltip))
            self.games_list.addItem(item)
            if game["id"] == select_id:
                self.games_list.setCurrentItem(item)
        self.games_list.blockSignals(False)
        if self.games_list.count() == 0:
            self._active_game_id = None
        elif self.games_list.currentItem() is None:
            self.games_list.setCurrentRow(0)

    def _add_game(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Open rulebook PDF", "", "PDF files (*.pdf)"
        )
        if not path:
            return
        name = Path(path).stem
        try:
            game_id = self.store.add_game(name, path)
        except Exception as exc:
            QMessageBox.critical(self, "Could not add game", str(exc))
            return
        self._refresh_games(select_id=game_id)
        out_dir = config.game_dir(game_id)
        worker = PreprocessWorker(path, str(out_dir), name, self)
        worker.progress.connect(self._on_preprocess_progress)
        worker.done.connect(lambda result, gid=game_id: self._on_preprocess_done(gid, result))
        worker.failed.connect(lambda err, gid=game_id: self._on_preprocess_failed(gid, err))
        worker.finished.connect(lambda: self._release_preprocessor(worker))
        self._preprocessors.append(worker)
        self.progress_bar.setVisible(True)
        worker.start()

    def _release_preprocessor(self, worker: PreprocessWorker) -> None:
        if worker in self._preprocessors:
            self._preprocessors.remove(worker)
        if not self._preprocessors:
            self.progress_bar.setVisible(False)

    def _on_preprocess_progress(self, done: int, total: int, message: str) -> None:
        self.progress_bar.setRange(0, total)
        self.progress_bar.setValue(done)
        self.status_label.setText(message)

    def _on_preprocess_done(self, game_id: int, result) -> None:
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
        )
        self._refresh_games(select_id=game_id)
        self._update_status()
        if self.engine.model is not None:
            n_ctx = self.engine.resolve_n_ctx(total)
            budget = max(0, n_ctx - config.RESERVED_FOR_REPLY)
            if total > budget:
                name = self.store.get_game(game_id)["name"]
                QMessageBox.warning(
                    self,
                    "Rulebook may not fit",
                    f"“{name}” is roughly {total:,} tokens "
                    f"({text_tokens:,} text + {image_tokens:,} image), but the "
                    f"resolved context is only {n_ctx:,} tokens (about {budget:,} "
                    "for the book).\n\n"
                    f"Large parts may be truncated or generation may fail. The "
                    f"model's maximum context is {self.engine.model.max_ctx:,} tokens; "
                    "consider removing images or using a model with more context.",
                )

    def _on_preprocess_failed(self, game_id: int, message: str) -> None:
        self.store.update_game(game_id, status="error", error=message)
        self._refresh_games(select_id=game_id)
        QMessageBox.critical(self, "Preprocessing failed", message)

    def _remove_game(self) -> None:
        game_id = self._selected_id(self.games_list)
        if game_id is None:
            return
        game = self.store.get_game(game_id)
        answer = QMessageBox.question(
            self,
            "Remove game",
            f"Remove “{game['name']}” and all of its chats?",
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        self._chat_cache.clear()
        self._active_chat_id = None
        if self._active_game_id == game_id:
            self._active_game_id = None
        self.store.delete_game(game_id)
        self._refresh_games()
        self._refresh_chats()
        self.chat_view.clear()

    # ------------------------------------------------------------------ chats
    def _on_game_changed(self, *_args) -> None:
        self._active_game_id = self._selected_id(self.games_list)
        self._active_chat_id = None
        self._chat_cache.clear()
        self._refresh_chats()
        self._update_title()
        self._update_status()

    def _refresh_chats(self, select_id: int | None = None) -> None:
        if select_id is None:
            select_id = self._selected_id(self.chats_list)
        self.chats_list.blockSignals(True)
        self.chats_list.clear()
        if self._active_game_id is not None:
            for chat in self.store.list_chats(self._active_game_id):
                item = QListWidgetItem(chat["title"])
                item.setData(Qt.ItemDataRole.UserRole, chat["id"])
                item.setToolTip(
                    f"{chat.get('message_count', 0)} messages\nUpdated {chat['updated_at']}"
                )
                self.chats_list.addItem(item)
                if chat["id"] == select_id:
                    self.chats_list.setCurrentItem(item)
        self.chats_list.blockSignals(False)
        if self.chats_list.currentItem() is None and self.chats_list.count():
            self.chats_list.setCurrentRow(0)
        elif self.chats_list.count() == 0:
            self._active_chat_id = None
            self.chat_view.render_conversation([])

    def _new_chat(self) -> int | None:
        if self._active_game_id is None:
            QMessageBox.information(self, "No game selected", "Add or select a game first.")
            return None
        chat_id = self.store.add_chat(self._active_game_id)
        self._refresh_chats(select_id=chat_id)
        return chat_id

    def _delete_chat(self) -> None:
        chat_id = self._selected_id(self.chats_list)
        if chat_id is None:
            return
        answer = QMessageBox.question(self, "Delete chat", "Delete this chat?")
        if answer != QMessageBox.StandardButton.Yes:
            return
        self._chat_cache.pop(chat_id, None)
        self.store.delete_chat(chat_id)
        if self._active_chat_id == chat_id:
            self._active_chat_id = None
        self._refresh_chats()

    def _on_chat_changed(self, *_args) -> None:
        self._active_chat_id = self._selected_id(self.chats_list)
        if self._active_chat_id is None:
            self.chat_view.render_conversation([])
        else:
            messages = self.store.get_messages(self._active_chat_id)
            self.chat_view.render_conversation(messages)
        self._update_title()
        self._update_status()

    def _get_chat(self, chat_id: int, n_ctx: int):
        chat = self._chat_cache.get(chat_id)
        if chat is None:
            # One live context at a time: its KV cache can be gigabytes.
            self._chat_cache.clear()
            chat = self.engine.new_chat(SYSTEM_PROMPT, n_ctx=n_ctx)
            self._chat_cache[chat_id] = chat
        return chat

    # ------------------------------------------------------------ generation
    def _send(self) -> None:
        if self._generation is not None and self._generation.isRunning():
            return
        if not self._require_model():
            return
        if self._active_game_id is None:
            QMessageBox.information(self, "No game selected", "Select a game first.")
            return

        text = self.input_edit.toPlainText().strip()
        if not text:
            return
        if self._active_chat_id is None:
            if self._new_chat() is None:
                return

        game = self.store.get_game(self._active_game_id)
        n_ctx = self.engine.resolve_n_ctx(game.get("token_count") or 0)
        try:
            chat = self._get_chat(self._active_chat_id, n_ctx)
        except Exception as exc:
            QMessageBox.critical(
                self,
                "Could not create context",
                f"{type(exc).__name__}: {exc}\n\n"
                f"This usually means the {n_ctx:,}-token context does not fit in "
                "memory. Try a smaller AIRBITER_N_CTX.",
            )
            return

        existing = self.store.get_messages(self._active_chat_id)
        if not any(message["role"] == "user" for message in existing):
            self.store.rename_chat(self._active_chat_id, text[:60].replace("\n", " "))
            self._refresh_chats(select_id=self._active_chat_id)

        self.store.add_message(self._active_chat_id, "user", text)
        self.chat_view.begin_user(text)
        self.input_edit.clear()

        messages = self.store.get_messages(self._active_chat_id)
        history = build_history(SYSTEM_PROMPT, game.get("parts"), messages)

        self.chat_view.begin_assistant()
        worker = GenerationWorker(chat, history, self)
        worker.token.connect(self.chat_view.append_token)
        worker.done.connect(self._on_generation_done)
        worker.failed.connect(self._on_generation_failed)
        worker.finished.connect(lambda: self._set_busy(False))
        self._generation = worker
        self._set_busy(True)
        worker.start()

    def _on_generation_done(self, text: str) -> None:
        if self._active_chat_id is not None:
            self.store.add_message(self._active_chat_id, "assistant", text)
        self.chat_view.end_assistant()
        self._generation = None
        self._refresh_chats(select_id=self._active_chat_id)
        self._update_status()

    def _on_generation_failed(self, message: str) -> None:
        self.chat_view.end_assistant()
        self.chat_view.show_note(f"Generation failed: {message}")
        self._generation = None
        self._update_status()
        QMessageBox.warning(self, "Generation failed", message)

    def _stop(self) -> None:
        if self._generation is not None:
            self._generation.stop()

    def _set_busy(self, busy: bool) -> None:
        self.send_button.setEnabled(not busy)
        self.stop_button.setEnabled(busy)
        self.games_list.setEnabled(not busy)
        self.chats_list.setEnabled(not busy)
        self.add_game_button.setEnabled(not busy)
        self.remove_game_button.setEnabled(not busy)
        self.new_chat_button.setEnabled(not busy)
        self.delete_chat_button.setEnabled(not busy)

    # ------------------------------------------------------------------ misc
    @staticmethod
    def _selected_id(list_widget: QListWidget) -> int | None:
        item = list_widget.currentItem()
        return None if item is None else item.data(Qt.ItemDataRole.UserRole)

    def _update_title(self) -> None:
        game = self.store.get_game(self._active_game_id) if self._active_game_id else None
        if game is None:
            self.title_label.setText("Select a game to begin")
            return
        title = game["name"]
        if self._active_chat_id is not None:
            chat = self.store.get_chat(self._active_chat_id)
            if chat:
                title = f"{game['name']}  ·  {chat['title']}"
        self.title_label.setText(title)

    def _update_status(self) -> None:
        parts = [self.engine.label]
        if not self._model_ready:
            parts.append("loading…")
        elif not has_ocr():
            parts.append("OCR unavailable")
        chat = self._chat_cache.get(self._active_chat_id)
        if chat is not None:
            try:
                stats = chat.stats()
                parts.append(f"context {stats.context_used:,}/{stats.context_size:,}")
            except Exception:
                pass
        self.status_label.setText("   |   ".join(parts))

    def closeEvent(self, event) -> None:  # noqa: N802 (Qt override)
        if self._generation is not None:
            self._generation.stop()
            self._generation.wait(3000)
        self.store.close()
        super().closeEvent(event)
