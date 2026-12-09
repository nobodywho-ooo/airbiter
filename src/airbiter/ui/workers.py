"""Background threads so model loading, preprocessing and generation never block
the Qt event loop."""

from __future__ import annotations

from typing import Any

from PySide6.QtCore import QThread, Signal

from ..engine import Engine
from ..preprocess import extract_content


class ModelLoader(QThread):
    loaded = Signal(object)
    failed = Signal(str)

    def __init__(self, engine: Engine, parent=None):
        super().__init__(parent)
        self.engine = engine

    def run(self) -> None:
        try:
            self.engine.load()
            self.loaded.emit(self.engine)
        except Exception as exc:  # pragma: no cover - depends on host/model
            self.failed.emit(f"{type(exc).__name__}: {exc}")


class PreprocessWorker(QThread):
    progress = Signal(int, int, str)
    done = Signal(object)
    failed = Signal(str)

    def __init__(self, pdf_path: str, out_dir: str, name: str, parent=None):
        super().__init__(parent)
        self.pdf_path = pdf_path
        self.out_dir = out_dir
        self.name = name

    def run(self) -> None:
        try:
            result = extract_content(
                self.pdf_path,
                self.out_dir,
                self.name,
                progress=lambda done, total, message: self.progress.emit(
                    done, total, message
                ),
            )
            self.done.emit(result)
        except Exception as exc:  # pragma: no cover - depends on the PDF
            self.failed.emit(f"{type(exc).__name__}: {exc}")


class GenerationWorker(QThread):
    token = Signal(str)
    done = Signal(str)
    failed = Signal(str)

    def __init__(self, chat: Any, messages: list[dict[str, Any]], parent=None):
        super().__init__(parent)
        self.chat = chat
        self.messages = messages
        self._stop = False

    def run(self) -> None:
        try:
            stream = self.chat.complete(self.messages)
            chunks: list[str] = []
            for token in stream:
                if self._stop:
                    break
                chunks.append(token)
                self.token.emit(token)
            self.done.emit("".join(chunks))
        except Exception as exc:
            self.failed.emit(f"{type(exc).__name__}: {exc}")

    def stop(self) -> None:
        self._stop = True
        try:
            self.chat.stop_generation()
        except Exception:
            pass
