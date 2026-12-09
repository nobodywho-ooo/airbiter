"""Transcript widget that streams tokens as they are generated."""

from __future__ import annotations

import html
from typing import Any

from PySide6.QtGui import QTextCursor
from PySide6.QtWidgets import QTextBrowser

STYLESHEET = """
body { font-size: 14px; }
.msg { margin: 6px 2px 10px 2px; }
.msg .role { font-weight: 600; }
.user .role { color: #2a6fbb; }
.assistant .role { color: #2e7d4f; }
.msg .body { margin-top: 2px; }
.note { color: #888888; font-style: italic; margin: 8px 2px; }
"""


def content_to_text(content: Any) -> str:
    """Flatten a stored message content (str or content-part list) to text."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        chunks = []
        for part in content:
            if part.get("type") == "text":
                chunks.append(part.get("text", ""))
            elif part.get("type") == "image":
                chunks.append(f"[image: {part.get('path', '?')}]")
        return "\n".join(chunks)
    return str(content)


def _as_html(text: str) -> str:
    return html.escape(text).replace("\n", "<br>")


class ChatView(QTextBrowser):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setOpenExternalLinks(True)
        self.document().setDefaultStyleSheet(STYLESHEET)
        self._streaming = False

    # ------------------------------------------------------------------ public
    def show_note(self, text: str) -> None:
        self.append(f'<div class="note">{_as_html(text)}</div>')

    def render_conversation(self, messages: list[dict[str, Any]]) -> None:
        self.clear()
        self._streaming = False
        if not messages:
            self.show_note("No messages yet. Ask a question about the rulebook.")
            return
        for message in messages:
            role = message["role"]
            if role == "user":
                self._block("You", content_to_text(message["content"]), "user")
            elif role == "assistant":
                self._block("Airbiter", content_to_text(message["content"]), "assistant")

    def begin_user(self, text: str) -> None:
        self._block("You", text, "user")

    def begin_assistant(self) -> None:
        self._streaming = True
        self.append('<div class="msg assistant"><span class="role">Airbiter</span><br><span class="body">')

    def append_token(self, token: str) -> None:
        if not token:
            return
        cursor = self.textCursor()
        cursor.movePosition(QTextCursor.MoveOperation.End)
        cursor.insertHtml(_as_html(token))
        self.setTextCursor(cursor)
        self.ensureCursorVisible()

    def end_assistant(self) -> None:
        if self._streaming:
            self.append("</span></div>")
            self._streaming = False

    # ----------------------------------------------------------------- private
    def _block(self, role: str, text: str, css_class: str) -> None:
        self.append(
            f'<div class="msg {css_class}"><span class="role">{role}</span>'
            f'<br><span class="body">{_as_html(text)}</span></div>'
        )
