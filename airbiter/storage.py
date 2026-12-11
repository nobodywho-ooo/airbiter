"""SQLite-backed persistence for games, chats and messages.

The expensive artifacts (rulebook content parts, extracted images) are stored on
disk under the game directory; the database only keeps the JSON of the content
parts plus lightweight statistics.
"""

from __future__ import annotations

import json
import logging
import shutil
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from . import config

log = logging.getLogger(__name__)

SCHEMA = """
CREATE TABLE IF NOT EXISTS games (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    name         TEXT NOT NULL,
    pdf_path     TEXT NOT NULL,
    pdf_sha256   TEXT,
    created_at   TEXT NOT NULL,
    status       TEXT NOT NULL DEFAULT 'processing',
    error        TEXT,
    page_count   INTEGER,
    char_count   INTEGER,
    token_count  INTEGER,
    image_count  INTEGER,
    ocr_pages    INTEGER,
    text_token_count INTEGER,
    model_key    TEXT,
    mtp          INTEGER NOT NULL DEFAULT 0,
    images       INTEGER NOT NULL DEFAULT 1,
    rulebook_in_system INTEGER NOT NULL DEFAULT 0,
    n_ctx        TEXT,
    thinking     INTEGER,
    content      TEXT
);
CREATE TABLE IF NOT EXISTS chats (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    game_id      INTEGER NOT NULL REFERENCES games(id) ON DELETE CASCADE,
    title        TEXT NOT NULL,
    created_at   TEXT NOT NULL,
    updated_at   TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS messages (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    chat_id      INTEGER NOT NULL REFERENCES chats(id) ON DELETE CASCADE,
    role         TEXT NOT NULL,
    content      TEXT NOT NULL,
    created_at   TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_chats_game ON chats(game_id, id);
CREATE INDEX IF NOT EXISTS idx_messages_chat ON messages(chat_id, id);
"""

_GAME_COLUMNS = {
    "name",
    "pdf_path",
    "pdf_sha256",
    "status",
    "error",
    "page_count",
    "char_count",
    "token_count",
    "image_count",
    "ocr_pages",
    "text_token_count",
    "model_key",
    "mtp",
    "images",
    "rulebook_in_system",
    "n_ctx",
    "thinking",
    "content",
}

# Columns added after the first release; ``CREATE TABLE IF NOT EXISTS`` does not
# add them to an existing database, so they are migrated in place.
_MIGRATIONS = {
    "text_token_count": "INTEGER",
    "model_key": "TEXT",
    "mtp": "INTEGER NOT NULL DEFAULT 0",
    "images": "INTEGER NOT NULL DEFAULT 1",
    "rulebook_in_system": "INTEGER NOT NULL DEFAULT 0",
    "n_ctx": "TEXT",
    "thinking": "INTEGER",
}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
    return {key: row[key] for key in row.keys()}


class Store:
    """Thread-safe wrapper around the SQLite database."""

    def __init__(self, db_path: Path | None = None):
        self.base_dir = config.data_dir()
        self.db_path = Path(db_path) if db_path else self.base_dir / "airbiter.sqlite3"
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON")
        self._conn.execute("PRAGMA journal_mode = WAL")
        with self._lock, self._conn:
            self._conn.executescript(SCHEMA)
            existing = {
                row["name"]
                for row in self._conn.execute("PRAGMA table_info(games)").fetchall()
            }
            for column, declaration in _MIGRATIONS.items():
                if column not in existing:
                    self._conn.execute(
                        f"ALTER TABLE games ADD COLUMN {column} {declaration}"
                    )

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    # ------------------------------------------------------------------ games
    def add_game(self, name: str, pdf_path: str | Path) -> int:
        with self._lock, self._conn:
            cur = self._conn.execute(
                "INSERT INTO games (name, pdf_path, created_at, status) "
                "VALUES (?, ?, ?, 'processing')",
                (name, str(pdf_path), _now()),
            )
            return int(cur.lastrowid)

    def update_game(self, game_id: int, **fields: Any) -> None:
        unknown = set(fields) - _GAME_COLUMNS
        if unknown:
            raise ValueError(f"Unknown game columns: {sorted(unknown)}")
        if "content" in fields and not isinstance(fields["content"], str):
            fields["content"] = json.dumps(fields["content"])
        assignments = ", ".join(f"{key} = ?" for key in fields)
        params = [*fields.values(), game_id]
        with self._lock, self._conn:
            self._conn.execute(f"UPDATE games SET {assignments} WHERE id = ?", params)

    def get_game(self, game_id: int) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM games WHERE id = ?", (game_id,)
            ).fetchone()
        if row is None:
            return None
        game = _row_to_dict(row)
        game["parts"] = json.loads(game.pop("content")) if game.get("content") else []
        return game

    def list_games(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, name, status, error, page_count, char_count, "
                "token_count, text_token_count, image_count, ocr_pages, "
                "model_key, mtp, images, rulebook_in_system, n_ctx, thinking, "
                "created_at "
                "FROM games ORDER BY id DESC"
            ).fetchall()
        return [_row_to_dict(row) for row in rows]

    def delete_game(self, game_id: int) -> None:
        with self._lock, self._conn:
            self._conn.execute("DELETE FROM games WHERE id = ?", (game_id,))
        shutil.rmtree(config.game_dir(game_id), ignore_errors=True)

    # ------------------------------------------------------------------ chats
    def add_chat(self, game_id: int, title: str = "New chat") -> int:
        now = _now()
        with self._lock, self._conn:
            cur = self._conn.execute(
                "INSERT INTO chats (game_id, title, created_at, updated_at) "
                "VALUES (?, ?, ?, ?)",
                (game_id, title, now, now),
            )
            return int(cur.lastrowid)

    def list_chats(self, game_id: int) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT c.id, c.game_id, c.title, c.created_at, c.updated_at, "
                "(SELECT COUNT(*) FROM messages m WHERE m.chat_id = c.id) AS message_count "
                "FROM chats c WHERE c.game_id = ? ORDER BY c.updated_at DESC, c.id DESC",
                (game_id,),
            ).fetchall()
        return [_row_to_dict(row) for row in rows]

    def get_chat(self, chat_id: int) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM chats WHERE id = ?", (chat_id,)
            ).fetchone()
        return _row_to_dict(row) if row else None

    def rename_chat(self, chat_id: int, title: str) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                "UPDATE chats SET title = ?, updated_at = ? WHERE id = ?",
                (title, _now(), chat_id),
            )

    def touch_chat(self, chat_id: int) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                "UPDATE chats SET updated_at = ? WHERE id = ?", (_now(), chat_id)
            )

    def delete_chat(self, chat_id: int) -> None:
        with self._lock, self._conn:
            self._conn.execute("DELETE FROM chats WHERE id = ?", (chat_id,))

    # --------------------------------------------------------------- messages
    def add_message(self, chat_id: int, role: str, content: Any) -> int:
        payload = content if isinstance(content, str) else json.dumps(content)
        with self._lock, self._conn:
            cur = self._conn.execute(
                "INSERT INTO messages (chat_id, role, content, created_at) "
                "VALUES (?, ?, ?, ?)",
                (chat_id, role, payload, _now()),
            )
            self._conn.execute(
                "UPDATE chats SET updated_at = ? WHERE id = ?", (_now(), chat_id)
            )
            return int(cur.lastrowid)

    def get_messages(self, chat_id: int) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, role, content, created_at FROM messages "
                "WHERE chat_id = ? ORDER BY id",
                (chat_id,),
            ).fetchall()
        messages = []
        for row in rows:
            message = _row_to_dict(row)
            try:
                message["content"] = json.loads(message["content"])
            except json.JSONDecodeError:
                pass
            messages.append(message)
        return messages

    def delete_messages_from(self, chat_id: int, message_id: int) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                "DELETE FROM messages WHERE chat_id = ? AND id >= ?",
                (chat_id, message_id),
            )

    def count_messages(self, chat_id: int) -> int:
        with self._lock:
            row = self._conn.execute(
                "SELECT COUNT(*) AS n FROM messages WHERE chat_id = ?", (chat_id,)
            ).fetchone()
        return int(row["n"])
