"""Local HTTP server: static UI plus a small JSON / NDJSON API.

Streaming endpoints (upload preprocessing, generation) reply with newline
delimited JSON so the webview can render progress and tokens as they arrive.
"""

from __future__ import annotations

import json
import logging
import mimetypes
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from .service import Service

log = logging.getLogger(__name__)

WEB_DIR = Path(__file__).parent / "web"

_CHARSET_TYPES = ("text/", "application/javascript", "application/json")


def _json_bytes(obj) -> bytes:
    return json.dumps(obj).encode("utf-8")


class Handler(BaseHTTPRequestHandler):
    server_version = "Airbiter/0.1"
    protocol_version = "HTTP/1.0"

    @property
    def service(self) -> Service:
        return self.server.service  # type: ignore[attr-defined]

    def log_message(self, fmt: str, *args) -> None:  # noqa: N802 (base class)
        log.debug("%s - %s", self.address_string(), fmt % args)

    # ------------------------------------------------------------ primitives
    def _send_json(self, obj, status: int = 200) -> None:
        body = _json_bytes(obj)
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _error(self, message: str, status: int = 400) -> None:
        if status >= 500:
            log.error("API %s: %s", status, message)
        elif status >= 400:
            log.warning("API %s: %s", status, message)
        self._send_json({"error": message}, status=status)

    def _begin_ndjson(self) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()

    def _emit(self, event: dict) -> None:
        self.wfile.write(_json_bytes(event) + b"\n")
        self.wfile.flush()

    def _read_body(self) -> bytes:
        length = int(self.headers.get("Content-Length") or 0)
        return self.rfile.read(length) if length else b""

    def _read_json(self) -> dict:
        body = self._read_body()
        if not body:
            return {}
        try:
            data = json.loads(body.decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            return {}
        return data if isinstance(data, dict) else {}

    # --------------------------------------------------------------- routing
    def do_GET(self):  # noqa: N802
        self._route("GET")

    def do_POST(self):  # noqa: N802
        self._route("POST")

    def do_DELETE(self):  # noqa: N802
        self._route("DELETE")

    def _route(self, method: str) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        query = parse_qs(parsed.query)
        try:
            if path.startswith("/api/"):
                if method == "GET":
                    return self._api_get(path, query)
                if method == "POST":
                    return self._api_post(path, query)
                if method == "DELETE":
                    return self._api_delete(path)
                return self._error("Method not allowed", 405)
            if method == "GET":
                return self._static(path)
            return self._error("Not found", 404)
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True
        except Exception as exc:  # pragma: no cover - defensive
            log.exception("Request failed: %s %s", method, path)
            try:
                self._error(f"{type(exc).__name__}: {exc}", 500)
            except Exception:
                self.close_connection = True

    # ------------------------------------------------------------------- GET
    def _api_get(self, path: str, query: dict) -> None:
        if path == "/api/status":
            return self._send_json(self.service.status())
        if path == "/api/games":
            return self._send_json(self.service.list_games())
        parts = [p for p in path.split("/") if p]
        if len(parts) == 4 and parts[1] == "games" and parts[3] == "chats":
            return self._send_json(self.service.list_chats(int(parts[2])))
        if len(parts) == 4 and parts[1] == "chats" and parts[3] == "messages":
            return self._send_json(self.service.get_messages(int(parts[2])))
        return self._error("Not found", 404)

    # ------------------------------------------------------------------ POST
    def _api_post(self, path: str, query: dict) -> None:
        parts = [p for p in path.split("/") if p]

        if path == "/api/games":
            name = (query.get("name") or ["Rulebook"])[0].strip() or "Rulebook"
            data = self._read_body()
            if not data:
                return self._error("The uploaded file was empty.")
            game_id, pdf_path = self.service.start_game(name, data)
            self._begin_ndjson()

            def progress(done: int, total: int, message: str) -> None:
                self._emit({"type": "progress", "done": done, "total": total, "message": message})

            try:
                info = self.service.preprocess_game(game_id, name, pdf_path, progress)
            except Exception as exc:
                log.exception("Preprocessing failed for game %s", game_id)
                self.service.fail_game(game_id, f"{type(exc).__name__}: {exc}")
                self._emit({"type": "error", "message": f"{type(exc).__name__}: {exc}"})
                return
            self._emit({"type": "done", **info})
            return

        if len(parts) == 4 and parts[1] == "games" and parts[3] == "chats":
            chat_id = self.service.add_chat(int(parts[2]))
            return self._send_json({"id": chat_id})

        if len(parts) == 4 and parts[1] == "games" and parts[3] == "open":
            game_id = int(parts[2])
            payload = self._read_json()
            try:
                settings = self.service.open_game(
                    game_id,
                    model=payload.get("model"),
                    mtp=payload.get("mtp"),
                    images=payload.get("images"),
                    rulebook_in_system=payload.get("rulebook_in_system"),
                    n_ctx=payload.get("n_ctx"),
                )
            except ValueError as exc:
                return self._error(str(exc))
            return self._send_json({"ok": True, **settings})

        if len(parts) == 4 and parts[1] == "chats" and parts[3] == "ask":
            chat_id = int(parts[2])
            text = (self._read_json().get("text") or "").strip()
            if not text:
                return self._error("The question was empty.")
            self._begin_ndjson()
            generator = self.service.ask(chat_id, text)
            try:
                for event in generator:
                    if event.get("type") == "error":
                        log.error("Chat %s generation failed: %s", chat_id, event.get("message"))
                    self._emit(event)
            except (BrokenPipeError, ConnectionResetError):
                self.close_connection = True
                self.service.stop(chat_id)
            finally:
                generator.close()
            return

        if len(parts) == 4 and parts[1] == "chats" and parts[3] == "stop":
            self.service.stop(int(parts[2]))
            return self._send_json({"ok": True})

        if path == "/api/thinking":
            value = bool(self._read_json().get("thinking"))
            return self._send_json({"thinking": self.service.set_thinking(value)})

        if path == "/api/log":
            payload = self._read_json()
            level = str(payload.get("level") or "info").lower()
            message = str(payload.get("message") or "")
            context = str(payload.get("context") or "")
            severity = {
                "error": logging.ERROR,
                "warning": logging.WARNING,
                "debug": logging.DEBUG,
            }.get(level, logging.INFO)
            log.log(severity, "client[%s]: %s %s", level, message, context)
            return self._send_json({"ok": True})

        return self._error("Not found", 404)

    # ---------------------------------------------------------------- DELETE
    def _api_delete(self, path: str) -> None:
        parts = [p for p in path.split("/") if p]
        if len(parts) == 3 and parts[1] == "games":
            self.service.delete_game(int(parts[2]))
            return self._send_json({"ok": True})
        if len(parts) == 3 and parts[1] == "chats":
            self.service.delete_chat(int(parts[2]))
            return self._send_json({"ok": True})
        return self._error("Not found", 404)

    # ---------------------------------------------------------------- static
    def _static(self, path: str) -> None:
        relative = "index.html" if path in ("", "/") else path.lstrip("/")
        target = (WEB_DIR / relative).resolve()
        root = WEB_DIR.resolve()
        if root not in target.parents or not target.is_file():
            if relative == "favicon.ico":
                self.send_response(204)
                self.end_headers()
                return
            return self._error("Not found", 404)
        data = target.read_bytes()
        ctype = mimetypes.guess_type(str(target))[0] or "application/octet-stream"
        if ctype.startswith(_CHARSET_TYPES) or ctype in ("text/css", "text/html"):
            ctype += "; charset=utf-8"
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)


class AirbiterServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, address, service: Service):
        super().__init__(address, Handler)
        self.service = service


def create_server(service: Service, host: str = "127.0.0.1", port: int = 0) -> AirbiterServer:
    return AirbiterServer((host, port), service)
