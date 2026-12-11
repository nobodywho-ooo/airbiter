import json
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from airbiter.server import create_server


class _FakeService:
    def __init__(self):
        self.stopped = []

    def status(self):
        return {
            "ready": True,
            "error": None,
            "model": "FakeModel",
            "max_ctx": 262144,
            "ocr": True,
            "default_ctx_max": None,
        }

    def list_games(self):
        return [
            {
                "id": 1,
                "name": "Fake",
                "status": "ready",
                "page_count": 2,
                "token_count": 10,
                "image_count": 0,
                "ocr_pages": 0,
            }
        ]

    def start_game(self, name, data):
        return 1, Path("/tmp/fake.pdf")

    def preprocess_game(self, game_id, name, pdf_path, progress=None):
        if progress:
            progress(0, 2, "Processing page 1")
            progress(1, 2, "Processing page 2")
            progress(2, 2, "Done")
        return {
            "game_id": game_id,
            "token_count": 10,
            "text_tokens": 8,
            "image_tokens": 2,
            "page_count": 2,
            "image_count": 0,
            "ocr_pages": 0,
        }

    def fail_game(self, game_id, message):
        pass

    def delete_game(self, game_id):
        pass

    def list_chats(self, game_id):
        return [{"id": 5, "game_id": game_id, "title": "chat", "message_count": 1}]

    def add_chat(self, game_id):
        return 5

    def delete_chat(self, chat_id):
        pass

    def get_messages(self, chat_id):
        return [{"id": 1, "role": "user", "content": "hi", "created_at": ""}]

    def ask(self, chat_id, text):
        yield {"type": "token", "text": "The "}
        yield {"type": "token", "text": "cat is blue."}
        yield {"type": "done", "text": "The cat is blue.", "context_used": 10, "context_size": 100}

    def stop(self, chat_id):
        self.stopped.append(chat_id)

    def unload(self):
        self.unloaded = True

    def open_game(
        self,
        game_id,
        model=None,
        mtp=None,
        images=None,
        rulebook_in_system=None,
        n_ctx=None,
        thinking=None,
    ):
        images = True if images is None else bool(images)
        n_ctx = str(n_ctx) if n_ctx not in (None, "", "auto") else "auto"
        return {
            "model": model or "qwen3.8-27b",
            "mtp": bool(mtp),
            "images": images,
            "rulebook_in_system": bool(rulebook_in_system) and not images,
            "n_ctx": n_ctx,
            "thinking": True if thinking is None else bool(thinking),
        }


@pytest.fixture
def server_url():
    server = create_server(_FakeService())
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address
    try:
        yield f"http://{host}:{port}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def _get(url):
    with urllib.request.urlopen(url, timeout=5) as response:
        return response.status, response.read()


def _post(url, data=b"", content_type="application/json"):
    request = urllib.request.Request(url, data=data, method="POST")
    request.add_header("Content-Type", content_type)
    with urllib.request.urlopen(request, timeout=5) as response:
        return response.status, response.read()


def _delete(url):
    request = urllib.request.Request(url, method="DELETE")
    with urllib.request.urlopen(request, timeout=5) as response:
        return response.status, response.read()


def _lines(body):
    return [json.loads(line) for line in body.decode().splitlines() if line.strip()]


def test_status_and_games(server_url):
    status, body = _get(server_url + "/api/status")
    assert status == 200
    assert json.loads(body)["model"] == "FakeModel"

    status, body = _get(server_url + "/api/games")
    assert json.loads(body)[0]["name"] == "Fake"

    status, body = _get(server_url + "/api/games/1/chats")
    assert json.loads(body)[0]["id"] == 5

    status, body = _get(server_url + "/api/chats/5/messages")
    assert json.loads(body)[0]["content"] == "hi"


def test_index_is_served(server_url):
    status, body = _get(server_url + "/")
    assert status == 200
    assert b"Airbiter" in body


def test_vendored_markdown_is_served(server_url):
    status, body = _get(server_url + "/vendor/markdown-it.min.js")
    assert status == 200
    assert b"markdown-it" in body


def test_upload_streams_progress(server_url):
    status, body = _post(server_url + "/api/games?name=Fake", b"pdf-bytes", "application/pdf")
    events = _lines(body)
    assert status == 200
    assert [e["type"] for e in events] == ["progress", "progress", "progress", "done"]
    assert events[-1]["game_id"] == 1


def test_ask_streams_tokens(server_url):
    status, body = _post(server_url + "/api/chats/5/ask", json.dumps({"text": "q?"}).encode())
    events = _lines(body)
    assert [e["type"] for e in events] == ["token", "token", "done"]
    assert events[-1]["context_used"] == 10


def test_stop_and_delete_routes(server_url):
    status, body = _post(server_url + "/api/chats/5/stop")
    assert json.loads(body) == {"ok": True}

    status, _ = _delete(server_url + "/api/games/1")
    assert status == 200
    status, _ = _delete(server_url + "/api/chats/5")
    assert status == 200


def test_open_game_route(server_url):
    status, body = _post(
        server_url + "/api/games/1/open",
        json.dumps({"model": "gemma-4-12b", "mtp": False, "images": True}).encode(),
    )
    assert status == 200
    payload = json.loads(body)
    assert payload["ok"] is True
    assert payload["model"] == "gemma-4-12b"
    assert payload["images"] is True
    assert payload["rulebook_in_system"] is False


def test_open_game_route_allows_system_prompt(server_url):
    status, body = _post(
        server_url + "/api/games/1/open",
        json.dumps(
            {
                "model": "qwen3.8-27b",
                "mtp": False,
                "images": False,
                "rulebook_in_system": True,
                "n_ctx": "65536",
            }
        ).encode(),
    )
    assert status == 200
    payload = json.loads(body)
    assert payload["images"] is False
    assert payload["rulebook_in_system"] is True
    assert payload["n_ctx"] == "65536"


def test_unload_route(server_url):
    status, body = _post(server_url + "/api/unload")
    assert status == 200
    assert json.loads(body) == {"ok": True}


def test_client_log_endpoint(server_url):
    status, body = _post(
        server_url + "/api/log", json.dumps({"level": "error", "message": "boom"}).encode()
    )
    assert status == 200
    assert json.loads(body) == {"ok": True}


def test_empty_question_is_rejected(server_url):
    request = urllib.request.Request(
        server_url + "/api/chats/5/ask", data=b"{}", method="POST"
    )
    with pytest.raises(urllib.error.HTTPError) as info:
        urllib.request.urlopen(request, timeout=5)
    assert info.value.code == 400
