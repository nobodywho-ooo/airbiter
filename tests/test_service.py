import time
import types

import pytest

from airbiter import config
from airbiter.service import Service
from airbiter.storage import Store


class _Stream:
    def __init__(self, text):
        self.text = text

    def __iter__(self):
        yield from self.text


class _Chat:
    def __init__(self):
        self.calls = []

    def complete(self, messages):
        self.calls.append(messages)
        return _Stream("The magic cat is blue.")

    def stats(self):
        return types.SimpleNamespace(context_used=42, context_size=1000)

    def stop_generation(self):
        pass


class _Engine:
    label = "FakeModel"

    def __init__(self):
        self.model = types.SimpleNamespace(max_ctx=262144)
        self.model_key = "fake-model"
        self._mtp = False
        self.chat = _Chat()
        self.chats_created = 0
        self.last_thinking = None

    @property
    def mtp_enabled(self):
        return self._mtp

    def load(self, key=None, mtp=None):
        self.model_key = key or self.model_key
        self._mtp = bool(mtp)
        self.model = types.SimpleNamespace(max_ctx=262144)
        return self

    def resolve_n_ctx(self, tokens, n_ctx="auto"):
        return 8192

    def new_chat(self, system_prompt=None, n_ctx=None, thinking=None):
        self.chats_created += 1
        self.last_thinking = thinking
        return self.chat


@pytest.fixture
def service(tmp_path, monkeypatch):
    monkeypatch.setenv("AIRBITER_DATA_DIR", str(tmp_path))
    instance = Service(store=Store(tmp_path / "test.sqlite3"), engine=_Engine())
    instance._model_ready = True
    instance._model_key = config.SELECTED_MODEL
    instance._model_mtp = False
    yield instance
    instance.close()


def test_ask_persists_and_streams(service):
    game_id = service.store.add_game("Fake", "fake.pdf")
    service.store.update_game(
        game_id,
        status="ready",
        content=[{"type": "text", "text": "RULEBOOK: cats are blue."}],
        token_count=10,
    )
    chat_id = service.add_chat(game_id)

    events = list(service.ask(chat_id, "What colour is the cat?"))

    assert events[-1]["type"] == "done"
    assert all(e["type"] == "token" for e in events[:-1])
    assert "".join(e["text"] for e in events if e["type"] == "token") == "The magic cat is blue."
    assert events[-1]["context_used"] == 42

    messages = service.get_messages(chat_id)
    assert [m["role"] for m in messages] == ["user", "assistant"]
    assert messages[0]["content"] == "What colour is the cat?"
    assert "blue" in messages[1]["content"]

    # The rulebook and the user turn both reached the model.
    history = service.engine.chat.calls[-1]
    assert history[1]["role"] == "user"
    assert history[1]["content"][0]["text"].startswith("RULEBOOK")
    assert history[-1]["content"] == "What colour is the cat?"


def test_chats_of_one_game_share_a_context(service):
    game_id = service.store.add_game("Fake", "fake.pdf")
    service.store.update_game(game_id, status="ready", content=[], token_count=0)
    first = service.add_chat(game_id)
    second = service.add_chat(game_id)

    list(service.ask(first, "first question"))
    list(service.ask(second, "second question"))

    # One Chat for the PDF, reused by both conversations.
    assert service.engine.chats_created == 1
    assert len(service.engine.chat.calls) == 2


def test_distinct_games_get_distinct_contexts(service):
    game_a = service.store.add_game("A", "a.pdf")
    game_b = service.store.add_game("B", "b.pdf")
    service.store.update_game(game_a, status="ready", content=[], token_count=0)
    service.store.update_game(game_b, status="ready", content=[], token_count=0)
    chat_a = service.add_chat(game_a)
    chat_b = service.add_chat(game_b)

    list(service.ask(chat_a, "q"))
    list(service.ask(chat_b, "q"))

    assert service.engine.chats_created == 2


def test_only_one_chat_is_live_at_a_time(service):
    game_a = service.store.add_game("A", "a.pdf")
    game_b = service.store.add_game("B", "b.pdf")
    service.store.update_game(game_a, status="ready", content=[], token_count=0)
    service.store.update_game(game_b, status="ready", content=[], token_count=0)
    chat_a = service.add_chat(game_a)
    chat_b = service.add_chat(game_b)

    list(service.ask(chat_a, "q"))
    list(service.ask(chat_b, "q"))
    # Switching back to A must rebuild its context, not keep both alive.
    list(service.ask(chat_a, "q"))

    assert service.engine.chats_created == 3
    assert service._chat_key[0] == game_a


def test_thinking_defaults_on_and_is_stored_per_rulebook(service):
    game_id = service.store.add_game("Fake", "fake.pdf")
    service.store.update_game(game_id, status="ready", content=[], token_count=0)
    assert service.game_settings(game_id)["thinking"] is True

    settings = service.open_game(game_id, thinking=False)
    assert settings["thinking"] is False
    assert service.store.get_game(game_id)["thinking"] == 0
    assert service.game_settings(game_id)["thinking"] is False


def test_thinking_is_part_of_the_chat_key(service):
    game_id = service.store.add_game("Fake", "fake.pdf")
    service.store.update_game(game_id, status="ready", content=[], token_count=0)
    # Flipping thinking changes the template, so the Chat must be rebuilt.
    on = {"thinking": True, "images": True, "rulebook_in_system": False}
    off = {"thinking": False, "images": True, "rulebook_in_system": False}
    service._get_chat(game_id, 8192, on)
    service._get_chat(game_id, 8192, off)
    assert service.engine.chats_created == 2
    assert service.engine.last_thinking is False


def test_chat_cache_is_keyed_by_context_size(service):
    game_id = service.store.add_game("A", "a.pdf")
    service.store.update_game(game_id, status="ready", content=[], token_count=0)

    settings = {"thinking": True, "images": True, "rulebook_in_system": False}
    service._get_chat(game_id, 8192, settings)
    service._get_chat(game_id, 16384, settings)

    # A changed context window must rebuild the Chat, not reuse the old one.
    assert service.engine.chats_created == 2


def test_delete_game_drops_its_live_chat(service):
    game_id = service.store.add_game("A", "a.pdf")
    service.store.update_game(game_id, status="ready", content=[], token_count=0)
    chat_id = service.add_chat(game_id)

    list(service.ask(chat_id, "q"))
    service.delete_game(game_id)

    assert service._chat is None
    assert service._chat_key is None


def test_ask_renames_chat_from_first_question(service):
    game_id = service.store.add_game("Fake", "fake.pdf")
    service.store.update_game(game_id, status="ready", content=[], token_count=0)
    chat_id = service.add_chat(game_id)

    list(service.ask(chat_id, "Can I sacrifice my car to smash the leader?"))

    assert service.store.get_chat(chat_id)["title"].startswith("Can I sacrifice")


def test_generation_is_serialised(service):
    # A real answer is already running, so a second ask must fail rather than
    # queue behind it.
    service._active = {"chat_id": 2, "chat": object()}
    service._generation_lock.acquire()
    try:
        events = list(service.ask(1, "hi"))
    finally:
        service._generation_lock.release()
        service._active = {}
    assert events == [
        {"type": "error", "message": "Another answer is still being generated."}
    ]


def test_open_game_saves_settings_and_prepares(service):
    game_id = service.store.add_game("Fake", "fake.pdf")
    service.store.update_game(game_id, status="ready", content=[], token_count=0)

    settings = service.open_game(
        game_id,
        model=config.SELECTED_MODEL,
        mtp=False,
        images=False,
        rulebook_in_system=True,
    )
    assert settings == {
        "model": config.SELECTED_MODEL,
        "mtp": False,
        "images": False,
        "rulebook_in_system": True,
        "n_ctx": "auto",
        "thinking": True,
    }

    game = service.store.get_game(game_id)
    assert game["model_key"] == config.SELECTED_MODEL
    assert game["images"] == 0
    assert game["rulebook_in_system"] == 1

    for _ in range(200):
        if service.status()["prepare"]["state"] in ("ready", "error"):
            break
        time.sleep(0.01)
    assert service.status()["prepare"]["state"] == "ready"


def test_open_game_forces_rulebook_out_of_system_with_images(service):
    game_id = service.store.add_game("Fake", "fake.pdf")
    service.store.update_game(game_id, status="ready", content=[], token_count=0)
    # Figures cannot live in a system prompt, so images win.
    settings = service.open_game(
        game_id, model=config.SELECTED_MODEL, images=True, rulebook_in_system=True
    )
    assert settings["images"] is True
    assert settings["rulebook_in_system"] is False


def test_open_game_forces_mtp_off_without_draft(service):
    game_id = service.store.add_game("Fake", "fake.pdf")
    service.store.update_game(game_id, status="ready", content=[], token_count=0)
    # bonsai-27b has no draft heads, so MTP cannot be enabled for it.
    settings = service.open_game(game_id, model="bonsai-27b", mtp=True, images=True)
    assert settings["mtp"] is False


def test_settings_default_rulebook_out_of_system(service):
    game_id = service.store.add_game("Fake", "fake.pdf")
    service.store.update_game(game_id, status="ready", content=[], token_count=0)
    assert service.game_settings(game_id) == {
        "model": config.SELECTED_MODEL,
        "mtp": False,
        "images": True,
        "rulebook_in_system": False,
        "n_ctx": "auto",
        "thinking": True,
    }


def test_open_game_sets_context_window(service):
    game_id = service.store.add_game("Fake", "fake.pdf")
    service.store.update_game(game_id, status="ready", content=[], token_count=0)

    settings = service.open_game(game_id, n_ctx="65536")
    assert settings["n_ctx"] == "65536"
    assert service.store.get_game(game_id)["n_ctx"] == "65536"

    with pytest.raises(ValueError):
        service.open_game(game_id, n_ctx="nonsense")


def test_explain_error_translates_oom():
    from airbiter.service import explain_error

    message = explain_error(
        RuntimeError("Insufficient Memory (kIOGPUCommandBufferCallbackErrorOutOfMemory)")
    )
    assert "ran out of memory" in message
    assert explain_error(ValueError("boom")) == "ValueError: boom"


def test_explain_error_recognises_mtp_oom():
    from airbiter.service import explain_error

    # Shape of the error nobodywho raises when Metal OOMs mid-draft: no
    # "out of memory" text, just a speculative status -3.
    message = explain_error(
        ValueError(
            "Error syncing context with chat history: Error reading token render "
            "into model MTP speculative decode call failed: llama.cpp MTP "
            "speculative call failed with status -3"
        )
    )
    assert "MTP speculative decoding" in message
    assert "turn MTP off" in message


def test_status_is_idle_before_any_model_loads(tmp_path, monkeypatch):
    monkeypatch.setenv("AIRBITER_DATA_DIR", str(tmp_path))
    instance = Service(store=Store(tmp_path / "idle.sqlite3"), engine=_Engine())
    try:
        status = instance.status()
        assert status["ready"] is False
        assert status["loading"] is False
        assert status["model"] is None
    finally:
        instance.close()


def test_context_key_covers_the_context_window(service):
    # The Chat key and the warm-up key are the same, so changing the window must
    # change both (otherwise a re-sized context would be marked ready unwarmed).
    settings = {"thinking": True, "images": True, "rulebook_in_system": False}
    assert service._context_key(1, 8192, settings) != service._context_key(1, 16384, settings)
    assert service._context_key(1, 8192, settings) == service._context_key(1, 8192, settings)


def test_unload_releases_the_model_and_chat(service):
    game_id = service.store.add_game("Fake", "fake.pdf")
    service.store.update_game(game_id, status="ready", content=[], token_count=0)
    service._get_chat(
        game_id, 8192, {"thinking": True, "images": True, "rulebook_in_system": False}
    )
    assert service._chat is not None

    service.unload()

    assert service._chat is None
    assert service._chat_key is None
    assert service._warm_key is None
    assert service._model_ready is False
    assert service._model_key is None
    assert service.engine.model is None
    assert service.status()["ready"] is False


def test_ask_before_model_ready(service):
    service._model_ready = False
    assert list(service.ask(1, "hi")) == [
        {"type": "error", "message": "The model is still loading."}
    ]
