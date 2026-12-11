import pytest

from airbiter.storage import Store


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setenv("AIRBITER_DATA_DIR", str(tmp_path))
    instance = Store(tmp_path / "test.sqlite3")
    yield instance
    instance.close()


def test_game_chat_message_roundtrip(store):
    game_id = store.add_game("Root", "/tmp/root.pdf")
    store.update_game(game_id, status="ready", content=[{"type": "text", "text": "hi"}])

    game = store.get_game(game_id)
    assert game["name"] == "Root"
    assert game["status"] == "ready"
    assert game["parts"] == [{"type": "text", "text": "hi"}]

    chat_id = store.add_chat(game_id, "first")
    store.add_message(chat_id, "user", "q?")
    store.add_message(chat_id, "assistant", "a!")

    messages = store.get_messages(chat_id)
    assert [m["role"] for m in messages] == ["user", "assistant"]
    assert messages[0]["content"] == "q?"

    assert store.count_messages(chat_id) == 2
    assert [c["id"] for c in store.list_chats(game_id)] == [chat_id]


def test_game_settings_defaults_and_update(store):
    game_id = store.add_game("X", "/tmp/x.pdf")
    game = store.get_game(game_id)
    assert game["images"] == 1
    assert game["mtp"] == 0
    assert game["rulebook_in_system"] == 0
    assert game["n_ctx"] is None
    assert game["thinking"] is None

    store.update_game(
        game_id, images=0, mtp=1, rulebook_in_system=1, n_ctx="65536", thinking=0
    )
    game = store.get_game(game_id)
    assert game["images"] == 0
    assert game["mtp"] == 1
    assert game["rulebook_in_system"] == 1
    assert game["n_ctx"] == "65536"
    assert game["thinking"] == 0


def test_delete_game_cascades_to_chats(store):
    game_id = store.add_game("X", "/tmp/x.pdf")
    chat_id = store.add_chat(game_id)
    store.add_message(chat_id, "user", "hi")

    store.delete_game(game_id)
    assert store.list_games() == []
    assert store.get_chat(chat_id) is None


def test_delete_messages_from(store):
    game_id = store.add_game("X", "/tmp/x.pdf")
    chat_id = store.add_chat(game_id)
    first = store.add_message(chat_id, "user", "1")
    store.add_message(chat_id, "assistant", "2")
    store.add_message(chat_id, "user", "3")

    store.delete_messages_from(chat_id, first)
    assert store.get_messages(chat_id) == []
