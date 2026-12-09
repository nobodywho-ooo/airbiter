from airbiter.ui.chat_view import content_to_text


def test_content_to_text_plain_string():
    assert content_to_text("hello") == "hello"


def test_content_to_text_parts():
    content = [
        {"type": "text", "text": "look:"},
        {"type": "image", "path": "/tmp/a.png"},
    ]
    text = content_to_text(content)
    assert "look:" in text
    assert "/tmp/a.png" in text


def test_content_to_text_unknown_type():
    assert content_to_text(42) == "42"
