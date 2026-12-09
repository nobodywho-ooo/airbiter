from PIL import Image

from airbiter.engine import build_history, estimate_tokens


def test_estimate_tokens_text_only():
    parts = [{"type": "text", "text": "abcd" * 100}]
    total, text, image = estimate_tokens(parts)
    assert text == 100
    assert image == 0
    assert total == 100


def test_estimate_tokens_image_geometry(tmp_path):
    path = tmp_path / "img.png"
    Image.new("RGB", (320, 320), "white").save(path)
    total, text, image = estimate_tokens([{"type": "image", "path": str(path)}])
    assert image == 10 * 10  # ceil(320 / 32) per axis
    assert total == image


def test_build_history_shape():
    history = build_history(
        "sys",
        [{"type": "text", "text": "book"}],
        [{"role": "user", "content": "why?"}],
    )
    assert [m["role"] for m in history] == ["system", "user", "assistant", "user"]
    assert history[1]["content"] == [{"type": "text", "text": "book"}]
    assert history[-1]["content"] == "why?"


def test_build_history_without_rulebook():
    history = build_history("sys", None, [{"role": "user", "content": "hi"}])
    assert history[1]["content"][0]["type"] == "text"
    assert history[1]["content"][0]["text"].startswith("[No rulebook")
