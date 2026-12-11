import types

import pytest
from PIL import Image

from airbiter import config
from airbiter.engine import (
    Engine,
    _round_up,
    build_history,
    estimate_tokens,
    visible_parts,
)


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


def test_build_history_rulebook_in_system():
    history = build_history(
        "sys",
        [{"type": "text", "text": "book"}, {"type": "image", "path": "x.png"}],
        [{"role": "user", "content": "why?"}],
        rulebook_in_system=True,
    )
    # No separate rulebook user turn (or its acknowledgement): the text is
    # folded into the system message and only the conversation follows.
    assert [m["role"] for m in history] == ["system", "user"]
    assert history[0]["content"].startswith("sys")
    assert "book" in history[0]["content"]
    assert "x.png" not in history[0]["content"]
    assert history[-1]["content"] == "why?"


def test_round_up():
    assert _round_up(168536, 4096) == 172032
    assert _round_up(4096, 4096) == 4096
    assert _round_up(1, 4096) == 4096


def _engine(max_ctx=262144):
    engine = Engine.__new__(Engine)
    engine.model = types.SimpleNamespace(max_ctx=max_ctx)
    return engine


def test_resolve_n_ctx_auto():
    assert _engine().resolve_n_ctx(156248) == 172032


def test_resolve_n_ctx_fixed():
    assert _engine().resolve_n_ctx(999999, "32768") == 32768
    # A fixed window is clamped to the model's maximum.
    assert _engine(max_ctx=16384).resolve_n_ctx(0, "32768") == 16384


def test_resolve_n_ctx_max():
    assert _engine(max_ctx=262144).resolve_n_ctx(0, "max") == 262144


def test_normalize_n_ctx():
    assert config.normalize_n_ctx(None) == "auto"
    assert config.normalize_n_ctx("") == "auto"
    assert config.normalize_n_ctx("auto") == "auto"
    assert config.normalize_n_ctx("MAX") == "max"
    assert config.normalize_n_ctx(65536) == "65536"
    assert config.normalize_n_ctx("65536") == "65536"
    with pytest.raises(ValueError):
        config.normalize_n_ctx("lots")
    with pytest.raises(ValueError):
        config.normalize_n_ctx(1024)


def test_visible_parts_can_drop_images():
    parts = [{"type": "text", "text": "rule"}, {"type": "image", "path": "x.png"}]
    assert visible_parts(parts, images=True) == parts
    assert visible_parts(parts, images=False) == [{"type": "text", "text": "rule"}]
    assert visible_parts(None, images=False) == []


def test_model_catalog_marks_draft_models():
    catalog = {model["key"]: model for model in config.model_catalog()}
    assert catalog["qwen3.8-27b"]["has_draft"] is True
    assert catalog["bonsai-27b"]["has_draft"] is False


def test_selected_model_spec_by_key():
    assert config.selected_model_spec("qwen3.8-27b")["draft"].endswith(
        "Qwen3.8-27B-UD-Q2_K_XL.gguf"
    )
    assert config.selected_model_spec("bonsai-27b")["draft"] is None
    assert config.selected_model_spec("bonsai-27b")["key"] == "bonsai-27b"
