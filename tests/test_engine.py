import types

from PIL import Image

from airbiter import config
from airbiter.engine import Engine, _round_up, build_history, estimate_tokens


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


def test_round_up():
    assert _round_up(168536, 4096) == 172032
    assert _round_up(4096, 4096) == 4096
    assert _round_up(1, 4096) == 4096


def _engine(max_ctx=262144):
    engine = Engine.__new__(Engine)
    engine.model = types.SimpleNamespace(max_ctx=max_ctx)
    return engine


def test_resolve_n_ctx_auto(monkeypatch):
    monkeypatch.setattr(config, "N_CTX_OVERRIDE", None)
    monkeypatch.setattr(config, "N_CTX_MAX", 262144)
    assert _engine().resolve_n_ctx(156248) == 172032


def test_resolve_n_ctx_auto_default_cap(monkeypatch):
    monkeypatch.setattr(config, "N_CTX_OVERRIDE", None)
    monkeypatch.setattr(config, "N_CTX_MAX", 131072)
    assert _engine().resolve_n_ctx(156248) == 131072


def test_resolve_n_ctx_auto_capped(monkeypatch):
    monkeypatch.setattr(config, "N_CTX_OVERRIDE", None)
    monkeypatch.setattr(config, "N_CTX_MAX", 65536)
    assert _engine().resolve_n_ctx(156248) == 65536


def test_resolve_n_ctx_fixed(monkeypatch):
    monkeypatch.setattr(config, "N_CTX_OVERRIDE", 32768)
    assert _engine().resolve_n_ctx(999999) == 32768


def test_resolve_n_ctx_max(monkeypatch):
    monkeypatch.setattr(config, "N_CTX_OVERRIDE", "max")
    monkeypatch.setattr(config, "N_CTX_MAX", 131072)
    # `max` ignores the automatic ceiling and uses the model's full context.
    assert _engine(max_ctx=262144).resolve_n_ctx(0) == 262144
