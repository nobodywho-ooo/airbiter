# Airbiter

A desktop app for asking questions about board game rules. You give it a PDF
rulebook; it extracts the text (OCR where needed) and the figures, injects the
**entire** rulebook into the context of a local LLM, and then you chat about the
rules. No RAG, no retrieval — the model always sees the whole book.

Built with [NobodyWho](https://nobodywho.ooo/) for local inference. The interface
is plain HTML/CSS/JS rendered in the **system webview** (WKWebView on macOS) via
[pywebview], backed by a small local HTTP server.

[pywebview]: https://pywebview.flowrl.com/

## How it works

Three layers, mirroring the UI:

```
games (PDFs)  ->  chats  ->  conversation
```

- **Preprocessing** — each PDF is parsed with PyMuPDF. Text is extracted
  directly; pages without a text layer are rasterised and OCR'd (Apple Vision via
  `ocrmac` on macOS, `pytesseract` as a fallback). Figures are filtered (no
  backgrounds, watermarks or tiny icons), downscaled and saved. The result is
  cached on disk, so it only runs once per game.
- **Injection** — the system prompt sets the assistant's behaviour. The rulebook
  is the **first user message**, as interleaved text/image parts, followed by a
  short acknowledgement. Everything is passed to `Chat.complete()` each turn; the
  underlying KV cache stays warm because the prefix is unchanged.
- **Inference** — one model is loaded once and shared. Context shifting is
  disabled so the rulebook is never silently evicted. The context window is
  sized from the rulebook; the app warns you if it cannot fit.
- **Contexts** — one `Chat` (and KV cache) is kept per **PDF**, not per
  conversation. Every chat of a book shares the already-prefilled rulebook, so
  switching chats only re-prefills that chat's own messages. The number of warm
  PDFs is capped by `AIRBITER_MAX_CONTEXTS` (default `2`).
- **Interface** — `airbiter/server.py` serves the UI from `airbiter/web/` and
  exposes the games/chats API, streaming tokens and upload progress as NDJSON.
  The webview only opens `http://127.0.0.1:<port>/`; all logic stays in Python.

## Setup

```sh
uv sync
uv run airbiter
```

Requirements:

- macOS with Apple Vision (for OCR) — Linux/Windows work but need `pytesseract`.
- Model files. By default the app looks for `../models` relative to the repo,
  i.e. `../models/qwen3.8-27b/...`. Override with `AIRBITER_MODELS_DIR`.
- NobodyWho is built from the local `../nobodywho/nobodywho/python` checkout
  (see `[tool.uv.sources]`), so a Rust toolchain is required. After changing
  the Rust source, rebuild with:
  `uv sync --reinstall-package nobodywho --no-cache`.

## Model selection

Model choice is a code constant in `airbiter/config.py`. Edit `SELECTED_MODEL`
to one of the entries in `MODELS`, or set `AIRBITER_MODEL`:

```sh
AIRBITER_MODEL=bonsai-27b uv run airbiter
```

Each entry needs a chat GGUF and a matching `mmproj` vision projector.

## Context budget

Each chat's context window is sized automatically from its rulebook:

```
rulebook tokens + 8k conversation + 4k reply, rounded up to 4k,
clamped to [8k, min(model.max_ctx, AIRBITER_N_CTX_MAX)]
```

A 30k-token book therefore gets a ~44k window, and a 156k-token book gets
~172k, instead of always allocating the model maximum. If the book still cannot
fit, you are warned when it is added.

Overrides (environment variables):

| Variable | Meaning |
| -------- | ------- |
| `AIRBITER_N_CTX=<int>` | fixed window for every chat |
| `AIRBITER_N_CTX=max` | always use the model's full trained context |
| `AIRBITER_N_CTX_MAX=<int>` | optional ceiling on the automatic size |
| `AIRBITER_N_CTX=auto` | default auto-sizing |

Memory: these qwen35 models are hybrid-attention (only 16 of 64 layers keep a
KV cache, ~64 KiB/token at f16):

| window | KV cache (f16) |
| ------ | -------------- |
| 32k    | ~2 GiB         |
| 64k    | ~4 GiB         |
| 128k   | ~8 GiB         |
| 160k   | ~10 GiB        |

Image cost for the `qwen3vl` projector is roughly
`ceil(width / 32) * ceil(height / 32)` tokens. Set `AIRBITER_REASONING=0` to
turn the reasoning channel off.

Because the whole book is prefilled at once, a very large rulebook can still run
out of GPU memory while being read even though the context size itself was
accepted (Root RPG is ~167k tokens). When that happens the app reports it and
the failure is visible instead of flashing by; using a smaller model or a
smaller book is the workaround.

## Logging

Errors (including client-side ones, which are forwarded to the server) are
written to the terminal and to the UI. Logging defaults to `DEBUG`; named
levels and raw numbers are accepted, and `1` also shows llama.cpp's own
diagnostics:

```sh
AIRBITER_LOG_LEVEL=1 uv run airbiter      # everything, incl. llama.cpp
AIRBITER_LOG_LEVEL=INFO uv run airbiter   # quieter
```

## Data

Games, chats and messages live in a SQLite database under the platform data
directory (`~/Library/Application Support/Airbiter` on macOS), together with the
extracted images. Override with `AIRBITER_DATA_DIR`.
