# Airbiter

A desktop app for asking questions about board game rules. You give it a PDF
rulebook; it extracts the text (OCR where needed) and the figures, injects the
**entire** rulebook into the context of a local LLM, and then you chat about the
rules. No RAG, no retrieval — the model always sees the whole book.

Built with [NobodyWho](https://nobodywho.ooo/) for local inference and Qt
(PySide6) for the interface.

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
  disabled so the rulebook is never silently evicted. The full rulebook has to
  fit in `N_CTX`; the app warns you if it doesn't.

## Setup

```sh
uv sync
uv run airbiter
```

Requirements:

- macOS with Apple Vision (for OCR) — Linux/Windows work but need `pytesseract`.
- Model files. By default the app looks for `../models` relative to the repo,
  i.e. `../models/qwen3.8-27b/...`. Override with `AIRBITER_MODELS_DIR`.

## Model selection

Model choice is a code constant in `src/airbiter/config.py`. Edit `SELECTED_MODEL`
to one of the entries in `MODELS`, or set `AIRBITER_MODEL`:

```sh
AIRBITER_MODEL=bonsai-27b uv run airbiter
```

Each entry needs a chat GGUF and a matching `mmproj` vision projector.

## Context budget

The whole rulebook must fit into `N_CTX` (default `131072`). The qwen35 models
are hybrid-attention: only 16 of 64 layers keep a growing KV cache, which works
out to roughly 64 KiB per token at f16:

| `N_CTX` | KV cache (f16) |
| ------- | -------------- |
| 32k     | ~2 GiB         |
| 64k     | ~4 GiB         |
| 128k    | ~8 GiB         |
| 160k    | ~10 GiB        |

Image cost for the `qwen3vl` projector is roughly
`ceil(width / 32) * ceil(height / 32)` tokens.

Set `AIRBITER_N_CTX` (and `AIRBITER_REASONING=0` to turn the reasoning channel
off) as needed.

## Data

Games, chats and messages live in a SQLite database under the platform data
directory (`~/Library/Application Support/Airbiter` on macOS), together with the
extracted images. Override with `AIRBITER_DATA_DIR`.
