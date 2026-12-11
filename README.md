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
- **Inference** — one model is loaded on demand (when a rulebook is opened) and
  shared. Nothing is loaded at startup, since the model is a per-rulebook
  choice. Context shifting is disabled so the rulebook is never silently
  evicted. The context window is sized from the rulebook (or set explicitly in
  its settings); the app warns you if it cannot fit. When the model has MTP
  draft heads, speculative decoding can be enabled per rulebook (it is off by
  default; see [MTP](#mtp-multi-token-prediction)).
- **Contexts** — exactly one `Chat` (and therefore one KV cache) is kept alive
  at a time. The `Chat` is keyed by **PDF**, not by conversation, so every chat
  of a book shares the already-prefilled rulebook and switching conversations
  only re-prefills that conversation's own messages. Opening a chat of a
  different book replaces the live `Chat`, freeing the previous KV cache rather
  than holding both (a second live context is what used to run the machine out
  of RAM). Opening a rulebook loads its model and **prefills the rulebook in the
  background**, so the first question does not have to wait for it.
- **Preferences** — each rulebook remembers which model to use, whether to
  enable MTP, and whether to send figures. These are chosen from the dialog that
  opens when a rulebook card is clicked (see
  [Per-rulebook settings](#per-rulebook-settings)).
- **Interface** — `airbiter/server.py` serves the UI from `airbiter/web/` and
  exposes the games/chats API, streaming tokens and upload progress as NDJSON.
  The webview only opens `http://127.0.0.1:<port>/`; all logic stays in Python.
  The app opens on a **library** of rulebook cards; clicking one shows that
  rulebook's settings, and confirming loads it and opens its chat interface,
  with the conversations for that book listed beside the transcript.
  Replies are rendered as Markdown while they stream, and the
  model's reasoning is folded into a collapsible block (see
  [Answers and reasoning](#answers-and-reasoning)). The whole UI uses a
  leather-and-parchment palette.

## Setup

```sh
uv sync
uv run airbiter
```

Requirements:

- macOS with Apple Vision (for OCR) — Linux/Windows work but need `pytesseract`.
- Model files. By default the app looks for `../models` relative to the repo,
  i.e. `../models/qwen3.8-27b/...`.
- NobodyWho is built from the local `../nobodywho/nobodywho/python` checkout
  (see `[tool.uv.sources]`), so a Rust toolchain is required. After changing
  the Rust source, rebuild with:
  `uv sync --reinstall-package nobodywho --no-cache`.
- Configuration lives in code and in the UI: model defaults and tuning constants
  are in `airbiter/config.py`, and everything per-rulebook is in its settings
  dialog. The only environment variables are `AIRBITER_LOG_LEVEL` and
  `AIRBITER_DATA_DIR`.

## Model selection

The default model is a code constant in `airbiter/config.py`: edit
`SELECTED_MODEL` to one of the entries in `MODELS`. This is only the default —
each rulebook can pick a different model in its settings dialog, and the app
swaps the loaded model at runtime when you open a book that needs another one.

Each entry needs a chat GGUF and a matching `mmproj` vision projector. An
entry may also set `draft`, a compatible **MTP draft-heads** GGUF (see below).

## Per-rulebook settings

Clicking a rulebook card opens a small settings dialog, pre-filled with that
book's saved choices:

- **Model** — any entry from `MODELS`. Changing it reloads the model (the
  previous weights are released first).
- **MTP speculative decoding** — only available for models that ship draft
  heads; the checkbox is disabled otherwise. See
  [MTP](#mtp-multi-token-prediction).
- **Include figures and diagrams** — when off, the images extracted from the PDF
  are left out of the context. The window is then sized from the text alone.
- **Put the rulebook in the system prompt** — folds the rulebook text into the
  system message instead of the first user turn (dropping the separate "here is
  the rulebook" exchange). Because a system message cannot hold media, this is
  only available when figures are off; turning figures back on unchecks and
  disables it.
- **Context window** — `auto` (the default) sizes the window from the rulebook,
  `max` uses the model's full trained context, and anything else is a fixed
  token count (at least 8k, clamped to the model maximum). Leave it blank for
  `auto`.
- **Let the model think** — turns the model's reasoning channel on or off
  (default on). Changing it rewrites the prompt's system region, so it is applied
  when the rulebook is opened/reloaded. See
  [Turning thinking off](#turning-thinking-off).

The settings are stored per rulebook. Confirming with **Open rulebook** saves
your choices and starts loading the context — loading the model if needed, then
prefilling the rulebook. The dialog stays open, locked, showing the progress
("Loading model…", "Reading the rulebook…") until loading succeeds, and only
then opens the chat interface. If loading fails the dialog stays open with the
error so the settings can be changed and retried. Cancelling just closes the
dialog.

## MTP (multi-token prediction)

When the selected model ships MTP draft heads, Airbiter can turn on speculative
decoding: the drafter proposes up to `k_max` tokens per step and the main model
verifies them in a single pass. The model's draft acceptance rate is logged at
the end of each answer.

**MTP is off by default.** nobodywho creates the draft context with the *same*
`n_ctx` as the target, so enabling it roughly **doubles the KV cache** (the
"~5% VRAM" figure only counts the draft weights). On a large auto-sized
rulebook context that readily runs the GPU out of memory, after which the Metal
backend can be left broken until Airbiter is restarted. Turn it on in a
rulebook's settings when you have headroom.

Two ways to supply the draft heads:

- **Bundled** — some GGUFs (Qwen3.5/Qwen3.8) embed the MTP layers
  (`*.nextn_predict_layers`). Point `draft` at the model file itself; nobodywho
  loads it only once. This is how the default `qwen3.8-27b` entry is set up.
- **Separate** — the `qwen4-35b-a3b` and `gemma-4-12b` / `gemma-4-26b-a4b`
  entries point `draft` at a standalone `mtp-*.gguf`. The Gemma-4 MTP draft
  heads (`gemma4-assistant`, e.g. `mtp-gemma-4-12b-it.gguf`) are exactly what
  nobodywho's `draft_model_path` expects.

A model with no `draft` simply runs without MTP.

The Gemma-4 entries are a good fit for a 24 GB Mac: sliding-window attention
means only 8 of 48 (12B) or 5 of 30 (26B-A4B) layers cache the whole context,
so the KV cost is ~16-20 KiB/token versus ~64 KiB/token for the Qwen3.8/qwen35
models.

Note: `bonsai-27b` ships a `Bonsai-27B-dspark-Q4_1.gguf`, but that is a
DFlash/**DSpark** draft model — a different speculative mechanism that
nobodywho does not expose (and whose `dspark` architecture the pinned llama.cpp
does not recognise). It is therefore not used; MTP only covers nextn draft
heads.

Whether MTP is on is a per-rulebook setting. The two tuning knobs — `MTP_K_MAX`
(max draft tokens per step, default `3`) and `MTP_P_MIN` (minimum draft-token
probability proposed, default `0.0`) — are code constants in
`airbiter/config.py`.

## Context budget

Each chat's context window is sized automatically from its rulebook:

```
rulebook tokens + 8k conversation + 4k reply, rounded up to 4k,
clamped to [8k, model.max_ctx]
```

A 30k-token book therefore gets a ~44k window, and a 156k-token book gets
~172k, instead of always allocating the model maximum. If the book still cannot
fit, you are warned when it is added.

This is the `auto` setting; a rulebook can instead set a fixed token count or
`max` in its settings (see [Per-rulebook settings](#per-rulebook-settings)).

Memory: these qwen35 models are hybrid-attention (only 16 of 64 layers keep a
KV cache, ~64 KiB/token at f16):

| window | KV cache (f16) |
| ------ | -------------- |
| 32k    | ~2 GiB         |
| 64k    | ~4 GiB         |
| 128k   | ~8 GiB         |
| 160k   | ~10 GiB        |

Image cost for the `qwen3vl` projector is roughly
`ceil(width / 32) * ceil(height / 32)` tokens; turning **Include figures and
diagrams** off in a rulebook's settings removes that cost. The **Let the model
think** option in that same dialog turns the reasoning channel on or off (see
[Answers and reasoning](#answers-and-reasoning)).

Because the whole book is prefilled at once, a very large rulebook can still run
out of GPU memory while being read even though the context size itself was
accepted (Root RPG is ~167k tokens). When that happens the app reports it and
the failure is visible instead of flashing by; using a smaller model or a
smaller book is the workaround.

## Answers and reasoning

Assistant replies are rendered as Markdown as the tokens arrive, so headings,
lists, code blocks, quotes and links appear progressively rather than only once
the answer is complete. Rendering is throttled (~80 ms) so a fast token stream
does not thrash the DOM; the final message is rendered once more on completion.

Reasoning models wrap their chain of thought in a pair of reasoning delimiters.
Airbiter splits that channel from the final answer and shows it in a collapsible
**Reasoning** block — open while the model is still thinking, and collapsed once
the answer begins (you can reopen it whenever you like). The model's reasoning
text is rendered as Markdown too.

Two delimiter families are recognised: the Qwen-style think tags, and the
Gemma-4 *thought channel* (its opening marker is the channel tag followed by
`thought`, and it closes with the reversed channel tag). Many chat templates
bake the *opening* delimiter into the prompt, so the token stream only ever
contains the **closing** one. `splitReasoning()` therefore handles three
shapes — an explicit opening delimiter, a bare closing delimiter, and
(mid-stream, before any delimiter has arrived) an implicit reasoning channel
while the rulebook has thinking on, which the front end reads from the game's
settings so it knows how to treat untagged text while streaming. On completion
the strict split is used, so a plain answer is never hidden inside the
reasoning block.

### Turning thinking off

**Let the model think** in a rulebook's settings turns the reasoning channel on
or off (the default comes from `ENABLE_REASONING` in `airbiter/config.py`).
Because `enable_thinking` rewrites the prompt — for the Qwen and Gemma-4
templates it changes the *system* region — the choice is applied when the
rulebook is (re)loaded, which re-prefills the whole book. Use it when a reply is
dominated by a long chain of thought, or to save the tokens/time it costs.

Turning thinking *down* rather than off isn't wired up: the Qwen template has a
`reasoning_effort` setting (`xhigh`/`high`/`medium`/`low`), but nobodywho's
`template_variables` only accepts booleans, so it can't be passed.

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

## Development

```sh
uv run pytest -q                 # test suite
node --check airbiter/web/app.js # syntax-check the front end
```

The front end is plain JS (no build step), so `airbiter/web/app.js` is served as
written. Markdown is rendered by [markdown-it](https://github.com/markdown-it/markdown-it)
(MIT), vendored as `airbiter/web/vendor/markdown-it.min.js` and loaded before
`app.js`; raw HTML is disabled so model output cannot inject markup. If you
touch the Rust side of NobodyWho, rebuild the extension as described in
[Setup](#setup).
