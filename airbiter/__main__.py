"""Entry point: serve the app and open it in the system webview."""

from __future__ import annotations

import gc
import logging
import os
import threading

from .server import create_server
from .service import Service


def _log_level() -> int:
    """AIRBITER_LOG_LEVEL=DEBUG (default), =1 (everything, incl. llama.cpp), ..."""
    raw = os.environ.get("AIRBITER_LOG_LEVEL", "DEBUG").strip()
    if raw.isdigit():
        return int(raw)
    return getattr(logging, raw.upper(), logging.INFO)


def main() -> None:
    logging.basicConfig(
        level=_log_level(),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    log = logging.getLogger("airbiter")

    service = Service()
    server = create_server(service)
    port = server.server_address[1]

    threading.Thread(target=server.serve_forever, daemon=True, name="airbiter-http").start()
    # No model is loaded until a rulebook is opened: the model is a per-rulebook
    # choice now, so loading one at startup would be wasted work.

    url = f"http://127.0.0.1:{port}/"
    log.info("Serving Airbiter at %s", url)

    try:
        import webview
    except ImportError as exc:  # pragma: no cover
        raise SystemExit(
            "pywebview is required to open the system webview. Run `uv sync` first."
        ) from exc

    # pywebview disables text selection by default (it injects
    # `body { user-select: none }`); turn it back on so messages can be copied.
    webview.create_window(
        "Airbiter", url, width=1440, height=920, min_size=(960, 640), text_select=True
    )
    try:
        webview.start()
    finally:
        server.shutdown()
        service.close()
        gc.collect()


if __name__ == "__main__":
    main()
