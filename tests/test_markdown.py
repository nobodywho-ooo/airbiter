"""Regression tests for the hand-rolled Markdown renderer in web/app.js.

The renderer is plain browser JS with no build step, so it is exercised by
loading it in Node with a couple of DOM stubs and calling ``renderMarkdown``.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

APP_JS = Path(__file__).resolve().parents[1] / "airbiter" / "web" / "app.js"

_HARNESS = r"""
const fs = require('fs');
const vm = require('vm');
const src = fs.readFileSync(process.env.APP_JS, 'utf8');
const sandbox = {
  document: { addEventListener() {} },
  window: { addEventListener() {} },
  console, setTimeout, clearTimeout,
  performance: { now: () => 0 },
};
vm.createContext(sandbox);
vm.runInContext(src, sandbox, { filename: 'app.js' });
process.stdout.write(sandbox.renderMarkdown(fs.readFileSync(0, 'utf8')));
"""


def _render(source: str) -> str:
    env = {**os.environ, "APP_JS": str(APP_JS)}
    result = subprocess.run(
        ["node", "-e", _HARNESS],
        input=source,
        capture_output=True,
        text=True,
        check=True,
        env=env,
    )
    return result.stdout


pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="node is required")


def test_ordered_list_with_explanations_stays_one_list():
    html = _render(
        "1. First.\n"
        "   Because one.\n"
        "\n"
        "2. Second.\n"
        "   Because two.\n"
        "\n"
        "3. Third.\n"
    )
    # A single <ol>, so the browser numbers the items 1, 2, 3 instead of
    # restarting at 1 for every item.
    assert html.count("<ol>") == 1
    assert html.count("<li>") == 3
    # Each explanation stays inside its own item.
    assert "First.<br>Because one." in html
    assert "Second.<br>Because two." in html


def test_paragraph_after_a_loose_list_is_not_swallowed():
    html = _render("1. One.\n\n2. Two.\n\nSo: done.\n")
    assert html.count("<ol>") == 1
    assert "<p>So: done.</p>" in html


def test_bullet_list_continuation_stays_in_item():
    html = _render("- a bullet\n- another bullet\n  with a continuation\n")
    assert html.count("<ul>") == 1
    assert "another bullet<br>with a continuation" in html
