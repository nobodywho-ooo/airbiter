"""Regression tests for the Markdown rendering in web/app.js.

The front end is plain browser JS with no build step, so it is exercised by
loading the vendored markdown-it and then app.js in Node with a couple of DOM
stubs, and calling ``renderMarkdown``.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

WEB = Path(__file__).resolve().parents[1] / "airbiter" / "web"
APP_JS = WEB / "app.js"
MARKDOWN_JS = WEB / "vendor" / "markdown-it.min.js"

_HARNESS = r"""
const fs = require('fs');
const vm = require('vm');
const markdown = fs.readFileSync(process.env.MARKDOWN_JS, 'utf8');
const app = fs.readFileSync(process.env.APP_JS, 'utf8');
const sandbox = {
  console, setTimeout, clearTimeout,
  performance: { now: () => 0 },
};
// In a browser window === globalThis; mirror that so window.markdownit resolves.
sandbox.window = sandbox;
sandbox.document = { addEventListener() {} };
sandbox.addEventListener = () => {};
vm.createContext(sandbox);
vm.runInContext(markdown, sandbox, { filename: 'markdown-it.min.js' });
vm.runInContext(app, sandbox, { filename: 'app.js' });
process.stdout.write(sandbox.renderMarkdown(fs.readFileSync(0, 'utf8')));
"""


def _render(source: str) -> str:
    env = {
        **os.environ,
        "APP_JS": str(APP_JS),
        "MARKDOWN_JS": str(MARKDOWN_JS),
    }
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
    # Each explanation stays inside its own item (markdown-it wraps loose list
    # items in a <p>, so the text is inside the <li>).
    assert "First." in html
    assert "Because one." in html
    assert "Because two." in html
    assert html.index("Because one.") < html.index("</li>")


def test_paragraph_after_a_loose_list_is_not_swallowed():
    html = _render("1. One.\n\n2. Two.\n\nSo: done.\n")
    assert html.count("<ol>") == 1
    assert "<p>So: done.</p>" in html


def test_bullet_list_continuation_stays_in_item():
    html = _render("- a bullet\n- another bullet\n  with a continuation\n")
    assert html.count("<ul>") == 1
    assert "another bullet" in html
    assert "with a continuation</li>" in html


def test_raw_html_is_escaped():
    html = _render("hello <script>alert(1)</script> world\n")
    assert "<script>" not in html
    assert "&lt;script&gt;" in html
