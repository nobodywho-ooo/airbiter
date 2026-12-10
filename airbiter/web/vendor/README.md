# Vendored front-end libraries

These are committed as-is because the app has no build step and the webview must
work offline.

## markdown-it

- Version: 14.1.0
- Source: <https://cdn.jsdelivr.net/npm/markdown-it@14.1.0/dist/markdown-it.min.js>
- SHA-256: `38c70a1e7ca91ab40e2d9e6e60129851a717ed1c7d4acbbdd41bf9503791cf68`
- License: MIT (see the header of the file)

Used by `app.js` to render assistant/user Markdown. It is configured with
`html: false` so raw HTML in model output is escaped rather than executed.
