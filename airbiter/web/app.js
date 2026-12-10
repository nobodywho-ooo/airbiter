'use strict';

const state = {
  status: null,
  games: [],
  activeGameId: null,
  chats: [],
  activeChatId: null,
  generating: false,
};

const $ = (sel) => document.querySelector(sel);

// ---------------------------------------------------------------- utilities
function escapeHtml(value) {
  return String(value).replace(/[&<>"']/g, (c) => ({
    '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;',
  }[c]));
}

// Delimiters the model wraps its reasoning in. Built from pieces because the
// raw token confuses some tooling.
const THINK = 'thi' + 'nk';
const REASONING_OPEN = ['<' + THINK, '<|' + THINK + '|>', '<|' + THINK + '>'];
const REASONING_CLOSE = ['</' + THINK, '<|/' + THINK + '|>', '<|/' + THINK + '>'];

function findEarliest(text, tokens) {
  let best = null;
  for (const token of tokens) {
    const index = text.indexOf(token);
    if (index >= 0 && (best === null || index < best.index)) {
      best = { index, token };
    }
  }
  return best;
}

function stripTagEdge(value) {
  return value.replace(/^>/, '').trim();
}

// Split model output into { reasoning, answer }.
//
// Many chat templates (Qwen included) bake the *opening* reasoning delimiter
// into the prompt, so the model only ever streams the closing one. We therefore
// accept an opening delimiter, a bare closing one, or (while reasoning is
// expected and nothing has arrived yet) treat the whole stream as reasoning.
function splitReasoning(raw, reasoningExpected) {
  const text = String(raw);
  const open = findEarliest(text, REASONING_OPEN);
  if (open) {
    const rest = text.slice(open.index + open.token.length);
    const close = findEarliest(rest, REASONING_CLOSE);
    if (!close) return { reasoning: stripTagEdge(rest), answer: '' };
    return {
      reasoning: stripTagEdge(rest.slice(0, close.index)),
      answer: stripTagEdge(rest.slice(close.index + close.token.length)),
    };
  }
  const close = findEarliest(text, REASONING_CLOSE);
  if (close) {
    return {
      reasoning: stripTagEdge(text.slice(0, close.index)),
      answer: stripTagEdge(text.slice(close.index + close.token.length)),
    };
  }
  if (reasoningExpected) return { reasoning: text.trim(), answer: '' };
  return { reasoning: '', answer: text };
}

function inlineMarkdown(text) {
  let s = escapeHtml(text);
  s = s.replace(/`([^`]+)`/g, '<code>$1</code>');
  s = s.replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>');
  s = s.replace(/(^|[^*])\*([^*\n]+)\*/g, '$1<em>$2</em>');
  s = s.replace(/\[([^\]]+)\]\((https?:[^)\s]+)\)/g,
    '<a href="$2" target="_blank" rel="noopener">$1</a>');
  return s;
}

function isBlockStart(line) {
  return /^\s*$/.test(line)
    || /^```/.test(line)
    || /^#{1,6}\s/.test(line)
    || /^\s*[-*+]\s+/.test(line)
    || /^\s*\d+[.)]\s+/.test(line)
    || /^\s*>/.test(line)
    || /^\s*(---|\*\*\*|___)\s*$/.test(line);
}

// Parse a whole list block at once. Handling lists line by line used to close
// the <ol> at the first indented explanation or blank line, so every item got
// its own <ol> (numbering restarted at 1) and the explanations fell outside the
// list. Blank lines between items (a "loose" list) and continuation lines now
// stay inside one list.
function parseList(lines, start, type) {
  const itemRegex = type === 'ul' ? /^\s*[-*+]\s+(.*)$/ : /^\s*\d+[.)]\s+(.*)$/;
  const items = [];
  let i = start;
  while (i < lines.length) {
    if (!lines[i].trim()) {
      // A blank line only ends the list if no item of the same kind follows.
      let j = i;
      while (j < lines.length && !lines[j].trim()) j += 1;
      if (j < lines.length && itemRegex.test(lines[j])) { i = j; continue; }
      break;
    }
    const match = lines[i].match(itemRegex);
    if (!match) break;
    const parts = [match[1].trim()];
    i += 1;
    // Continuation lines (indented or lazy) belong to this item.
    while (i < lines.length) {
      const next = lines[i];
      if (!next.trim() || itemRegex.test(next) || isBlockStart(next)) break;
      parts.push(next.trim());
      i += 1;
    }
    items.push(parts);
  }
  return { items, next: i };
}

function renderMarkdown(text) {
  const lines = String(text).replace(/\r\n/g, '\n').split('\n');
  const out = [];
  let i = 0;
  while (i < lines.length) {
    const line = lines[i];

    if (/^```/.test(line)) {
      const code = [];
      i += 1;
      while (i < lines.length && !/^```\s*$/.test(lines[i])) { code.push(lines[i]); i += 1; }
      i += 1;
      out.push('<pre><code>' + escapeHtml(code.join('\n')) + '</code></pre>');
      continue;
    }

    if (!line.trim()) { i += 1; continue; }
    if (/^\s*(---|\*\*\*|___)\s*$/.test(line)) { out.push('<hr>'); i += 1; continue; }

    const heading = line.match(/^(#{1,6})\s+(.*)$/);
    if (heading) {
      const level = heading[1].length;
      out.push('<h' + level + '>' + inlineMarkdown(heading[2]) + '</h' + level + '>');
      i += 1;
      continue;
    }

    if (/^\s*>\s?/.test(line)) {
      const quote = [];
      while (i < lines.length && /^\s*>\s?/.test(lines[i])) {
        quote.push(lines[i].replace(/^\s*>\s?/, ''));
        i += 1;
      }
      out.push('<blockquote>' + renderMarkdown(quote.join('\n')) + '</blockquote>');
      continue;
    }

    const isBullet = /^\s*[-*+]\s+/.test(line);
    const isOrdered = /^\s*\d+[.)]\s+/.test(line);
    if (isBullet || isOrdered) {
      const type = isBullet ? 'ul' : 'ol';
      const { items, next } = parseList(lines, i, type);
      out.push('<' + type + '>');
      for (const parts of items) {
        // Keep the model's line breaks inside an item (e.g. a heading sentence
        // followed by its explanation).
        out.push('<li>' + parts.map((part) => inlineMarkdown(part)).join('<br>') + '</li>');
      }
      out.push('</' + type + '>');
      i = next;
      continue;
    }

    const paragraph = [line];
    i += 1;
    while (i < lines.length && !isBlockStart(lines[i])) { paragraph.push(lines[i]); i += 1; }
    out.push('<p>' + inlineMarkdown(paragraph.join(' ')) + '</p>');
  }
  return out.join('\n');
}

// Reasoning goes into a collapsible block; the rest is the answer. While the
// answer is still empty the block stays open so thinking streams visibly; once
// the answer begins it collapses out of the way.
function renderAssistant(raw, reasoningExpected) {
  const { reasoning, answer } = splitReasoning(raw, reasoningExpected);
  let html = '';
  if (reasoning) {
    const open = answer ? '' : ' open';
    html += '<details class="reasoning"' + open + '><summary>Reasoning</summary>'
      + '<div class="reasoning-body">' + renderMarkdown(reasoning) + '</div></details>';
  }
  if (answer) html += renderMarkdown(answer);
  return html;
}

function contentToText(content) {
  if (typeof content === 'string') return content;
  if (Array.isArray(content)) {
    return content.map((part) => {
      if (part && part.type === 'text') return part.text || '';
      if (part && part.type === 'image') return '[image]';
      return '';
    }).join('\n');
  }
  return String(content);
}

function toast(message) {
  const el = $('#toast');
  el.textContent = message;
  el.hidden = false;
  clearTimeout(toast._timer);
  toast._timer = setTimeout(() => { el.hidden = true; }, 4000);
}

// Surface front-end errors in the browser console *and* the Python log, so
// nothing is only ever shown fleetingly in the UI.
function logError(message, context) {
  console.error(message, context || '');
  try {
    fetch('/api/log', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ level: 'error', message, context: context || '' }),
    });
  } catch (_) { /* ignore */ }
}

window.addEventListener('error', (event) =>
  logError('Uncaught: ' + event.message, event.filename + ':' + event.lineno));
window.addEventListener('unhandledrejection', (event) =>
  logError('Unhandled rejection: ' + ((event.reason && event.reason.message) || event.reason)));

function scrollMessages() {
  const box = $('#messages');
  box.scrollTop = box.scrollHeight;
}

function setGenerating(on) {
  state.generating = on;
  syncSendButton();
  $('#stop').disabled = !on;
  $('#gen-indicator').hidden = !on;
}

function pendingHtml(label) {
  return '<span class="pending-label">' + escapeHtml(label) + '</span>'
    + '<span class="dots"><span></span><span></span><span></span></span>';
}

async function api(path, options) {
  const res = await fetch(path, options);
  if (!res.ok) {
    let message = res.statusText;
    try { message = (await res.json()).error || message; } catch (_) { /* ignore */ }
    throw new Error(message);
  }
  return res.json();
}

async function readNdjson(res, onEvent) {
  if (!res.body || !res.body.getReader) {
    const text = await res.text();
    for (const line of text.split('\n')) {
      if (line.trim()) onEvent(JSON.parse(line));
    }
    return;
  }
  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = '';
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    let index;
    while ((index = buffer.indexOf('\n')) >= 0) {
      const line = buffer.slice(0, index);
      buffer = buffer.slice(index + 1);
      if (line.trim()) onEvent(JSON.parse(line));
    }
  }
  if (buffer.trim()) onEvent(JSON.parse(buffer));
}

const gameName = (id) => (state.games.find((g) => g.id === id) || {}).name || '';

// ------------------------------------------------------------------- status
function renderStatus() {
  const el = $('#model-status');
  const s = state.status;
  if (!s) { el.textContent = 'connecting…'; el.className = 'status loading'; return; }
  if (s.error) { el.textContent = 'model failed: ' + s.error; el.className = 'status error'; return; }
  if (!s.ready) { el.textContent = 'loading ' + s.model + '…'; el.className = 'status loading'; return; }
  const bits = [s.model];
  if (s.max_ctx) bits.push('max ' + Math.round(s.max_ctx / 1024) + 'k');
  if (!s.ocr) bits.push('OCR unavailable');
  el.textContent = bits.join(' · ');
  el.className = 'status ready';
  $('#send').disabled = state.generating;
}

// Keep the "Think" checkbox in step with the server, without clobbering it
// while the user is interacting with it.
function syncThinkingToggle() {
  const box = $('#thinking-toggle');
  if (!box || document.activeElement === box) return;
  box.disabled = !state.status;
  if (state.status) box.checked = Boolean(state.status.thinking);
}

// Some chat templates bake the opening reasoning delimiter into the prompt, so
// only the closing one is streamed. When thinking is on, streamed text with no
// delimiter yet is still the reasoning channel.
function reasoningEnabled() {
  return Boolean(state.status && state.status.thinking);
}

function syncSendButton() {
  const ready = Boolean(state.status && state.status.ready);
  $('#send').disabled = !ready || state.generating;
}

async function refreshStatus() {
  try {
    state.status = await api('/api/status');
  } catch (_) {
    state.status = null;
  }
  renderStatus();
  syncThinkingToggle();
  return Boolean(state.status && (state.status.ready || state.status.error));
}

async function pollStatus() {
  const settled = await refreshStatus();
  if (!settled) setTimeout(pollStatus, 1000);
}

// -------------------------------------------------------------------- games
function gameMeta(game) {
  if (game.status === 'processing') return 'processing…';
  if (game.status === 'error') return 'failed';
  const bits = [];
  if (game.page_count) bits.push(game.page_count + ' pages');
  if (game.token_count) bits.push('~' + Math.round(game.token_count / 1000) + 'k tok');
  if (game.image_count) bits.push(game.image_count + ' figs');
  if (game.ocr_pages) bits.push(game.ocr_pages + ' OCR');
  return bits.join(' · ') || 'ready';
}

async function loadGames(selectId) {
  state.games = await api('/api/games');
  const ul = $('#games');
  ul.innerHTML = '';
  if (!state.games.length) {
    ul.innerHTML = '<li class="empty">No rulebooks yet. Add a PDF to begin.</li>';
    return;
  }
  for (const game of state.games) {
    const li = document.createElement('li');
    li.className = 'item' + (game.id === state.activeGameId ? ' active' : '');
    const name = document.createElement('span');
    name.className = 'name';
    name.textContent = game.name;
    const meta = document.createElement('span');
    meta.className = 'meta';
    meta.textContent = gameMeta(game);
    li.append(name, meta);
    li.addEventListener('click', () => selectGame(game.id));
    ul.appendChild(li);
  }
  if (selectId) await selectGame(selectId);
}

async function selectGame(id, force) {
  if (state.activeGameId === id && !force) return;
  state.activeGameId = id;
  state.activeChatId = null;
  await loadGames();
  await loadChats(id);
}

async function uploadPdf(file) {
  const name = file.name.replace(/\.pdf$/i, '');
  const progress = $('#upload-progress');
  progress.hidden = false;
  showProgress(0, 'Uploading…');
  try {
    const res = await fetch('/api/games?name=' + encodeURIComponent(name), {
      method: 'POST',
      body: file,
    });
    if (!res.ok) throw new Error(await res.text());
    let gameId = null;
    await readNdjson(res, (event) => {
      if (event.type === 'progress') {
        showProgress(event.done / Math.max(event.total, 1), event.message);
      } else if (event.type === 'done') {
        gameId = event.game_id;
        showProgress(1, 'Ready');
        if (event.token_count) {
          const budget = state.status && state.status.max_ctx;
          if (budget && event.token_count > budget * 0.95) {
            toast('This rulebook is ~' + event.token_count.toLocaleString()
              + ' tokens and may not fit the context.');
          }
        }
      } else if (event.type === 'error') {
        logError('Preprocessing failed: ' + event.message);
        toast('Preprocessing failed: ' + event.message);
      }
    });
    await loadGames(gameId);
  } catch (err) {
    logError('Upload failed: ' + err.message);
    toast('Upload failed: ' + err.message);
  } finally {
    setTimeout(() => { progress.hidden = true; }, 800);
  }
}

function showProgress(fraction, message) {
  $('#upload-progress .bar span').style.width = Math.round(fraction * 100) + '%';
  $('#upload-progress .label').textContent = message;
}

async function deleteGame() {
  if (!state.activeGameId) return;
  if (!confirm('Remove this game and all of its chats?')) return;
  await api('/api/games/' + state.activeGameId, { method: 'DELETE' });
  state.activeGameId = null;
  state.activeChatId = null;
  await loadGames();
  await loadChats(null);
  $('#messages').innerHTML = '';
  $('#chat-title').textContent = 'Select a game to begin';
  updateContext(null, null);
}

// -------------------------------------------------------------------- chats
function renderChats() {
  const ul = $('#chats');
  ul.innerHTML = '';
  if (!state.chats.length) {
    ul.innerHTML = '<li class="empty">No chats yet.</li>';
    return;
  }
  for (const chat of state.chats) {
    const li = document.createElement('li');
    li.className = 'item' + (chat.id === state.activeChatId ? ' active' : '');
    const name = document.createElement('span');
    name.className = 'name';
    name.textContent = chat.title;
    const meta = document.createElement('span');
    meta.className = 'meta';
    meta.textContent = (chat.message_count || 0) + ' messages';
    li.append(name, meta);
    li.addEventListener('click', () => selectChat(chat.id));
    ul.appendChild(li);
  }
}

async function loadChats(gameId, selectId) {
  if (gameId == null) {
    state.chats = [];
    state.activeChatId = null;
    renderChats();
    return;
  }
  state.chats = await api('/api/games/' + gameId + '/chats');
  renderChats();
  const target = selectId ?? state.activeChatId;
  if (target && state.chats.some((c) => c.id === target)) {
    await selectChat(target);
  } else if (state.chats.length) {
    await selectChat(state.chats[0].id);
  } else {
    state.activeChatId = null;
    renderChats();
    $('#chat-title').textContent = gameName(gameId) + '  ·  new chat';
    $('#messages').innerHTML = '<div class="empty">No messages yet. Ask a question about the rulebook.</div>';
    updateContext(null, null);
  }
}

async function refreshChatsMeta() {
  if (state.activeGameId == null) return;
  try {
    state.chats = await api('/api/games/' + state.activeGameId + '/chats');
    renderChats();
    const chat = state.chats.find((c) => c.id === state.activeChatId);
    if (chat) {
      $('#chat-title').textContent = gameName(state.activeGameId) + '  ·  ' + chat.title;
    }
  } catch (err) {
    logError('Failed to refresh chat list: ' + err.message);
  }
}

async function selectChat(id) {
  state.activeChatId = id;
  renderChats();
  const chat = state.chats.find((c) => c.id === id);
  $('#chat-title').textContent = gameName(state.activeGameId) + (chat ? '  ·  ' + chat.title : '');
  updateContext(null, null);
  const messages = await api('/api/chats/' + id + '/messages');
  renderMessages(messages);
}

async function newChat() {
  if (!state.activeGameId) { toast('Select a game first.'); return; }
  const created = await api('/api/games/' + state.activeGameId + '/chats', { method: 'POST' });
  state.activeChatId = created.id;
  await loadChats(state.activeGameId, created.id);
  $('#input').focus();
}

async function deleteChat() {
  if (!state.activeChatId) return;
  if (!confirm('Delete this chat?')) return;
  await api('/api/chats/' + state.activeChatId, { method: 'DELETE' });
  state.activeChatId = null;
  await loadChats(state.activeGameId);
}

// ----------------------------------------------------------------- messages
function renderMessages(messages) {
  const box = $('#messages');
  box.innerHTML = '';
  if (!messages.length) {
    box.innerHTML = '<div class="empty">No messages yet. Ask a question about the rulebook.</div>';
    return;
  }
  for (const message of messages) {
    if (message.role === 'user') {
      appendMessage('user', contentToText(message.content));
    } else if (message.role === 'assistant') {
      appendMessage('assistant', message.content, renderAssistant);
    }
  }
  scrollMessages();
}

function appendMessage(role, text, render) {
  const box = $('#messages');
  const empty = box.querySelector('.empty');
  if (empty) empty.remove();
  const wrap = document.createElement('div');
  wrap.className = 'msg ' + role;
  const roleEl = document.createElement('div');
  roleEl.className = 'role';
  roleEl.textContent = role === 'assistant' ? 'Airbiter' : role === 'user' ? 'You' : 'Error';
  const body = document.createElement('div');
  body.className = 'body';
  if (typeof render === 'function') {
    body.classList.add('rendered');
    body.innerHTML = render(text);
  } else {
    body.textContent = text;
  }
  wrap.append(roleEl, body);
  box.appendChild(wrap);
  return wrap;
}

function updateContext(used, size) {
  const el = $('#context-usage');
  if (used == null || size == null) { el.textContent = ''; return; }
  el.textContent = 'context ' + Number(used).toLocaleString() + ' / ' + Number(size).toLocaleString();
}

// --------------------------------------------------------------------- send
async function send() {
  if (state.generating) return;
  if (!state.status || !state.status.ready) { toast('The model is still loading.'); return; }
  if (!state.activeGameId) { toast('Select a game first.'); return; }
  const input = $('#input');
  const text = input.value.trim();
  if (!text) return;
  if (!state.activeChatId) {
    await newChat();
    if (!state.activeChatId) return;
  }

  input.value = '';
  appendMessage('user', text);
  const isFirstQuestion =
    document.querySelectorAll('#messages .msg').length === 1;
  const wrap = appendMessage('assistant', '');
  const body = wrap.querySelector('.body');
  body.classList.add('rendered');
  // Shown until the first token arrives; prefilling a whole rulebook can take
  // a long time, so an empty bubble is not good enough.
  body.innerHTML = pendingHtml(isFirstQuestion ? 'Reading the rulebook…' : 'Thinking…');
  let answer = '';
  let gotToken = false;
  let lastRender = 0;
  setGenerating(true);
  scrollMessages();

  try {
    const res = await fetch('/api/chats/' + state.activeChatId + '/ask', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text }),
    });
    if (!res.ok) {
      let message = res.statusText;
      try { message = (await res.json()).error || message; } catch (_) { /* ignore */ }
      throw new Error(message);
    }
    await readNdjson(res, (event) => {
      if (event.type === 'token') {
        if (!gotToken) {
          gotToken = true;
          body.innerHTML = '';
        }
        answer += event.text;
        const now = performance.now();
        if (now - lastRender > 80) {
          lastRender = now;
          body.innerHTML = renderAssistant(answer, reasoningEnabled());
          scrollMessages();
        }
      } else if (event.type === 'done') {
        answer = event.text;
        // Complete text: only treat it as reasoning if a delimiter really is
        // present, so a plain answer never ends up hidden in the block.
        body.innerHTML = renderAssistant(answer, false);
        updateContext(event.context_used, event.context_size);
        scrollMessages();
      } else if (event.type === 'error') {
        logError('Generation error: ' + event.message);
        wrap.remove();
        appendMessage('error', event.message);
        scrollMessages();
      }
    });
  } catch (err) {
    logError('Send failed: ' + err.message);
    wrap.remove();
    appendMessage('error', err.message);
    scrollMessages();
  } finally {
    setGenerating(false);
    // Refresh titles/counts without re-rendering the transcript, so an error
    // bubble stays on screen instead of being wiped by a reload.
    await refreshChatsMeta();
  }
}

async function stop() {
  if (!state.activeChatId) return;
  try {
    await fetch('/api/chats/' + state.activeChatId + '/stop', { method: 'POST' });
  } catch (_) { /* ignore */ }
}

// --------------------------------------------------------------------- init
function init() {
  $('#add-game').addEventListener('click', () => $('#pdf-input').click());
  $('#pdf-input').addEventListener('change', (event) => {
    const file = event.target.files[0];
    event.target.value = '';
    if (file) uploadPdf(file);
  });
  $('#delete-game').addEventListener('click', deleteGame);
  $('#new-chat').addEventListener('click', newChat);
  $('#delete-chat').addEventListener('click', deleteChat);
  $('#send').addEventListener('click', send);
  $('#stop').addEventListener('click', stop);
  $('#thinking-toggle').addEventListener('change', async (event) => {
    const thinking = event.target.checked;
    try {
      const res = await api('/api/thinking', {
        method: 'POST',
        body: JSON.stringify({ thinking }),
      });
      if (state.status) state.status.thinking = res.thinking;
    } catch (err) {
      logError('Could not change thinking: ' + err.message);
      event.target.checked = !thinking;
    }
  });
  $('#input').addEventListener('keydown', (event) => {
    if (event.key === 'Enter' && !event.shiftKey) {
      event.preventDefault();
      send();
    }
  });
  pollStatus();
  loadGames().catch((err) => {
    logError('Failed to load games: ' + err.message);
    toast(err.message);
  });
}

document.addEventListener('DOMContentLoaded', init);
