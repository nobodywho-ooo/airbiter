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
// raw tokens confuse some tooling.
const THINK = 'thi' + 'nk';
const CHANNEL = '<|' + 'channel>';
const CHANNEL_END = '<' + 'channel|>';
// Order matters for ties in findEarliest: the longer open tag must win.
const REASONING_OPEN = [
  // Qwen: the opening tag is usually baked into the prompt, not streamed.
  '<' + THINK, '<|' + THINK + '|>', '<|' + THINK + '>',
  // Gemma-4: reasoning lives in a "thought" channel.
  CHANNEL + 'thought', CHANNEL,
];
const REASONING_CLOSE = [
  '</' + THINK, '<|/' + THINK + '|>', '<|/' + THINK + '>',
  CHANNEL_END,
];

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

// Markdown is rendered by markdown-it (vendored in web/vendor, loaded before
// this file). Raw HTML is off so model output can never inject markup, and soft
// line breaks are kept as <br> because the model tends to put each sentence on
// its own line.
const markdown = typeof window.markdownit === 'function'
  ? window.markdownit({ html: false, breaks: true })
  : null;

if (markdown) {
  // Open links in the system browser rather than navigating the webview away.
  const defaultLinkOpen = markdown.renderer.rules.link_open
    || ((tokens, idx, options, env, self) => self.renderToken(tokens, idx, options));
  markdown.renderer.rules.link_open = (tokens, idx, options, env, self) => {
    tokens[idx].attrSet('target', '_blank');
    tokens[idx].attrSet('rel', 'noopener noreferrer');
    return defaultLinkOpen(tokens, idx, options, env, self);
  };
}

function renderMarkdown(text) {
  if (!markdown) {
    // The vendored parser failed to load; degrade to escaped plain text rather
    // than breaking the whole UI.
    return '<p>' + escapeHtml(String(text)).replace(/\n/g, '<br>') + '</p>';
  }
  return markdown.render(String(text));
}

// Reasoning goes into a collapsible block; the rest is the answer. While the
// answer is still empty the block stays open so thinking streams visibly; once
// the answer begins it collapses out of the way.
function assistantHtml(split) {
  let html = '';
  if (split.reasoning) {
    const open = split.answer ? '' : ' open';
    html += '<details class="reasoning"' + open + '><summary>Reasoning</summary>'
      + '<div class="reasoning-body">' + renderMarkdown(split.reasoning) + '</div></details>';
  }
  if (split.answer) html += renderMarkdown(split.answer);
  return html;
}

function renderAssistant(raw, reasoningExpected) {
  return assistantHtml(splitReasoning(raw, reasoningExpected));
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
  if (on) setGenLabel('working…');
}

// The header indicator tracks what the model is doing, so it isn't just a
// generic "working…" while a long chain of thought streams.
function setGenLabel(text) {
  const el = $('#gen-label');
  if (el) el.textContent = text;
}

function pendingHtml(label) {
  return '<span class="pending-label">' + escapeHtml(label) + '</span>'
    + '<span class="dots"><span></span><span></span><span></span></span>';
}

// While the model is thinking, show the same collapsible Reasoning block it will
// fill in, rather than a bare "working…" placeholder.
function pendingReasoningHtml(label) {
  return '<details class="reasoning" open><summary>Reasoning</summary>'
    + '<div class="reasoning-body">' + pendingHtml(label) + '</div></details>';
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
  if (!s) {
    el.textContent = 'connecting…';
    el.className = 'status loading';
  } else if (s.error) {
    el.textContent = 'model failed: ' + s.error;
    el.className = 'status error';
  } else if (s.ready) {
    const bits = [s.model];
    if (s.max_ctx) bits.push('max ' + Math.round(s.max_ctx / 1024) + 'k');
    if (!s.ocr) bits.push('OCR unavailable');
    el.textContent = bits.join(' · ');
    el.className = 'status ready';
  } else if (s.loading) {
    el.textContent = 'loading ' + (s.model || 'model') + '…';
    el.className = 'status loading';
  } else {
    el.textContent = 'no model loaded';
    el.className = 'status idle';
  }
  renderPrepare();
}

// Show how far the current rulebook's context is from being ready, both in the
// conversation header and (while it is open) in the settings dialog.
function renderPrepare() {
  const prep = (state.status && state.status.prepare) || null;
  const banner = $('#prepare-status');
  const active = prep && prep.game_id === state.activeGameId
    && prep.state !== 'ready' && prep.state !== 'idle';
  banner.hidden = !active;
  banner.textContent = active ? (prep.message || prep.state) : '';

  if ($('#settings-modal').hidden) return;
  const mine = prep && prep.game_id === state.settingsGameId ? prep : null;
  const status = $('#settings-status');
  status.textContent = mine && mine.state !== 'idle' ? (mine.message || mine.state) : '';
  status.className = 'meta ' + (mine ? mine.state : '');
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

// Keep polling forever: the model can be swapped at any time (a rulebook can
// pick a different one), so the header and prepare banner must stay live.
let _polling = false;
async function pollStatus() {
  if (_polling) { await refreshStatus(); return; }
  _polling = true;
  for (;;) {
    await refreshStatus();
    await new Promise((resolve) => setTimeout(resolve, 1500));
  }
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

async function loadGames() {
  state.games = await api('/api/games');
  renderGames();
}

function renderGames() {
  const grid = $('#games');
  grid.innerHTML = '';
  if (!state.games.length) {
    grid.innerHTML = '<div class="empty">No rulebooks yet. Add a PDF to begin.</div>';
    return;
  }
  for (const game of state.games) {
    const card = document.createElement('div');
    card.className = 'game-card status-' + (game.status || 'ready')
      + (game.id === state.activeGameId ? ' active' : '');
    card.tabIndex = 0;
    card.setAttribute('role', 'button');

    const name = document.createElement('div');
    name.className = 'game-name';
    name.textContent = game.name;
    const meta = document.createElement('div');
    meta.className = 'game-meta';
    meta.textContent = gameMeta(game);

    const remove = document.createElement('button');
    remove.className = 'card-delete';
    remove.type = 'button';
    remove.title = 'Delete rulebook';
    remove.setAttribute('aria-label', 'Delete ' + game.name);
    remove.textContent = '\u2715';
    remove.addEventListener('click', (event) => {
      event.stopPropagation();
      deleteGame(game.id);
    });

    const open = () => openSettings(game.id);
    card.addEventListener('click', open);
    card.addEventListener('keydown', (event) => {
      if (event.key === 'Enter' || event.key === ' ') {
        event.preventDefault();
        open();
      }
    });

    card.append(remove, name, meta);
    grid.appendChild(card);
  }
}

// Close the open rulebook and return to the library.
async function showLibrary() {
  state.activeGameId = null;
  state.activeChatId = null;
  $('#chat-view').hidden = true;
  $('#library-view').hidden = false;
  updateContext(null, null);
  await loadGames();
}

// "Open" a rulebook: leave the library and show its chat interface.
async function selectGame(id) {
  state.activeGameId = id;
  state.activeChatId = null;
  $('#library-view').hidden = true;
  $('#chat-view').hidden = false;
  $('#game-title').textContent = gameName(id);
  await loadChats(id);
}

// ------------------------------------------------------------- preferences
function populateModels(selected) {
  const select = $('#settings-model');
  select.innerHTML = '';
  const models = (state.status && state.status.models) || [];
  for (const model of models) {
    const option = document.createElement('option');
    option.value = model.key;
    option.textContent = model.label;
    if (model.has_draft) option.dataset.hasDraft = '1';
    select.appendChild(option);
  }
  if (selected) select.value = selected;
}

// MTP is only possible on models that ship draft heads.
function updateMtpAvailability() {
  const option = $('#settings-model').selectedOptions[0];
  const hasDraft = Boolean(option && option.dataset.hasDraft);
  const mtp = $('#settings-mtp');
  mtp.disabled = !hasDraft;
  if (!hasDraft) mtp.checked = false;
}

// A system prompt cannot hold figures, so the rulebook only fits there when
// images are turned off.
function updateSystemPromptAvailability() {
  const images = $('#settings-images').checked;
  const system = $('#settings-system');
  system.disabled = images;
  if (images) system.checked = false;
}

// Opening a card shows its preferences. The context is only loaded once the
// user confirms with "Open rulebook".
async function openSettings(id) {
  const game = state.games.find((g) => g.id === id);
  if (!game) return;
  if (!state.status || !state.status.models) await refreshStatus();
  state.settingsGameId = id;
  $('#settings-game').textContent = game.name;
  populateModels(game.model_key);
  $('#settings-mtp').checked = Boolean(game.mtp);
  $('#settings-images').checked = game.images == null ? true : Boolean(game.images);
  $('#settings-system').checked = Boolean(game.rulebook_in_system);
  $('#settings-ctx').value = game.n_ctx && game.n_ctx !== 'auto' ? game.n_ctx : '';
  updateMtpAvailability();
  updateSystemPromptAvailability();
  setSettingsBusy(false);
  $('#settings-status').textContent = '';
  $('#settings-modal').hidden = false;
}

async function confirmSettings() {
  const id = state.settingsGameId;
  if (id == null || settingsBusy) return;
  const model = $('#settings-model').value;
  const mtp = $('#settings-mtp').checked;
  const images = $('#settings-images').checked;
  const inSystem = $('#settings-system').checked && !images;
  const nCtx = $('#settings-ctx').value.trim();
  setSettingsBusy(true);
  let saved;
  try {
    saved = await api('/api/games/' + id + '/open', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        model,
        mtp,
        images,
        rulebook_in_system: inSystem,
        n_ctx: nCtx === '' ? 'auto' : nCtx,
      }),
    });
  } catch (err) {
    logError('Could not open rulebook: ' + err.message);
    toast(err.message);
    setSettingsBusy(false);
    return;
  }
  const game = state.games.find((g) => g.id === id);
  if (game) {
    game.model_key = saved.model;
    game.mtp = saved.mtp ? 1 : 0;
    game.images = saved.images ? 1 : 0;
    game.rulebook_in_system = saved.rulebook_in_system ? 1 : 0;
    game.n_ctx = saved.n_ctx;
  }
  // Do not leave this dialog until the model is loaded and the context is
  // ready. A failure keeps it open (with the error) so settings can be retried.
  const ready = await waitForPrepare(id);
  setSettingsBusy(false);
  if (!ready || state.settingsGameId !== id) return;
  state.settingsGameId = null;
  $('#settings-modal').hidden = true;
  await selectGame(id);
}

// Poll the prepare state until the context is ready (true) or failed (false).
async function waitForPrepare(id) {
  for (;;) {
    let status = null;
    try {
      status = await api('/api/status');
    } catch (_) { /* transient; keep waiting */ }
    if (status) {
      state.status = status;
      renderStatus();
      const prep = status.prepare || {};
      if (prep.game_id === id) {
        if (prep.state === 'ready') return true;
        if (prep.state === 'error') return false;
      }
    }
    await new Promise((resolve) => setTimeout(resolve, 400));
  }
}

// While busy, the dialog is locked (and cannot be dismissed) so the chat never
// opens before the model is loaded.
let settingsBusy = false;
function setSettingsBusy(busy) {
  settingsBusy = busy;
  $('#settings-ok').disabled = busy;
  $('#settings-ok').textContent = busy ? 'Loading…' : 'Open rulebook';
  $('#settings-cancel').disabled = busy;
  $('#settings-model').disabled = busy;
  $('#settings-images').disabled = busy;
  $('#settings-ctx').disabled = busy;
  if (busy) {
    $('#settings-mtp').disabled = true;
    $('#settings-system').disabled = true;
  } else {
    updateMtpAvailability();
    updateSystemPromptAvailability();
  }
}

function cancelSettings() {
  if (settingsBusy) return; // must wait for the model to finish loading
  state.settingsGameId = null;
  $('#settings-modal').hidden = true;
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
    await readNdjson(res, (event) => {
      if (event.type === 'progress') {
        showProgress(event.done / Math.max(event.total, 1), event.message);
      } else if (event.type === 'done') {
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
    await loadGames();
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

async function deleteGame(id) {
  if (id == null) return;
  const game = state.games.find((g) => g.id === id);
  const label = game ? '"' + game.name + '"' : 'this rulebook';
  if (!confirm('Remove ' + label + ' and all of its chats?')) return;
  await api('/api/games/' + id, { method: 'DELETE' });
  if (state.activeGameId === id) {
    await showLibrary();
  } else {
    await loadGames();
  }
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
    $('#chat-title').textContent = 'New chat';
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
      $('#chat-title').textContent = chat.title;
    }
  } catch (err) {
    logError('Failed to refresh chat list: ' + err.message);
  }
}

async function selectChat(id) {
  state.activeChatId = id;
  renderChats();
  const chat = state.chats.find((c) => c.id === id);
  $('#chat-title').textContent = chat ? chat.title : 'New chat';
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
  // a long time, so an empty bubble is not good enough. When thinking is on,
  // show the Reasoning block straight away so it is visible while the model
  // thinks rather than only after the first token.
  const placeholder = isFirstQuestion ? 'Reading the rulebook…' : 'Thinking…';
  // The first question may still be prefilling the rulebook, which isn't
  // reasoning, so only show the Reasoning shell when we know it's warm.
  body.innerHTML = reasoningEnabled() && !isFirstQuestion
    ? pendingReasoningHtml(placeholder)
    : pendingHtml(placeholder);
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
          const expected = reasoningEnabled();
          const split = splitReasoning(answer, expected);
          // The first few tokens are just the opening delimiter, which renders
          // to nothing; keep the Reasoning placeholder until real text lands.
          body.innerHTML = assistantHtml(split)
            || (expected ? pendingReasoningHtml('Thinking…') : '');
          setGenLabel(expected && !split.answer ? 'thinking…' : 'writing…');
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
  $('#back-to-library').addEventListener('click', showLibrary);
  $('#delete-game').addEventListener('click', () => deleteGame(state.activeGameId));
  $('#settings-model').addEventListener('change', updateMtpAvailability);
  $('#settings-images').addEventListener('change', updateSystemPromptAvailability);
  $('#settings-ok').addEventListener('click', confirmSettings);
  $('#settings-cancel').addEventListener('click', cancelSettings);
  $('#settings-modal').addEventListener('click', (event) => {
    if (event.target === $('#settings-modal')) cancelSettings();
  });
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
  document.addEventListener('keydown', (event) => {
    if (event.key === 'Escape' && !$('#settings-modal').hidden) cancelSettings();
  });
  pollStatus();
  loadGames().catch((err) => {
    logError('Failed to load games: ' + err.message);
    toast(err.message);
  });
}

document.addEventListener('DOMContentLoaded', init);
