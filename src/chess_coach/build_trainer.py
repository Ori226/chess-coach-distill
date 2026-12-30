#!/usr/bin/env python3
"""Build a standalone, iPhone-friendly interactive HTML puzzle trainer with Gemini explanations."""

from __future__ import annotations

import json
from pathlib import Path

BASE_DIR = Path.cwd()
PUZZLES_JSON = BASE_DIR / "puzzles.json"
TRAINER_HTML = BASE_DIR / "trainer.html"

HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en" dir="ltr">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<meta name="apple-mobile-web-app-capable" content="yes" />
<meta name="apple-mobile-web-app-status-bar-style" content="black" />
<title>My Chess Blunder Trainer (Stockfish + AI Coach)</title>
<style>
  :root {
    --bg: #161512;
    --panel: #262421;
    --text: #ececec;
    --muted: #a6a39e;
    --accent: #81b64c;
    --gemini: #4285f4;
    --danger: #e05a47;
    --warn: #e6a23c;
    --light-sq: #eeeed2;
    --dark-sq: #769656;
    --sel-sq: #f6f669;
  }
  * { box-sizing: border-box; -webkit-tap-highlight-color: transparent; }
  html, body {
    margin: 0;
    padding: 0;
    background: var(--bg);
    color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    touch-action: manipulation;
  }
  body {
    padding: 16px 12px 32px;
    padding-top: calc(16px + env(safe-area-inset-top, 0px));
  }
  .app {
    max-width: 980px;
    width: 100%;
    margin: 0 auto;
    display: grid;
    grid-template-columns: minmax(280px, 440px) minmax(0, 1fr);
    gap: 18px;
    align-items: start;
  }
  @media (max-width: 900px) {
    .app { grid-template-columns: minmax(0, 1fr); gap: 12px; }
  }
  .board-wrap {
    background: var(--panel);
    padding: 8px;
    border-radius: 12px;
    display: flex;
    justify-content: center;
    min-width: 0;
  }
  .board {
    width: 100%;
    max-width: 460px;
    display: grid;
    grid-template-columns: repeat(8, minmax(0, 1fr));
    grid-template-rows: repeat(8, minmax(0, 1fr));
    aspect-ratio: 1 / 1;
    border: 2px solid #3c3a37;
    user-select: none;
    direction: ltr;
  }
  .sq {
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: clamp(26px, 9.2vw, 44px);
    cursor: pointer;
    position: relative;
    line-height: 1;
  }
  .sq.light { background: var(--light-sq); }
  .sq.dark { background: var(--dark-sq); }
  .sq.selected { background: var(--sel-sq) !important; }
  .sq.hint { box-shadow: inset 0 0 0 4px var(--warn); }
  .piece-w { color: #ffffff; text-shadow: 0 1px 2px #000, 0 0 2px #000; }
  .piece-b { color: #1a1a1a; text-shadow: 0 0 1px rgba(255,255,255,0.35); }
  .coord {
    position: absolute;
    font-size: 10px;
    font-weight: 700;
    opacity: 0.7;
    pointer-events: none;
    color: #222;
  }
  .coord-file { bottom: 1px; right: 3px; }
  .coord-rank { top: 1px; left: 3px; }
  .panel {
    background: var(--panel);
    padding: 16px;
    border-radius: 12px;
    display: flex;
    flex-direction: column;
    gap: 12px;
    min-width: 0;
  }
  h1 { margin: 0; font-size: 1.2rem; }
  .stats-row {
    display: flex;
    gap: 8px;
    flex-wrap: wrap;
    font-size: 0.88rem;
    color: var(--muted);
    align-items: center;
  }
  .badge {
    background: #33312e;
    padding: 5px 10px;
    border-radius: 6px;
    color: var(--text);
  }
  .turn-banner {
    font-size: 1rem;
    font-weight: 700;
    padding: 10px 12px;
    border-radius: 8px;
    background: #33312e;
  }
  .feedback, .pv-box, .gemini-box {
    padding: 12px;
    border-radius: 8px;
    font-size: 0.94rem;
    line-height: 1.55;
    display: none;
  }
  .feedback.ok { display: block; background: rgba(129, 182, 76, 0.2); border: 1px solid var(--accent); }
  .feedback.err { display: block; background: rgba(224, 90, 71, 0.2); border: 1px solid var(--danger); }
  .feedback.info { display: block; background: rgba(230, 162, 60, 0.18); border: 1px solid var(--warn); }
  .pv-box { display: block; background: #1e1c19; border: 1px solid #3c3a37; font-size: 0.88rem; }
  .pv-box.hidden { display: none; }
  .pv-line { direction: ltr; display: inline-block; font-family: ui-monospace, monospace; color: #dcdcdc; }
  .gemini-box { display: block; background: rgba(66, 133, 244, 0.14); border: 1px solid var(--gemini); }
  .gemini-box.hidden { display: none; }
  .chat-log { display: flex; flex-direction: column; gap: 8px; margin-top: 8px; max-height: 260px; overflow-y: auto; }
  .chat-msg { padding: 8px 10px; border-radius: 8px; font-size: 0.9rem; line-height: 1.45; }
  .chat-msg.user { background: #33312e; align-self: flex-start; border: 1px solid #4d4a45; }
  .chat-msg.model { background: rgba(66, 133, 244, 0.18); align-self: stretch; }
  .chat-input-row { display: flex; gap: 6px; margin-top: 10px; }
  .chat-input-row input { direction: rtl; flex: 1; }
  .quick-chips { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 8px; }
  .chip-btn { background: #2d2b28; border: 1px solid #4d4a45; color: var(--text); border-radius: 999px; padding: 5px 10px; font-size: 0.8rem; cursor: pointer; }
  .chip-btn:hover { border-color: var(--gemini); }
  .controls {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(105px, 1fr));
    gap: 8px;
  }
  button, select, input {
    background: #3a3733;
    color: var(--text);
    border: 1px solid #4d4a45;
    padding: 11px 12px;
    border-radius: 8px;
    cursor: pointer;
    font-size: 0.95rem;
    min-height: 44px;
    min-width: 0;
    max-width: 100%;
  }
  input { cursor: text; width: 100%; direction: ltr; }
  button:active { transform: scale(0.98); }
  button.primary { background: var(--accent); color: #111; font-weight: 700; border: none; }
  button.gemini-btn { background: var(--gemini); color: #fff; font-weight: 700; border: none; }
  details.settings {
    background: #1e1c19;
    padding: 10px 12px;
    border-radius: 8px;
    border: 1px solid #3c3a37;
    font-size: 0.9rem;
  }
  details.settings summary { cursor: pointer; font-weight: 600; color: var(--muted); }
  .settings-body { display: flex; flex-direction: column; gap: 8px; margin-top: 10px; }
  a { color: #8ab4f8; text-decoration: none; }
</style>
</head>
<body>
<div class="app">
  <div class="board-wrap">
    <div id="board" class="board"></div>
  </div>
  <div class="panel">
    <h1>My Chess Blunder Trainer (Stockfish + AI Coach)</h1>
    <div class="stats-row">
      <span class="badge" id="scoreBadge">Solved: 0 / 0</span>
      <span class="badge" id="streakBadge">Streak: 0</span>
      <span class="badge" id="datasetBadge" style="display:none">Collected: 0</span>
    </div>
    <div class="stats-row">
      <select id="resultFilter" style="flex:1">
        <option value="loss" selected>Games I lost</option>
        <option value="all">All results</option>
        <option value="win">Games I won</option>
        <option value="draw">Draws</option>
      </select>
      <select id="phaseFilter" style="flex:1">
        <option value="all">All game phases</option>
        <option value="opening">Opening</option>
        <option value="middlegame">Middlegame</option>
        <option value="endgame">Endgame</option>
      </select>
    </div>

    <div class="turn-banner" id="turnBanner">Loading...</div>
    <div class="stats-row" id="metaRow"></div>
    <div class="feedback" id="feedback"></div>
    <div class="pv-box hidden" id="pvBox"></div>
    <div class="gemini-box hidden" id="geminiBox">
      <div id="geminiStatic"></div>
      <div class="chat-log" id="geminiChatLog"></div>
      <div class="quick-chips" id="quickChips">
        <button type="button" class="chip-btn" data-q="Explain simply why the move I played was bad, and what the idea behind Stockfish's best move is.">Why was my move bad?</button>
        <button type="button" class="chip-btn" data-q="Explain the idea behind Stockfish's best move and continuation.">Explain best move</button>
        <button type="button" class="chip-btn" data-q="What is the main tactical threat in this position?">Main threat?</button>
      </div>
      <div class="chat-input-row" id="geminiChatRow">
        <input id="geminiChatInput" type="text" placeholder="Ask the coach about this position (e.g., What if Nf6?)" />
        <button id="geminiSendBtn" class="gemini-btn" style="min-width:72px;">Send</button>
      </div>
    </div>

    <div class="controls">
      <button id="prevBtn">Prev</button>
      <button id="nextBtn" class="primary">Next</button>
      <button id="hintBtn">Hint</button>
      <button id="showBtn">Solution</button>
      <button id="resetBtn">Reset</button>
      <button id="geminiBtn" class="gemini-btn">Explain with AI ✨</button>
    </div>

    <details class="settings" id="geminiSettings">
      <summary>AI Settings (Default: Local Offline Coach + Board Tools)</summary>
      <div class="settings-body">
        <div class="stats-row">
          <select id="providerSelect" style="flex:1">
            <option value="local_server" selected>Local Offline Coach (Qwen3.5-2B + Board Tools)</option>
            <option value="openrouter_server">DeepSeek (via Server + Collect Examples)</option>
            <option value="gemini_server">Gemini (via Server + Collect Examples)</option>
            <option value="ollama">Local Ollama (qwen3.5)</option>
            <option value="gemini">Gemini API (Manual Key)</option>
          </select>
          <select id="modelSelect" style="flex:1">
            <option value="deepseek/deepseek-v4.1-flash-1214" selected>deepseek-v4.1-flash (Fast &amp; Low Cost)</option>
            <option value="deepseek/deepseek-chat-v3-0324">deepseek-chat-v3-0324 (MIT)</option>
            <option value="gemini-3.5-flash-lite">gemini-3.5-flash-lite</option>
            <option value="qwen3.5:9b">qwen3.5:9b (Fast Local)</option>
          </select>
        </div>
        <input id="ollamaUrlInput" type="text" placeholder="Ollama URL (default: http://127.0.0.1:11434)" />
        <input id="apiKeyInput" type="password" placeholder="Gemini API Key (only needed in Manual Key mode)" />
        <button id="saveKeyBtn">Save Settings</button>
        <span style="color: var(--muted); font-size: 0.82rem;">
          In server mode, API keys are read from your local .env and examples are saved to dataset/collected_examples.jsonl.
        </span>
      </div>
    </details>

    <div class="stats-row" id="gameLinkRow"></div>
  </div>
</div>

<script>
const DATA = __PUZZLES_DATA__;
const STORAGE_KEY = "chess_trainer_state_v5";
const UNICODE = {
  K: "♔", Q: "♕", R: "♖", B: "♗", N: "♘", P: "♙",
  k: "♚", q: "♛", r: "♜", b: "♝", n: "♞", p: "♟"
};
const PHASE_EN = { opening: "Opening", middlegame: "Middlegame", endgame: "Endgame" };
const RESULT_EN = { win: "Win", loss: "Loss", draw: "Draw", unknown: "Unknown" };

let state = loadState();
let filtered = [];
let currentIdx = 0;
let selectedSq = null;
let hintSq = null;
let grid = [];

function loadState() {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (raw) {
      const parsed = JSON.parse(raw);
      return {
        solved: new Set(parsed.solved || []),
        streak: parsed.streak || 0,
        provider: parsed.provider || "local_server",
        ollamaUrl: parsed.ollamaUrl || "http://127.0.0.1:11434",
        apiKey: parsed.apiKey || "",
        model: parsed.model || "deepseek/deepseek-v4.1-flash-1214",
        chats: parsed.chats || {}
      };
    }
  } catch {}
  return {
    solved: new Set(),
    streak: 0,
    provider: "local_server",
    ollamaUrl: "http://127.0.0.1:11434",
    apiKey: "",
    model: "deepseek/deepseek-v4.1-flash-1214",
    chats: {}
  };
}

function saveState() {
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify({
      solved: [...state.solved],
      streak: state.streak,
      provider: state.provider,
      ollamaUrl: state.ollamaUrl,
      apiKey: state.apiKey,
      model: state.model,
      chats: state.chats
    }));
  } catch {}
}

document.getElementById("providerSelect").value = state.provider;
document.getElementById("ollamaUrlInput").value = state.ollamaUrl;
document.getElementById("apiKeyInput").value = state.apiKey;
document.getElementById("modelSelect").value = state.model;

function parseFen(fen) {
  return fen.split(" ")[0].split("/").map(row => {
    const arr = [];
    for (const ch of row) {
      if (/\d/.test(ch)) {
        for (let i = 0; i < Number(ch); i++) arr.push(null);
      } else {
        arr.push(ch);
      }
    }
    return arr;
  });
}

function sqName(r, c) {
  return "abcdefgh"[c] + (8 - r);
}

function setFeedback(type, html) {
  const fb = document.getElementById("feedback");
  fb.className = "feedback " + type;
  fb.innerHTML = html;
}

function showPvBox(p) {
  const box = document.getElementById("pvBox");
  const lines = [];
  if (p.best_pv_san) {
    lines.push(`<div><b>Best line (Stockfish):</b> <span class="pv-line">${escapeHtml(p.best_pv_san)}</span></div>`);
  }
  if (p.refutation_pv_san) {
    lines.push(`<div><b>Refutation after ${escapeHtml(p.played_san)}:</b> <span class="pv-line">${escapeHtml(p.refutation_pv_san)}</span></div>`);
  }
  if (lines.length) {
    box.innerHTML = lines.join("");
    box.classList.remove("hidden");
  }
}

function escapeHtml(str) {
  return str.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/\n/g, "<br>");
}

function renderGeminiCache(p, forceShow = false) {
  const gBox = document.getElementById("geminiBox");
  const gStatic = document.getElementById("geminiStatic");
  const chatLog = document.getElementById("geminiChatLog");
  const chat = state.chats[p.id] || [];
  const baseText = p.explanation || "";

  if (!forceShow && !baseText && chat.length === 0) {
    gBox.classList.add("hidden");
    return;
  }

  gStatic.innerHTML = baseText ? `<b>Explanation:</b><br>${escapeHtml(baseText)}` : "";
  const aiLabel = state.provider === "local_server" ? "AI Coach" : (state.provider === "ollama" ? state.model : (state.provider === "openrouter_server" ? "DeepSeek" : "Gemini"));
  chatLog.innerHTML = chat.map(m =>
    `<div class="chat-msg ${m.role === "user" ? "user" : "model"}"><b>${m.role === "user" ? "You" : aiLabel}:</b> ${escapeHtml(m.text)}</div>`
  ).join("");
  gBox.classList.remove("hidden");
  chatLog.scrollTop = chatLog.scrollHeight;
}

function clearFeedback() {
  const fb = document.getElementById("feedback");
  fb.className = "feedback";
  fb.innerHTML = "";
  document.getElementById("pvBox").classList.add("hidden");
}

function render() {
  if (!filtered.length) {
    document.getElementById("scoreBadge").textContent = "Solved: 0 / 0";
    document.getElementById("turnBanner").textContent = "No blunder puzzles found in puzzles.json.";
    document.getElementById("metaRow").innerHTML = "";
    document.getElementById("board").innerHTML = "";
    return;
  }
  const p = filtered[currentIdx];
  if (!p) return;
  const flip = p.turn === "black";

  const solvedInFilter = filtered.filter(x => state.solved.has(x.id)).length;
  document.getElementById("scoreBadge").textContent = `Solved: ${solvedInFilter} / ${filtered.length}`;
  document.getElementById("streakBadge").textContent = `Streak: ${state.streak}`;
  document.getElementById("turnBanner").textContent =
    `Puzzle ${currentIdx + 1} of ${filtered.length} — ${p.turn === "white" ? "White" : "Black"} to move (move ${p.move_number})`;
  document.getElementById("metaRow").innerHTML = `
    <span class="badge">Result: ${escapeHtml(RESULT_EN[p.game_result] || p.game_result || "unknown")}</span>
    <span class="badge">Phase: ${escapeHtml(PHASE_EN[p.phase] || p.phase || "unknown")}</span>
    <span class="badge">Opponent: ${escapeHtml(p.opponent || "Unknown")}</span>
    <span class="badge">ECO: ${escapeHtml(p.eco || "?")}</span>
  `;
  const safeUrl = (p.url && /^https?:\/\//i.test(p.url)) ? p.url : "";
  document.getElementById("gameLinkRow").innerHTML = safeUrl
    ? `<a href="${escapeHtml(safeUrl)}" target="_blank" rel="noopener">Open original game ↗</a>`
    : "";

  const boardEl = document.getElementById("board");
  boardEl.innerHTML = "";

  for (let vr = 0; vr < 8; vr++) {
    for (let vc = 0; vc < 8; vc++) {
      const r = flip ? 7 - vr : vr;
      const c = flip ? 7 - vc : vc;
      const name = sqName(r, c);
      const isLight = (r + c) % 2 === 0;
      const sq = document.createElement("div");
      sq.className = "sq " + (isLight ? "light" : "dark");
      if (selectedSq === name) sq.classList.add("selected");
      if (hintSq === name) sq.classList.add("hint");

      const piece = grid[r][c];
      if (piece) {
        const span = document.createElement("span");
        span.textContent = UNICODE[piece];
        span.className = piece === piece.toUpperCase() ? "piece-w" : "piece-b";
        sq.appendChild(span);
      }

      if (vr === 7) {
        const cf = document.createElement("span");
        cf.className = "coord coord-file";
        cf.textContent = "abcdefgh"[c];
        sq.appendChild(cf);
      }
      if (vc === 0) {
        const cr = document.createElement("span");
        cr.className = "coord coord-rank";
        cr.textContent = 8 - r;
        sq.appendChild(cr);
      }

      sq.addEventListener("click", () => onSquareClick(r, c, name));
      boardEl.appendChild(sq);
    }
  }
}

function onSquareClick(r, c, name) {
  const p = filtered[currentIdx];
  const piece = grid[r][c];
  const isUserPiece = piece && (p.turn === "white" ? piece === piece.toUpperCase() : piece === piece.toLowerCase());

  if (!selectedSq) {
    if (isUserPiece) { selectedSq = name; render(); }
    return;
  }
  if (selectedSq === name) { selectedSq = null; render(); return; }
  if (isUserPiece) { selectedSq = name; render(); return; }

  const attemptUci = selectedSq + name;
  const bestBase = p.best_uci.slice(0, 4);
  const playedBase = p.played_uci.slice(0, 4);

  if (attemptUci === bestBase) {
    const fr = 8 - Number(selectedSq[1]);
    const fc = "abcdefgh".indexOf(selectedSq[0]);
    grid[r][c] = grid[fr][fc];
    grid[fr][fc] = null;
    selectedSq = null;
    hintSq = null;
    if (!state.solved.has(p.id)) {
      state.solved.add(p.id);
      state.streak += 1;
      saveState();
    }
    setFeedback("ok", `Correct! The best move is <b>${escapeHtml(p.best_san)}</b>.<br>In the game you played <b>${escapeHtml(p.played_san)}</b> (a loss of ${(p.cp_loss/100).toFixed(1)} pawns).`);
    showPvBox(p);
    renderGeminiCache(p);
    render();
  } else if (attemptUci === playedBase) {
    state.streak = 0;
    saveState();
    selectedSq = null;
    setFeedback("err", `That is the exact blunder you played in the game (<b>${escapeHtml(p.played_san)}</b>, losing ${(p.cp_loss/100).toFixed(1)} pawns). Try another move!`);
    showPvBox(p);
    renderGeminiCache(p);
    render();
  } else {
    state.streak = 0;
    saveState();
    selectedSq = null;
    setFeedback("err", `Not the best move (${escapeHtml(attemptUci)}). Try again or click "Hint".`);
    render();
  }
}

function loadPuzzle(idx) {
  currentIdx = Math.max(0, Math.min(idx, filtered.length - 1));
  const p = filtered[currentIdx];
  grid = parseFen(p.fen);
  selectedSq = null;
  hintSq = null;
  clearFeedback();
  document.getElementById("geminiBox").classList.add("hidden");
  render();
}

function applyFilters() {
  const phaseVal = document.getElementById("phaseFilter").value;
  const resVal = document.getElementById("resultFilter").value;
  filtered = DATA.puzzles.filter(p =>
    (phaseVal === "all" || p.phase === phaseVal) &&
    (resVal === "all" || p.game_result === resVal)
  );
  if (filtered.length === 0) {
    filtered = [...DATA.puzzles];
    document.getElementById("phaseFilter").value = "all";
    document.getElementById("resultFilter").value = "all";
  }
  loadPuzzle(0);
}

async function refreshDatasetBadge() {
  if (location.protocol !== "http:" && location.protocol !== "https:") return;
  try {
    const r = await fetch("/api/dataset/stats");
    if (!r.ok) return;
    const d = await r.json();
    const b = document.getElementById("datasetBadge");
    b.textContent = `Collected: ${d.collected_examples}`;
    b.style.display = "inline-block";
  } catch {}
}

async function askGemini(customQuestion = null) {
  const p = filtered[currentIdx];
  renderGeminiCache(p, true);
  const chatLog = document.getElementById("geminiChatLog");

  if (state.provider === "gemini" && !state.apiKey) {
    document.getElementById("geminiSettings").open = true;
    chatLog.innerHTML += `<div class="chat-msg model">To use a manual key, paste your API key in Settings below and click 'Save Settings'.</div>`;
    return;
  }

  const userText = (customQuestion || "Explain simply why the move I played was bad, and what the idea behind Stockfish's best move is.").trim();
  if (!userText) return;

  if (!state.chats[p.id]) state.chats[p.id] = [];
  state.chats[p.id].push({ role: "user", text: userText });
  renderGeminiCache(p, true);

  const loadingEl = document.createElement("div");
  loadingEl.className = "chat-msg model";
  loadingEl.textContent = `${state.provider === "local_server" ? "Local Coach (Offline)" : (state.provider === "ollama" ? state.model : (state.provider === "openrouter_server" ? "DeepSeek" : "Gemini"))} is thinking...`;
  chatLog.appendChild(loadingEl);
  chatLog.scrollTop = chatLog.scrollHeight;

  const systemText = [
    "You are a chess coach explaining clearly and concisely in English (2-3 sentences).",
    "Strict rules:",
    "1. Rely ONLY on the exact Stockfish and move facts below.",
    "2. Do NOT invent positional claims unless explicitly shown in the move annotations or tool output.",
    `- Side to move: ${p.turn} (move ${p.move_number}, phase: ${p.phase})`,
    `- Position (FEN): ${p.fen}`,
    `- Played move (blunder): ${p.played_san} — lost ${(p.cp_loss/100).toFixed(1)} pawns`,
    `- Stockfish refutation line: ${p.refutation_pv_san || "N/A"}`,
    `- Stockfish best move: ${p.best_san}`,
    `- Stockfish best continuation: ${p.best_pv_san || p.best_san}`
  ].join("\n");

  try {
    let reply = "";
    if (state.provider === "local_server") {
      const messages = state.chats[p.id].map(m => ({
        role: m.role === "user" ? "user" : "assistant",
        content: m.text
      }));
      const resp = await fetch("/api/local/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          system: systemText,
          messages,
          puzzle_meta: {
            id: p.id,
            fen: p.fen,
            turn: p.turn,
            move_number: p.move_number,
            phase: p.phase,
            played_san: p.played_san,
            best_san: p.best_san,
            best_pv_san: p.best_pv_san,
            refutation_pv_san: p.refutation_pv_san,
            cp_loss: p.cp_loss
          }
        })
      });
      const json = await resp.json();
      if (!resp.ok) throw new Error(json.error || `HTTP ${resp.status}`);
      reply = json.reply || "No reply returned.";
    } else if (state.provider === "ollama") {
      const messages = [
        { role: "system", content: systemText },
        ...state.chats[p.id].map(m => ({ role: m.role === "user" ? "user" : "assistant", content: m.text }))
      ];
      const isHttp = location.protocol === "http:" || location.protocol === "https:";
      const endpoint = isHttp ? "/api/ollama/chat" : `${state.ollamaUrl.replace(/\/$/, "")}/api/chat`;
      const resp = await fetch(endpoint, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ model: state.model, messages, stream: false, think: false, keep_alive: "30m" })
      });
      const json = await resp.json();
      if (!resp.ok) throw new Error(json.error || `HTTP ${resp.status}`);
      reply = (json.message?.content || "No response received.").trim();
    } else if (state.provider === "openrouter_server") {
      const messages = state.chats[p.id].map(m => ({
        role: m.role === "user" ? "user" : "assistant",
        content: m.text
      }));
      const resp = await fetch("/api/openrouter/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          model: state.model,
          system: systemText,
          messages,
          puzzle_meta: {
            id: p.id,
            fen: p.fen,
            turn: p.turn,
            move_number: p.move_number,
            phase: p.phase,
            played_san: p.played_san,
            best_san: p.best_san,
            best_pv_san: p.best_pv_san,
            refutation_pv_san: p.refutation_pv_san,
            cp_loss: p.cp_loss
          }
        })
      });
      const json = await resp.json();
      if (!resp.ok) throw new Error(json.error || `HTTP ${resp.status}`);
      reply = json.reply || "No response received.";
      refreshDatasetBadge();
    } else if (state.provider === "gemini_server") {
      const contents = state.chats[p.id].map(m => ({
        role: m.role === "user" ? "user" : "model",
        parts: [{ text: m.text }]
      }));
      const resp = await fetch("/api/gemini/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          model: state.model,
          system: systemText,
          contents,
          puzzle_meta: {
            id: p.id,
            fen: p.fen,
            turn: p.turn,
            move_number: p.move_number,
            phase: p.phase,
            played_san: p.played_san,
            best_san: p.best_san,
            best_pv_san: p.best_pv_san,
            refutation_pv_san: p.refutation_pv_san,
            cp_loss: p.cp_loss
          }
        })
      });
      const json = await resp.json();
      if (!resp.ok) throw new Error(json.error || `HTTP ${resp.status}`);
      reply = json.reply || "No response received.";
      refreshDatasetBadge();
    } else {
      const contents = state.chats[p.id].map(m => ({
        role: m.role === "user" ? "user" : "model",
        parts: [{ text: m.text }]
      }));
      const url = `https://generativelanguage.googleapis.com/v1beta/models/${encodeURIComponent(state.model)}:generateContent?key=${encodeURIComponent(state.apiKey)}`;
      const resp = await fetch(url, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          systemInstruction: { parts: [{ text: systemText }] },
          contents
        })
      });
      const json = await resp.json();
      if (!resp.ok) throw new Error(json.error?.message || `HTTP ${resp.status}`);
      reply = (json.candidates?.[0]?.content?.parts?.[0]?.text || "No response received.").trim();
    }
    state.chats[p.id].push({ role: "model", text: reply });
    saveState();
    renderGeminiCache(p, true);
  } catch (err) {
    state.chats[p.id].pop();
    loadingEl.textContent = `Error (${state.provider}): ${err.message}`;
  }
}

document.getElementById("prevBtn").addEventListener("click", () => loadPuzzle(currentIdx - 1));
document.getElementById("nextBtn").addEventListener("click", () => loadPuzzle((currentIdx + 1) % filtered.length));
document.getElementById("resetBtn").addEventListener("click", () => loadPuzzle(currentIdx));
document.getElementById("hintBtn").addEventListener("click", () => {
  const p = filtered[currentIdx];
  hintSq = p.best_uci.slice(0, 2);
  setFeedback("info", `Hint: Move the piece on <b>${escapeHtml(hintSq)}</b>.`);
  render();
});
document.getElementById("showBtn").addEventListener("click", () => {
  const p = filtered[currentIdx];
  state.streak = 0;
  saveState();
  hintSq = p.best_uci.slice(0, 2);
  setFeedback("info", `Solution: <b>${escapeHtml(p.best_san)}</b> (${escapeHtml(p.best_uci)}).<br>In the game you played <b>${escapeHtml(p.played_san)}</b> (a loss of ${(p.cp_loss/100).toFixed(1)} pawns).`);
  showPvBox(p);
  renderGeminiCache(p);
  render();
});
document.getElementById("geminiBtn").addEventListener("click", () => askGemini());
document.querySelectorAll("#quickChips .chip-btn").forEach(btn => {
  btn.addEventListener("click", () => askGemini(btn.getAttribute("data-q")));
});
document.getElementById("geminiSendBtn").addEventListener("click", () => {
  const inp = document.getElementById("geminiChatInput");
  const q = inp.value.trim();
  if (!q) return;
  inp.value = "";
  askGemini(q);
});
document.getElementById("geminiChatInput").addEventListener("keydown", (e) => {
  if (e.key === "Enter") {
    e.preventDefault();
    document.getElementById("geminiSendBtn").click();
  }
});
document.getElementById("saveKeyBtn").addEventListener("click", () => {
  state.provider = document.getElementById("providerSelect").value;
  state.ollamaUrl = document.getElementById("ollamaUrlInput").value.trim() || "http://127.0.0.1:11434";
  state.apiKey = document.getElementById("apiKeyInput").value.trim();
  state.model = document.getElementById("modelSelect").value;
  saveState();
  document.getElementById("geminiSettings").open = false;
  askGemini();
});
document.getElementById("phaseFilter").addEventListener("change", applyFilters);
document.getElementById("resultFilter").addEventListener("change", applyFilters);

applyFilters();
refreshDatasetBadge();
</script>
</body>
</html>
"""


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Build standalone trainer.html from puzzles.json.")
    parser.add_argument("--puzzles", type=Path, default=PUZZLES_JSON, help="Path to puzzles.json")
    parser.add_argument("--out", type=Path, default=TRAINER_HTML, help="Output HTML file path")
    args = parser.parse_args()

    if not args.puzzles.exists():
        raise SystemExit(
            f"Error: Puzzle file not found: {args.puzzles}\n"
            "Run `chess-coach-analyze --pgn path/to/games.pgn` first (or use `--puzzles examples/demo_puzzles.json`)."
        )
    data = json.loads(args.puzzles.read_text(encoding="utf-8"))
    html = HTML_TEMPLATE.replace("__PUZZLES_DATA__", json.dumps(data, ensure_ascii=False))
    args.out.write_text(html, encoding="utf-8")
    print(f"Built {args.out} with {len(data.get('puzzles', []))} puzzles.")


if __name__ == "__main__":
    main()
