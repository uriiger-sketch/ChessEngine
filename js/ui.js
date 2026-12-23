'use strict';
// UI controller — ES module, runs on main thread

import {
  initState, makeMove, getLegalMoves, getGameStatus,
  isInCheck, PIECE_GLYPHS, opposite, positionKey
} from './chess.js';
import { loadModel, isReady as nnIsReady, lastError as nnError } from './neural.js';
import { searchBestMove, searchNetworkMove, createAnalysis, analyseStep, resetEngine, zobristOf, staticEvalOf } from './engine.js';
import { APP_VERSION } from './version.js';
import { loadBook, bookMove, openingName, inBook } from './book.js';
import {
  toSAN, reviewMove, explainReply, describeMove, walkLine, uciToMoves,
  unsafeMoves, inspectPiece
} from './explain.js';
import { runReview } from './review.js';

// ── State ──────────────────────────────────────────────────────────────────
let gameState     = null;
let humanSide     = 'white';
let aiSide        = 'black';
let legalMoves    = [];
let selectedSq    = null;
let selectedLegal = [];
let thinkTimeMs   = 5000;   // set from the slider: 1–15 whole seconds
// 'engine': the full engine. 'network': the trained network on its own,
// choosing by its own prediction with no look-ahead (see searchNetworkMove).
let opponent      = 'engine';
// How far the network-only opponent looks ahead, in moves (its move and your
// reply each). Measured: at 3 moves it starts winning games against the full
// engine at 0.1s; at 1 move it never does.
let lookMoves     = 3;
let openingLabel  = '';     // last named opening reached in this game
let gameOver      = false;
let sideToMove    = 'white';
let aiThinking    = false;
let boardFlipped  = false; // true when playing as Black (board rotated 180°)
let posCounts     = new Map(); // position key → occurrences, for threefold repetition
let gameId        = 0;         // bumped per game so stale search results are ignored

// Zobrist keys of every position played, as [lo, hi, lo, hi, …]. The engine
// needs these to see that a line would repeat a position from earlier in the
// real game, not just within its own search.
let zobristKeys   = [];

// Score the engine reported for its own move, in centipawns from its point of
// view. A searched score is a far better reading than a static one, so the
// evaluation bar prefers it while it is current.
let searchedEval  = null;

// ── Modes ──────────────────────────────────────────────────────────────────
//   play   just the game
//   learn  a coach: every move is graded and explained, with the reasons
//          drawn on the board and the lines replayable step by step; plus
//          Back, to return to the start of your last turn and play again
//   help   Back as well, plus the engine's three best moves on your turn
//
// Modes can be switched at any point in a game; nothing restarts. Back is
// limited to once per move — after using it you must play before using it
// again — so it is a way to try an alternative, not to rewind the game.
const MODES = ['play', 'learn', 'help'];
const MODE_CAPTIONS = {
  play:  'Just you and the engine.',
  learn: 'Every move explained. Tap a reason to see it on the board.',
  help:  'Your three best moves, refined for your first minute until you move.',
};
let mode          = loadMode();
let backUsed      = false;
let history       = [];   // snapshot taken before each move

// ── Help mode state ────────────────────────────────────────────────────────
// Suggestions come from a continuous analysis in the second worker (see
// js/worker.js). It deepens for as long as it is your turn, keeps everything
// it has learned from move to move, and during the engine's turn ponders the
// position after the reply it expects — so when that reply comes, the
// suggestion is usually already deep. The old approach ran a fresh timed
// search each turn and threw the worker away whenever you moved early.
const HINT_COUNT   = 3;
let hints          = [];      // [{move, score, mateIn}] best first
let hintDepth      = 0;
let hintsPending   = false;   // true until the first usable depth arrives
let hintsLive      = false;   // true while the analysis is still deepening
let hintReqId      = 0;
let hintSource     = null;    // 'worker' or 'main': who is answering the current request
let hintWatchdog   = null;
let mainJob        = null;    // on-page analysis, when the worker cannot be used
// null = not heard from yet, true = matching build, false = unusable.
let hintWorkerOk   = null;
// If no suggestion has arrived by then, the page analyses on its own thread.
// Generous, because a worker's first load can be slow on a poor connection.
const HINT_WATCHDOG_MS = 4000;
// How long the suggestions keep refining on the player's turn, from the moment
// the turn starts, unless they move sooner. The panel counts it down.
const HINT_TURN_MS = 60000;
// How much worse than equal a draw counts for the player in Help mode's
// analysis (see "Contempt" in js/engine.js). Off: it was measured (test/
// timeodds.js --contempt) after the mop-up endgame fix and showed no benefit —
// the repetition draws it was meant to prevent came from won endgames the
// engine could not finish, and the mop-up term fixed those directly.
const HELP_CONTEMPT_CP = 0;
let hintTurnStart  = 0;
let hintTicker     = null;
let hintsDrawn     = 0;       // how many of `hints` have arrows on the board

// ── Learn mode state ───────────────────────────────────────────────────────
// `coach` holds what is known about the last exchange of moves: the review of
// the player's move (grade, reasons, the stronger move) and the explanation of
// the engine's reply. `coach.view` is what the board is being asked to show:
// one section's line at one step, optionally with one reason's marks. When
// that position is not the one in the game, the board is in replay — it draws
// the line's position instead, and a tap on it returns to the game.
let coach          = null;
let reviewReqId    = 0;
let inspect        = null;    // an enemy piece being looked at: {text, arrows, squares}
let coachCollapsed = false;
let lastAIInfo     = null;    // search info for the engine move being applied
const REVIEW_MS    = 1600;    // thinking time for a review that was not prepared
const WEAK_GRADES  = ['inaccuracy', 'mistake', 'blunder'];

// ── DOM References ─────────────────────────────────────────────────────────
const boardEl      = document.getElementById('board');
const hintLayer    = document.getElementById('hint-layer');
const hintPanel    = document.getElementById('hint-panel');
const statusEl     = document.getElementById('status');
const capturedEl   = document.getElementById('captured-wrap');
const promoModal   = document.getElementById('promo-modal');
const promoChoices = document.getElementById('promo-choices');
const thinkingEl   = document.getElementById('thinking-overlay');
const newGameBtn   = document.getElementById('new-game-btn');
const backBtn      = document.getElementById('back-btn');
const modeSwitch   = document.getElementById('mode-switch');
const modeCaption  = document.getElementById('mode-caption');
const evalFillEl   = document.getElementById('eval-white-fill');
const evalTextEl   = document.getElementById('eval-text');
const confirmModal = document.getElementById('confirm-modal');
const confirmTitle = document.getElementById('confirm-title');
const confirmSub   = document.getElementById('confirm-sub');
const confirmYes   = document.getElementById('confirm-yes');
const confirmNo    = document.getElementById('confirm-no');
const coachEl      = document.getElementById('coach');
const coachLayer   = document.getElementById('coach-layer');
const coachGrade   = document.getElementById('coach-grade');
const coachText    = document.getElementById('coach-text');
const coachTabs    = document.getElementById('coach-tabs');
const coachItems   = document.getElementById('coach-items');
const coachTip     = document.getElementById('coach-tip');
const coachFold    = document.getElementById('coach-fold');
const stepperEl    = document.getElementById('coach-stepper');
const stepLabel    = document.getElementById('step-label');
const stepLive     = document.getElementById('step-live');
const previewTag   = document.getElementById('preview-tag');

// ── Search Workers ─────────────────────────────────────────────────────────
// The engine runs in a Web Worker so a multi-second search never freezes the
// board or the spinner. If module workers are unavailable the engine still
// runs on the main thread — correct, just less smooth.
//
// Help mode gets a second worker of its own, running a continuous analysis.
// Sharing one would queue the engine's reply behind it; with two, the
// analysis can even keep working (pondering) while the engine thinks.
let worker      = null;
let workerReqId = 0;
const pendingSearches = new Map();

// The version in the URL keeps any cache from handing this page a worker from
// another release; the 'hello' check catches whatever gets through anyway.
function makeWorker(role) {
  return new Worker(new URL(`./worker.js?v=${APP_VERSION}&role=${role}`, import.meta.url),
                    { type: 'module' });
}

try {
  worker = makeWorker('engine');
  worker.onmessage = (e) => {
    const msg = e.data;
    if (msg.type === 'hello' && msg.version !== APP_VERSION) {
      console.warn(`[chessnn] engine worker is v${msg.version}, page is v${APP_VERSION}`);
    }
    if (msg.type === 'result') {
      const resolve = pendingSearches.get(msg.id);
      if (resolve) { pendingSearches.delete(msg.id); resolve(msg); }
    }
  };
  worker.onerror = () => { worker = null; };   // fall back to main thread
} catch (_) {
  worker = null;
}

let hintWorker = null;
function getHintWorker() {
  if (hintWorkerOk === false || !worker) return null;
  if (hintWorker) return hintWorker;
  try {
    hintWorker = makeWorker('hints');
    hintWorker.onmessage = (e) => {
      const msg = e.data;
      if (msg.type === 'hello') {
        if (msg.version === APP_VERSION) { hintWorkerOk = true; return; }
        console.warn(`[chessnn] hint worker is v${msg.version}, page is v${APP_VERSION} — analysing on the page instead`);
        abandonHintWorker();
      } else if (msg.type === 'analysis') {
        receiveAnalysis(msg, 'worker');
      } else if (msg.type === 'review') {
        receiveReview(msg);
      } else if (msg.type === 'review-error') {
        console.warn('[chessnn] review failed in the worker:', msg.message);
        if (coach && coach.id === msg.id && coach.pending) reviewOnPage(coach);
      } else if (msg.type === 'analysis-error') {
        console.warn('[chessnn] hint worker failed:', msg.message);
        if (msg.id === hintReqId && hintSource === 'worker') startMainAnalysis(msg.id);
      }
    };
    hintWorker.onerror = (e) => {
      console.warn('[chessnn] hint worker error:', e.message || e);
      abandonHintWorker();
    };
  } catch (_) {
    hintWorker = null;
    hintWorkerOk = false;
  }
  return hintWorker;
}

// Stop relying on the hint worker for this session, and if a request is
// waiting on it, answer it from the page instead.
function abandonHintWorker() {
  hintWorkerOk = false;
  if (hintWorker) { try { hintWorker.terminate(); } catch (_) {} hintWorker = null; }
  if (hintsWanted() && hintSource === 'worker' && (hintsPending || hintsLive)) startMainAnalysis(hintReqId);
  if (coach && coach.pending) reviewOnPage(coach);
}

// Resolves to {move, info}, searching off-thread when possible.
function findBestMove(state, timeLimit, historyKeys) {
  const withNN = nnIsReady();
  if (worker) {
    return new Promise(resolve => {
      const id = ++workerReqId;
      pendingSearches.set(id, resolve);
      worker.postMessage({
        type: 'search', id, state, timeLimit, useNN: withNN, history: historyKeys, opponent,
        lookMoves, gamePly: history.length,
      });
    });
  }
  return new Promise(resolve => {
    setTimeout(() => {
      const side = state._sideToMove || 'white';
      const move = opponent === 'network'
        ? (bookMove(state, side, history.length) ||
           searchNetworkMove(state, { history: historyKeys, plies: 2 * lookMoves }))
        : searchBestMove(state, timeLimit, withNN, { history: historyKeys });
      resolve({ move, info: null });
    }, 20);
  });
}

function resetSearchState() {
  if (worker) worker.postMessage({ type: 'reset' });
  else resetEngine();
}

// Opening names come from the book, loaded in the background.
loadBook().then(() => { if (!aiThinking && !gameOver && gameState) updateStatus(); });

// ── Neural Network Initialization ──────────────────────────────────────────
// Pure-JS inference (js/neural.js) — no TensorFlow.js, no CDN, works offline.
// The network is always used once loaded; the main thread loads its own copy
// for the evaluation bar and each worker loads one for its searches. The game
// is still fully playable if the model cannot be loaded.
(async function () {
  try {
    await loadModel();
    if (nnIsReady()) {
      updateEvalBar();
      if (!aiThinking && !gameOver) updateStatus();
    } else {
      console.warn('Neural net unavailable:', nnError());
    }
  } catch (e) {
    console.warn('Neural net failed to load:', e);
  }
})();

// ── Board Rendering ────────────────────────────────────────────────────────
// buildBoard places 64 divs in visual order.
// When boardFlipped, visual (vr,vc) → logical (7-vr, 7-vc) so Black's pieces appear at bottom.
function buildBoard() {
  boardEl.innerHTML = '';
  for (let vr = 0; vr < 8; vr++) {
    for (let vc = 0; vc < 8; vc++) {
      const lr = boardFlipped ? 7 - vr : vr;
      const lc = boardFlipped ? 7 - vc : vc;

      const div = document.createElement('div');
      div.className = `sq ${(lr + lc) % 2 === 0 ? 'light' : 'dark'}`;
      div.dataset.r = lr; // logical row stored in DOM
      div.dataset.c = lc;

      // Rank label on visual-left column (vc === 0)
      if (vc === 0) {
        const s = document.createElement('span');
        s.className = 'coord coord-rank';
        s.textContent = 8 - lr;
        div.appendChild(s);
      }
      // File label on visual-bottom row (vr === 7)
      if (vr === 7) {
        const s = document.createElement('span');
        s.className = 'coord coord-file';
        s.textContent = String.fromCharCode(97 + lc);
        div.appendChild(s);
      }

      boardEl.appendChild(div);
    }
  }
}

function getSquareEl(r, c) {
  return boardEl.querySelector(`[data-r="${r}"][data-c="${c}"]`);
}

function renderBoard() {
  // In replay the board shows a position from one of the coach's lines.
  const replay = replayState();
  const shown = replay || gameState;
  boardEl.classList.toggle('replay', !!replay);
  previewTag.hidden = !replay;

  boardEl.querySelectorAll('.sq').forEach(sq => {
    const r = +sq.dataset.r;
    const c = +sq.dataset.c;
    const piece = shown.board[r][c];
    const glyph = PIECE_GLYPHS[piece] || '';

    const old = sq.querySelector('.piece-span');
    if (old) old.remove();

    if (glyph) {
      const span = document.createElement('span');
      span.className = `piece-span ${piece > 0 ? 'piece-w' : 'piece-b'}`;
      span.textContent = glyph;
      sq.appendChild(span);
    }

    sq.classList.remove('selected', 'legal', 'legal-cap', 'unsafe', 'last-move-from', 'last-move-to');
  });

  const last = replay ? coach.view.line.moves[coach.view.step - 1] : gameState.lastMove;
  if (last) {
    const { from: [fr, fc], to: [tr, tc] } = last;
    getSquareEl(fr, fc)?.classList.add('last-move-from');
    getSquareEl(tr, tc)?.classList.add('last-move-to');
  }

  if (selectedSq && !replay) {
    const [sr, sc] = selectedSq;
    getSquareEl(sr, sc)?.classList.add('selected');
    // Learn mode marks the squares where the piece would simply be lost.
    const unsafe = mode === 'learn' ? unsafeMoves(gameState, selectedLegal) : [];
    for (const mv of selectedLegal) {
      const el = getSquareEl(mv.to[0], mv.to[1]);
      el?.classList.add(mv.captured !== 0 || mv.enPassant ? 'legal-cap' : 'legal');
      if (unsafe.includes(mv)) el?.classList.add('unsafe');
    }
  }
  renderCoachLayer();
}

function renderCaptured() {
  const board = gameState.board;
  const start = { 1: 8, 2: 2, 3: 2, 4: 2, 5: 1, 6: 1 };
  const wCnt = {}, bCnt = {};
  for (let r = 0; r < 8; r++)
    for (let c = 0; c < 8; c++) {
      const p = board[r][c];
      if (p > 0) wCnt[p] = (wCnt[p] || 0) + 1;
      if (p < 0) bCnt[-p] = (bCnt[-p] || 0) + 1;
    }

  let html = '';
  for (let pt = 5; pt >= 1; pt--) {
    const n = (start[pt] || 0) - (wCnt[pt] || 0);
    for (let i = 0; i < n; i++) html += `<span class="piece-w">${PIECE_GLYPHS[pt]}</span>`;
  }
  html += '<span style="display:inline-block;width:12px"></span>';
  for (let pt = 5; pt >= 1; pt--) {
    const n = (start[pt] || 0) - (bCnt[pt] || 0);
    for (let i = 0; i < n; i++) html += `<span class="piece-b">${PIECE_GLYPHS[-pt]}</span>`;
  }
  capturedEl.innerHTML = html;
}

// ── Evaluation Bar ─────────────────────────────────────────────────────────
// whiteAdv: positive = White is winning (pawn units).
function updateEvalBar() {
  if (!gameState || !evalFillEl || !evalTextEl) return;
  let whiteAdv = 0;

  if (searchedEval !== null) {
    // The engine's own score for the move it just chose, seen from White. A
    // searched score is a much better reading than a static one.
    whiteAdv = (aiSide === 'white' ? searchedEval : -searchedEval) / 100;
  } else {
    try {
      // Otherwise the engine's own leaf evaluation, so the bar and the engine
      // never disagree about what the position is worth.
      whiteAdv = staticEvalOf(gameState, sideToMove, nnIsReady()) / 100;
    } catch (_) {}
  }

  // Lichess-style sigmoid: 50% at 0, ~88% at ±4 pawns
  const prob = 1 / (1 + Math.exp(-whiteAdv / 4));
  evalFillEl.style.width = `${(prob * 100).toFixed(1)}%`;

  const abs = Math.abs(whiteAdv);
  if (abs > 49) {
    evalTextEl.textContent = whiteAdv > 0 ? 'W+' : 'B+';
  } else {
    evalTextEl.textContent = (whiteAdv >= 0 ? '+' : '') + whiteAdv.toFixed(1);
  }
}

// ── Tap Handling ───────────────────────────────────────────────────────────
boardEl.addEventListener('click', onBoardTap);
boardEl.addEventListener('touchstart', e => {
  e.preventDefault();
  const t = e.changedTouches[0];
  const el = document.elementFromPoint(t.clientX, t.clientY);
  if (el) {
    const sq = el.closest('.sq');
    if (sq) sq.dispatchEvent(new MouseEvent('click', { bubbles: true }));
  }
}, { passive: false });

function onBoardTap(e) {
  // A tap on a replayed position returns to the game; it never plays a move.
  if (replayState()) { leaveReplay(); return; }
  if (gameOver || sideToMove !== humanSide || aiThinking) return;
  const sqEl = e.target.closest('.sq');
  if (!sqEl) return;
  handleSquareTap(+sqEl.dataset.r, +sqEl.dataset.c);
}

function selectSquare(r, c) {
  selectedSq = [r, c];
  selectedLegal = legalMoves.filter(mv => mv.from[0] === r && mv.from[1] === c);
  inspect = null;
  renderBoard();
  renderCoachTip();
}

function deselect() {
  selectedSq = null; selectedLegal = [];
  inspect = null;
  renderBoard();
  renderCoachTip();
}

function handleSquareTap(r, c) {
  const piece = gameState.board[r][c];
  const friendSign = humanSide === 'white' ? 1 : -1;

  if (!selectedSq) {
    if (Math.sign(piece) !== friendSign) {
      // Learn mode: tapping an enemy piece shows what it attacks.
      if (mode !== 'learn') return;
      const again = inspect && inspect.r === r && inspect.c === c;
      inspect = piece !== 0 && !again
        ? Object.assign({ r, c }, inspectPiece(gameState, r, c, friendSign)) : null;
      renderBoard();
      renderCoachTip();
      return;
    }
    selectSquare(r, c);
    return;
  }

  const [sr, sc] = selectedSq;
  if (sr === r && sc === c) { deselect(); return; }

  const candidates = selectedLegal.filter(mv => mv.to[0] === r && mv.to[1] === c);
  if (candidates.length > 0) {
    if (candidates.some(mv => mv.promotion)) {
      showPromoDialog(candidates, mv => applyMove(mv, humanSide));
    } else {
      applyMove(candidates[0], humanSide);
    }
    return;
  }

  if (Math.sign(piece) === friendSign) selectSquare(r, c);
  else deselect();
}

// ── Move Application ───────────────────────────────────────────────────────
function applyMove(mv, bySide) {
  if (bySide === humanSide) clearHints();
  history.push(snapshot());

  // Learn mode needs the position the move was played from.
  const learning = mode === 'learn';
  const before = learning ? JSON.parse(JSON.stringify(gameState)) : null;
  if (before) before._sideToMove = bySide;
  const keysBefore = learning ? zobristKeys.slice() : null;
  const plyBefore = history.length - 1;
  const choices = legalMoves.length;
  inspect = null;

  gameState = makeMove(gameState, mv);
  gameState._sideToMove = opposite(bySide);
  sideToMove = opposite(bySide);
  selectedSq = null; selectedLegal = [];
  recordPosition();
  const named = openingName(gameState, sideToMove);
  if (named) openingLabel = named;

  // The player has committed to a move, so Back is available again.
  if (bySide === humanSide) {
    backUsed = false;
    searchedEval = null;
  }

  if (learning) {
    if (bySide === humanSide) startReview(before, mv, keysBefore, plyBefore, choices);
    else coachReply(before, mv, plyBefore);
  }

  renderBoard();
  renderCoach();
  renderCaptured();
  updateStatus();
  updateEvalBar();
  updateBackBtn();

  if (!gameOver) {
    legalMoves = getLegalMoves(gameState, sideToMove);
    if (sideToMove === aiSide) {
      if (bySide === humanSide) ponderHints(mv);
      requestAIMove();
    } else {
      requestHints();
    }
  }
}

// ── Repetition Tracking ────────────────────────────────────────────────────
function recordPosition() {
  const k = positionKey(gameState, sideToMove);
  posCounts.set(k, (posCounts.get(k) || 0) + 1);
  const [lo, hi] = zobristOf(gameState, sideToMove);
  zobristKeys.push(lo, hi);
}

function currentRepCount() {
  return posCounts.get(positionKey(gameState, sideToMove)) || 1;
}

// ── History / Back ─────────────────────────────────────────────────────────
function snapshot() {
  return {
    state: JSON.parse(JSON.stringify(gameState)),
    sideToMove,
    gameOver,
    posCounts: new Map(posCounts),
    zobristKeys: zobristKeys.slice(),
    searchedEval,
    openingLabel,
  };
}

function restore(snap) {
  gameState = JSON.parse(JSON.stringify(snap.state));
  gameState._sideToMove = snap.sideToMove;
  sideToMove   = snap.sideToMove;
  gameOver     = snap.gameOver;
  posCounts    = new Map(snap.posCounts);
  zobristKeys  = snap.zobristKeys.slice();
  searchedEval = snap.searchedEval;
  openingLabel = snap.openingLabel || '';
  selectedSq   = null;
  selectedLegal = [];
  legalMoves   = getLegalMoves(gameState, sideToMove);
}

// Index of the most recent position where it was the player's turn.
function lastHumanTurnIndex() {
  for (let i = history.length - 1; i >= 0; i--) {
    if (history[i].sideToMove === humanSide) return i;
  }
  return -1;
}

function canGoBack() {
  return mode !== 'play' && !backUsed && lastHumanTurnIndex() >= 0;
}

// Return to the start of the player's last turn — undoing their move and the
// engine's reply if it has come — so they can play something else.
function goBack() {
  if (!canGoBack()) return;
  const idx = lastHumanTurnIndex();

  // Invalidate any search still running: its answer is for a position that is
  // about to stop existing.
  gameId++;
  aiThinking = false;
  hideThinking();
  clearHints();
  clearCoach();

  const snap = history[idx];
  history.length = idx;
  restore(snap);
  backUsed = true;

  renderBoard();
  renderCaptured();
  updateStatus();
  if (!gameOver && statusEl.className === '') {
    setStatus(`${cap(sideToMove)} to move — try another move`);
  }
  updateEvalBar();
  updateBackBtn();
  requestHints();
}

function updateBackBtn() {
  backBtn.disabled = !canGoBack();
}

// ── Help mode: the player's best moves ─────────────────────────────────────
function hintsWanted() {
  return mode === 'help' && gameState !== null && !gameOver && !aiThinking &&
         sideToMove === humanSide;
}

function hintPayload(type, extra) {
  return Object.assign({
    type,
    state: JSON.parse(JSON.stringify(gameState)),
    count: HINT_COUNT,
    useNN: nnIsReady(),
    history: zobristKeys.slice(),
    player: humanSide === 'white' ? 1 : -1,
    contemptCp: HELP_CONTEMPT_CP,
  }, extra);
}

function requestHints() {
  clearHints();
  prepareReview();
  if (!hintsWanted()) return;

  const id = ++hintReqId;
  hintsPending = true;
  hintsLive = true;
  hintTurnStart = Date.now();
  // Refresh the countdown once a second between depth updates.
  hintTicker = setInterval(() => {
    if (id !== hintReqId || !hintsLive) { clearInterval(hintTicker); hintTicker = null; return; }
    renderHintNote();
  }, 1000);
  renderHintPanel();

  const hw = getHintWorker();
  if (!hw) { startMainAnalysis(id); return; }

  hintSource = 'worker';
  hw.postMessage(hintPayload('analyse', { id, budgetMs: HINT_TURN_MS }));
  // Never wait silently: if the worker has said nothing useful in time, the
  // page does the analysis itself.
  hintWatchdog = setTimeout(() => {
    if (id !== hintReqId || !hintsPending || hintSource !== 'worker') return;
    console.warn('[chessnn] hint worker did not answer — analysing on the page instead');
    if (hintWorkerOk !== true) abandonHintWorker();
    else startMainAnalysis(id);
  }, HINT_WATCHDOG_MS);
}

// Analysis on the page's own thread: the fallback when the worker is missing,
// from another build, or not answering. It runs in short slices with a pause
// between them so taps still get through, and it cannot ponder, but it always
// produces suggestions.
function startMainAnalysis(id) {
  if (id !== hintReqId || !hintsWanted()) return;
  hintSource = 'main';
  const job = { a: createAnalysis(gameState, HINT_COUNT, nnIsReady(), zobristKeys.slice(),
                                 { contemptSide: humanSide === 'white' ? 1 : -1,
                                   contemptCp: HELP_CONTEMPT_CP }) };
  mainJob = job;
  const step = () => {
    if (mainJob !== job || id !== hintReqId || !hintsWanted()) return;
    try {
      if (analyseStep(job.a, 40) && job.a.depth >= 4) {
        receiveAnalysis({ id, lines: job.a.lines, depth: job.a.depth, done: job.a.done }, 'main');
      }
    } catch (err) {
      console.error('[chessnn] analysis failed:', err);
      hintsPending = false; hintsLive = false;
      hintPanel.innerHTML = '<span class="hint-note">Suggestions unavailable — try New Game.</span>';
      return;
    }
    if (!job.a.done && Date.now() - hintTurnStart < HINT_TURN_MS) setTimeout(step, 15);
    else receiveAnalysis({ id, lines: job.a.lines, depth: job.a.depth, done: true }, 'main');
  };
  setTimeout(step, 0);
}

// The player has just moved and the engine is thinking: have the analysis
// work on the position after the engine's most likely reply.
function ponderHints(played) {
  const hw = mode === 'help' && hintWorkerOk !== false ? getHintWorker() : null;
  if (hw) hw.postMessage(hintPayload('ponder', { played }));
}

function stopHints() {
  if (hintWorker) hintWorker.postMessage({ type: 'stop' });
}

// Each new depth replaces the lines. If the suggested moves are the same as
// before, only the scores and depth are updated in place, so the arrows do not
// flicker every time the analysis goes one ply deeper.
function receiveAnalysis(msg, source) {
  if (msg.id !== hintReqId || !hintsWanted()) return;   // the position has moved on
  if (source !== hintSource) return;                    // superseded by the fallback
  if (!msg.lines || !msg.lines.length) return;
  if (hintWatchdog) { clearTimeout(hintWatchdog); hintWatchdog = null; }
  const same = msg.lines.length === hints.length &&
    msg.lines.every((l, i) => sameMove(l.move, hints[i].move));
  hints = msg.lines;
  hintDepth = msg.depth;
  hintsPending = false;
  hintsLive = !msg.done;
  if (!same) {
    clearHintDisplay();
    renderHintLayer();
  }
  renderHintPanel();
}

function sameMove(a, b) {
  return a && b && a.from[0] === b.from[0] && a.from[1] === b.from[1] &&
         a.to[0] === b.to[0] && a.to[1] === b.to[1] && a.piece === b.piece;
}

function clearHintDisplay() {
  hintsDrawn = 0;
  hintPanel.innerHTML = '';
  while (hintLayer.firstChild) hintLayer.removeChild(hintLayer.firstChild);
}

// Drop the current suggestions from the screen. The worker is left running:
// what it has learned carries over, and the next request redirects it.
function clearHints() {
  hintReqId++;
  if (hintTicker) { clearInterval(hintTicker); hintTicker = null; }
  hintSource = null;
  mainJob = null;
  if (hintWatchdog) { clearTimeout(hintWatchdog); hintWatchdog = null; }
  hintsPending = false;
  hintsLive = false;
  hints = [];
  hintDepth = 0;
  clearHintDisplay();
}

function formatScore(h) {
  if (h.mateIn !== null && h.mateIn !== undefined) {
    return h.mateIn > 0 ? `mate in ${h.mateIn}` : `mated in ${-h.mateIn}`;
  }
  const p = h.score / 100;
  return (p >= 0 ? '+' : '−') + Math.abs(p).toFixed(1);
}

function renderHintPanel() {
  const chipsEl = [...hintPanel.querySelectorAll('.hint-chip')];
  hintPanel.querySelector('.hint-note')?.remove();

  hints.forEach((h, i) => {
    if (chipsEl[i]) {                       // already shown: refresh the score only
      chipsEl[i].querySelector('.score').textContent = formatScore(h);
      return;
    }
    const chip = document.createElement('button');
    chip.className = `hint-chip r${i + 1}`;
    chip.title = 'Tap to pick up this piece';
    chip.innerHTML =
      `<span class="num">${i + 1}</span>` +
      `<span class="san">${toSAN(gameState, sideToMove, h.move)}</span>` +
      `<span class="score">${formatScore(h)}</span>`;
    // Tapping a suggestion picks the piece up, so one more tap plays it.
    bindTap(chip, () => {
      if (!hintsWanted()) return;
      selectSquare(h.move.from[0], h.move.from[1]);
    });
    hintPanel.appendChild(chip);
  });

  renderHintNote();
}

// "depth 17 · refining · 42s", then "depth 24 · final" once the minute is up
// (or sooner, if the analysis has nothing left to find, e.g. a forced mate).
function renderHintNote() {
  let note = hintPanel.querySelector('.hint-note');
  if (!hintsPending && !hints.length) { note?.remove(); return; }
  if (!note) {
    note = document.createElement('span');
    note.className = 'hint-note';
    note.title = 'How many moves ahead the analysis has looked. It keeps refining for your first minute.';
    hintPanel.appendChild(note);
  }
  if (hintsPending) {
    note.innerHTML = 'Finding your best move<span class="dots"></span>';
  } else if (hintsLive) {
    const left = Math.max(0, Math.ceil((HINT_TURN_MS - (Date.now() - hintTurnStart)) / 1000));
    note.textContent = `depth ${hintDepth} · refining · ${left}s`;
  } else {
    note.textContent = `depth ${hintDepth} · final`;
  }
}

// Arrows over the board, numbered and coloured to match the chips.
const SVG_NS = 'http://www.w3.org/2000/svg';
const HINT_COLORS = ['var(--hint-1)', 'var(--hint-2)', 'var(--hint-3)'];
const HINT_WIDTH  = [17, 14, 12];

function renderHintLayer() {

  const centre = (r, c) => {
    const vr = boardFlipped ? 7 - r : r;
    const vc = boardFlipped ? 7 - c : c;
    return [vc * 100 + 50, vr * 100 + 50];
  };

  // Only suggestions not yet drawn. Each new one is inserted beneath those
  // already there, so the best suggestion stays on top where arrows cross.
  for (let i = hintsDrawn; i < hints.length; i++) {
    const mv = hints[i].move;
    const [x1, y1] = centre(mv.from[0], mv.from[1]);
    const [x2, y2] = centre(mv.to[0], mv.to[1]);
    const color = HINT_COLORS[i];
    const w = HINT_WIDTH[i];

    const g = document.createElementNS(SVG_NS, 'g');
    g.setAttribute('class', 'hint-arrow');

    // Mark the destination with a ring in the hint's colour. A flat tint was
    // tried first and mixed into muddy grey on the light squares.
    const vr = boardFlipped ? 7 - mv.to[0] : mv.to[0];
    const vc = boardFlipped ? 7 - mv.to[1] : mv.to[1];
    const ring = document.createElementNS(SVG_NS, 'rect');
    ring.setAttribute('x', vc * 100 + 4); ring.setAttribute('y', vr * 100 + 4);
    ring.setAttribute('width', 92); ring.setAttribute('height', 92);
    ring.setAttribute('rx', 10);
    ring.setAttribute('fill', color);
    ring.setAttribute('fill-opacity', '0.14');
    ring.setAttribute('stroke', color);
    ring.setAttribute('stroke-width', 7);
    g.appendChild(ring);

    // Shaft, stopping short of the square's centre to leave room for the head.
    const dx = x2 - x1, dy = y2 - y1;
    const len = Math.hypot(dx, dy);
    const ux = dx / len, uy = dy / len;
    const head = 34, half = w * 1.35;
    const sx = x1 + ux * 30, sy = y1 + uy * 30;
    const bx = x2 - ux * head, by = y2 - uy * head;

    const shaft = document.createElementNS(SVG_NS, 'line');
    shaft.setAttribute('x1', sx); shaft.setAttribute('y1', sy);
    shaft.setAttribute('x2', bx); shaft.setAttribute('y2', by);
    shaft.setAttribute('stroke', color);
    shaft.setAttribute('stroke-width', w);
    shaft.setAttribute('stroke-linecap', 'round');
    shaft.setAttribute('opacity', '0.88');
    g.appendChild(shaft);

    const px = -uy, py = ux;   // perpendicular
    const tip = document.createElementNS(SVG_NS, 'polygon');
    tip.setAttribute('points',
      `${x2},${y2} ${bx + px * half},${by + py * half} ${bx - px * half},${by - py * half}`);
    tip.setAttribute('fill', color);
    tip.setAttribute('opacity', '0.92');
    g.appendChild(tip);

    // Numbered badge in the corner of the destination square.
    const bxc = vc * 100 + 20, byc = vr * 100 + 20;
    const badge = document.createElementNS(SVG_NS, 'circle');
    badge.setAttribute('cx', bxc); badge.setAttribute('cy', byc);
    badge.setAttribute('r', 15);
    badge.setAttribute('fill', color);
    badge.setAttribute('stroke', '#1a1a1a');
    badge.setAttribute('stroke-width', 2.5);
    g.appendChild(badge);

    const num = document.createElementNS(SVG_NS, 'text');
    num.setAttribute('x', bxc); num.setAttribute('y', byc + 6);
    num.setAttribute('text-anchor', 'middle');
    num.setAttribute('font-size', '18');
    num.setAttribute('font-weight', '800');
    num.setAttribute('fill', '#111');
    num.setAttribute('font-family', '-apple-system, BlinkMacSystemFont, sans-serif');
    num.textContent = String(i + 1);
    g.appendChild(num);

    hintLayer.insertBefore(g, hintLayer.firstChild);
  }
  hintsDrawn = hints.length;
}

// ── Learn mode: the coach ──────────────────────────────────────────────────
//
// What the player sees, in the panel under the board:
//   a grade and one sentence answering "why?",
//   a tab per line — their move, the stronger move, the engine's reply —
//   and under the open tab its reasons. Tapping a reason draws it on the
//   board: arrows for attacks and defences, rings on the squares that matter.
//   The stepper replays the open line move by move.
//
// The reasons come from js/explain.js; the grade and the lines from the
// engine, through js/review.js running in the analysis worker.

function learnWanted() {
  return mode === 'learn' && gameState !== null && !gameOver;
}

// While the player thinks, deepen the position quietly. Whatever they then
// play is reviewed from that depth, usually at once.
function prepareReview() {
  if (!learnWanted() || aiThinking || sideToMove !== humanSide) return;
  const hw = hintWorkerOk !== false ? getHintWorker() : null;
  if (hw) hw.postMessage(hintPayload('prepare', { id: 0, count: 1, budgetMs: 20000 }));
}

function clearCoach() {
  reviewReqId++;
  if (coach && coach.timer) clearTimeout(coach.timer);
  coach = null;
  inspect = null;
  if (gameState) { renderBoard(); renderCoach(); }
}

// The player has moved: ask for the review, and show what can be said at once.
function startReview(before, mv, keys, ply, choices) {
  if (coach && coach.timer) clearTimeout(coach.timer);
  const id = ++reviewReqId;
  coach = {
    id, before, move: mv, side: humanSide, ply, choices,
    san: toSAN(before, humanSide, mv),
    book: inBook(before, humanSide, mv, ply),
    req: { state: before, played: mv, useNN: nnIsReady(), history: keys, budgetMs: REVIEW_MS },
    pending: true, onPage: false, review: null, reply: null, view: null, touched: false, timer: null,
  };

  const hw = hintWorkerOk !== false ? getHintWorker() : null;
  if (!hw) { reviewOnPage(coach); return; }
  hw.postMessage(Object.assign({ type: 'review', id }, coach.req));
  // Never wait silently on a worker: past this, the page does the review.
  const c = coach;
  c.timer = setTimeout(() => { if (coach === c && c.pending) reviewOnPage(c); }, 6000);
}

// The fallback: the same review, in short slices on the page's own thread.
function reviewOnPage(c) {
  if (c.onPage) return;
  c.onPage = true;
  runReview(c.req, () => coach === c && c.pending, () => new Promise(r => setTimeout(r, 15)))
    .then(res => { if (res) receiveReview(Object.assign({ id: c.id }, res)); })
    .catch(err => {
      console.error('[chessnn] review failed:', err);
      if (coach === c) { c.pending = false; c.failed = true; renderCoach(); }
    });
}

function receiveReview(msg) {
  const c = coach;
  if (!c || c.id !== msg.id || !c.pending) return;     // the game has moved on
  if (c.timer) { clearTimeout(c.timer); c.timer = null; }
  c.pending = false;
  try {
    c.review = reviewMove({
      before: c.before, side: c.side, move: c.move, best: msg.best, played: msg.played,
      gamePly: c.ply, legalCount: c.choices, book: c.book, opening: openingLabel,
    });
  } catch (err) {
    console.error('[chessnn] could not explain the move:', err);
    c.failed = true;
  }
  settleView();
  renderBoard();
  renderCoach();
}

// The engine has moved: say why, and what it threatens now.
function coachReply(before, mv, ply) {
  if (!coach) {
    // No move of the player's to go with it (the engine opened the game, or
    // Learn mode was switched on during its turn).
    coach = { id: ++reviewReqId, side: humanSide, pending: false, review: null, reply: null,
              view: null, touched: false, timer: null };
  }
  try {
    const pv = lastAIInfo && lastAIInfo.pv ? uciToMoves(before, aiSide, lastAIInfo.pv).slice(1) : [];
    coach.reply = explainReply({ before, side: aiSide, move: mv, pv, gamePly: ply });
    coach.reply.ply = ply;
    coach.reply.book = !!(lastAIInfo && lastAIInfo.book);
  } catch (err) {
    console.error('[chessnn] could not explain the reply:', err);
  }
  settleView();
}

function coachSections() {
  if (!coach) return [];
  const out = coach.review ? coach.review.sections.slice() : [];
  if (coach.reply) out.push(coach.reply.section);
  return out;
}

function sectionById(id) { return coachSections().find(sec => sec.id === id) || null; }

// Positions along a section's line, worked out once.
function lineOf(sec) {
  if (!sec._walk) {
    const w = walkLine(sec.line.start, sec.line.side, sec.line.moves);
    sec._walk = { states: w.states, sides: w.sides, notes: [] };
    sec._ply = sec.id === 'reply' ? coach.reply.ply : coach.ply;
  }
  return sec._walk;
}

function sameBoard(a, b) {
  for (let r = 0; r < 8; r++) for (let c = 0; c < 8; c++) if (a.board[r][c] !== b.board[r][c]) return false;
  return true;
}

// Is the position the view asks for the one actually on the board?
function viewIsLive() {
  const v = coach && coach.view;
  if (!v || v.step === null) return true;
  const w = lineOf(v.sec);
  return w.sides[v.step] === sideToMove && sameBoard(w.states[v.step], gameState);
}

function replayState() {
  const v = coach && coach.view;
  if (mode !== 'learn' || !v || v.step === null || viewIsLive()) return null;
  return lineOf(v.sec).states[v.step];
}

// Show `step` of a section's line, with the marks of reason `item` (or -1).
function setView(secId, step, item) {
  const sec = sectionById(secId);
  if (!sec) { coach.view = null; return; }
  coach.view = { sec, line: sec.line, step, item };
}

// The player asked for something on the board: put down whatever was held.
function pick(secId, step, item) {
  coach.touched = true;
  selectedSq = null; selectedLegal = [];
  inspect = null;
  setView(secId, step, item);
  renderBoard();
  renderCoach();
}

// Choose what to show when something new arrives. A line the player is in
// the middle of replaying is left alone.
function settleView() {
  if (!coach) return;
  if (coach.touched && replayState()) return;
  const secs = coachSections();
  if (!secs.length) { coach.view = null; return; }
  const weak = coach.review && WEAK_GRADES.includes(coach.review.grade);
  const reply = secs.find(sec => sec.id === 'reply');
  const sec = (!weak && reply) || secs.find(sec => sec.id === 'played') || secs[0];
  // Show the first reason straight away when it concerns the position on the
  // board; otherwise leave the board alone until the player asks.
  setView(sec.id, sec.items[0].step, 0);
  if (!viewIsLive()) setView(sec.id, null, -1);
  coach.touched = false;
}

function leaveReplay() {
  if (!coach || !coach.view) return;
  coach.view.step = null;
  coach.view.item = -1;
  renderBoard();
  renderCoach();
}

function stepTo(step) {
  const v = coach && coach.view;
  if (!v) return;
  const n = v.line.moves.length;
  step = Math.max(0, Math.min(n, step));
  // A reason that belongs to this step brings its marks with it.
  pick(v.sec.id, step, v.sec.items.findIndex(it => it.step === step));
}

// What a move of the open line does, for the stepper's caption and marks.
function stepNotes(v, step) {
  const w = lineOf(v.sec);
  if (step < 1) return null;
  if (!w.notes[step]) {
    w.notes[step] = describeMove(w.states[step - 1], w.sides[step - 1], v.line.moves[step - 1],
                                 { you: humanSide === 'white' ? 1 : -1, gamePly: v.sec._ply + step - 1 });
  }
  return w.notes[step];
}

function moveLabel(v, step) {
  lineOf(v.sec);
  const ply = v.sec._ply + step - 1;
  return `${Math.floor(ply / 2) + 1}${ply % 2 === 0 ? '.' : '…'} ${stepNotes(v, step).san}`;
}

const TONE_ICON = { good: '✓', bad: '✗', warn: '!', info: '•' };

function renderCoach() {
  const on = mode === 'learn';
  coachEl.hidden = !on;
  const secs = on ? coachSections() : [];
  const full = on && !!coach && (coach.pending || secs.length > 0 || coach.failed);
  document.body.classList.toggle('coach-full', full && !coachCollapsed);
  coachEl.classList.toggle('collapsed', coachCollapsed);
  coachEl.classList.toggle('intro', !full);
  if (!on) return;

  // ── Head: the grade and the one-sentence answer ──
  coachFold.hidden = !full;
  coachFold.textContent = coachCollapsed ? '▴' : '▾';
  coachFold.setAttribute('aria-label', coachCollapsed ? 'Show the explanation' : 'Show the game settings');
  const rv = coach && coach.review;
  coachGrade.hidden = !rv && !(coach && coach.pending);
  if (rv) {
    coachGrade.textContent = rv.label;
    coachGrade.className = 'grade ' + rv.tone;
    coachText.innerHTML = '';
    const b = document.createElement('b');
    b.textContent = rv.san + ' ';
    coachText.append(b, rv.headline);
  } else if (coach && coach.pending) {
    coachGrade.textContent = '…';
    coachGrade.className = 'grade info';
    coachText.innerHTML = `<b></b>Looking at your move<span class="dots"></span>`;
    coachText.querySelector('b').textContent = coach.san + ' ';
  } else if (coach && coach.failed) {
    coachText.textContent = 'This move could not be analysed.';
  } else if (coach && coach.reply) {
    coachText.innerHTML = '';
    const b = document.createElement('b');
    b.textContent = `Engine: ${coach.reply.san} `;
    coachText.append(b, coach.reply.book ? 'An opening-book move. ' + coach.reply.headline : coach.reply.headline);
  } else {
    coachText.textContent = 'Play a move and it will be explained here.';
  }

  // ── Tabs and the open tab's reasons ──
  const v = coach && coach.view;
  coachTabs.innerHTML = '';
  coachItems.innerHTML = '';
  for (const sec of secs) {
    const tab = document.createElement('button');
    tab.className = 'coach-tab';
    tab.setAttribute('role', 'tab');
    tab.setAttribute('aria-selected', String(!!v && v.sec === sec));
    tab.dataset.sec = sec.id;
    tab.textContent = sec.title;
    bindTap(tab, () => pick(sec.id, sec.items[0].step, 0));
    coachTabs.appendChild(tab);
  }
  if (v) {
    v.sec.items.forEach((it, i) => {
      const li = document.createElement('li');
      li.className = `coach-item ${it.tone}` + (v.item === i && v.step === it.step ? ' on' : '');
      li.setAttribute('role', 'button');
      li.innerHTML = `<span class="ic">${TONE_ICON[it.tone] || '•'}</span><span class="tx"></span>`;
      li.querySelector('.tx').textContent = it.text;
      // A plain click, so that a touch which starts on a reason can still
      // scroll the list.
      li.addEventListener('click', () => {
        const same = v.item === i && v.step === it.step;
        if (same && replayState()) { leaveReplay(); return; }
        pick(v.sec.id, it.step, i);
      });
      coachItems.appendChild(li);
    });
    const onItem = coachItems.querySelector('.on');
    if (onItem && onItem.scrollIntoView) onItem.scrollIntoView({ block: 'nearest' });
  }

  // ── Stepper ──
  stepperEl.hidden = !v;
  if (v) {
    const n = v.line.moves.length;
    const at = v.step === null ? -1 : v.step;
    stepLabel.textContent = at < 0 ? `${n} move${n === 1 ? '' : 's'} in this line`
      : at === 0 ? `Before the move · 0/${n}` : `${moveLabel(v, at)} · ${at}/${n}`;
    document.getElementById('step-first').disabled = at === 0;
    document.getElementById('step-prev').disabled = at === 0;
    document.getElementById('step-next').disabled = at >= n;
    stepLive.hidden = !replayState();
  }
  renderCoachTip();
}

// One line of running commentary under the reasons.
function renderCoachTip() {
  if (mode !== 'learn') return;
  const v = coach && coach.view;
  let text = '';
  if (inspect) {
    text = inspect.text;
  } else if (selectedSq) {
    const lost = unsafeMoves(gameState, selectedLegal).length;
    if (lost) text = `Red squares: the piece would be lost there (${lost} of its ${selectedLegal.length} moves).`;
    else if (selectedLegal.length) text = 'Every square this piece can reach is safe for it.';
    else text = 'This piece has no legal move.';
  } else if (v && v.step !== null && v.item < 0) {
    if (v.step === 0) text = 'The position before the move.';
    else {
      const d = stepNotes(v, v.step);
      text = d.notes.length ? d.notes[0].text : 'A quiet move.';
    }
  } else if (!coach || (!coach.pending && !coachSections().length)) {
    text = 'Tap one of your pieces to see where it is safe, or an enemy piece to see what it attacks.';
  } else if (coach && !coach.touched && coachSections().length) {
    text = 'Tap a reason to see it on the board. ◀ ▶ replay the line.';
  }
  coachTip.textContent = text;
  coachTip.hidden = !text;
}

// ── Drawing reasons on the board ───────────────────────────────────────────
const MARK_COLORS = {
  attack: 'var(--mark-attack)', danger: 'var(--mark-attack)',
  defend: 'var(--mark-defend)', good: 'var(--mark-defend)',
  line: 'var(--mark-line)', focus: 'var(--mark-line)',
  move: 'var(--mark-move)',
};

function boardXY(r, c) {
  const vr = boardFlipped ? 7 - r : r;
  const vc = boardFlipped ? 7 - c : c;
  return [vc * 100, vr * 100];
}

function svgEl(name, attrs) {
  const el = document.createElementNS(SVG_NS, name);
  for (const k in attrs) el.setAttribute(k, attrs[k]);
  return el;
}

function drawRing(layer, sq, kind) {
  const [x, y] = boardXY(sq[0], sq[1]);
  const color = MARK_COLORS[kind] || MARK_COLORS.focus;
  layer.appendChild(svgEl('rect', {
    x: x + 5, y: y + 5, width: 90, height: 90, rx: 12, class: 'mark-ring ' + kind,
    fill: color, 'fill-opacity': kind === 'focus' ? 0.22 : 0.16, stroke: color, 'stroke-width': 7,
  }));
}

function drawArrow(layer, from, to, kind) {
  const [fx, fy] = boardXY(from[0], from[1]);
  const [tx, ty] = boardXY(to[0], to[1]);
  const x1 = fx + 50, y1 = fy + 50, x2 = tx + 50, y2 = ty + 50;
  const len = Math.hypot(x2 - x1, y2 - y1);
  if (len < 1) return;
  const ux = (x2 - x1) / len, uy = (y2 - y1) / len;
  const w = kind === 'move' ? 11 : 13;
  const head = 32, half = w * 1.4;
  const bx = x2 - ux * head, by = y2 - uy * head;
  const color = MARK_COLORS[kind] || MARK_COLORS.line;
  const g = svgEl('g', { class: 'mark-arrow ' + kind, opacity: kind === 'move' ? 0.75 : 0.9 });
  g.appendChild(svgEl('line', {
    x1: x1 + ux * 26, y1: y1 + uy * 26, x2: bx, y2: by,
    stroke: color, 'stroke-width': w, 'stroke-linecap': 'round',
    'stroke-dasharray': kind === 'defend' ? '4 20' : 'none',
  }));
  g.appendChild(svgEl('polygon', {
    points: `${x2},${y2} ${bx - uy * half},${by + ux * half} ${bx + uy * half},${by - ux * half}`,
    fill: color,
  }));
  layer.appendChild(g);
}

function renderCoachLayer() {
  while (coachLayer.firstChild) coachLayer.removeChild(coachLayer.firstChild);
  if (mode !== 'learn' || !gameState) return;

  let marks = null, moved = null;
  const v = coach && coach.view;
  if (inspect) marks = inspect;
  else if (selectedSq) marks = null;                 // the legal-move dots have the board
  else if (v && v.step !== null) {
    if (v.step === 0) moved = { from: v.line.moves[0].from, to: v.line.moves[0].to, next: true };
    else if (replayState()) moved = v.line.moves[v.step - 1];
    if (v.item >= 0) marks = v.sec.items[v.item];
    else if (v.step > 0) { const d = stepNotes(v, v.step); marks = d.notes[0] || null; }
  }

  // The move itself underneath, then rings, then arrows on top.
  if (moved && !(marks && marks.arrows.some(a => a.kind === 'move'))) drawArrow(coachLayer, moved.from, moved.to, 'move');
  if (!marks) return;
  for (const q of marks.squares) drawRing(coachLayer, q.sq, q.kind);
  for (const a of marks.arrows) drawArrow(coachLayer, a.from, a.to, a.kind);
}

// ── AI ─────────────────────────────────────────────────────────────────────
function requestAIMove() {
  aiThinking = true;
  showThinking();

  const snap    = JSON.parse(JSON.stringify(gameState));
  const keys    = zobristKeys.slice();
  const forSide = aiSide;
  const forGame = gameId;

  findBestMove(snap, thinkTimeMs, keys).then(res => {
    // Discard results from a game or position that has since moved on.
    if (forGame !== gameId) return;

    aiThinking = false;
    hideThinking();

    if (gameOver || sideToMove !== forSide) return;

    const best = res && res.move;
    if (!best) { setStatus('AI has no legal move!'); return; }

    // The network-only opponent's score is a one-move prediction, not a
    // searched evaluation, so the bar keeps using the engine's own reading.
    searchedEval = opponent === 'engine' && res.info && typeof res.info.score === 'number'
      ? res.info.score : null;
    lastAIInfo = res.info || null;
    applyMove(best, forSide);
    lastAIInfo = null;
  });
}

// ── Status ─────────────────────────────────────────────────────────────────
function updateStatus() {
  const st = getGameStatus(gameState, sideToMove, currentRepCount());
  if (st.over) {
    gameOver = true;
    if (st.result === 'white_wins')      setStatus('White wins by checkmate!', 'mate');
    else if (st.result === 'black_wins') setStatus('Black wins by checkmate!', 'mate');
    else if (st.reason === 'stalemate')  setStatus('Stalemate — draw.', 'draw');
    else                                 setStatus(`Draw — ${st.reason}.`, 'draw');
    return;
  }
  gameOver = false;
  if (isInCheck(gameState, sideToMove)) {
    setStatus(`${cap(sideToMove)} to move — Check!`, 'check');
  } else {
    setStatus(`${cap(sideToMove)} to move`);
  }
}

function setStatus(msg, cls = '') {
  statusEl.textContent = msg;
  statusEl.className = cls;
  // The opening being played, when the game has reached a named book position
  // (and it stays shown after the game leaves the book, as the game's opening).
  if (openingLabel && cls !== 'mate' && cls !== 'draw') {
    const span = document.createElement('span');
    span.className = 'opening';
    span.textContent = ' · ' + openingLabel;
    statusEl.appendChild(span);
  }
}

function cap(s) { return s.charAt(0).toUpperCase() + s.slice(1); }

function showThinking() {
  thinkingEl.removeAttribute('hidden');
  setStatus(opponent === 'network' ? 'Network choosing…' : 'AI thinking…', 'thinking');
}
function hideThinking() {
  thinkingEl.setAttribute('hidden', '');
}

// ── Promotion Dialog ───────────────────────────────────────────────────────
function showPromoDialog(candidates, callback) {
  const isWhite = humanSide === 'white';
  const opts = [
    { code: 5, glyph: isWhite ? '♕' : '♛' },
    { code: 4, glyph: isWhite ? '♖' : '♜' },
    { code: 3, glyph: isWhite ? '♗' : '♝' },
    { code: 2, glyph: isWhite ? '♘' : '♞' },
  ];
  promoChoices.innerHTML = '';
  for (const { code, glyph } of opts) {
    const div = document.createElement('div');
    div.className = 'promo-piece';
    div.textContent = glyph;
    const pick = () => {
      promoModal.setAttribute('hidden', '');
      const sign = isWhite ? 1 : -1;
      const mv = candidates.find(m => m.piece === sign * code) || candidates[0];
      callback(mv);
    };
    div.addEventListener('click', pick);
    div.addEventListener('touchstart', e => { e.preventDefault(); pick(); }, { passive: false });
    promoChoices.appendChild(div);
  }
  promoModal.removeAttribute('hidden');
}

// ── Confirmation dialog ────────────────────────────────────────────────────
// Resolves true for Yes, false for No, a tap outside the card, or Escape.
let confirmResolve = null;

function confirmDialog(title, sub) {
  if (confirmResolve) confirmResolve(false);   // never stack two dialogs
  confirmTitle.textContent = title;
  confirmSub.textContent = sub;
  confirmModal.removeAttribute('hidden');
  return new Promise(resolve => { confirmResolve = resolve; });
}

function closeConfirm(answer) {
  if (!confirmResolve) return;
  confirmModal.setAttribute('hidden', '');
  const r = confirmResolve;
  confirmResolve = null;
  r(answer);
}

// ── Controls ───────────────────────────────────────────────────────────────
const playWhiteBtn = document.getElementById('play-white-btn');
const playBlackBtn = document.getElementById('play-black-btn');

// Taps are bound for both mouse and touch; touchstart is intercepted so iOS
// does not wait for its click delay.
function bindTap(el, fn) {
  el.addEventListener('click', fn);
  el.addEventListener('touchstart', e => { e.preventDefault(); fn(); }, { passive: false });
}

// A game with moves on the board and no result yet is worth asking about.
function gameInProgress() {
  return history.length > 0 && !gameOver;
}

async function requestNewGame(side) {
  if (gameInProgress()) {
    const title = side === humanSide ? 'Start a new game?' : `Start a new game as ${cap(side)}?`;
    if (!(await confirmDialog(title, 'The current game will be lost.'))) return;
  }
  // An update that arrived mid-game is applied now, between games.
  if (updateReady) { reloadInto(side); return; }
  playWhiteBtn.classList.toggle('active', side === 'white');
  playBlackBtn.classList.toggle('active', side === 'black');
  startNewGame(side);
}

bindTap(playWhiteBtn, () => requestNewGame('white'));
bindTap(playBlackBtn, () => requestNewGame('black'));
bindTap(newGameBtn,   () => requestNewGame(humanSide));
bindTap(backBtn,      () => goBack());

// Learn mode: the stepper and the fold that swaps the explanation for the
// game settings and back.
bindTap(document.getElementById('step-first'), () => stepTo(0));
bindTap(document.getElementById('step-prev'),  () => stepTo((coach && coach.view && coach.view.step !== null ? coach.view.step : 1) - 1));
bindTap(document.getElementById('step-next'),  () => stepTo((coach && coach.view && coach.view.step !== null ? coach.view.step : 0) + 1));
bindTap(stepLive, () => leaveReplay());
bindTap(coachFold, () => { coachCollapsed = !coachCollapsed; renderCoach(); });
document.addEventListener('keydown', e => {
  if (mode !== 'learn' || !coach || !coach.view || confirmResolve) return;
  if (e.key === 'ArrowRight') document.getElementById('step-next').click();
  if (e.key === 'ArrowLeft')  document.getElementById('step-prev').click();
  if (e.key === 'Escape')     leaveReplay();
});

bindTap(confirmYes, () => closeConfirm(true));
bindTap(confirmNo,  () => closeConfirm(false));
confirmModal.addEventListener('click', e => { if (e.target === confirmModal) closeConfirm(false); });
document.addEventListener('keydown', e => {
  if (!confirmResolve) return;
  if (e.key === 'Escape') closeConfirm(false);
  if (e.key === 'Enter')  closeConfirm(true);
});

// ── Engine think time / network look-ahead ─────────────────────────────────
// One slider, two meanings. Against the full engine it sets thinking time, any
// whole number of seconds from 1 to 15. Against the network it sets how many
// moves ahead the network looks, 1 to 5. Each value is kept between visits,
// and applies from the opponent's next move.
const thinkSlider = document.getElementById('think-slider');
const thinkValue  = document.getElementById('think-value');
const thinkLabel  = document.querySelector('#think-row label');

function paintSlider(value, min, max, text, spoken) {
  thinkSlider.min = String(min);
  thinkSlider.max = String(max);
  thinkSlider.value = String(value);
  thinkValue.textContent = text;
  thinkSlider.setAttribute('aria-valuetext', spoken);
  // The filled part of the track, which WebKit cannot style on its own.
  thinkSlider.style.setProperty('--fill', `${((value - min) / (max - min)) * 100}%`);
}

function setThinkSeconds(sec, save) {
  sec = Math.min(15, Math.max(1, Math.round(+sec) || 5));
  thinkTimeMs = sec * 1000;
  if (opponent === 'engine') paintSlider(sec, 1, 15, `${sec} s`, `${sec} second${sec === 1 ? '' : 's'}`);
  if (save) { try { localStorage.setItem('chessnn.thinkSec', String(sec)); } catch (_) {} }
}

function setLookMoves(n, save) {
  n = Math.min(5, Math.max(1, Math.round(+n) || 3));
  lookMoves = n;
  if (opponent === 'network') paintSlider(n, 1, 5, `${n} move${n === 1 ? '' : 's'}`, `${n} move${n === 1 ? '' : 's'} ahead`);
  if (save) { try { localStorage.setItem('chessnn.lookMoves', String(n)); } catch (_) {} }
}

thinkSlider.addEventListener('input', () => {
  if (opponent === 'network') setLookMoves(thinkSlider.value, true);
  else setThinkSeconds(thinkSlider.value, true);
});
{
  let sec = null, look = null;
  try { sec = localStorage.getItem('chessnn.thinkSec'); look = localStorage.getItem('chessnn.lookMoves'); } catch (_) {}
  setThinkSeconds(sec || 5, false);
  setLookMoves(look || 3, false);
}

// ── Opponent ───────────────────────────────────────────────────────────────
// Can be changed at any point; it applies from the opponent's next move.
const oppButtons = document.querySelectorAll('.opp-btn');

function setOpponent(o, save) {
  if (o !== 'engine' && o !== 'network') o = 'engine';
  opponent = o;
  oppButtons.forEach(b => b.setAttribute('aria-checked', String(b.dataset.opp === o)));
  if (o === 'network') { thinkLabel.textContent = 'Network looks ahead'; setLookMoves(lookMoves, false); }
  else { thinkLabel.textContent = 'Engine thinks'; setThinkSeconds(thinkTimeMs / 1000, false); }
  if (save) { try { localStorage.setItem('chessnn.opponent', o); } catch (_) {} }
}

oppButtons.forEach(b => bindTap(b, () => setOpponent(b.dataset.opp, true)));
{
  let saved = null;
  try { saved = localStorage.getItem('chessnn.opponent'); } catch (_) {}
  setOpponent(saved || 'engine', false);
}

// ── Mode switching ─────────────────────────────────────────────────────────
function loadMode() {
  try {
    const m = localStorage.getItem('chessnn.mode');
    if (MODES.includes(m)) return m;
  } catch (_) { /* storage unavailable — fall back to the default */ }
  return 'play';
}

function setMode(next) {
  if (!MODES.includes(next)) return;
  const changed = next !== mode;
  mode = next;
  try { localStorage.setItem('chessnn.mode', mode); } catch (_) {}

  modeSwitch.dataset.mode = mode;
  modeSwitch.querySelectorAll('.mode-btn').forEach(b =>
    b.setAttribute('aria-checked', String(b.dataset.mode === mode)));
  document.body.classList.toggle('mode-help', mode === 'help');
  document.body.classList.toggle('mode-learn', mode === 'learn');

  // Cross-fade the caption rather than snapping it.
  if (changed) {
    modeCaption.classList.add('swap');
    setTimeout(() => {
      modeCaption.textContent = MODE_CAPTIONS[mode];
      modeCaption.classList.remove('swap');
    }, 150);
  } else {
    modeCaption.textContent = MODE_CAPTIONS[mode];
  }

  updateBackBtn();
  if (mode !== 'learn') clearCoach();
  if (mode === 'help') { if (!hints.length && !hintsPending) requestHints(); }
  else if (mode === 'learn') { clearHints(); prepareReview(); }
  else { clearHints(); stopHints(); }
  if (gameState) { renderBoard(); renderCoach(); }
}

modeSwitch.querySelectorAll('.mode-btn').forEach(btn => {
  bindTap(btn, () => setMode(btn.dataset.mode));
});

// ── Updates ────────────────────────────────────────────────────────────────
// The page keeps running the code it loaded with even after a newer service
// worker takes over, so an update only really arrives on a reload. It is
// applied at once when no game is under way, and otherwise at the next New
// Game — never in the middle of one.
let updateReady = false;

function reloadInto(side) {
  try { sessionStorage.setItem('chessnn.side', side); } catch (_) {}
  location.reload();
}

if ('serviceWorker' in navigator) {
  const wasControlled = !!navigator.serviceWorker.controller;
  navigator.serviceWorker.addEventListener('controllerchange', () => {
    // The very first install also claims the page; that is not an update.
    if (!wasControlled || updateReady) return;
    updateReady = true;
    if (!gameInProgress()) reloadInto(humanSide);
  });
  window.addEventListener('load', () => {
    // 'none': always check sw.js itself with the server, so a release is
    // noticed on the next visit instead of whenever the HTTP cache expires.
    navigator.serviceWorker.register('sw.js', { updateViaCache: 'none' }).catch(() => {});
  });
}

// The footer shows the version actually running, not whatever the HTML says.
document.getElementById('version').textContent = 'v' + APP_VERSION.replace(/\.0$/, '');

// ── Initialization ─────────────────────────────────────────────────────────
function startNewGame(chosenHumanSide = humanSide) {
  gameId++;            // invalidates any search still running for the old game
  aiThinking   = false;
  hideThinking();
  clearHints();
  stopHints();
  clearCoach();
  resetSearchState();  // no knowledge carries over between games
  humanSide    = chosenHumanSide;
  aiSide       = opposite(chosenHumanSide);
  boardFlipped = humanSide === 'black'; // rotate board so player's pieces are always at bottom
  gameState    = initState();
  gameState._sideToMove = 'white';
  sideToMove   = 'white';
  gameOver     = false;
  selectedSq   = null;
  selectedLegal = [];
  posCounts    = new Map();
  zobristKeys  = [];
  history      = [];
  backUsed     = false;
  openingLabel = '';
  searchedEval = null;
  recordPosition();
  legalMoves   = getLegalMoves(gameState, 'white');
  buildBoard();     // rebuild grid with correct orientation
  renderBoard();
  renderCaptured();
  updateEvalBar();
  updateBackBtn();
  renderCoach();
  setStatus('White to move');
  if (aiSide === 'white') requestAIMove(); // AI goes first when playing as Black
  else requestHints();
}

buildBoard();
setMode(mode);
{
  // Colour chosen just before an update reload.
  let side = 'white';
  try { side = sessionStorage.getItem('chessnn.side') || 'white'; sessionStorage.removeItem('chessnn.side'); } catch (_) {}
  if (side !== 'white' && side !== 'black') side = 'white';
  playWhiteBtn.classList.toggle('active', side === 'white');
  playBlackBtn.classList.toggle('active', side === 'black');
  startNewGame(side);
}
