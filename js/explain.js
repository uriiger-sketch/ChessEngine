'use strict';
// Learn mode's coach: turns a move into reasons a person can read, each with
// the squares and arrows that show it on the board.
//
// Two sources feed it, and they are kept apart on purpose:
//
//  • What a move DOES is read straight off the board here — it captures,
//    forks, pins, leaves something unguarded, develops a piece. These are
//    facts about the position, found with a static exchange evaluation, and
//    they are stated as facts.
//  • Whether the move is GOOD comes only from the engine's search (see
//    js/review.js): the grade, the stronger move, the line that punishes a
//    mistake. Nothing here second-guesses that; a claim about material is
//    made only when the engine's own score agrees with it.
//
// Everything works on js/chess.js states, so the page can use it directly.

import { makeMove, getLegalMoves, isInCheck, findKing, opposite, PIECE_GLYPHS } from './chess.js';

const NAME = ['', 'pawn', 'knight', 'bishop', 'rook', 'queen', 'king'];
const CP   = [0, 100, 320, 330, 500, 900, 10000];
const PTS  = [0, 1, 3, 3, 5, 9, 0];

const ROOK_D   = [[-1, 0], [1, 0], [0, 1], [0, -1]];
const BISHOP_D = [[-1, 1], [-1, -1], [1, 1], [1, -1]];
const KING_D   = [...ROOK_D, ...BISHOP_D];
const KNIGHT_D = [[1, 2], [1, -2], [-1, 2], [-1, -2], [2, 1], [2, -1], [-2, 1], [-2, -1]];

const on = (r, c) => r >= 0 && r < 8 && c >= 0 && c < 8;
const sgn = side => (side === 'white' ? 1 : -1);
export const sqName = (r, c) => String.fromCharCode(97 + c) + (8 - r);
const same = (a, b) => a[0] === b[0] && a[1] === b[1];

export function sameMove(a, b) {
  return !!a && !!b && same(a.from, b.from) && same(a.to, b.to) && a.piece === b.piece;
}

// ── Attacks and exchanges ──────────────────────────────────────────────────

/** Squares of every piece of sign `s` that attacks (r, c). */
export function attackers(board, r, c, s) {
  const out = [];
  // A pawn of sign s stands one row behind the square it attacks.
  for (const dc of [-1, 1]) {
    if (on(r + s, c + dc) && board[r + s][c + dc] === s) out.push([r + s, c + dc]);
  }
  for (const [dr, dc] of KNIGHT_D) {
    if (on(r + dr, c + dc) && board[r + dr][c + dc] === s * 2) out.push([r + dr, c + dc]);
  }
  for (const [dr, dc] of KING_D) {
    if (on(r + dr, c + dc) && board[r + dr][c + dc] === s * 6) out.push([r + dr, c + dc]);
  }
  for (let d = 0; d < 8; d++) {
    const [dr, dc] = KING_D[d];
    const straight = d < 4;
    let nr = r + dr, nc = c + dc;
    while (on(nr, nc)) {
      const p = board[nr][nc];
      if (p !== 0) {
        if (p === s * 5 || p === s * (straight ? 4 : 3)) out.push([nr, nc]);
        break;
      }
      nr += dr; nc += dc;
    }
  }
  return out;
}

function leastAttacker(board, r, c, s) {
  let best = null, bestV = Infinity;
  for (const a of attackers(board, r, c, s)) {
    const v = CP[Math.abs(board[a[0]][a[1]])];
    if (v < bestV) { bestV = v; best = a; }
  }
  return best;
}

/**
 * Static exchange evaluation of a move, in centipawns for the mover: what the
 * capture sequence on the destination square nets if both sides keep taking
 * with their cheapest piece and may stop whenever that is better. For a move
 * to an empty square it is zero or negative — negative means the piece is
 * simply lost there.
 */
export function seeMove(board, mv) {
  const b = board.map(row => row.slice());
  const [fr, fc] = mv.from, [tr, tc] = mv.to;
  let side = Math.sign(b[fr][fc]);
  let sitting = Math.abs(b[fr][fc]);
  const gain = [CP[Math.abs(b[tr][tc])]];
  if (mv.enPassant) { gain[0] = CP[1]; b[fr][tc] = 0; }
  b[fr][fc] = 0;
  b[tr][tc] = side * sitting;

  let d = 0;
  while (true) {
    side = -side;
    const a = leastAttacker(b, tr, tc, side);
    if (!a) break;
    const t = Math.abs(b[a[0]][a[1]]);
    // A king cannot take a piece that is still defended.
    if (t === 6 && attackers(b, tr, tc, -side).length) break;
    d++;
    gain[d] = CP[sitting] - gain[d - 1];
    b[a[0]][a[1]] = 0;
    b[tr][tc] = side * t;
    sitting = t;
  }
  while (d > 0) { gain[d - 1] = -Math.max(-gain[d - 1], gain[d]); d--; }
  return gain[0];
}

/**
 * Captures `side` could make right now that win material, keyed by the square
 * of the piece that would be lost: Map(sq → {move, gain, target}).
 * Asking about the side that is NOT to move answers "what is threatened".
 */
export function captureThreats(state, side) {
  const out = new Map();
  for (const m of getLegalMoves(state, side)) {
    if (!m.captured && !m.enPassant) continue;
    if (Math.abs(m.captured) === 6) continue;
    if (m.promotion && Math.abs(m.piece) !== 5) continue;
    const g = seeMove(state.board, m);
    if (g <= 0) continue;
    const target = [m.enPassant ? m.from[0] : m.to[0], m.to[1]];
    const key = target[0] * 8 + target[1];
    const cur = out.get(key);
    if (!cur || g > cur.gain) out.set(key, { move: m, gain: g, target });
  }
  return out;
}

// ── Notation ───────────────────────────────────────────────────────────────

/** Standard algebraic notation with piece glyphs, e.g. "♘f3", "exd5", "O-O". */
export function toSAN(state, side, mv) {
  if (mv.castle) return mv.castle === 'K' ? 'O-O' : 'O-O-O';

  const file = c => String.fromCharCode(97 + c);
  const [fr, fc] = mv.from, [tr, tc] = mv.to;
  const pt = Math.abs(state.board[fr][fc]);
  const capture = mv.captured !== 0 || mv.enPassant;

  let san = '';
  if (pt === 1) {
    if (capture) san += file(fc) + 'x';
    san += sqName(tr, tc);
    if (mv.promotion) san += '=' + PIECE_GLYPHS[Math.abs(mv.piece)];
  } else {
    san += PIECE_GLYPHS[pt];
    // Disambiguate when another piece of the same kind can reach the square.
    const rivals = getLegalMoves(state, side).filter(o =>
      Math.abs(state.board[o.from[0]][o.from[1]]) === pt &&
      same(o.to, mv.to) && !same(o.from, mv.from));
    if (rivals.length) {
      const sameFile = rivals.some(o => o.from[1] === fc);
      const sameRank = rivals.some(o => o.from[0] === fr);
      if (!sameFile) san += file(fc);
      else if (!sameRank) san += String(8 - fr);
      else san += sqName(fr, fc);
    }
    if (capture) san += 'x';
    san += sqName(tr, tc);
  }

  const after = makeMove(state, mv);
  const them = opposite(side);
  if (isInCheck(after, them)) san += getLegalMoves(after, them).length === 0 ? '#' : '+';
  return san;
}

/** Engine PV strings ("e2e4", "e7e8q") → move objects, as far as they are legal. */
export function uciToMoves(state, side, strs) {
  const out = [];
  let st = state, s = side;
  for (const u of strs || []) {
    const fc = u.charCodeAt(0) - 97, fr = 8 - +u[1];
    const tc = u.charCodeAt(2) - 97, tr = 8 - +u[3];
    const promo = u[4] ? { n: 2, b: 3, r: 4, q: 5 }[u[4]] : 0;
    const mv = getLegalMoves(st, s).find(m =>
      m.from[0] === fr && m.from[1] === fc && m.to[0] === tr && m.to[1] === tc &&
      (promo ? Math.abs(m.piece) === promo : !m.promotion));
    if (!mv) break;
    out.push(mv);
    st = makeMove(st, mv);
    s = opposite(s);
  }
  return out;
}

/** Every position along a line: states[k] is the board after k moves. */
export function walkLine(start, side, moves) {
  const states = [start], sides = [side];
  let st = start, s = side;
  for (const mv of moves) {
    st = makeMove(st, mv);
    s = opposite(s);
    st._sideToMove = s;
    states.push(st);
    sides.push(s);
  }
  return { states, sides };
}

// ── What a move does ───────────────────────────────────────────────────────

const lower = t => (t ? t.charAt(0).toLowerCase() + t.slice(1) : t);
const cap = t => t.charAt(0).toUpperCase() + t.slice(1);
const article = name => (name === 'queen' || name === 'king' ? 'the ' : 'a ') + name;

function slideSquares(board, r, c) {
  const p = board[r][c], t = Math.abs(p), s = Math.sign(p);
  const dirs = t === 3 ? BISHOP_D : t === 4 ? ROOK_D : t === 5 ? KING_D : [];
  const out = [];
  for (const [dr, dc] of dirs) {
    let nr = r + dr, nc = c + dc;
    while (on(nr, nc)) {
      if (Math.sign(board[nr][nc]) === s) break;
      out.push([nr, nc]);
      if (board[nr][nc] !== 0) break;
      nr += dr; nc += dc;
    }
  }
  return out;
}

function isPassed(board, r, c, s) {
  for (let rr = r - s; rr >= 0 && rr < 8; rr -= s) {
    for (const cc of [c - 1, c, c + 1]) {
      if (on(rr, cc) && board[rr][cc] === -s) return false;
    }
  }
  return true;
}

/**
 * Everything worth saying about one move.
 *
 * @param {object} before  position the move is played from
 * @param {string} side    'white' | 'black', the mover
 * @param {object} mv      the move
 * @param {object} [ctx]   { you: 1|-1|0 — whose eyes the text is written for,
 *                           gamePly: plies played before this move }
 * @returns {{san, after, check, mate, notes: {tone, text, arrows, squares, key}[]}}
 *   tone is from the MOVER's point of view: 'good', 'bad' or 'info'.
 *   Marks refer to the position after the move.
 */
export function describeMove(before, side, mv, ctx = {}) {
  const s = sgn(side), them = opposite(side);
  const you = ctx.you || 0;
  const gamePly = ctx.gamePly ?? 99;
  const B = before.board;
  const after = makeMove(before, mv);
  after._sideToMove = them;
  const A = after.board;
  const [fr, fc] = mv.from, [tr, tc] = mv.to;
  const mover = Math.abs(B[fr][fc]);            // a pawn, even when it promotes
  const moved = Math.abs(A[tr][tc]);
  const notes = [];
  const add = (tone, text, marks = {}, key = '') =>
    notes.push({ tone, text, arrows: marks.arrows || [], squares: marks.squares || [], key });

  // Whose piece, in words. Written for the reader when we know who that is.
  const mine   = you === s ? 'your ' : you === -s ? 'its ' : 'the ';
  const theirs = you === -s ? 'your ' : 'the ';
  const own = (b, r, c) => `${mine}${NAME[Math.abs(b[r][c])]} on ${sqName(r, c)}`;
  const foe = (b, r, c) => `${theirs}${NAME[Math.abs(b[r][c])]} on ${sqName(r, c)}`;

  const check = isInCheck(after, them);
  const replies = getLegalMoves(after, them);
  const mate = check && replies.length === 0;

  if (mate) {
    const k = findKing(A, them);
    add('good', 'Checkmate — the king is attacked and has no way out.',
        { squares: [{ sq: k, kind: 'danger' }], arrows: attackers(A, k[0], k[1], s).map(a => ({ from: a, to: k, kind: 'attack' })) }, 'mate');
    return { san: toSAN(before, side, mv), after, check, mate, notes };
  }
  if (!check && replies.length === 0) {
    add('info', 'Stalemate — the opponent has no legal move, so the game is drawn.', {}, 'stalemate');
    return { san: toSAN(before, side, mv), after, check, mate, notes };
  }

  // ── Capture ──
  const capSq = mv.enPassant ? [fr, tc] : [tr, tc];
  const victim = mv.enPassant ? 1 : Math.abs(mv.captured);
  if (victim) {
    const net = seeMove(B, mv);
    const what = `${theirs}${NAME[victim]} on ${sqName(capSq[0], capSq[1])}`;
    const marks = { squares: [{ sq: [tr, tc], kind: net >= -60 ? 'good' : 'danger' }] };
    const guarded = attackers(A, tr, tc, -s).length > 0;
    const prev = before.lastMove;
    const pair = (a, b) => (a === b ? `a trade of ${NAME[a]}s` : `${article(NAME[b])} for ${article(NAME[a])}`);
    if (prev && prev.captured && same(prev.to, [tr, tc]) && net >= -60) {
      // Taking back is the second half of an exchange, not a windfall.
      const gave = Math.abs(prev.captured);
      add(CP[victim] > CP[gave] + 60 ? 'good' : 'info',
          `Takes back on ${sqName(tr, tc)}, completing the exchange: ${pair(gave, victim)}.`, marks, 'cap');
    } else if (net >= CP[victim] - 40) {
      add('good', `Wins ${what} — ${guarded ? 'taking back would cost more than it gains' : 'nothing was defending it'}.`, marks, 'cap');
    } else if (net > 60) {
      add('good', `Takes ${what} and comes out ahead in the exchange: ${article(NAME[victim])} for ${article(NAME[mover])}.`, marks, 'cap');
    } else if (net >= -60) {
      add('info', `Offers an even exchange: ${pair(mover, victim)}.`, marks, 'cap');
    } else {
      const rec = leastAttacker(A, tr, tc, -s);
      if (rec) marks.arrows = [{ from: rec, to: [tr, tc], kind: 'attack' }];
      add('bad', `Takes ${what}, but ${mine}${NAME[moved]} is taken back: ${article(NAME[mover])} for ${article(NAME[victim])}.`, marks, 'cap');
    }
  }

  if (mv.promotion) add('good', `Promotes the pawn to ${article(NAME[moved])}.`, { squares: [{ sq: [tr, tc], kind: 'good' }] }, 'promo');

  if (mv.castle) {
    const rookC = mv.castle === 'K' ? 5 : 3;
    add('good', 'Castles: the king goes behind its pawns and the rook comes toward the centre.',
        { squares: [{ sq: [tr, tc], kind: 'good' }, { sq: [tr, rookC], kind: 'good' }] }, 'castle');
  }

  // ── Check ──
  const enemyKing = findKing(A, them);
  if (check && enemyKing) {
    const givers = attackers(A, enemyKing[0], enemyKing[1], s);
    const direct = givers.some(g => same(g, [tr, tc]));
    const arrows = givers.map(g => ({ from: g, to: enemyKing, kind: 'attack' }));
    const squares = [{ sq: enemyKing, kind: 'danger' }];
    if (!direct) {
      const g = givers[0];
      add('good', `Discovered check: moving out of the way lets ${own(A, g[0], g[1])} attack the king.`, { arrows, squares }, 'check');
    } else if (givers.length > 1) {
      add('good', 'Double check — two pieces attack the king at once, so it has to move.', { arrows, squares }, 'check');
    } else {
      add('good', `Check — ${theirs}king has to deal with it before anything else.`, { arrows, squares }, 'check');
    }
  }

  // ── What the move leaves hanging ──
  const exposedBefore = captureThreats(before, them);
  const exposedAfter  = captureThreats(after, them);
  const hanging = [...exposedAfter.entries()].sort((a, b) => b[1].gain - a[1].gain);
  let shown = 0;
  for (const [key, th] of hanging) {
    if (shown >= 2) break;
    const [r, c] = th.target;
    const by = th.move.from;
    const marks = { arrows: [{ from: by, to: th.move.to, kind: 'attack' }], squares: [{ sq: [r, c], kind: 'danger' }] };
    const taker = `${theirs}${NAME[Math.abs(A[by[0]][by[1]])]}`;
    const defended = attackers(A, r, c, s).length > 0;
    if (r === tr && c === tc) {
      if (victim) continue;                 // the capture note has already weighed the recapture
      const why = !defended ? 'nothing defends it'
        : CP[Math.abs(A[by[0]][by[1]])] < CP[moved] ? `${taker} is worth less than it` : 'it is attacked more times than it is defended';
      add('bad', `${cap(own(A, r, c))} is not safe: ${taker} can take it, and ${why}.`, marks, 'hang' + key);
    } else if (exposedBefore.has(key)) {
      add('bad', `Leaves ${own(A, r, c)} under attack — ${taker} can still take it.`, marks, 'hang' + key);
    } else {
      add('bad', `Unguards ${own(A, r, c)}: ${taker} can now take it${defended ? ' and win material' : ' for free'}.`, marks, 'hang' + key);
    }
    shown++;
  }

  // ── What the move rescues ──
  for (const [key, th] of exposedBefore) {
    if (exposedAfter.has(key)) continue;
    const [r, c] = th.target;
    const by = th.move.from;
    if (r === fr && c === fc) {
      if (exposedAfter.has(tr * 8 + tc)) continue;
      if (victim && same(capSq, by)) continue;          // the capture note already says it
      add('good', `Moves ${mine}${NAME[mover]} out of the attack from ${theirs}${NAME[Math.abs(B[by[0]][by[1]])]}.`,
          { arrows: [{ from: by, to: [fr, fc], kind: 'attack' }], squares: [{ sq: [tr, tc], kind: 'good' }] }, 'save');
    } else if (A[r][c] === B[r][c] && A[r][c] !== 0) {
      if (victim && same(capSq, by)) {
        add('good', `Removes the piece that was attacking ${own(A, r, c)}.`, { squares: [{ sq: [r, c], kind: 'good' }] }, 'save');
      } else if (attackers(A, r, c, s).some(a => same(a, [tr, tc])) && !attackers(B, r, c, s).some(a => same(a, [fr, fc]))) {
        add('good', `Protects ${own(A, r, c)}, which was under attack.`,
            { arrows: [{ from: [tr, tc], to: [r, c], kind: 'defend' }], squares: [{ sq: [r, c], kind: 'good' }] }, 'save');
      } else {
        add('good', `Deals with the attack on ${own(A, r, c)}.`, { squares: [{ sq: [r, c], kind: 'good' }] }, 'save');
      }
    }
  }

  // ── A threat of mate ──
  if (!check) {
    for (const m of getLegalMoves(after, side)) {
      const next = makeMove(after, m);
      if (isInCheck(next, them) && getLegalMoves(next, them).length === 0) {
        add('good', `Threatens checkmate next move with ${toSAN(after, side, m)}.`,
            { arrows: [{ from: m.from, to: m.to, kind: 'attack' }], squares: [{ sq: enemyKing, kind: 'danger' }] }, 'matethreat');
        break;
      }
    }
  }

  // ── New threats ──
  const threatsBefore = captureThreats(before, side);
  const threatsAfter  = check ? new Map() : captureThreats(after, side);
  const fresh = [...threatsAfter.entries()]
    .filter(([key]) => !threatsBefore.has(key))
    .sort((a, b) => b[1].gain - a[1].gain);
  const fromMoved = fresh.filter(([, th]) => same(th.move.from, [tr, tc]));
  const mark = list => ({
    arrows: list.map(([, th]) => ({ from: th.move.from, to: th.target, kind: 'attack' })),
    squares: list.map(([, th]) => ({ sq: th.target, kind: 'danger' })),
  });
  if (fromMoved.length >= 2) {
    const [a, b] = fromMoved;
    add('good', `Fork: ${mine}${NAME[moved]} attacks ${foe(A, a[1].target[0], a[1].target[1])} and ${foe(A, b[1].target[0], b[1].target[1])} at the same time — only one can be saved.`,
        mark(fromMoved.slice(0, 2)), 'threat');
  } else {
    for (const entry of fresh.slice(0, 2)) {
      const th = entry[1];
      const [r, c] = th.target;
      const undefended = attackers(A, r, c, -s).length === 0;
      const how = undefended ? 'nothing defends it'
        : CP[Math.abs(A[th.move.from[0]][th.move.from[1]])] < CP[Math.abs(A[r][c])] ? 'by a piece worth less' : 'more times than it is defended';
      if (same(th.move.from, [tr, tc])) {
        add('good', `Threatens ${foe(A, r, c)} — ${undefended ? how : 'it is attacked ' + how}.`, mark([entry]), 'threat' + entry[0]);
      } else {
        add('good', `Uncovers an attack on ${foe(A, r, c)} from ${own(A, th.move.from[0], th.move.from[1])}.`, mark([entry]), 'threat' + entry[0]);
      }
    }
  }

  // ── Pins and skewers by the piece that moved ──
  if (moved >= 3 && moved <= 5) {
    const dirs = moved === 3 ? BISHOP_D : moved === 4 ? ROOK_D : KING_D;
    for (const [dr, dc] of dirs) {
      let nr = tr + dr, nc = tc + dc, first = null;
      while (on(nr, nc)) {
        const p = A[nr][nc];
        if (p !== 0) {
          if (Math.sign(p) === s) break;
          if (!first) { if (Math.abs(p) === 6) break; first = [nr, nc]; }
          else {
            const x = Math.abs(A[first[0]][first[1]]), y = Math.abs(p);
            const marks = { arrows: [{ from: [tr, tc], to: [nr, nc], kind: 'line' }], squares: [{ sq: first, kind: 'danger' }] };
            if (y === 6 && x >= 2) {
              add('good', `Pins ${foe(A, first[0], first[1])} to the king — it cannot legally move.`, marks, 'pin');
            } else if (x >= 2 && CP[y] > CP[x] + 50 && CP[y] > CP[moved] + 50) {
              add('good', `Pins ${foe(A, first[0], first[1])} to the ${NAME[y]} — if it moves, the ${NAME[y]} is lost.`, marks, 'pin');
            } else if (CP[x] > CP[y] + 50 && CP[x] > CP[moved] + 50 && y >= 2) {
              add('good', `Skewer: ${foe(A, first[0], first[1])} must move, and the ${NAME[y]} behind it is then attacked.`, marks, 'pin');
            }
            break;
          }
        }
        nr += dr; nc += dc;
      }
    }
  }

  // ── Position ──
  const homeRow = s > 0 ? 7 : 0;
  const rankFromHome = s > 0 ? 7 - tr : tr;       // 0 = own back rank

  if ((mover === 2 || mover === 3) && fr === homeRow && tr !== homeRow && !mv.captured) {
    const rim = mover === 2 && (tc === 0 || tc === 7);
    add(rim ? 'info' : 'good',
        `Develops ${mine}${NAME[mover]}${rim ? ' — though on the edge of the board a knight reaches only half as many squares' : ', bringing a new piece into the game'}.`,
        { squares: [{ sq: [tr, tc], kind: rim ? 'focus' : 'good' }] }, 'dev');
  }

  if (mover === 1 && !victim && (tr === 3 || tr === 4) && (tc === 3 || tc === 4)) {
    const ctl = [[tr - s, tc - 1], [tr - s, tc + 1]].filter(([r, c]) => on(r, c));
    add('good', `Puts a pawn in the centre, where it claims space and guards ${ctl.map(([r, c]) => sqName(r, c)).join(' and ')}.`,
        { squares: ctl.map(sq => ({ sq, kind: 'focus' })) }, 'centre');
  }

  if (mover === 1 && rankFromHome >= 4 && !mv.promotion && isPassed(A, tr, tc, s)) {
    const left = 7 - rankFromHome;
    add('good', `Advances a passed pawn — no enemy pawn can stop it, and it is ${left} square${left === 1 ? '' : 's'} from promoting.`,
        { arrows: [{ from: [tr, tc], to: [s > 0 ? 0 : 7, tc], kind: 'line' }] }, 'passed');
  }

  if (mover === 4 && !victim) {
    let ownPawn = false, enemyPawn = false;
    for (let r = 0; r < 8; r++) { if (A[r][tc] === s) ownPawn = true; if (A[r][tc] === -s) enemyPawn = true; }
    if (!ownPawn && fc !== tc) {
      add('good', `Puts the rook on ${enemyPawn ? 'a half-open' : 'an open'} file, where no pawn of its own blocks it.`,
          { arrows: [{ from: [tr, tc], to: [s > 0 ? 0 : 7, tc], kind: 'line' }] }, 'file');
    }
  }

  // A line opened for another long-range piece.
  {
    let best = null;
    for (let r = 0; r < 8; r++) for (let c = 0; c < 8; c++) {
      const p = B[r][c];
      if (Math.sign(p) !== s || Math.abs(p) < 3 || Math.abs(p) > 5) continue;
      if ((r === fr && c === fc) || A[r][c] !== p) continue;
      const was = slideSquares(B, r, c), now = slideSquares(A, r, c);
      const gain = now.length - was.length;
      if (gain >= 3 && (!best || gain > best.gain)) {
        best = { gain, r, c, opened: now.filter(q => !was.some(w => same(w, q))) };
      }
    }
    if (best && !mv.castle) {
      add('good', `Opens a line for ${own(A, best.r, best.c)}.`,
          { squares: best.opened.map(sq => ({ sq, kind: 'focus' })).concat([{ sq: [best.r, best.c], kind: 'good' }]) }, 'open');
    }
  }

  if (mover === 5 && gamePly < 12 && fr === homeRow && !victim && !check) {
    add('info', 'Brings the queen out early. It can be chased by smaller pieces, and each time it runs the opponent develops for free.',
        { squares: [{ sq: [tr, tc], kind: 'focus' }] }, 'earlyq');
  }

  if (mover === 6 && !mv.castle) {
    const had = s > 0 ? (before.wKc || before.wQc) : (before.bKc || before.bQc);
    let queens = 0;
    for (let r = 0; r < 8; r++) for (let c = 0; c < 8; c++) if (Math.abs(A[r][c]) === 5) queens++;
    if (had && queens > 0) {
      add('bad', 'Moves the king, so castling is no longer possible for the rest of the game.',
          { squares: [{ sq: [tr, tc], kind: 'danger' }] }, 'nocastle');
    }
  }

  return { san: toSAN(before, side, mv), after, check, mate, notes };
}

// ── Material along a line ──────────────────────────────────────────────────

function counts(board) {
  const w = [0, 0, 0, 0, 0, 0, 0], b = [0, 0, 0, 0, 0, 0, 0];
  for (let r = 0; r < 8; r++) for (let c = 0; c < 8; c++) {
    const p = board[r][c];
    if (p > 0) w[p]++; else if (p < 0) b[-p]++;
  }
  return { w, b };
}

// `minor` counts knights and bishops that cannot honestly be told apart —
// when both kinds came off and one was won back, "a piece" is the truth.
function listPieces(lost, minor = 0) {
  const parts = [];
  for (let t = 5; t >= 1; t--) {
    if (t === 1 && minor) parts.push(minor === 1 ? 'a piece' : `${['', '', 'two', 'three', 'four'][minor]} pieces`);
    if (lost[t] === 1) parts.push(article(NAME[t]));
    else if (lost[t] > 1) parts.push(`${['', '', 'two', 'three', 'four'][lost[t]] || lost[t]} ${NAME[t]}s`);
  }
  if (parts.length <= 1) return parts[0] || '';
  return parts.slice(0, -1).join(', ') + ' and ' + parts[parts.length - 1];
}

/**
 * What changed hands between two boards, for the side with sign `me`.
 * pts > 0 means `me` came out ahead (pawn = 1 … queen = 9).
 */
export function materialSwing(b0, b1, me) {
  const c0 = counts(b0), c1 = counts(b1);
  const [m0, m1] = me > 0 ? [c0.w, c1.w] : [c0.b, c1.b];
  const [t0, t1] = me > 0 ? [c0.b, c1.b] : [c0.w, c1.w];
  const mine = [0, 0, 0, 0, 0, 0, 0], theirs = [0, 0, 0, 0, 0, 0, 0];
  let pts = 0;
  for (let t = 1; t <= 5; t++) {
    pts += (m1[t] - m0[t]) * PTS[t] - (t1[t] - t0[t]) * PTS[t];
    mine[t] = Math.max(0, m0[t] - m1[t]);
    theirs[t] = Math.max(0, t0[t] - t1[t]);
  }
  // Report the net result, not every piece that came off along the way: like
  // for like cancels, and so does a bishop for a knight.
  const cancel = (i, j) => { const n = Math.min(mine[i], theirs[j]); mine[i] -= n; theirs[j] -= n; return n; };
  const minorsOff = l => (l[2] > 0 ? 1 : 0) + (l[3] > 0 ? 1 : 0);
  const blurred = (minorsOff(mine) === 2 && theirs[2] + theirs[3] > 0) ||
                  (minorsOff(theirs) === 2 && mine[2] + mine[3] > 0);
  for (let t = 1; t <= 5; t++) cancel(t, t);
  const crossed = cancel(2, 3) + cancel(3, 2) > 0;
  let myMinors = 0, theirMinors = 0;
  if (blurred || crossed) {
    myMinors = mine[2] + mine[3]; mine[2] = mine[3] = 0;
    theirMinors = theirs[2] + theirs[3]; theirs[2] = theirs[3] = 0;
  }
  const lostMine = listPieces(mine, myMinors), lostTheirs = listPieces(theirs, theirMinors);
  let words = null;
  if (lostMine && lostTheirs) {
    words = pts < 0 ? `gives up ${lostMine} for ${lostTheirs}`
          : pts > 0 ? `wins ${lostTheirs} for ${lostMine}`
          : `trades ${lostMine} for ${lostTheirs}`;
  } else if (lostMine) words = `loses ${lostMine}`;
  else if (lostTheirs) words = `wins ${lostTheirs}`;
  return { pts, words };
}

// The engine's line can stop in the middle of an exchange. Finish it with the
// obvious winning captures, so material is counted on a settled board.
function settle(state, side) {
  let st = state, s = side;
  for (let i = 0; i < 6; i++) {
    let best = null;
    for (const th of captureThreats(st, s).values()) if (!best || th.gain > best.gain) best = th;
    if (!best) break;
    st = makeMove(st, best.move);
    s = opposite(s);
  }
  return st;
}

// ── Grading a move against the engine's analysis ───────────────────────────

export const GRADES = {
  best:       { label: 'Best move',  tone: 'good' },
  book:       { label: 'Book move',  tone: 'good' },
  forced:     { label: 'Only move',  tone: 'info' },
  excellent:  { label: 'Excellent',  tone: 'good' },
  good:       { label: 'Good',       tone: 'good' },
  inaccuracy: { label: 'Inaccuracy', tone: 'warn' },
  mistake:    { label: 'Mistake',    tone: 'bad'  },
  blunder:    { label: 'Blunder',    tone: 'bad'  },
};
const WEAK = { inaccuracy: 1, mistake: 1, blunder: 1 };

const cpOf = l => (l.mateIn != null ? (l.mateIn > 0 ? 10000 : -10000) : l.score);
// Winning chances from a centipawn score — the usual logistic fit.
const winChance = cp => 1 / (1 + Math.exp(-0.00368 * Math.max(-3000, Math.min(3000, cp))));

export function formatEval(l) {
  if (l.mateIn != null) return l.mateIn > 0 ? `mate in ${l.mateIn}` : `mated in ${-l.mateIn}`;
  const p = l.score / 100;
  return (p >= 0 ? '+' : '−') + Math.abs(p).toFixed(1);
}

/**
 * The coach's verdict on the player's move.
 *
 * @param {object} r
 *   before, side, move   the position, the mover and what they played
 *   best   {move, score, mateIn, pv}   the engine's choice; pv starts with it
 *   played {score, mateIn, pv}         the engine's view of the move played;
 *                                      pv is the continuation AFTER it
 *   gamePly, legalCount, book, opening
 * @returns {{grade, label, tone, loss, headline, sections}}
 *   Each section is one line that can be stepped through on the board:
 *   { id, title, line: {start, side, moves}, items: [{tone, text, step, arrows, squares}] }
 *   An item's marks belong to the position after `step` moves of its line.
 */
export function reviewMove(r) {
  const { before, side, move, best, played } = r;
  const s = sgn(side), them = opposite(side);
  const ctx = { you: s, gamePly: r.gamePly ?? 99 };
  const isBest = sameMove(move, best.move);

  const bestCp = cpOf(best), playedCp = Math.min(cpOf(played), bestCp);
  const drop = winChance(bestCp) - winChance(playedCp);
  const loss = Math.max(0, (Math.max(-1500, Math.min(1500, bestCp)) - Math.max(-1500, Math.min(1500, playedCp))) / 100);

  let grade;
  if (r.legalCount === 1) grade = 'forced';
  else if (isBest) grade = 'best';
  else if (drop >= 0.15) grade = 'blunder';
  else if (drop >= 0.10) grade = 'mistake';
  else if (drop >= 0.05) grade = 'inaccuracy';
  else if (drop >= 0.02) grade = 'good';
  else grade = 'excellent';
  // Mate is a fact, not a matter of degree.
  const allowsMate = played.mateIn != null && played.mateIn < 0 && !(best.mateIn != null && best.mateIn < 0);
  const missesMate = best.mateIn != null && best.mateIn > 0 && !(played.mateIn != null && played.mateIn > 0);
  if (allowsMate) grade = 'blunder';
  else if (missesMate && !isBest) grade = playedCp >= 500 ? 'inaccuracy' : 'mistake';
  if (r.book && !WEAK[grade] && grade !== 'forced') grade = 'book';

  const me = describeMove(before, side, move, ctx);
  const playedLine = { start: before, side, moves: [move, ...(played.pv || [])] };
  const bestLine = { start: before, side, moves: best.pv && best.pv.length ? best.pv : [best.move] };
  const endOf = line => {
    const w = walkLine(line.start, line.side, line.moves);
    const n = w.states.length - 1;
    return settle(w.states[n], w.sides[n]).board;
  };
  const swingPlayed = materialSwing(before.board, endOf(playedLine), s);
  const swingBest = materialSwing(before.board, endOf(bestLine), s);
  const gap = swingPlayed.pts - swingBest.pts;
  // A material story is told only when the engine's score backs it.
  const materialTold = gap <= -1 && bestCp - playedCp >= 55 * -gap;

  const toItem = step => n => ({ tone: n.tone, text: n.text, step, arrows: n.arrows, squares: n.squares });
  const sections = [];
  const weak = !!WEAK[grade];

  // ── The move played ──
  const mineItems = me.notes.slice(0, 4).map(toItem(1));
  let replySan = null;
  if (!me.mate && played.pv && played.pv.length) {
    const reply = played.pv[0];
    const rd = describeMove(me.after, them, reply, ctx);
    replySan = rd.san;
    const first = rd.notes.find(n => n.tone === 'good') || rd.notes[0];
    // Only a forcing reply "shows the problem"; a developing move does not.
    const sharp = weak && !!first && /^(cap|check|mate|matethreat|threat|pin|promo)/.test(first.key);
    const lead = sharp ? `The reply ${rd.san} shows the problem.` : `The engine expects ${rd.san} in reply.`;
    mineItems.push({
      tone: sharp ? 'bad' : 'info',
      text: first ? `${lead} ${first.text}` : lead,
      step: 2,
      arrows: (first ? first.arrows : []).concat([{ from: reply.from, to: reply.to, kind: 'move' }]),
      squares: first ? first.squares : [],
    });
    if (weak && materialTold && swingPlayed.words && playedLine.moves.length > 2) {
      mineItems.push({ tone: 'bad', text: `Played out, this line ${swingPlayed.words}. Step through it with the arrows.`,
                       step: playedLine.moves.length, arrows: [], squares: [] });
    }
  }
  if (!mineItems.length) mineItems.push({ tone: 'info', text: 'A quiet move: it makes no threat and leaves nothing hanging.', step: 1, arrows: [], squares: [] });
  sections.push({ id: 'played', title: `You: ${me.san}`, line: playedLine, items: mineItems });

  // ── The stronger move ──
  let better = null;
  if (!isBest && grade !== 'forced' && grade !== 'book') {
    better = describeMove(before, side, best.move, ctx);
    const items = better.notes.filter(n => n.tone !== 'bad').slice(0, 3).map(toItem(1));
    if (!items.length) items.push({ tone: 'info', text: 'A quieter move that keeps everything protected and improves the position.', step: 1, arrows: [], squares: [] });
    if (materialTold && swingBest.pts > 0 && swingBest.words) {
      items.push({ tone: 'good', text: `Played out, this line ${swingBest.words}.`, step: bestLine.moves.length, arrows: [], squares: [] });
    }
    items.push({ tone: 'info', step: 1, arrows: [], squares: [],
                 text: `The engine scores it ${formatEval(best)} for you, against ${formatEval({ score: Math.min(played.score, best.score), mateIn: played.mateIn })} for ${me.san}.` });
    sections.push({ id: 'better', title: `${grade === 'excellent' ? 'Also good' : 'Stronger'}: ${better.san}`, line: bestLine, items });
  }

  // ── One sentence that answers "why?" ──
  const good1 = me.notes.find(n => n.tone === 'good');
  const bad1 = me.notes.find(n => n.tone === 'bad');
  let headline;
  if (me.mate) headline = 'Checkmate. Nothing could be better.';
  else if (grade === 'forced') headline = 'It was the only legal move.';
  else if (grade === 'book') headline = `Opening theory${r.opening ? ` — ${r.opening}` : ''}. ${good1 ? good1.text : 'Masters play this here.'}`;
  else if (grade === 'best') headline = good1 ? `The engine would play the same. ${good1.text}` : 'Exactly what the engine would play.';
  else if (!weak) {
    headline = (good1 ? good1.text : 'A sound move.') +
      (loss >= 0.15 ? ` ${better.san} was a little stronger.` : ` ${better.san} is the engine's choice, but there is almost nothing between them.`);
  } else if (allowsMate) {
    headline = `It allows checkmate in ${-played.mateIn}${replySan ? `, starting with ${replySan}` : ''}.`;
  } else if (missesMate) {
    headline = `It misses checkmate in ${best.mateIn}, starting with ${better.san}.`;
  } else if (materialTold && swingPlayed.pts < 0 && swingPlayed.words) {
    headline = `It ${swingPlayed.words}${replySan ? ` after ${replySan}` : ''}.`;
  } else if (materialTold && swingBest.pts > 0 && swingBest.words) {
    headline = `It misses a chance: ${better.san} ${swingBest.words}.`;
  } else if (bad1) {
    headline = `${bad1.text} ${better.san} was stronger.`;
  } else {
    const why = better.notes.find(n => n.tone === 'good');
    headline = `It gives away about ${loss.toFixed(1)} pawn${loss.toFixed(1) === '1.0' ? '' : 's'} of advantage. ${better.san} was stronger${why ? ': it ' + lower(why.text) : '.'}`;
  }
  // A sound move that leaves something en prise needs a word, or the red
  // marks next to a good grade look like a contradiction.
  if (!weak && bad1 && grade !== 'forced' && !me.mate) {
    headline += bad1.key === 'cap'
      ? ' It gives up material on purpose — step through the line to see what comes back.'
      : ' The red marks show the risk; the line shows why it holds.';
  }

  return { grade, label: GRADES[grade].label, tone: GRADES[grade].tone, loss, san: me.san, headline, sections };
}

/**
 * Why the engine played its move, and what the player now has to watch.
 *
 * @param {object} r  { before, side (the engine's), move, pv (moves after it), gamePly }
 * @returns {{san, headline, section}}
 */
export function explainReply(r) {
  const { before, side, move } = r;
  const s = sgn(side);
  const d = describeMove(before, side, move, { you: -s, gamePly: r.gamePly ?? 99 });
  // From the player's side of the board the engine's good news is a warning.
  // Only what bites is a warning: a threat is, a developing move is not.
  const sharp = /^(cap|check|mate|matethreat|threat|pin|promo)/;
  const toneFor = n => (n.tone === 'bad' ? 'good' : n.tone === 'good' && sharp.test(n.key) ? 'warn' : 'info');
  const items = d.notes.slice(0, 4).map(n => ({ tone: toneFor(n), text: n.text, step: 1, arrows: n.arrows, squares: n.squares, key: n.key }));

  // Anything of the player's that was already hanging and still is.
  if (!d.mate) {
    for (const [key, th] of captureThreats(d.after, side)) {
      if (items.some(i => i.key === 'threat' + key || i.key === 'threat' || i.key === 'cap')) continue;
      if (items.length >= 5) break;
      const [tr, tc] = th.target;
      items.push({
        tone: 'warn', step: 1, key: 'still' + key,
        text: `Your ${NAME[Math.abs(d.after.board[tr][tc])]} on ${sqName(tr, tc)} is still under attack.`,
        arrows: [{ from: th.move.from, to: th.target, kind: 'attack' }],
        squares: [{ sq: th.target, kind: 'danger' }],
      });
    }
  }
  if (!items.length) {
    items.push({ tone: 'info', step: 1, arrows: [], squares: [],
                 text: 'A quiet move with no direct threat — it improves a piece and waits.' });
  }
  const first = d.notes[0];
  const headline = first ? first.text : 'A quiet move with no direct threat.';
  const line = { start: before, side, moves: [move, ...(r.pv || [])] };
  return { san: d.san, headline, mate: d.mate, section: { id: 'reply', title: `Engine: ${d.san}`, line, items } };
}

// ── Looking at a piece ─────────────────────────────────────────────────────

/**
 * Where a piece is safe to go. For each of its legal moves, the squares on
 * which it would simply be lost.
 */
export function unsafeMoves(state, moves) {
  return moves.filter(mv => !mv.castle && seeMove(state.board, mv) <= -90);
}

/**
 * What an enemy piece is doing: everything of `you` it attacks, and which of
 * those it could actually win.
 */
export function inspectPiece(state, r, c, you) {
  const B = state.board;
  const p = B[r][c];
  const s = Math.sign(p);
  const side = s > 0 ? 'white' : 'black';
  const winning = captureThreats(state, side);
  const arrows = [], squares = [{ sq: [r, c], kind: 'focus' }];
  const hits = [];
  for (let tr = 0; tr < 8; tr++) for (let tc = 0; tc < 8; tc++) {
    const q = B[tr][tc];
    if (Math.sign(q) !== -s || Math.abs(q) === 6) continue;
    if (!attackers(B, tr, tc, s).some(a => a[0] === r && a[1] === c)) continue;
    const th = winning.get(tr * 8 + tc);
    const wins = !!th && same(th.move.from, [r, c]);
    arrows.push({ from: [r, c], to: [tr, tc], kind: wins ? 'attack' : 'line' });
    if (wins) squares.push({ sq: [tr, tc], kind: 'danger' });
    hits.push({ name: NAME[Math.abs(q)], sq: sqName(tr, tc), wins });
  }
  const whose = you === -s ? 'your' : 'the';
  const what = `The ${NAME[Math.abs(p)]} on ${sqName(r, c)}`;
  let text;
  if (!hits.length) text = `${what} attacks none of ${whose} pieces right now.`;
  else {
    const danger = hits.filter(h => h.wins), calm = hits.filter(h => !h.wins);
    const list = hs => hs.map(h => `${whose} ${h.name} on ${h.sq}`).join(' and ');
    text = danger.length
      ? `${what} can win ${list(danger)}${calm.length ? `; it also eyes ${list(calm)}, which ${calm.length > 1 ? 'are' : 'is'} defended` : ''}.`
      : `${what} attacks ${list(calm)}, but ${calm.length > 1 ? 'they are' : 'it is'} defended well enough.`;
  }
  const protectors = attackers(B, r, c, s);
  for (const a of protectors) arrows.push({ from: a, to: [r, c], kind: 'defend' });
  const hunters = attackers(B, r, c, -s);
  text += protectors.length
    ? ` It is defended ${protectors.length === 1 ? 'once' : protectors.length + ' times'}${hunters.length ? ` and attacked ${hunters.length === 1 ? 'once' : hunters.length + ' times'}` : ''}.`
    : hunters.length ? ' Nothing defends it, and you are attacking it.' : ' Nothing defends it.';
  return { text, arrows, squares };
}
