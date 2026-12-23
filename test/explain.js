'use strict';
// Learn mode's explanations: that the reasons read off the board are true,
// and that the engine's review grades moves the way a player would expect.
//
// Usage: node test/explain.js

import { initState, makeMove, getLegalMoves, opposite } from '../js/chess.js';
import {
  describeMove, reviewMove, explainReply, uciToMoves, seeMove, captureThreats,
  materialSwing, unsafeMoves, inspectPiece, walkLine,
} from '../js/explain.js';
import { runReview } from '../js/review.js';
import { zobristOf } from '../js/engine.js';

let failures = 0;
function check(name, ok, detail) {
  if (!ok) failures++;
  console.log(`${ok ? 'PASS' : 'FAIL'}  ${name}${detail ? '  — ' + detail : ''}`);
}

// Play a list of moves ("e2e4 e7e5 …") from the starting position.
function setup(line) {
  let state = initState(), side = 'white', ply = 0;
  state._sideToMove = side;
  const keys = [...zobristOf(state, side)];
  for (const u of line.split(' ').filter(Boolean)) {
    const [mv] = uciToMoves(state, side, [u]);
    if (!mv) throw new Error(`illegal move ${u} in "${line}"`);
    state = makeMove(state, mv);
    side = opposite(side);
    state._sideToMove = side;
    keys.push(...zobristOf(state, side));
    ply++;
  }
  return { state, side, ply, keys };
}
const move = (pos, uci) => uciToMoves(pos.state, pos.side, [uci])[0];
const says = (d, re) => d.notes.some(n => re.test(n.text));
const note = (d, re) => d.notes.find(n => re.test(n.text));

// ── Reasons read off the board ─────────────────────────────────────────────
{
  const pos = setup('');
  const d = describeMove(pos.state, 'white', move(pos, 'e2e4'), { you: 1, gamePly: 0 });
  check('1.e4 takes the centre', says(d, /pawn in the centre/), d.notes.map(n => n.text).join(' | '));
  const open = note(d, /Opens a line for your bishop on f1/);
  check('1.e4 opens the bishop, and marks the diagonal', !!open && open.squares.length >= 4);
}
{
  const pos = setup('e2e4 e7e5 d1h5 b8c6');
  const d = describeMove(pos.state, 'white', move(pos, 'f1c4'), { you: 1, gamePly: 4 });
  const t = note(d, /Threatens checkmate next move with ♕xf7#/);
  check('a mate threat is named, with its arrow', !!t && t.arrows.length === 1, d.notes.map(n => n.text).join(' | '));
}
{
  const pos = setup('e2e4 e7e5 d1h5 b8c6 f1c4 g8f6');
  const d = describeMove(pos.state, 'white', move(pos, 'h5f7'), { you: 1 });
  check('checkmate is recognised', d.mate && d.san === '♕xf7#' && says(d, /^Checkmate/));
}
{
  // 7.Ne4?? in a Scandinavian: the knight goes to a square where it is lost.
  const pos = setup('e2e4 d7d5 e4d5 d8d5 b1c3 d5a5 d2d4 c7c6 g1f3 c8g4 f1e2 e7e6 e1g1 g8f6');
  const mv = move(pos, 'c3e4');
  check('SEE: a knight to an attacked, undefended square is lost', seeMove(pos.state.board, mv) === -320);
  const d = describeMove(pos.state, 'white', mv, { you: 1 });
  const h = note(d, /Your knight on e4 is not safe/);
  check('the hanging knight is reported, in red on its square',
        !!h && h.tone === 'bad' && h.squares.some(q => q.kind === 'danger' && q.sq[0] === 4 && q.sq[1] === 4));
  const knight = getLegalMoves(pos.state, 'white').filter(m => m.from[0] === 5 && m.from[1] === 2);
  check('the unsafe squares of that knight include e4', unsafeMoves(pos.state, knight).some(m => m.to[0] === 4 && m.to[1] === 4));
  const pin = describeMove(setup('e2e4 d7d5 e4d5 d8d5 b1c3 d5a5 d2d4 c7c6 g1f3').state, 'black',
                           move(setup('e2e4 d7d5 e4d5 d8d5 b1c3 d5a5 d2d4 c7c6 g1f3'), 'c8g4'), { you: 1 });
  check('a pin to the queen is seen from the other side', says(pin, /Pins your knight on f3 to the queen/));
}
{
  const pos = setup('e2e4 e7e5 g1f3 b8c6 f1b5 a7a6 b5c6');
  const d = describeMove(pos.state, 'black', move(pos, 'd7c6'), { you: 1 });
  check('a recapture is called a recapture, not a win', says(d, /Takes back on c6/) && !says(d, /Wins/),
        d.notes.map(n => n.text).join(' | '));
}
{
  const pos = setup('e2e4 e7e5 g1f3 b8c6 f1b5 a7a6 b5c6 d7c6 f3e5');
  const d = describeMove(pos.state, 'black', move(pos, 'd8d4'), { you: 1 });
  const f = note(d, /^Fork/);
  check('a fork names both targets and draws both arrows', !!f && f.arrows.length === 2 && /knight on e5/.test(f.text) && /pawn on e4/.test(f.text));
}
{
  const pos = setup('e2e4 e7e5 g1f3 b8c6 f1b5 a7a6 b5c6 d7c6 f3e5 d8d4 e5f3 d4e4');
  const d = describeMove(pos.state, 'white', move(pos, 'd1e2'), { you: 1 });
  check('a pin to the king is absolute', says(d, /Pins the queen on e4 to the king/));
  const th = captureThreats(setup('e2e4 d7d5').state, 'black');
  check('threats: after 1.e4 d5 Black threatens the e4 pawn', th.has(4 * 8 + 4));
}
{
  const a = setup('').state.board, b = setup('e2e4 d7d5 e4d5 d8d5 b1c3 d5a5').state.board;
  check('an even trade nets to nothing', materialSwing(a, b, 1).pts === 0 && materialSwing(a, b, 1).words === null);
  const c = setup('e2e4 e7e5 d1h5 b8c6 h5e5').state.board;
  const sw = materialSwing(a, c, 1);
  check('material: a pawn up reads "wins a pawn"', sw.pts === 1 && sw.words === 'wins a pawn', sw.words);
}
{
  const pos = setup('e2e4 d7d5 e4d5 d8d5 b1c3 d5a5 d2d4 c7c6 g1f3 c8g4');
  const i = inspectPiece(pos.state, 4, 6, 1);
  check('inspecting the bishop on g4 shows what it attacks', /attacks your knight on f3/.test(i.text) && i.arrows.length >= 1, i.text);
}

// ── The engine's verdict ───────────────────────────────────────────────────
async function review(line, uci) {
  const pos = setup(line);
  const mv = move(pos, uci);
  const res = await runReview({ state: pos.state, played: mv, useNN: false, history: pos.keys, budgetMs: 1500 },
                              () => true, () => Promise.resolve());
  return reviewMove({ before: pos.state, side: pos.side, move: mv, best: res.best, played: res.played,
                      gamePly: pos.ply, legalCount: getLegalMoves(pos.state, pos.side).length });
}
const linesAreLegal = r => r.sections.every(sec => {
  const w = walkLine(sec.line.start, sec.line.side, sec.line.moves);
  return sec.line.moves.every((m, i) => getLegalMoves(w.states[i], w.sides[i]).some(x =>
    x.from[0] === m.from[0] && x.from[1] === m.from[1] && x.to[0] === m.to[0] && x.to[1] === m.to[1]));
});
const marksOnBoard = r => r.sections.every(sec => sec.items.every(it =>
  it.step >= 0 && it.step <= sec.line.moves.length &&
  it.arrows.every(a => a.from.concat(a.to).every(v => v >= 0 && v < 8)) &&
  it.squares.every(q => q.sq.every(v => v >= 0 && v < 8))));

{
  const r = await review('e2e4 e7e5 d1h5 b8c6 f1c4', 'g8f6');
  check('walking into mate is a blunder', r.grade === 'blunder', r.label);
  check('…and the reason given is the mate', /allows checkmate in 1.*♕xf7#/.test(r.headline), r.headline);
  check('the stronger move is offered with its own line', r.sections.some(sec => sec.id === 'better' && sec.line.moves.length >= 1));
  check('every line is legal move by move', linesAreLegal(r));
  check('every mark is on the board', marksOnBoard(r));
}
{
  const r = await review('e2e4 e7e5 d1h5 b8c6 f1c4', 'g7g6');
  check('the only good defence is graded well', ['best', 'excellent', 'good'].includes(r.grade), r.label);
}
{
  const r = await review('e2e4 d7d5 e4d5 d8d5 b1c3 d5a5 d2d4 c7c6 g1f3 c8g4 f1e2 e7e6 e1g1 g8f6', 'c3e4');
  check('hanging a knight is a blunder', r.grade === 'blunder' || r.grade === 'mistake', r.label);
  check('…and the lost piece is the reason given', /knight|a piece/.test(r.headline), r.headline);
  const played = r.sections.find(sec => sec.id === 'played');
  check('the punishing reply is shown at step 2 with its arrow',
        played.items.some(it => it.step === 2 && /♘xe4/.test(it.text) && it.arrows.some(a => a.kind === 'move')));
  check('every line is legal move by move', linesAreLegal(r));
}
{
  const r = await review('e2e4 e7e5 g1f3 b8c6 f1c4 g8f6', 'f3e5');
  check('giving a knight for a pawn is a blunder, and the piece is named', WEAK(r) && /knight|a piece/.test(r.headline), `${r.label}: ${r.headline}`);
}
function WEAK(r) { return ['mistake', 'blunder'].includes(r.grade); }

// ── The engine's reply ─────────────────────────────────────────────────────
{
  const pos = setup('e2e4 d7d5 e4d5 d8d5 b1c3 d5a5 d2d4 c7c6 g1f3');
  const e = explainReply({ before: pos.state, side: 'black', move: move(pos, 'c8g4'), pv: [], gamePly: pos.ply });
  const pin = e.section.items.find(it => /Pins your knight/.test(it.text));
  check("the engine's pin is a warning to the player", !!pin && pin.tone === 'warn' && pin.arrows.length === 1);
  check('its developing move is not a warning', e.section.items.some(it => /Develops/.test(it.text) && it.tone === 'info'));
}

console.log('\n' + '='.repeat(60));
console.log(failures ? `${failures} check(s) FAILED.` : 'All explanation checks passed.');
process.exit(failures ? 1 : 0);
