'use strict';
// Learn mode: the engine's side of a move review.
//
// Given a position and the move the player made in it, find
//   • the move the engine would have played, its score and its line, and
//   • the score of the move actually played, with the line that follows it —
//     which, for a mistake, is the refutation.
// js/explain.js turns the pair into words and board marks.
//
// The same routine runs in the analysis worker and, when there is no usable
// worker, on the page itself. It works in short steps with a pause between
// them so that either can still read its messages while it runs.

import { createAnalysis, analyseStep, pvMoves } from './engine.js';
import { makeMove, getLegalMoves, isInCheck } from './chess.js';

const STEP_MS   = 120;
const MIN_DEPTH = 6;     // below this a score is not worth grading a move on
const DEEP      = 10;    // a prepared analysis this deep needs no more time

function sameMove(a, b) {
  return a && b && a.from[0] === b.from[0] && a.from[1] === b.from[1] &&
         a.to[0] === b.to[0] && a.to[1] === b.to[1] && a.piece === b.piece;
}

/**
 * @param {object}   req    { state, played, useNN, history, budgetMs }
 *                          state is the position BEFORE the move, with
 *                          _sideToMove set; history its zobrist keys
 * @param {function} alive  () => boolean — false abandons the review
 * @param {function} pause  () => Promise — yields between steps
 * @param {object}   [prepared]  an analysis of the same position already
 *                               under way, so its depth is not thrown away
 * @returns {Promise<object|null>} { best, played, depth } or null if abandoned
 */
export async function runReview(req, alive, pause, prepared) {
  const side = req.state._sideToMove || 'white';
  const them = side === 'white' ? 'black' : 'white';
  const budget = req.budgetMs > 0 ? req.budgetMs : 1600;
  const t0 = Date.now();
  const left = () => budget - (Date.now() - t0);

  // ── The engine's own choice ──
  const a = prepared || createAnalysis(req.state, 1, req.useNN, req.history, {});
  while (!a.done && a.depth < DEEP && (a.depth < MIN_DEPTH ? left() > -budget : left() > budget * 0.55)) {
    analyseStep(a, STEP_MS);
    await pause();
    if (!alive()) return null;
  }
  const top = a.lines[0];
  if (!top || !top.move) return null;
  const best = { move: top.move, score: top.score, mateIn: top.mateIn,
                 pv: pvMoves(req.state, side, top.pv) };
  if (!best.pv.length) best.pv = [top.move];

  // ── The move that was played ──
  if (sameMove(req.played, top.move)) {
    return { best, played: { score: top.score, mateIn: top.mateIn, pv: best.pv.slice(1) }, depth: a.depth };
  }

  const after = makeMove(req.state, req.played);
  after._sideToMove = them;
  if (getLegalMoves(after, them).length === 0) {
    // The move ended the game: mate is as good as it gets, stalemate is a draw.
    const mate = isInCheck(after, them);
    return { best, played: { score: mate ? 32000 : 0, mateIn: mate ? 1 : null, pv: [] }, depth: a.depth };
  }

  // Its score is the opponent's best reply, negated — searched one ply
  // shallower than the best move was, so the two are measured alike.
  const b = createAnalysis(after, 1, req.useNN, null, {});
  const want = Math.max(MIN_DEPTH - 1, a.depth - 1);
  while (!b.done && b.depth < want && (b.depth < MIN_DEPTH - 1 ? left() > -budget : left() > 0)) {
    analyseStep(b, STEP_MS);
    await pause();
    if (!alive()) return null;
  }
  const reply = b.lines[0];
  if (!reply) return null;
  const mateIn = reply.mateIn == null ? null
    : reply.mateIn > 0 ? -reply.mateIn          // they mate us
    : -reply.mateIn + 1;                        // we mate them, one move later
  return {
    best,
    played: { score: -reply.score, mateIn, pv: pvMoves(after, them, reply.pv) },
    depth: Math.min(a.depth, b.depth + 1),
  };
}
