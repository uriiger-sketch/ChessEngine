'use strict';
// Learn mode in a real browser: every move gets a grade and reasons, a tapped
// reason is drawn on the board, the lines replay step by step without touching
// the game, and a piece shows where it is safe.
//
// Usage: node test/learn.js   (serves the project root on a spare port)

import { createRequire } from 'module';
import http from 'http';
import fs from 'fs';
import path from 'path';
import { fileURLToPath } from 'url';

const require = createRequire(import.meta.url);
const { chromium } = require(process.env.PLAYWRIGHT_PATH || 'playwright');

const ROOT = path.join(path.dirname(fileURLToPath(import.meta.url)), '..');
const PORT = 8233;
const sleep = ms => new Promise(r => setTimeout(r, ms));
const TYPES = {
  '.html': 'text/html', '.js': 'text/javascript', '.css': 'text/css',
  '.json': 'application/json', '.png': 'image/png', '.bin': 'application/octet-stream',
};

// When set, the analysis worker is replaced by this script, to prove the
// review still arrives when the worker cannot be used.
let hintWorkerOverride = null;

const server = http.createServer((req, res) => {
  let p = decodeURIComponent(req.url.split('?')[0]);
  if (p === '/') p = '/index.html';
  if (hintWorkerOverride && req.url.includes('role=hints')) {
    res.writeHead(200, { 'Content-Type': 'text/javascript' });
    res.end(hintWorkerOverride);
    return;
  }
  const file = path.join(ROOT, p);
  if (!file.startsWith(ROOT) || !fs.existsSync(file) || fs.statSync(file).isDirectory()) {
    res.writeHead(404); res.end('not found'); return;
  }
  res.writeHead(200, { 'Content-Type': TYPES[path.extname(file)] || 'application/octet-stream' });
  fs.createReadStream(file).pipe(res);
}).listen(PORT);

let failures = 0;
function check(name, ok, detail) {
  if (!ok) failures++;
  console.log(`${ok ? 'PASS' : 'FAIL'}  ${name}${detail ? '  — ' + detail : ''}`);
}

const browser = await chromium.launch(process.env.CHROMIUM ? { executablePath: process.env.CHROMIUM } : {});
const context = await browser.newContext({ viewport: { width: 390, height: 844 } });
const page = await context.newPage();
const errors = [];
page.on('pageerror', e => errors.push('pageerror: ' + e.message));
page.on('console', m => { if (m.type() === 'error') errors.push('console: ' + m.text()); });

const URL0 = `http://localhost:${PORT}/index.html`;
const open = async () => {
  await page.goto(URL0, { waitUntil: 'networkidle' });
  await page.evaluate(() => {
    localStorage.setItem('chessnn.thinkSec', '1');
    localStorage.setItem('chessnn.mode', 'learn');
    localStorage.setItem('chessnn.opponent', 'engine');
  });
  await page.reload({ waitUntil: 'networkidle' });
  await sleep(1200);
};

const sq = name => `#board .sq[data-r="${8 - +name[1]}"][data-c="${name.charCodeAt(0) - 97}"]`;
const tap = name => page.click(sq(name));
const play = async (from, to) => { await tap(from); await sleep(80); await tap(to); };
const status = () => page.textContent('#status');
const waitForEngine = async () => {
  for (let i = 0; i < 150; i++) {
    await sleep(150);
    if (!/thinking|choosing/i.test(await status())) return true;
  }
  return false;
};
const grade = () => page.$eval('#coach-grade', el => (el.hidden ? '' : el.textContent.trim()));
const waitForGrade = async () => {
  for (let i = 0; i < 80; i++) {
    await sleep(150);
    const g = await grade();
    if (g && g !== '…') return g;
  }
  return '';
};
const tabs = () => page.$$eval('.coach-tab', els => els.map(e => ({
  id: e.dataset.sec, text: e.textContent, on: e.getAttribute('aria-selected') === 'true' })));
const items = () => page.$$eval('.coach-item', els => els.map(e => ({
  text: e.querySelector('.tx').textContent, on: e.classList.contains('on'), tone: e.className })));
const marks = () => page.$$eval('#coach-layer > *', els => els.length);
const replaying = () => page.$eval('#board', el => el.classList.contains('replay'));
const board = () => page.$$eval('#board .sq', els => els.map(s => {
  const p = s.querySelector('.piece-span');
  return p ? p.textContent + (p.classList.contains('piece-w') ? 'w' : 'b') : '.';
}).join(''));
const visible = sel => page.$eval(sel, el => el.offsetParent !== null);

await open();

// ── Before the first move ─────────────────────────────────────────────────
check('Learn mode shows the coach', await visible('#coach'));
check('…with guidance before any move', /Tap one of your pieces/.test(await page.textContent('#coach-tip')));
check('the game settings are still there', await visible('#think-row') && await visible('#colour-row'));

// ── A piece shows where it is safe ────────────────────────────────────────
await tap('g1');
await sleep(150);
check('picking up a piece says whether its squares are safe', /safe|lost/.test(await page.textContent('#coach-tip')),
      await page.textContent('#coach-tip'));
await tap('g1');

// ── A move is graded and explained ────────────────────────────────────────
await play('e2', 'e4');
const g1 = await waitForGrade();
check('the move gets a grade', !!g1, g1);
check('…and a sentence of explanation', (await page.textContent('#coach-text')).length > 20, await page.textContent('#coach-text'));
await waitForEngine();
await sleep(300);
let t = await tabs();
check('there is a tab for your move and one for the reply',
      t.some(x => x.id === 'played') && t.some(x => x.id === 'reply'), t.map(x => x.text).join(' | '));
check("the reply's reasons are listed", (await items()).length > 0);
check('with a review on show the coach takes the place of the settings', !(await visible('#think-row')));
check('the board is the game, not a replay', !(await replaying()));

// ── A blunder: why, shown on the board ────────────────────────────────────
// Whatever Black played, a queen dropped on h5 and then given away on f7 (or
// any other square where it is simply lost) is a blunder.
await play('d1', 'h5');
await waitForEngine();
await sleep(300);
await tap('h5');
await sleep(200);
const unsafe = await page.$$eval('#board .sq.unsafe', els => els.map(e => [e.dataset.r, e.dataset.c]));
check('squares where the queen would be lost are marked', unsafe.length > 0, `${unsafe.length} squares`);
check('…and counted in words', /Red squares/.test(await page.textContent('#coach-tip')));

if (unsafe.length) {
  const live0 = await board();
  await page.click(`#board .sq[data-r="${unsafe[0][0]}"][data-c="${unsafe[0][1]}"]`);
  const g = await waitForGrade();
  check('giving the queen away is graded a blunder or a mistake', /Blunder|Mistake/.test(g), g);
  await waitForEngine();
  await sleep(400);
  const live = await board();
  check('the game went on', live !== live0);

  t = await tabs();
  check('after a bad move the open tab is your move', t.find(x => x.on)?.id === 'played', t.map(x => x.text + (x.on ? '*' : '')).join(' | '));
  check('a stronger move is offered', t.some(x => x.id === 'better'), t.map(x => x.text).join(' | '));
  check('nothing is drawn until asked', (await marks()) === 0 && !(await replaying()));

  // Tap the first reason: the board goes back to the position it is about.
  await page.click('.coach-item');
  await sleep(250);
  check('tapping a reason selects it', (await items())[0].on);
  check('…replays the position it belongs to', await replaying());
  check('…and draws it on the board', (await marks()) > 0, `${await marks()} marks`);
  check('the replay is not the game position', (await board()) !== live);
  check('the replay is labelled', await visible('#preview-tag'));

  // Step through the line.
  const label1 = await page.textContent('#step-label');
  await page.click('#step-next');
  await sleep(200);
  const label2 = await page.textContent('#step-label');
  check('▶ steps to the next move of the line', label1 !== label2 && /2\/\d+/.test(label2), `${label1} → ${label2}`);
  await page.click('#step-first');
  await sleep(200);
  check('⏮ goes to the position before the move', /0\/\d+/.test(await page.textContent('#step-label')));
  check('…where the move itself is drawn as an arrow', (await page.$$eval('#coach-layer .mark-arrow.move', e => e.length)) === 1);

  // The stronger move, on the same starting position.
  await page.click('.coach-tab[data-sec="better"]');
  await sleep(250);
  check('the stronger move replays on the board too', await replaying() && (await items()).length > 0);

  // A tap on the board returns to the game and plays nothing.
  await tap('a1');
  await sleep(250);
  check('a tap on the board ends the replay', !(await replaying()));
  check('…and the game is exactly as it was', (await board()) === live);
  check('…with no piece picked up', (await page.$$eval('#board .sq.selected', e => e.length)) === 0);

  // The engine's reply is about the position on the board: no replay needed.
  await page.click('.coach-tab[data-sec="reply"]');
  await sleep(250);
  check("the reply's reasons are drawn on the live board", !(await replaying()) && (await marks()) > 0);

  // Keyboard stepping, and Escape to return.
  await page.keyboard.press('ArrowRight');
  await sleep(200);
  check('→ steps the open line', await replaying());
  await page.keyboard.press('Escape');
  await sleep(200);
  check('Esc returns to the game', !(await replaying()) && (await board()) === live);

  // An enemy piece shows what it attacks.
  const enemy = await page.$$eval('#board .sq', els => {
    const el = els.find(s => s.querySelector('.piece-b') && +s.dataset.r > 0) || els.find(s => s.querySelector('.piece-b'));
    return [el.dataset.r, el.dataset.c];
  });
  await page.click(`#board .sq[data-r="${enemy[0]}"][data-c="${enemy[1]}"]`);
  await sleep(200);
  check('tapping an enemy piece says what it attacks', /^The \w+ on [a-h][1-8]/.test(await page.textContent('#coach-tip')),
        await page.textContent('#coach-tip'));
  check('…and nothing was played', (await board()) === live);

  // The fold swaps the explanation for the settings.
  await page.click('#coach-fold');
  await sleep(150);
  check('folding the coach brings the settings back', await visible('#think-row') && !(await visible('#coach-items')));
  await page.click('#coach-fold');
  await sleep(150);
  check('…and unfolding restores the reasons', await visible('#coach-items'));

  // Back clears the review along with the move.
  await page.click('#back-btn');
  await sleep(300);
  check('Back clears the review', (await tabs()).length === 0 && (await grade()) === '');
  check('…and takes the move back', (await board()) === live0);
}

// ── Other modes are untouched ─────────────────────────────────────────────
await page.click('.mode-btn[data-mode="play"]');
await sleep(300);
check('the coach is hidden outside Learn mode', !(await visible('#coach')) && (await marks()) === 0);
check('…and the settings are back', await visible('#think-row'));

// ── The engine opens: its move is explained without one of yours ──────────
await page.click('.mode-btn[data-mode="learn"]');
await page.click('#play-black-btn');
await sleep(200);
if (await visible('#confirm-yes')) await page.click('#confirm-yes');
await waitForEngine();
await sleep(400);
t = await tabs();
check("playing Black, the engine's first move is explained", t.length === 1 && t[0].id === 'reply', t.map(x => x.text).join(' | '));
check('…from your side of the board', /^Engine:/.test(await page.textContent('#coach-text')), await page.textContent('#coach-text'));

// ── Without a usable worker the page reviews the move itself ──────────────
hintWorkerOverride = "self.postMessage({ type: 'hello', version: '0.0.1' });";
await open();
await play('e2', 'e4');
const g2 = await waitForGrade();
check('a move is still graded when the analysis worker is from another release', !!g2, g2);
hintWorkerOverride = null;

check('no console or page errors', errors.length === 0, errors.join(' ; '));

console.log('\n' + '='.repeat(60));
console.log(failures ? `${failures} check(s) FAILED.` : 'All Learn-mode checks passed.');
await browser.close();
server.close();
process.exit(failures ? 1 : 0);
