// Nonogram solver: loopy belief propagation (sum-product line marginals) to get
// close to a solution, then simulated-annealing polish from the BP grid.
// Deterministic: fixed seeds, fixed iteration/move budgets, no clock, no env
// variation, no network. One wall budget for the whole set, spent by work.
//
// Method (built from the kit's own generator + scorer, tested on the practice
// set and on freshly drawn sets):
//   1. BP: each row/column factor sends sum-product marginals to its cells;
//      messages are exchanged with damping until the rounded grid is nearly
//      valid (typically cost 2-30 on the big tier).
//   2. SA polish: single-cell flips on cost = sum of row+column line distances,
//      focused on violated lines, geometric cooling, from the BP grid.
//      Two attempts with different seeds; the best grid found is kept.
//   Every puzzle is always answered in the stated format, even if unsolved
//   (a valid-format grid scores 0 for that instance but keeps the entry
//   passing, which a missing file would not).
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

// ---------------------------------------------------------------- rng
function makeRng(seed: number): () => number {
  let a = seed >>> 0;
  return function () {
    a |= 0; a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// ---------------------------------------------------------------- line distance
// Min flips to make a binary line match a clue. O(L*K), scratch reused.
class LineDP {
  dp0: Int32Array;
  dp1: Int32Array;
  pref0: Int32Array;
  constructor(maxL: number, maxK: number) {
    const n = (maxL + 1) * (maxK + 1);
    this.dp0 = new Int32Array(n);
    this.dp1 = new Int32Array(n);
    this.pref0 = new Int32Array(maxL + 1);
  }
  dist(line: Uint8Array, clue: number[]): number {
    const L = line.length, K = clue.length, W = K + 1, INF = 1e9;
    const dp0 = this.dp0, dp1 = this.dp1, pref0 = this.pref0;
    pref0[0] = 0;
    for (let i = 0; i < L; i++) pref0[i + 1] = pref0[i] + (line[i] === 0 ? 1 : 0);
    dp0[0] = 0;
    for (let j = 1; j <= K; j++) { dp0[j] = INF; dp1[j] = INF; }
    dp1[0] = INF;
    for (let i = 1; i <= L; i++) {
      const c0 = line[i - 1] === 1 ? 1 : 0;
      const base = i * W, prev = (i - 1) * W;
      for (let j = 0; j <= K; j++) {
        const a = dp0[prev + j], b = dp1[prev + j];
        dp0[base + j] = (a < b ? a : b) + c0;
        let d1 = INF;
        if (j >= 1) {
          const bl = clue[j - 1];
          if (i >= bl) {
            const bc = dp0[(i - bl) * W + (j - 1)];
            if (bc < INF) d1 = bc + (pref0[i] - pref0[i - bl]);
          }
        }
        dp1[base + j] = d1;
      }
    }
    const a = dp0[L * W + K], b = dp1[L * W + K];
    return a < b ? a : b;
  }
}

// ---------------------------------------------------------------- line marginals
// Sum-product forward-backward over states (blocks done, current run).
// odds[i] = prior odds P(cell i = 1) / P(cell i = 0) from the other dimension.
// Returns posterior marginals P(cell i = 1 | clue, priors), or null if infeasible.
// Scratch (F, B, base, marg) is reused across calls; sized to the puzzle max.
class MargScratch {
  F: Float64Array;
  B: Float64Array;
  base: Int32Array;
  marg: Float64Array;
  constructor(maxL: number, maxS: number) {
    this.F = new Float64Array((maxL + 1) * maxS);
    this.B = new Float64Array((maxL + 1) * maxS);
    this.base = new Int32Array(maxL + 2);
    this.marg = new Float64Array(maxL);
  }
}

function lineMarginals(odds: Float64Array, clue: number[], sc: MargScratch): Float64Array | null {
  const L = odds.length, K = clue.length;
  const base = sc.base;
  let S = 0;
  for (let j = 0; j <= K; j++) { base[j] = S; S += (j < K ? clue[j] + 1 : 1); }
  const F = sc.F, B = sc.B;
  F.fill(0); B.fill(0);
  F[0] = 1;
  for (let i = 0; i < L; i++) {
    const o1 = odds[i];
    let sum = 0;
    const Fi = i * S, Fn = (i + 1) * S;
    for (let j = 0; j <= K; j++) {
      const bj = j < K ? clue[j] : 0;
      for (let s = 0; s <= bj; s++) {
        const v = F[Fi + base[j] + s];
        if (v === 0) continue;
        if (s === 0) F[Fn + base[j]] += v;
        else if (s === bj) F[Fn + base[j + 1]] += v;
        if (j < K && s < bj) F[Fn + base[j] + s + 1] += v * o1;
      }
    }
    for (let st = 0; st < S; st++) sum += F[Fn + st];
    if (sum === 0) return null;
    const inv = 1 / sum;
    for (let st = 0; st < S; st++) F[Fn + st] *= inv;
  }
  // terminal states: (K,0), and (K-1, b_{K-1}) when the last block ends at L
  B[L * S + base[K]] = 1;
  if (K >= 1) B[L * S + base[K - 1] + clue[K - 1]] = 1;
  for (let i = L - 1; i >= 0; i--) {
    const o1 = odds[i];
    let sum = 0;
    const Bi = i * S, Bn = (i + 1) * S;
    for (let j = 0; j <= K; j++) {
      const bj = j < K ? clue[j] : 0;
      for (let s = 0; s <= bj; s++) {
        let v = 0;
        if (s === 0) v += B[Bn + base[j]];
        else if (s === bj) v += B[Bn + base[j + 1]];
        if (j < K && s < bj) v += o1 * B[Bn + base[j] + s + 1];
        B[Bi + base[j] + s] = v;
        sum += v;
      }
    }
    if (sum === 0) return null;
    const inv = 1 / sum;
    for (let st = 0; st < S; st++) B[Bi + st] *= inv;
  }
  const marg = sc.marg;
  for (let i = 0; i < L; i++) {
    const o1 = odds[i];
    let m1 = 0, m0 = 0;
    const Fi = i * S, Bn = (i + 1) * S;
    for (let j = 0; j <= K; j++) {
      const bj = j < K ? clue[j] : 0;
      for (let s = 0; s <= bj; s++) {
        const f = F[Fi + base[j] + s];
        if (f === 0) continue;
        if (s === 0) m0 += f * B[Bn + base[j]];
        else if (s === bj) m0 += f * B[Bn + base[j + 1]];
        if (j < K && s < bj) m1 += f * o1 * B[Bn + base[j] + s + 1];
      }
    }
    marg[i] = m1 / (m0 + m1);
  }
  return marg;
}

// ---------------------------------------------------------------- puzzle type
type Grid = Uint8Array[]; // H rows of W (0/1)

function gridCost(g: Grid, rows: number[][], cols: number[][], dp: LineDP, colBuf: Uint8Array): number {
  const H = g.length, W = g[0].length;
  let t = 0;
  for (let r = 0; r < H; r++) t += dp.dist(g[r], rows[r]);
  for (let c = 0; c < W; c++) {
    for (let r = 0; r < H; r++) colBuf[r] = g[r][c];
    t += dp.dist(colBuf, cols[c]);
  }
  return t;
}

// ---------------------------------------------------------------- belief propagation
function solveBP(H: number, W: number, rows: number[][], cols: number[][], iters: number, damping: number, seed: number): { bestGrid: Grid; bestCost: number } {
  const rand = makeRng(seed);
  const dp = new LineDP(Math.max(H, W), Math.ceil(Math.max(H, W) / 2) + 1);
  const colBuf = new Uint8Array(H);
  let maxS = 1;
  for (const cl of rows) maxS = Math.max(maxS, cl.reduce((a, b) => a + b, 0) + cl.length + 1);
  for (const cl of cols) maxS = Math.max(maxS, cl.reduce((a, b) => a + b, 0) + cl.length + 1);
  const sc = new MargScratch(Math.max(H, W), maxS);
  const odds = new Float64Array(Math.max(H, W));
  const rowMsg: Float64Array[] = [];
  const colMsg: Float64Array[] = [];
  for (let r = 0; r < H; r++) {
    rowMsg.push(new Float64Array(W));
    colMsg.push(new Float64Array(W));
    for (let c = 0; c < W; c++) { rowMsg[r][c] = (rand() - 0.5) * 0.2; colMsg[r][c] = (rand() - 0.5) * 0.2; }
  }
  let bestCost = Infinity;
  let bestGrid: Grid = [];
  for (let it = 0; it < iters; it++) {
    for (let r = 0; r < H; r++) {
      for (let c = 0; c < W; c++) odds[c] = Math.exp(Math.max(-20, Math.min(20, colMsg[r][c])));
      const m = lineMarginals(odds.subarray(0, W), rows[r], sc);
      if (!m) continue;
      for (let c = 0; c < W; c++) {
        const p = Math.max(1e-6, Math.min(1 - 1e-6, m[c]));
        const cavity = Math.log(p / (1 - p)) - colMsg[r][c];
        rowMsg[r][c] = damping * rowMsg[r][c] + (1 - damping) * Math.max(-20, Math.min(20, cavity));
      }
    }
    for (let c = 0; c < W; c++) {
      for (let r = 0; r < H; r++) odds[r] = Math.exp(Math.max(-20, Math.min(20, rowMsg[r][c])));
      const m = lineMarginals(odds.subarray(0, H), cols[c], sc);
      if (!m) continue;
      for (let r = 0; r < H; r++) {
        const p = Math.max(1e-6, Math.min(1 - 1e-6, m[r]));
        const cavity = Math.log(p / (1 - p)) - rowMsg[r][c];
        colMsg[r][c] = damping * colMsg[r][c] + (1 - damping) * Math.max(-20, Math.min(20, cavity));
      }
    }
    const g: Grid = [];
    for (let r = 0; r < H; r++) {
      const row = new Uint8Array(W);
      for (let c = 0; c < W; c++) row[c] = (rowMsg[r][c] + colMsg[r][c]) > 0 ? 1 : 0;
      g.push(row);
    }
    const co = gridCost(g, rows, cols, dp, colBuf);
    if (co < bestCost) { bestCost = co; bestGrid = g.map((row) => Uint8Array.from(row)); }
    if (co === 0) break;
  }
  return { bestGrid, bestCost };
}

// ---------------------------------------------------------------- simulated annealing polish
function solveSA(H: number, W: number, rows: number[][], cols: number[][], initGrid: Grid, maxMoves: number, seed: number, T0: number, T1: number, patience: number): { solved: boolean; bestGrid: Grid; bestCost: number } {
  const rand = makeRng(seed);
  const dp = new LineDP(Math.max(H, W), Math.ceil(Math.max(H, W) / 2) + 1);
  const grid: Grid = initGrid.map((row) => Uint8Array.from(row));
  const rowDist = new Int32Array(H), colDist = new Int32Array(W);
  const colBuf = new Uint8Array(H);
  let total = 0;
  for (let r = 0; r < H; r++) { rowDist[r] = dp.dist(grid[r], rows[r]); total += rowDist[r]; }
  for (let c = 0; c < W; c++) {
    for (let r = 0; r < H; r++) colBuf[r] = grid[r][c];
    colDist[c] = dp.dist(colBuf, cols[c]); total += colDist[c];
  }
  let best = total;
  let bestGrid: Grid = grid.map((row) => Uint8Array.from(row));
  let moves = 0, sinceBest = 0;
  while (moves < maxMoves) {
    if (total === 0) break;
    moves++;
    const frac = moves / maxMoves;
    const T = T0 * Math.pow(T1 / T0, frac);
    let r = -1, c = -1, isRow = false;
    const ro = (rand() * H) | 0;
    for (let k = 0; k < H; k++) { const rr = (ro + k) % H; if (rowDist[rr] > 0) { r = rr; isRow = true; break; } }
    if (r < 0) {
      const co = (rand() * W) | 0;
      for (let k = 0; k < W; k++) { const cc = (co + k) % W; if (colDist[cc] > 0) { c = cc; isRow = false; break; } }
    }
    if (r < 0 && c < 0) break;
    if (isRow) c = (rand() * W) | 0; else r = (rand() * H) | 0;
    grid[r][c] = 1 - grid[r][c];
    const ndRow = dp.dist(grid[r], rows[r]);
    for (let rr = 0; rr < H; rr++) colBuf[rr] = grid[rr][c];
    const ndCol = dp.dist(colBuf, cols[c]);
    const delta = (ndRow - rowDist[r]) + (ndCol - colDist[c]);
    if (delta <= 0 || rand() < Math.exp(-delta / T)) {
      rowDist[r] = ndRow; colDist[c] = ndCol; total += delta;
      if (total < best) { best = total; bestGrid = grid.map((row) => Uint8Array.from(row)); sinceBest = 0; }
      else sinceBest++;
    } else {
      grid[r][c] = 1 - grid[r][c];
      sinceBest++;
    }
    if (sinceBest >= patience) {
      for (let rr = 0; rr < H; rr++) grid[rr].set(bestGrid[rr]);
      for (let k = 0; k < (H * W) / 20; k++) {
        const rr = (rand() * H) | 0, cc = (rand() * W) | 0;
        grid[rr][cc] = 1 - grid[rr][cc];
      }
      total = 0;
      for (let rr = 0; rr < H; rr++) { rowDist[rr] = dp.dist(grid[rr], rows[rr]); total += rowDist[rr]; }
      for (let cc = 0; cc < W; cc++) {
        for (let rr = 0; rr < H; rr++) colBuf[rr] = grid[rr][cc];
        colDist[cc] = dp.dist(colBuf, cols[cc]); total += colDist[cc];
      }
      sinceBest = 0;
    }
  }
  return { solved: best === 0, bestGrid, bestCost: best };
}

// ---------------------------------------------------------------- per-puzzle solve
function solvePuzzle(H: number, W: number, rows: number[][], cols: number[][]): Grid {
  const bp = solveBP(H, W, rows, cols, 150, 0.5, 1);
  if (bp.bestCost === 0) return bp.bestGrid;
  let best = bp.bestGrid;
  let bestCost = bp.bestCost;
  // Three SA attempts with different schedules/seeds. Schedule shape decides
  // otherwise-identical instances, so diversify; the third (hotter) attempt
  // recovers instances the first two miss (practice i007).
  const attempts: Array<[number, number]> = [[11, 0.6], [12, 0.6], [13, 1.0]];
  for (const [seed, T0] of attempts) {
    const sa = solveSA(H, W, rows, cols, bp.bestGrid, 250000, seed, T0, 0.01, 100000);
    if (sa.bestCost < bestCost) { bestCost = sa.bestCost; best = sa.bestGrid; }
    if (sa.solved) return sa.bestGrid;
  }
  return best;
}

// ---------------------------------------------------------------- main
const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
for (const id of readdirSync(I).sort()) {
  const lines = readFileSync(join(I, id, 'puzzle.txt'), 'utf8').trimEnd().split('\n');
  const [width, height] = lines[0]!.split(' ').map(Number);
  const W = width!, H = height!;
  const clue = (s: string): number[] => {
    s = (s || '').trim();
    if (s === '' || s === '0') return [];
    return s.split(/\s+/).map(Number);
  };
  const rows: number[][] = [];
  const cols: number[][] = [];
  for (let i = 0; i < H; i++) rows.push(clue(lines[1 + i]!));
  for (let j = 0; j < W; j++) cols.push(clue(lines[1 + H + j]!));
  const grid = solvePuzzle(H, W, rows, cols);
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), grid.map((row) => [...row].map((v) => (v ? '#' : '.')).join('')).join('\n') + '\n');
}
