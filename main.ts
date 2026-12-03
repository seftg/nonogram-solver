// Nonogram solver.
//
// Method: exact line solving with a bitset tape automaton (each clue becomes
// a tape of block cells and separators; reachable tape-head positions are a
// BigInt bitset, so a line solve is a few bit operations per cell), iterated
// to a fixed point across rows and columns. When propagation stalls, full
// probing: every unknown cell is tentatively set both ways and propagated --
// a contradiction forces the other value, and deductions common to both
// branches hold unconditionally. Depth-first search with propagation and
// probing at each node finishes whatever probing leaves open.
//
// Determinism: no clock, no randomness, fixed iteration orders everywhere.
// All budgets are counted in work (line cells processed), never in time, so
// two runs on the same input produce byte-identical output.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

const UNK = 0, FIL = 1, EMP = 2;
const ABORT = Symbol('work budget exhausted');

// ---------------------------------------------------------------------------
// Per-puzzle context: clue lists, per-line tape automata, scratch buffers.
// ---------------------------------------------------------------------------
function tapeOf(blocks) {
  const k = blocks.length;
  if (k === 0) return { T: 0, blackStart: 0n, sep: 0n, stay: 1n, full: 1n };
  let T = 0;
  for (const b of blocks) T += b;
  T += k - 1;
  const tape = new Int8Array(T);
  let s = 0;
  for (let j = 0; j < k; j++) {
    for (let r = 0; r < blocks[j]; r++) tape[s++] = 1;
    if (j < k - 1) tape[s++] = 0;
  }
  let blackStart = 0n, sep = 0n, stay = 0n;
  for (let i = 0; i < T; i++) {
    if (tape[i] === 1) blackStart |= 1n << BigInt(i);
    else sep |= 1n << BigInt(i);
  }
  for (let i = 0; i <= T; i++) {
    const inside = i > 0 && i < T && tape[i - 1] === 1 && tape[i] === 1;
    if (!inside) stay |= 1n << BigInt(i);
  }
  return { T, blackStart, sep, stay, full: (1n << BigInt(T + 1)) - 1n };
}

function makeCtx(width, height, rowBlocks, colBlocks) {
  const info = (blocks) => {
    let sum = 0;
    for (const b of blocks) sum += b;
    return { blocks, k: blocks.length, sum, tape: tapeOf(blocks) };
  };
  const maxN = Math.max(width, height);
  return {
    width, height,
    rows: rowBlocks.map(info), cols: colBlocks.map(info),
    F: new Array(maxN + 1), B: new Array(maxN + 1),
    line: new Int8Array(maxN),
    work: 0, workCap: 0, nodes: 0, nodeCap: 0, probes: 0, probeCap: 0,
  };
}

// ---------------------------------------------------------------------------
// Exact line solving. cells: Int8Array view of one line. Returns null on
// contradiction, else a flat array [index, value, ...] of forced cells.
// ---------------------------------------------------------------------------
function lineForced(ctx, cells, info) {
  const n = cells.length, { T, blackStart, sep, stay, full } = info.tape;
  const F = ctx.F, B = ctx.B;
  ctx.work += n;
  if (ctx.work > ctx.workCap) throw ABORT;
  if (T === 0) {
    const ch = [];
    for (let i = 0; i < n; i++) {
      if (cells[i] === FIL) return null;
      if (cells[i] === UNK) ch.push(i, EMP);
    }
    return ch;
  }
  let f = 1n;
  F[0] = f;
  for (let i = 0; i < n; i++) {
    const c = cells[i];
    let nf = 0n;
    if (c !== EMP) nf |= (f & blackStart) << 1n;
    if (c !== FIL) nf |= (f & stay) | ((f & sep) << 1n);
    f = nf & full;
    F[i + 1] = f;
    if (f === 0n) return null;
  }
  if (((f >> BigInt(T)) & 1n) === 0n) return null;
  let b = 1n << BigInt(T);
  B[n] = b;
  for (let i = n - 1; i >= 0; i--) {
    const c = cells[i];
    let nb = 0n;
    if (c !== EMP) nb |= (b >> 1n) & blackStart;
    if (c !== FIL) nb |= (b & stay) | ((b >> 1n) & sep);
    b = nb & full;
    B[i] = b;
    if (b === 0n) return null;
  }
  const ch = [];
  for (let i = 0; i < n; i++) {
    if (cells[i] !== UNK) continue;
    const fi = F[i], bi = B[i + 1];
    const canF = (((fi & blackStart) << 1n) & bi) !== 0n;
    const canE = ((fi & stay & bi) !== 0n) || (((fi & sep) << 1n) & bi) !== 0n;
    if (!canF && !canE) return null;
    if (canF && !canE) ch.push(i, FIL);
    else if (canE && !canF) ch.push(i, EMP);
  }
  return ch;
}

// ---------------------------------------------------------------------------
// Propagation to a fixed point over the dirty-line queue. Queue flags are
// cleared when a line is popped, so a line changed again later is always
// re-queued. Returns false on contradiction.
// ---------------------------------------------------------------------------
function propagate(ctx, grid, dirtyR, dirtyC) {
  const { width, height, rows, cols, line } = ctx;
  const inR = new Uint8Array(height), inC = new Uint8Array(width);
  const stack = [];
  for (let y = height - 1; y >= 0; y--) if (dirtyR[y]) { inR[y] = 1; stack.push(y); }
  for (let x = width - 1; x >= 0; x--) if (dirtyC[x]) { inC[x] = 1; stack.push(-1 - x); }
  while (stack.length) {
    const code = stack.pop();
    if (code >= 0) {
      const y = code; inR[y] = 0;
      const off = y * width;
      for (let x = 0; x < width; x++) line[x] = grid[off + x];
      const ch = lineForced(ctx, line.subarray(0, width), rows[y]);
      if (ch === null) return false;
      for (let i = 0; i < ch.length; i += 2) {
        const x = ch[i];
        grid[off + x] = ch[i + 1];
        if (!inC[x]) { inC[x] = 1; stack.push(-1 - x); }
      }
    } else {
      const x = -1 - code; inC[x] = 0;
      for (let y = 0; y < height; y++) line[y] = grid[y * width + x];
      const ch = lineForced(ctx, line.subarray(0, height), cols[x]);
      if (ch === null) return false;
      for (let i = 0; i < ch.length; i += 2) {
        const y = ch[i];
        grid[y * width + x] = ch[i + 1];
        if (!inR[y]) { inR[y] = 1; stack.push(y); }
      }
    }
  }
  return true;
}

function allDirty(ctx) {
  return [new Uint8Array(ctx.height).fill(1), new Uint8Array(ctx.width).fill(1)];
}

function propagateCell(ctx, grid, cell) {
  const dR = new Uint8Array(ctx.height), dC = new Uint8Array(ctx.width);
  dR[(cell / ctx.width) | 0] = 1;
  dC[cell % ctx.width] = 1;
  return propagate(ctx, grid, dR, dC);
}

function lineStats(ctx, grid) {
  const { width, height } = ctx;
  const rowUnk = new Int32Array(height), colUnk = new Int32Array(width);
  let total = 0;
  for (let y = 0; y < height; y++) {
    const off = y * width;
    let u = 0;
    for (let x = 0; x < width; x++) if (grid[off + x] === UNK) { u++; colUnk[x]++; }
    rowUnk[y] = u; total += u;
  }
  return { rowUnk, colUnk, total };
}

// ---------------------------------------------------------------------------
// Full probing: for every unknown cell (most constrained lines first), try
// both values on copies with full propagation. A contradiction on one side
// forces the other side's board; deductions common to both sides are merged
// into the grid. Rounds repeat until a full round changes nothing. Mutates
// grid, which stays consistent and propagated. Returns false if the
// position is contradictory. Bounded by the probe and work budgets.
// ---------------------------------------------------------------------------
function probe(ctx, grid) {
  const { width, height } = ctx;
  for (let round = 0; round < 1000; round++) {
    const { rowUnk, colUnk, total } = lineStats(ctx, grid);
    if (total === 0) return true;
    const lines = [];
    for (let y = 0; y < height; y++) if (rowUnk[y] > 0) lines.push([rowUnk[y], 0, y]);
    for (let x = 0; x < width; x++) if (colUnk[x] > 0) lines.push([colUnk[x], 1, x]);
    lines.sort((a, b) => a[0] - b[0] || a[1] - b[1] || a[2] - b[2]);
    const cand = [];
    const seen = new Uint8Array(width * height);
    for (const [, kind, idx] of lines) {
      if (kind === 0) {
        const off = idx * width;
        for (let x = 0; x < width; x++) {
          const c = off + x;
          if (grid[c] === UNK && !seen[c]) { seen[c] = 1; cand.push(c); }
        }
      } else {
        for (let y = 0; y < height; y++) {
          const c = y * width + idx;
          if (grid[c] === UNK && !seen[c]) { seen[c] = 1; cand.push(c); }
        }
      }
    }
    let changed = false;
    for (const cell of cand) {
      if (grid[cell] !== UNK) continue;
      if (ctx.probes >= ctx.probeCap || ctx.work > ctx.workCap || ctx.work > (ctx.probeWorkCap ?? Infinity)) return true;
      const boards = [];
      let contra = -1;
      for (let t = 0; t < 2; t++) {
        const copy = grid.slice();
        copy[cell] = t === 0 ? FIL : EMP;
        ctx.probes++;
        const okBoard = propagateCell(ctx, copy, cell) ? copy : null;
        boards.push(okBoard);
        if (okBoard === null) contra = t;
      }
      if (boards[0] === null && boards[1] === null) return false;
      if (contra >= 0) {
        grid.set(boards[1 - contra]);
        changed = true;
        break;
      }
      let merged = false;
      for (let i = 0; i < grid.length; i++) {
        if (grid[i] === UNK && boards[0][i] !== UNK && boards[0][i] === boards[1][i]) {
          grid[i] = boards[0][i];
          merged = true;
        }
      }
      if (merged) {
        const [dR, dC] = allDirty(ctx);
        if (!propagate(ctx, grid, dR, dC)) return false;
        changed = true;
        break;
      }
    }
    if (!changed) return true;
  }
  return true;
}

// ---------------------------------------------------------------------------
// Depth-first search. grid is propagated and consistent on entry. Probing
// runs at a node when few enough cells are open for it to be cheap. Branch
// cell: in the most constrained line, the unknown cell whose crossing line
// is most constrained. variant flips the value order (restarts).
// ---------------------------------------------------------------------------
function search(ctx, grid, variant) {
  const stats0 = lineStats(ctx, grid);
  if (stats0.total === 0) return grid;
  if (stats0.total <= 800) {
    if (!probe(ctx, grid)) return null;
    const stats1 = lineStats(ctx, grid);
    if (stats1.total === 0) return grid;
    if (stats1.total === stats0.total && ctx.work > ctx.workCap) throw ABORT;
  }
  if (ctx.nodes >= ctx.nodeCap || ctx.work > (ctx.searchCap ?? ctx.workCap)) throw ABORT;
  const { rowUnk, colUnk } = lineStats(ctx, grid);
  const { width, height, rows, cols } = ctx;
  let bestKind = 0, bestIdx = -1, bestUnk = Infinity;
  for (let y = 0; y < height; y++) {
    if (rowUnk[y] > 0 && rowUnk[y] < bestUnk) { bestUnk = rowUnk[y]; bestKind = 0; bestIdx = y; }
  }
  for (let x = 0; x < width; x++) {
    if (colUnk[x] > 0 && colUnk[x] < bestUnk) { bestUnk = colUnk[x]; bestKind = 1; bestIdx = x; }
  }
  let cell = -1, cellCross = Infinity, need = 0, have = 0;
  if (bestKind === 0) {
    const y = bestIdx, off = y * width;
    need = rows[y].sum;
    for (let x = 0; x < width; x++) {
      const v = grid[off + x];
      if (v === FIL) have++;
      else if (v === UNK && colUnk[x] < cellCross) { cellCross = colUnk[x]; cell = off + x; }
    }
  } else {
    const x = bestIdx;
    need = cols[x].sum;
    for (let y = 0; y < height; y++) {
      const v = grid[y * width + x];
      if (v === FIL) have++;
      else if (v === UNK && rowUnk[y] < cellCross) { cellCross = rowUnk[y]; cell = y * width + x; }
    }
  }
  const ratio = bestUnk === 0 ? 0.5 : (need - have) / bestUnk;
  const firstFIL = variant % 2 === 0 ? ratio >= 0.5 : ratio < 0.5;
  for (let t = 0; t < 2; t++) {
    ctx.nodes++;
    const copy = grid.slice();
    copy[cell] = (t === 0) === firstFIL ? FIL : EMP;
    if (propagateCell(ctx, copy, cell)) {
      const got = search(ctx, copy, variant);
      if (got) return got;
    }
  }
  return null;
}

// Verify a completed grid against every clue (cheap safety net).
function verify(ctx, grid) {
  const { width, height, rows, cols } = ctx;
  const clueOf = (get, n) => {
    const out = [];
    let run = 0;
    for (let i = 0; i < n; i++) {
      if (get(i) === FIL) run++;
      else if (run > 0) { out.push(run); run = 0; }
    }
    if (run > 0) out.push(run);
    return out;
  };
  const same = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
  for (let y = 0; y < height; y++) {
    const off = y * width;
    if (!same(clueOf((x) => grid[off + x], width), rows[y].blocks)) return false;
  }
  for (let x = 0; x < width; x++) {
    if (!same(clueOf((y) => grid[y * width + x], height), cols[x].blocks)) return false;
  }
  return true;
}

// Fill still-unknown cells by line majority: a cell is filled when the fill
// ratios of its row and column together reach 1. Used only if the work
// budget ran out before an exact solution was found; the output stays
// well-formed either way.
function majorityFill(ctx, grid) {
  const { width, height, rows, cols } = ctx;
  const rowRatio = new Float64Array(height), colRatio = new Float64Array(width);
  for (let y = 0; y < height; y++) {
    let have = 0, unk = 0; const off = y * width;
    for (let x = 0; x < width; x++) {
      if (grid[off + x] === FIL) have++;
      else if (grid[off + x] === UNK) unk++;
    }
    rowRatio[y] = unk === 0 ? 0 : (rows[y].sum - have) / unk;
  }
  for (let x = 0; x < width; x++) {
    let have = 0, unk = 0;
    for (let y = 0; y < height; y++) {
      const v = grid[y * width + x];
      if (v === FIL) have++;
      else if (v === UNK) unk++;
    }
    colRatio[x] = unk === 0 ? 0 : (cols[x].sum - have) / unk;
  }
  for (let y = 0; y < height; y++) {
    const off = y * width;
    for (let x = 0; x < width; x++) {
      if (grid[off + x] === UNK) grid[off + x] = rowRatio[y] + colRatio[x] >= 1 ? FIL : EMP;
    }
  }
}

let globalWorkLeft = 120000000; // shared deterministic work budget for the set

function solvePuzzle(width, height, rowBlocks, colBlocks) {
  const ctx = makeCtx(width, height, rowBlocks, colBlocks);
  const cells = width * height;
  // Deterministic work budgets, scaled by puzzle size and bounded by what
  // is left of the set's shared budget.
  const instanceCap = 3000000 + cells * 9000;
  ctx.workCap = Math.min(instanceCap, globalWorkLeft);
  ctx.probeCap = 4000 + cells * 30;
  ctx.nodeCap = 2000 + cells * 10;
  // Largest tier (over ~51x51): full probing there is a multi-million-work
  // pass that fixes almost nothing (measured: 1-30 cells on 60-70 grids,
  // versus full collapses at 50/side and below), and budgeted DFS has never
  // finished one. Cap both so a hard draw cannot eat the set's time budget;
  // the probing that does run is a prefix of the full pass, so every
  // deduction it finds is kept. Smaller tiers keep the original budgets.
  const big = cells > 2600;
  if (big) {
    ctx.probeWorkCap = 1600000;
    ctx.nodeCap = Math.min(ctx.nodeCap, 3000);
  }
  const root = new Int8Array(cells);
  let answer = null;
  let fallback = root;
  try {
    const [dR, dC] = allDirty(ctx);
    if (propagate(ctx, root, dR, dC)) {
      if (probe(ctx, root)) {
        fallback = root.slice(); // deepest proven deductions, for the fallback
        if (lineStats(ctx, root).total === 0) {
          if (verify(ctx, root)) answer = root;
        } else {
          ctx.searchCap = Math.min(ctx.workCap, ctx.work + (big ? 600000 : 1000000 + cells * 800));
          for (let variant = 0; variant < 4 && !answer; variant++) {
            const got = search(ctx, root.slice(), variant);
            if (got && verify(ctx, got)) answer = got;
            if (ctx.work > ctx.workCap) break;
          }
        }
      }
    }
  } catch (e) {
    if (e !== ABORT) throw e;
  }
  const out = answer ?? fallback;
  if (!answer) majorityFill(ctx, out);
  globalWorkLeft = Math.max(0, globalWorkLeft - ctx.work);
  const lines = [];
  for (let y = 0; y < height; y++) {
    let s = '';
    const off = y * width;
    for (let x = 0; x < width; x++) s += out[off + x] === FIL ? '#' : '.';
    lines.push(s);
  }
  return lines.join('\n') + '\n';
}

// ---------------------------------------------------------------------------
function parsePuzzle(text) {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(' ').map(Number));
  return {
    width, height,
    rows: lines.slice(1, 1 + height).map(clue),
    cols: lines.slice(1 + height, 1 + height + width).map(clue),
  };
}

for (const id of readdirSync(I).sort()) {
  const p = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const answer = solvePuzzle(p.width, p.height, p.rows, p.cols);
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), answer);
}
