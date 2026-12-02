// Nonogram solver: exact line solving (DP), propagation, failed-literal probing, DFS.
// Deterministic: no clock, no randomness. Work is counted in operation units.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const POOL = 1_500_000_000;
const BUDGET = { budget: true };

type Puzzle = { id: string; W: number; H: number; rows: number[][]; cols: number[][] };

function parseClue(s: string | undefined): number[] {
  return (s ?? '')
    .trim()
    .split(/\s+/)
    .filter((x) => x.length > 0)
    .map(Number)
    .filter((x) => x > 0);
}

function load(id: string): Puzzle {
  const lines = readFileSync(join(I, id, 'puzzle.txt'), 'utf8').split('\n');
  const head = lines[0]!.trim().split(/\s+/).map(Number);
  const W = head[0]!;
  const H = head[1]!;
  const rows: number[][] = [];
  const cols: number[][] = [];
  for (let r = 0; r < H; r++) rows.push(parseClue(lines[1 + r]));
  for (let c = 0; c < W; c++) cols.push(parseClue(lines[1 + H + c]));
  return { id, W, H, rows, cols };
}

function verify(p: Puzzle, grid: Int8Array): boolean {
  const { W, H } = p;
  const check = (get: (i: number) => number, n: number, cl: number[]): boolean => {
    const runs: number[] = [];
    let run = 0;
    for (let i = 0; i < n; i++) {
      if (get(i) === 1) run++;
      else if (run > 0) {
        runs.push(run);
        run = 0;
      }
    }
    if (run > 0) runs.push(run);
    if (runs.length !== cl.length) return false;
    for (let i = 0; i < runs.length; i++) if (runs[i] !== cl[i]) return false;
    return true;
  };
  for (let r = 0; r < H; r++) if (!check((i) => grid[r * W + i]!, W, p.rows[r]!)) return false;
  for (let c = 0; c < W; c++) if (!check((i) => grid[i * W + c]!, H, p.cols[c]!)) return false;
  return true;
}

// grid cells: 0 unknown, 1 filled, 2 empty
function solve(p: Puzzle, limit: number, st: { used: number }): Int8Array | null {
  const { W, H } = p;
  const N = W * H;
  const L = H + W;
  const clues = p.rows.concat(p.cols);
  let maxK = 0;
  for (const c of clues) if (c.length > maxK) maxK = c.length;
  const M = Math.max(W, H) + 2;
  const grid = new Int8Array(N);
  const pre = new Uint8Array((maxK + 2) * M);
  const suf = new Uint8Array((maxK + 2) * M);
  const ne = new Int32Array(M);
  const nn = new Int32Array(M);
  const diff = new Int32Array(M);
  const buf = new Int8Array(M);
  const lastChanged = new Int32Array(L);
  const probedAt = new Int32Array(N).fill(-1);
  const score = new Float64Array(N);
  const dirty = new Uint8Array(L);
  const queue: number[] = [];
  let qh = 0;
  const trail: number[] = [];
  let probing = false;
  let tick = 0;

  function setCell(idx: number, v: number): void {
    grid[idx] = v;
    trail.push(idx);
    const r = (idx / W) | 0;
    const c = idx - r * W;
    if (!dirty[r]) {
      dirty[r] = 1;
      queue.push(r);
    }
    if (!dirty[H + c]) {
      dirty[H + c] = 1;
      queue.push(H + c);
    }
    if (!probing) {
      tick++;
      lastChanged[r] = tick;
      lastChanged[H + c] = tick;
    }
  }

  function undo(mark: number): void {
    while (trail.length > mark) grid[trail.pop()!] = 0;
  }

  function lineSolve(l: number): boolean {
    const isRow = l < H;
    const n = isRow ? W : H;
    const cl = clues[l]!;
    const k = cl.length;
    st.used += n * (k + 1) * 2 + n;
    if (st.used > limit) throw BUDGET;
    const n1 = n + 1;
    if (isRow) {
      const b = l * W;
      for (let i = 0; i < n; i++) buf[i] = grid[b + i]!;
    } else {
      const c = l - H;
      for (let i = 0; i < n; i++) buf[i] = grid[i * W + c]!;
    }
    // run lengths of non-empty cells
    ne[0] = 0;
    for (let i = 1; i <= n; i++) ne[i] = buf[i - 1] !== 2 ? ne[i - 1]! + 1 : 0;
    nn[n] = 0;
    for (let i = n - 1; i >= 0; i--) nn[i] = buf[i] !== 2 ? nn[i + 1]! + 1 : 0;
    // prefix table
    pre[0] = 1;
    for (let i = 1; i <= n; i++) pre[i] = pre[i - 1]! && buf[i - 1] !== 1 ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const len = cl[j - 1]!;
      const base = j * n1;
      const pb = (j - 1) * n1;
      pre[base] = 0;
      for (let i = 1; i <= n; i++) {
        let v = 0;
        if (buf[i - 1] !== 1 && pre[base + i - 1]) v = 1;
        else if (i >= len && ne[i]! >= len) {
          const s = i - len;
          if (j === 1) {
            if (pre[s]) v = 1;
          } else if (s >= 1 && buf[s - 1] !== 1 && pre[pb + s - 1]) v = 1;
        }
        pre[base + i] = v;
      }
    }
    if (!pre[k * n1 + n]) return false;
    // suffix table
    {
      const base = k * n1;
      suf[base + n] = 1;
      for (let i = n - 1; i >= 0; i--) suf[base + i] = suf[base + i + 1]! && buf[i] !== 1 ? 1 : 0;
    }
    for (let j = k - 1; j >= 0; j--) {
      const len = cl[j]!;
      const base = j * n1;
      const nb = (j + 1) * n1;
      suf[base + n] = 0;
      for (let i = n - 1; i >= 0; i--) {
        let v = 0;
        if (buf[i] !== 1 && suf[base + i + 1]) v = 1;
        else if (nn[i]! >= len) {
          const e = i + len;
          if (e === n) {
            if (suf[nb + n]) v = 1;
          } else if (buf[e] !== 1 && suf[nb + e + 1]) v = 1;
        }
        suf[base + i] = v;
      }
    }
    // can-fill via difference array
    for (let i = 0; i <= n; i++) diff[i] = 0;
    for (let j = 0; j < k; j++) {
      const len = cl[j]!;
      const pb = j * n1;
      const nb = (j + 1) * n1;
      for (let s = 0; s + len <= n; s++) {
        if (nn[s]! < len) continue;
        const e = s + len;
        const left = s === 0 ? pre[pb] : buf[s - 1] !== 1 && pre[pb + s - 1];
        if (!left) continue;
        const right = e === n ? suf[nb + n] : buf[e] !== 1 && suf[nb + e + 1];
        if (!right) continue;
        diff[s]!++;
        diff[e]!--;
      }
    }
    let cover = 0;
    const rowBase = l * W;
    const col = l - H;
    for (let i = 0; i < n; i++) {
      cover += diff[i]!;
      if (buf[i] !== 0) continue;
      const canFill = cover > 0;
      let canEmpty = false;
      for (let j = 0; j <= k; j++) {
        if (pre[j * n1 + i] && suf[j * n1 + i + 1]) {
          canEmpty = true;
          break;
        }
      }
      if (canFill && !canEmpty) setCell(isRow ? rowBase + i : i * W + col, 1);
      else if (!canFill && canEmpty) setCell(isRow ? rowBase + i : i * W + col, 2);
      else if (!canFill && !canEmpty) return false;
    }
    return true;
  }

  function propagate(): boolean {
    while (qh < queue.length) {
      const l = queue[qh++]!;
      if (!dirty[l]) continue;
      dirty[l] = 0;
      const ok = lineSolve(l);
      if (!ok) {
        for (let q = qh; q < queue.length; q++) dirty[queue[q]!] = 0;
        dirty[l] = 0;
        queue.length = 0;
        qh = 0;
        return false;
      }
      dirty[l] = 0;
    }
    queue.length = 0;
    qh = 0;
    return true;
  }

  // failed-literal probing to fixpoint; returns false on contradiction
  function probeAll(): boolean {
    let progress = true;
    while (progress) {
      progress = false;
      for (let c = 0; c < N; c++) {
        if (grid[c] !== 0) continue;
        const r = (c / W) | 0;
        const cc = c - r * W;
        if (lastChanged[r]! <= probedAt[c]! && lastChanged[H + cc]! <= probedAt[c]!) continue;
        probedAt[c] = tick;
        const m = trail.length;
        probing = true;
        setCell(c, 1);
        const ok1 = propagate();
        let idx1: number[] = [];
        let val1: number[] = [];
        if (ok1) {
          idx1 = trail.slice(m);
          val1 = idx1.map((x) => grid[x]!);
        }
        undo(m);
        setCell(c, 2);
        const ok2 = propagate();
        const common: number[] = [];
        let n2 = 0;
        if (ok1 && ok2) {
          n2 = trail.length - m;
          for (let t = 0; t < idx1.length; t++) {
            if (grid[idx1[t]!] === val1[t]) common.push(idx1[t]!, val1[t]!);
          }
        }
        undo(m);
        probing = false;
        if (!ok1 && !ok2) return false;
        if (!ok1) {
          setCell(c, 2);
          if (!propagate()) return false;
          progress = true;
        } else if (!ok2) {
          setCell(c, 1);
          if (!propagate()) return false;
          progress = true;
        } else {
          score[c] = idx1.length * n2;
          let any = false;
          for (let t = 0; t < common.length; t += 2) {
            const x = common[t]!;
            if (grid[x] === 0) {
              setCell(x, common[t + 1]!);
              any = true;
            }
          }
          if (any) {
            if (!propagate()) return false;
            progress = true;
          }
        }
      }
    }
    return true;
  }

  function dfs(): boolean {
    if (!probeAll()) return false;
    let best = -1;
    let bs = -1;
    for (let c = 0; c < N; c++) {
      if (grid[c] === 0 && score[c]! > bs) {
        bs = score[c]!;
        best = c;
      }
    }
    if (best < 0) return verify(p, grid);
    const m = trail.length;
    for (let v = 1; v <= 2; v++) {
      setCell(best, v);
      if (propagate() && dfs()) return true;
      undo(m);
    }
    return false;
  }

  for (let l = 0; l < L; l++) {
    dirty[l] = 1;
    queue.push(l);
  }
  if (!propagate()) return null;
  return dfs() ? grid : null;
}

function render(p: Puzzle, grid: Int8Array | null): string {
  const out: string[] = [];
  for (let r = 0; r < p.H; r++) {
    let s = '';
    for (let c = 0; c < p.W; c++) s += grid && grid[r * p.W + c] === 1 ? '#' : '.';
    out.push(s);
  }
  return out.join('\n') + '\n';
}

function main(): void {
  const ids = readdirSync(I).sort();
  const puzzles: Puzzle[] = [];
  for (const id of ids) {
    try {
      puzzles.push(load(id));
    } catch {
      // skip unreadable puzzle
    }
  }
  // safe default first: valid all-empty grid for every puzzle
  for (const p of puzzles) {
    mkdirSync(join(O, p.id), { recursive: true });
    writeFileSync(join(O, p.id, 'solution.txt'), render(p, null));
  }
  const order = puzzles.slice().sort((a, b) => a.W * a.H - b.W * b.H || (a.id < b.id ? -1 : 1));
  let pool = POOL;
  for (let t = 0; t < order.length; t++) {
    const p = order[t]!;
    const remaining = order.length - t;
    const limit = Math.min(pool, Math.floor((2 * pool) / (remaining + 1)));
    const st = { used: 0 };
    let g: Int8Array | null = null;
    try {
      g = solve(p, limit, st);
    } catch {
      g = null;
    }
    pool = Math.max(0, pool - Math.min(st.used, limit));
    if (g) writeFileSync(join(O, p.id, 'solution.txt'), render(p, g));
  }
}

main();
