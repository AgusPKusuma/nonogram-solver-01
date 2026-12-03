// Nonogram solver v2: windowed exact line solver, propagation, root probing,
// DFS with restarts. Deterministic: no clock, no randomness source, work counted in units.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const POOL = 1_500_000_000;
const BUDGET = { budget: true };

type Puzzle = { id: string; W: number; H: number; rows: number[][]; cols: number[][] };

function parseClue(s: string | undefined): number[] {
  return (s ?? '').trim().split(/\s+/).filter((x) => x.length > 0).map(Number).filter((x) => x > 0);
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
  const offs: Int32Array[] = [];
  const slackOf = new Int32Array(L);
  for (let l = 0; l < L; l++) {
    const cl = clues[l]!;
    const n = l < H ? W : H;
    const a = new Int32Array(cl.length + 1);
    let s = 0;
    for (let j = 0; j < cl.length; j++) {
      a[j] = s;
      s += cl[j]! + 1;
    }
    a[cl.length] = s;
    offs.push(a);
    slackOf[l] = cl.length === 0 ? 0 : n - (s - 1);
  }
  const SW = Math.max(W, H) + 1;
  const fw = new Uint8Array((maxK + 1) * SW);
  const bw = new Uint8Array((maxK + 1) * SW);
  const lt = new Int16Array((maxK + 1) * SW);
  const ft = new Int16Array((maxK + 1) * SW);
  const buf = new Int8Array(M);
  const P1 = new Int32Array(M + 1);
  const P2 = new Int32Array(M + 1);
  const diff = new Int32Array(M + 2);
  const dirty = new Uint8Array(L);
  const queue: number[] = [];
  let qh = 0;
  const trail: number[] = [];
  const lastChanged = new Int32Array(L);
  const probedAt = new Int32Array(N).fill(-1);
  const score = new Float64Array(N);
  const sz1 = new Int32Array(N);
  const sz2 = new Int32Array(N);
  let SC = 1;
  let VO = 0;
  let attemptEnd = Infinity;
  const ATT = { att: true };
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
    const base0 = isRow ? l * W : l - H;
    const stride = isRow ? 1 : W;
    let unknown = 0;
    P1[0] = 0;
    P2[0] = 0;
    for (let i = 0; i < n; i++) {
      const v = grid[base0 + i * stride]!;
      buf[i] = v;
      if (v === 0) unknown++;
      P1[i + 1] = P1[i]! + (v === 1 ? 1 : 0);
      P2[i + 1] = P2[i]! + (v === 2 ? 1 : 0);
    }
    if (k === 0) {
      if (P1[n]! > 0) return false;
      st.used += n;
      if (unknown === 0) return true;
      for (let i = 0; i < n; i++) if (buf[i] === 0) setCell(base0 + i * stride, 2);
      return true;
    }
    const sl = slackOf[l]!;
    const w = sl + 1;
    st.used += k * w * 3 + n;
    if (st.used > limit) throw BUDGET;
    const a = offs[l]!;
    // forward
    {
      let any = false;
      {
        const len = cl[0]!;
        for (let d = 0; d <= sl; d++) {
          const s = d;
          const e = s + len;
          fw[d] = P2[e]! - P2[s]! === 0 && P1[s]! === 0 ? 1 : 0;
        }
      }
      for (let j = 1; j < k; j++) {
        const len = cl[j]!;
        const aj = a[j]!;
        const pe = a[j]! - 1;
        const pb = (j - 1) * SW;
        const cb = j * SW;
        let last = -1;
        any = false;
        for (let d = 0; d <= sl; d++) {
          if (fw[pb + d]) last = d;
          let v = 0;
          if (last >= 0) {
            const s = aj + d;
            const e = s + len;
            if (P2[e]! - P2[s]! === 0 && P1[s]! - P1[pe + last]! === 0) v = 1;
          }
          fw[cb + d] = v;
          if (v) any = true;
        }
        if (!any) return false;
      }
      const len = cl[k - 1]!;
      const aj = a[k - 1]!;
      const cb = (k - 1) * SW;
      let ok = false;
      for (let d = 0; d <= sl; d++) {
        if (fw[cb + d] && P1[n]! - P1[aj + d + len]! === 0) {
          ok = true;
          break;
        }
      }
      if (!ok) return false;
    }
    // backward
    {
      const len = cl[k - 1]!;
      const aj = a[k - 1]!;
      const cb = (k - 1) * SW;
      for (let d = 0; d <= sl; d++) {
        const s = aj + d;
        const e = s + len;
        bw[cb + d] = P2[e]! - P2[s]! === 0 && P1[n]! - P1[e]! === 0 ? 1 : 0;
      }
      for (let j = k - 2; j >= 0; j--) {
        const lenj = cl[j]!;
        const aj2 = a[j]!;
        const nb = (j + 1) * SW;
        const cb2 = j * SW;
        const an = a[j + 1]!;
        let first = -1;
        for (let d = sl; d >= 0; d--) {
          if (bw[nb + d]) first = d;
          let v = 0;
          if (first >= 0) {
            const s = aj2 + d;
            const e = s + lenj;
            if (P2[e]! - P2[s]! === 0 && P1[an + first]! - P1[e]! === 0) v = 1;
          }
          bw[cb2 + d] = v;
        }
      }
    }
    if (unknown === 0) return true;
    for (let j = 0; j < k; j++) {
      const cb = j * SW;
      let last = -1;
      for (let d = 0; d <= sl; d++) {
        if (fw[cb + d]) last = d;
        lt[cb + d] = last;
      }
      let first = -1;
      for (let d = sl; d >= 0; d--) {
        if (bw[cb + d]) first = d;
        ft[cb + d] = first;
      }
    }
    for (let i = 0; i <= n; i++) diff[i] = 0;
    for (let j = 0; j < k; j++) {
      const len = cl[j]!;
      const aj = a[j]!;
      const cb = j * SW;
      for (let d = 0; d <= sl; d++) {
        if (fw[cb + d] && bw[cb + d]) {
          diff[aj + d]!++;
          diff[aj + d + len]!--;
        }
      }
    }
    const canE = emptyMark;
    for (let i = 0; i < n; i++) canE[i] = 0;
    for (let g = 0; g <= k; g++) {
      const ag = a[g]!;
      const lo = g === 0 ? 0 : ag - 1;
      const hi = g === k ? n - 1 : ag + sl - 1;
      for (let i = lo; i <= hi; i++) {
        if (buf[i] !== 0 || canE[i]) continue;
        const t = i - ag + 1;
        let prevEnd = 0;
        if (g > 0) {
          const lm = t < sl ? t : sl;
          if (lm < 0) continue;
          const Lx = lt[(g - 1) * SW + lm]!;
          if (Lx < 0) continue;
          prevEnd = ag - 1 + Lx;
        }
        let nextStart = n;
        if (g < k) {
          const tt = t < 0 ? 0 : t;
          if (tt > sl) continue;
          const Rx = ft[g * SW + tt]!;
          if (Rx < 0) continue;
          nextStart = ag + Rx;
        }
        if (P1[nextStart]! - P1[prevEnd]! === 0) canE[i] = 1;
      }
    }
    let cover = 0;
    for (let i = 0; i < n; i++) {
      cover += diff[i]!;
      if (buf[i] !== 0) continue;
      const cf = cover > 0;
      const ce = canE[i] === 1;
      if (cf && !ce) setCell(base0 + i * stride, 1);
      else if (!cf && ce) setCell(base0 + i * stride, 2);
      else if (!cf && !ce) return false;
    }
    return true;
  }
  const emptyMark = new Uint8Array(M);

  function propagate(): boolean {
    while (qh < queue.length) {
      const l = queue[qh++]!;
      if (!dirty[l]) continue;
      dirty[l] = 0;
      if (!lineSolve(l)) {
        for (let q = qh; q < queue.length; q++) dirty[queue[q]!] = 0;
        queue.length = 0;
        qh = 0;
        return false;
      }
    }
    queue.length = 0;
    qh = 0;
    return true;
  }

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
          score[c] = SC === 0 ? idx1.length * n2 : SC === 1 ? idx1.length + n2 : SC === 2 ? Math.min(idx1.length, n2) : Math.max(idx1.length, n2) + 0.001 * Math.min(idx1.length, n2);
          sz1[c] = idx1.length; sz2[c] = n2;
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

  // ---- search ----
  for (let l = 0; l < L; l++) {
    dirty[l] = 1;
    queue.push(l);
  }
  if (!propagate()) return null;
  if (!probeAll()) return null;
  const rootMark = trail.length;
  const rootGrid = grid.slice();

  function dfs(): boolean {
    if (st.used > attemptEnd) throw ATT;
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
    const firstV = VO === 0 ? 1 : VO === 1 ? 2 : VO === 2 ? (sz1[best]! >= sz2[best]! ? 1 : 2) : (sz1[best]! >= sz2[best]! ? 2 : 1);
    for (let q = 0; q < 2; q++) {
      const v = q === 0 ? firstV : 3 - firstV;
      setCell(best, v);
      if (propagate() && dfs()) return true;
      undo(m);
      queue.length = 0;
      qh = 0;
      dirty.fill(0);
    }
    return false;
  }
  const CFG = [[1, 0], [2, 0], [1, 2], [3, 0], [1, 1]];
  let att = 0;
  let slice = 500_000_000;
  for (;;) {
    const cfg = CFG[att % CFG.length]!;
    SC = cfg[0]!;
    VO = cfg[1]!;
    attemptEnd = st.used + slice;
    try {
      return dfs() ? grid : null;
    } catch (e) {
      if (e !== ATT) throw e;
    }
    probing = false;
    undo(rootMark);
    queue.length = 0;
    qh = 0;
    dirty.fill(0);
    grid.set(rootGrid);
    probedAt.fill(-1);
    tick++;
    for (let l = 0; l < L; l++) lastChanged[l] = tick;
    att++;
    slice = Math.floor(slice * 1.1);
    if (att > 200) return null;
  }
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
  for (const p of puzzles) {
    mkdirSync(join(O, p.id), { recursive: true });
    writeFileSync(join(O, p.id, 'solution.txt'), render(p, null));
  }
  const order = puzzles.slice().sort((a, b) => a.W * a.H - b.W * b.H || (a.id < b.id ? -1 : 1));
  let pool = POOL;
  for (let t = 0; t < order.length; t++) {
    const p = order[t]!;
    const remaining = order.length - t;
    const limit = remaining === 1 ? pool : Math.floor(pool / 2);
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