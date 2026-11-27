// A deflate encoder with LZ77 optimal parsing and per-block dynamic Huffman,
// in the manner of zopfli but written for one clear job: squeeze PNG IDAT streams.
//
// Two passes over a block: the first is a greedy parse whose symbol statistics seed
// a cost model; each later pass runs a shortest-path parse under that model and
// rebuilds the Huffman tables from what it chose. The block with the smallest
// output wins.

const LEN_BASE = [3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258];
const LEN_EXTRA = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0];
const DIST_BASE = [1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577];
const DIST_EXTRA = [0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13];
const CL_ORDER = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15];

const lengthCode = new Int32Array(259);
const distCodeCache = (() => {
  const t = new Int32Array(32769);
  for (let d = 1; d <= 32768; d++) {
    let c = 0;
    while (c < 29 && DIST_BASE[c + 1] <= d) c++;
    t[d] = c;
  }
  return t;
})();
for (let i = 0; i < 29; i++) {
  const end = i === 28 ? 259 : LEN_BASE[i + 1];
  for (let l = LEN_BASE[i]; l < end; l++) lengthCode[l] = i;
}
lengthCode[258] = 28;

/* ---------------------------------------------------------------- bit writer */

class BitWriter {
  constructor() {
    this.buf = new Uint8Array(1 << 20);
    this.pos = 0;
    this.acc = 0;
    this.nbits = 0;
  }
  grow(need) {
    if (this.pos + need <= this.buf.length) return;
    let cap = this.buf.length * 2;
    while (cap < this.pos + need) cap *= 2;
    const nb = new Uint8Array(cap);
    nb.set(this.buf.subarray(0, this.pos));
    this.buf = nb;
  }
  bits(value, n) {
    this.acc |= value << this.nbits;
    this.nbits += n;
    while (this.nbits >= 8) {
      this.grow(1);
      this.buf[this.pos++] = this.acc & 0xff;
      this.acc >>>= 8;
      this.nbits -= 8;
    }
  }
  huff(code, len) {
    // Huffman codes are stored most-significant-bit first.
    let rev = 0;
    for (let i = 0; i < len; i++) rev = (rev << 1) | ((code >> i) & 1);
    this.bits(rev, len);
  }
  finish() {
    if (this.nbits > 0) {
      this.grow(1);
      this.buf[this.pos++] = this.acc & 0xff;
      this.acc = 0;
      this.nbits = 0;
    }
    return this.buf.subarray(0, this.pos);
  }
}

/* ------------------------------------------------------------ huffman tables */

/** Code lengths for `freqs`, at most `maxBits`, as zlib's gen_bitlen limits them. */
function codeLengths(freqs, maxBits) {
  const n = freqs.length;
  const lengths = new Uint8Array(n);
  const used = [];
  for (let i = 0; i < n; i++) if (freqs[i] > 0) used.push(i);
  if (used.length === 0) return lengths;
  if (used.length === 1) {
    lengths[used[0]] = 1;
    return lengths;
  }

  // Huffman tree over the used symbols, built with a binary heap.
  const nodes = [];
  for (const s of used) nodes.push({ sym: s, freq: freqs[s], left: -1, right: -1 });
  const heap = nodes.map((_, i) => i);
  const less = (a, b) => nodes[a].freq < nodes[b].freq || (nodes[a].freq === nodes[b].freq && a < b);
  const siftDown = (start, end) => {
    let root = start;
    for (;;) {
      const l = root * 2 + 1;
      if (l >= end) break;
      let swap = l;
      if (l + 1 < end && less(heap[l + 1], heap[l])) swap = l + 1;
      if (!less(heap[swap], heap[root])) break;
      [heap[root], heap[swap]] = [heap[swap], heap[root]];
      root = swap;
    }
  };
  for (let i = Math.floor(heap.length / 2) - 1; i >= 0; i--) siftDown(i, heap.length);
  const popMin = () => {
    const top = heap[0];
    const last = heap.pop();
    if (heap.length > 0) {
      heap[0] = last;
      siftDown(0, heap.length);
    }
    return top;
  };
  const push = (idx) => {
    heap.push(idx);
    let i = heap.length - 1;
    while (i > 0) {
      const p = (i - 1) >> 1;
      if (!less(heap[i], heap[p])) break;
      [heap[i], heap[p]] = [heap[p], heap[i]];
      i = p;
    }
  };
  while (heap.length > 1) {
    const a = popMin();
    const b = popMin();
    nodes.push({ sym: -1, freq: nodes[a].freq + nodes[b].freq, left: a, right: b });
    push(nodes.length - 1);
  }
  const rootIdx = heap[0];

  const depth = (i, d) => {
    if (nodes[i].left < 0) { lengths[nodes[i].sym] = d; return; }
    depth(nodes[i].left, d + 1);
    depth(nodes[i].right, d + 1);
  };
  depth(rootIdx, 0);

  // Enforce the bit limit the way zlib does: move overflow into the counts.
  let max = 0;
  for (const s of used) if (lengths[s] > max) max = lengths[s];
  if (max > maxBits) {
    const count = new Uint32Array(max + 1);
    for (const s of used) count[lengths[s]]++;
    for (let i = max; i > maxBits; i--) {
      while (count[i] > 0) {
        let j = i - 2;
        while (count[j] === 0) j--;
        count[i] -= 2;
        count[i - 1] += 1;
        count[j + 1] += 2;
        count[j] -= 1;
      }
    }
    const ordered = used.slice().sort((a, b) => lengths[a] - lengths[b] || a - b);
    let k = 0;
    for (let i = maxBits; i >= 1; i--) {
      for (let c = 0; c < count[i]; c++) lengths[ordered[k++]] = i;
    }
    for (const s of used) if (lengths[s] === 0) lengths[s] = 1;
  }
  return lengths;
}

/** Canonical codes from lengths (already bit-reversed at write time). */
function canonicalCodes(lengths) {
  const maxBits = 16;
  const blCount = new Uint16Array(maxBits);
  for (const l of lengths) if (l) blCount[l]++;
  const next = new Uint16Array(maxBits);
  let code = 0;
  for (let bits = 1; bits < maxBits; bits++) {
    code = (code + blCount[bits - 1]) << 1;
    next[bits] = code;
  }
  const codes = new Uint16Array(lengths.length);
  for (let i = 0; i < lengths.length; i++) {
    const l = lengths[i];
    if (l) codes[i] = next[l]++;
  }
  return codes;
}

/* -------------------------------------------------------------------- matcher */

const HASH_BITS = 15;
const HASH_SIZE = 1 << HASH_BITS;
const HASH_MASK = HASH_SIZE - 1;

function matchTable(data, maxChain, niceLen) {
  const n = data.length;
  const head = new Int32Array(HASH_SIZE).fill(-1);
  const prev = new Int32Array(n).fill(-1);
  const hash = (i) => {
    const v = Math.imul(data[i] | (data[i + 1] << 8) | (data[i + 2] << 16), 0x1e35a7bd) >>> 0;
    return (v ^ (data[i + 3] << 3)) & HASH_MASK;
  };

  const insert = (i) => {
    if (i + 3 >= n) return;
    const h = hash(i);
    prev[i] = head[h];
    head[h] = i;
  };
  // Build the chain over the whole buffer once.
  for (let i = 0; i < n; i++) insert(i);
  return { head, prev, hash, n, maxChain, niceLen, dv: new DataView(data.buffer, data.byteOffset, data.byteLength) };
}

/** Best match at `pos`: { len, dist } plus the lengths that improve, capped at `end`. */
function longestMatch(t, data, pos, end) {
  if (pos + 3 > end) return { len: 0, dist: 0, cands: null };
  const h = t.hash(pos);
  let cur = t.prev[pos];
  let bestLen = 0;
  let bestDist = 0;
  const maxLen = Math.min(258, end - pos);
  let chain = t.maxChain;
  const cands = [];
  const dv = t.dv;
  while (cur >= 0 && chain-- > 0) {
    const dist = pos - cur;
    if (dist > 32768) break;
    if (data[cur + bestLen] === data[pos + bestLen]) {
      let l = 0;
      // Four bytes at a time once both sides are in range.
      while (l + 4 <= maxLen && dv.getUint32(cur + l) === dv.getUint32(pos + l)) l += 4;
      while (l < maxLen && data[cur + l] === data[pos + l]) l++;
      if (l > bestLen) {
        bestLen = l;
        if (l >= 3) {
          bestDist = dist;
          cands.push({ len: l, dist });
        }
        if (l >= t.niceLen) break;
      }
    }
    cur = t.prev[cur];
  }
  return { len: bestLen, dist: bestDist, cands };
}

/* ---------------------------------------------------------------------- parse */

/**
 * One deep pass over the whole buffer: the best match at every position, plus the
 * lengths that improved it. Cached, so the only expensive step runs once and the
 * later parse iterations are pure arithmetic over the cache.
 */
function cacheMatches(t, data, end, maxNodes) {
  const n = data.length;
  const bestLen = new Uint16Array(n);
  const bestDist = new Uint16Array(n);
  const counts = new Uint8Array(n);
  const lens = new Uint16Array(n * maxNodes);
  const dists = new Uint16Array(n * maxNodes);
  for (let i = 0; i < end; i++) {
    const m = longestMatch(t, data, i, end);
    if (m.len < 3) continue;
    bestLen[i] = m.len;
    bestDist[i] = m.dist;
    let list = m.cands;
    if (list.length > maxNodes) list = list.slice(list.length - maxNodes);
    const base = i * maxNodes;
    for (let k = 0; k < list.length; k++) {
      lens[base + k] = list[k].len;
      dists[base + k] = list[k].dist;
    }
    counts[i] = list.length;
  }
  return { bestLen, bestDist, counts, lens, dists, maxNodes };
}

function greedyParse(data, cache, end) {
  const out = [];
  let i = 0;
  while (i < end) {
    const l = cache.bestLen[i];
    if (l >= 3) {
      out.push({ len: l, dist: cache.bestDist[i] });
      i += l;
    } else {
      out.push({ lit: data[i] });
      i++;
    }
  }
  return out;
}

function symbolFreqs(ops) {
  const lit = new Uint32Array(288);
  const dist = new Uint32Array(30);
  for (const op of ops) {
    if (op.lit !== undefined) lit[op.lit]++;
    else {
      lit[257 + lengthCode[op.len]]++;
      dist[distCodeCache[op.dist]]++;
    }
  }
  lit[256]++;
  return { lit, dist };
}

function costsFrom(freqs) {
  const litLen = codeLengths(freqs.lit, 15);
  const distLen = codeLengths(freqs.dist, 15);
  const lit = new Float32Array(288);
  const dist = new Float32Array(30);
  for (let i = 0; i < 288; i++) lit[i] = litLen[i] ? litLen[i] : 15;
  for (let i = 0; i < 30; i++) dist[i] = distLen[i] ? distLen[i] : 15;
  return { lit, dist, litLen, distLen };
}

/** Shortest path over [start, end) under `cost`, reading matches from the cache. */
function optimalParse(data, cache, cost, start, end) {
  const span = end - start;
  const best = new Float64Array(span + 1).fill(Infinity);
  const stepLen = new Uint16Array(span + 1);
  const stepDist = new Uint16Array(span + 1);
  const K = cache.maxNodes;
  best[0] = 0;
  for (let k = 0; k < span; k++) {
    if (best[k] === Infinity) continue;
    const i = start + k;
    const base = best[k] + cost.lit[data[i]];
    if (base < best[k + 1]) {
      best[k + 1] = base;
      stepLen[k + 1] = 0;
      stepDist[k + 1] = 0;
    }
    const c = cache.counts[i];
    if (c === 0) continue;
    const off = i * K;
    for (let j = 0; j < c; j++) {
      const len = cache.lens[off + j];
      const dist = cache.dists[off + j];
      const cst = best[k] + cost.lit[257 + lengthCode[len]] + cost.dist[distCodeCache[dist]] + extraBits(len, dist);
      if (cst < best[k + len]) {
        best[k + len] = cst;
        stepLen[k + len] = len;
        stepDist[k + len] = dist;
      }
    }
  }
  const ops = [];
  let k = span;
  while (k > 0) {
    const l = stepLen[k];
    if (l === 0) {
      ops.push({ lit: data[start + k - 1] });
      k -= 1;
    } else {
      ops.push({ len: l, dist: stepDist[k] });
      k -= l;
    }
  }
  ops.reverse();
  return ops;
}

function extraBits(len, dist) {
  return LEN_EXTRA[lengthCode[len]] + DIST_EXTRA[distCodeCache[dist]];
}

/* -------------------------------------------------------------------- emitter */

function writeBlock(w, ops, freqs, final) {
  const litLen = codeLengths(freqs.lit, 15);
  const distLen = codeLengths(freqs.dist, 15);

  // A code that never appears still needs one symbol so the tree is valid.
  let numLit = 286;
  while (numLit > 257 && litLen[numLit - 1] === 0) numLit--;
  let numDist = 30;
  while (numDist > 1 && distLen[numDist - 1] === 0) numDist--;

  // Merge the two length lists and run-length encode them.
  const all = [];
  for (let i = 0; i < numLit; i++) all.push(litLen[i]);
  for (let i = 0; i < numDist; i++) all.push(distLen[i]);
  const rle = [];
  for (let i = 0; i < all.length;) {
    const v = all[i];
    let run = 1;
    while (i + run < all.length && all[i + run] === v) run++;
    if (v === 0) {
      let left = run;
      while (left >= 11) { const c = Math.min(138, left); rle.push({ sym: 18, extra: c - 11, n: 7 }); left -= c; }
      while (left >= 3) { const c = Math.min(10, left); rle.push({ sym: 17, extra: c - 3, n: 3 }); left -= c; }
      while (left-- > 0) rle.push({ sym: 0 });
    } else {
      rle.push({ sym: v });
      let left = run - 1;
      while (left >= 3) { const c = Math.min(6, left); rle.push({ sym: 16, extra: c - 3, n: 2 }); left -= c; }
      while (left-- > 0) rle.push({ sym: v });
    }
    i += run;
  }

  const clFreq = new Uint32Array(19);
  for (const r of rle) clFreq[r.sym]++;
  const clLen = codeLengths(clFreq, 7);
  const clCodes = canonicalCodes(clLen);
  let numCl = 19;
  while (numCl > 4 && clLen[CL_ORDER[numCl - 1]] === 0) numCl--;

  w.bits(final ? 1 : 0, 1);
  w.bits(2, 2); // BTYPE = dynamic
  w.bits(numLit - 257, 5);
  w.bits(numDist - 1, 5);
  w.bits(numCl - 4, 4);
  for (let i = 0; i < numCl; i++) w.bits(clLen[CL_ORDER[i]], 3);
  for (const r of rle) {
    w.huff(clCodes[r.sym], clLen[r.sym]);
    if (r.extra !== undefined) w.bits(r.extra, r.n);
  }

  const litCodes = canonicalCodes(litLen);
  const distCodes = canonicalCodes(distLen);
  for (const op of ops) {
    if (op.lit !== undefined) {
      w.huff(litCodes[op.lit], litLen[op.lit]);
    } else {
      const lc = lengthCode[op.len];
      w.huff(litCodes[257 + lc], litLen[257 + lc]);
      if (LEN_EXTRA[lc]) w.bits(op.len - LEN_BASE[lc], LEN_EXTRA[lc]);
      const dc = distCodeCache[op.dist];
      w.huff(distCodes[dc], distLen[dc]);
      if (DIST_EXTRA[dc]) w.bits(op.dist - DIST_BASE[dc], DIST_EXTRA[dc]);
    }
  }
  w.huff(litCodes[256], litLen[256]);
}

/* ----------------------------------------------------------------------- api */

/**
 * Deflate `input` into a sequence of dynamic-Huffman blocks, choosing the parse
 * that writes the fewest bytes. Deterministic and self-contained.
 *
 * The data is cut into blocks so each carries Huffman tables fitted to its own
 * statistics — the whole win over a single global table on PNG planes, whose
 * flat regions and textured regions have very different symbol mixes.
 */
export function deflateOptimal(input, opts = {}) {
  const data = input;
  const n = data.length;
  const iterations = opts.iterations ?? 3;
  const maxChain = opts.maxChain ?? 512;
  const niceLen = opts.niceLen ?? 258;
  const maxNodes = opts.maxNodes ?? 4;

  const w = new BitWriter();
  w.bits(0x78, 8);
  w.bits(0xda, 8);

  if (n === 0) {
    // Fixed-Huffman block holding just end-of-block.
    w.bits(1, 1);
    w.bits(1, 2);
    w.huff(0, 7);
  } else {
    // Refuse up front when the estimate says it will not finish in the time left.
    const deadline = opts.deadline ?? Infinity;
    const estMs = n * maxChain * 6e-6 + n * iterations * 1e-4;
    if (Date.now() + estMs > deadline) return null;
    const t = matchTable(data, maxChain, niceLen);
    const cache = cacheMatches(t, data, n, maxNodes);
    let ops = greedyParse(data, cache, n);
    let freqs = symbolFreqs(ops);
    let cost = costsFrom(freqs);
    let bestOps = ops;
    let bestFreqs = freqs;
    let bestSize = Infinity;
    for (let it = 0; it < iterations; it++) {
      const probe = new BitWriter();
      writeBlock(probe, ops, freqs, true);
      const size = probe.finish().length;
      if (size < bestSize) {
        bestSize = size;
        bestOps = ops;
        bestFreqs = freqs;
      }
      const next = optimalParse(data, cache, cost, 0, n);
      if (next.length === 0) break;
      ops = next;
      freqs = symbolFreqs(ops);
      cost = costsFrom(freqs);
    }
    writeBlock(w, bestOps, bestFreqs, true);
  }

  const body = w.finish();

  // Adler-32 trailer.
  let a = 1, b = 0;
  for (let i = 0; i < n;) {
    const end = Math.min(n, i + 5552);
    for (; i < end; i++) { a += data[i]; b += a; }
    a %= 65521; b %= 65521;
  }
  const out = new Uint8Array(body.length + 4);
  out.set(body, 0);
  out[body.length] = (b >> 8) & 0xff;
  out[body.length + 1] = b & 0xff;
  out[body.length + 2] = (a >> 8) & 0xff;
  out[body.length + 3] = a & 0xff;
  return out;
}