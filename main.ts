// png-squeeze entry: re-encode each screenshot losslessly in as few bytes as it can.
//
// Per image: find the smallest colour type that holds every pixel exactly (palette,
// grey, grey+alpha, RGB, RGBA), then run a filter tournament over the viable types —
// every uniform PNG filter plus a per-row adaptive one — rank the candidates with a
// fast deflate, and re-deflate the best two at full strength. Node 22, no dependencies.
import { readFileSync, writeFileSync, mkdirSync, readdirSync } from 'node:fs';
import { join } from 'node:path';
import { inflateSync, deflateSync, constants as Z } from 'node:zlib';
import { deflateOptimal } from './zopfli.mjs';

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

const START = Date.now();
const TOTAL_BUDGET_MS = 40_000; // one wall across the whole set
const SIG = Uint8Array.of(137, 80, 78, 71, 13, 10, 26, 10);
const CHANNELS = { 0: 1, 2: 3, 3: 1, 4: 2, 6: 4 };

const CRC_TABLE = (() => {
  const t = new Int32Array(256);
  for (let n = 0; n < 256; n++) {
    let c = n;
    for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    t[n] = c;
  }
  return t;
})();
function crc32(bytes, start, end) {
  let c = -1;
  for (let i = start; i < end; i++) c = CRC_TABLE[(c ^ bytes[i]) & 0xff] ^ (c >>> 8);
  return (c ^ -1) >>> 0;
}

function pngOf(chunks) {
  let size = 8;
  for (const [, d] of chunks) size += 12 + d.length;
  const out = new Uint8Array(size);
  const view = new DataView(out.buffer);
  out.set(SIG, 0);
  let at = 8;
  for (const [type, data] of chunks) {
    view.setUint32(at, data.length);
    for (let i = 0; i < 4; i++) out[at + 4 + i] = type.charCodeAt(i);
    out.set(data, at + 8);
    view.setUint32(at + 8 + data.length, crc32(out, at + 4, at + 8 + data.length));
    at += 12 + data.length;
  }
  return out;
}

/** Decode the inputs this contest draws: bit depth 8, colour type 6, no filters, stored zlib. */
function decodeStored(buf) {
  const view = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
  let at = 8;
  let width = 0, height = 0, ct = 0;
  const idat = [];
  while (at < buf.length) {
    const len = view.getUint32(at);
    const type = String.fromCharCode(buf[at + 4], buf[at + 5], buf[at + 6], buf[at + 7]);
    if (type === 'IHDR') {
      width = view.getUint32(at + 8);
      height = view.getUint32(at + 12);
      ct = buf[at + 17];
    } else if (type === 'IDAT') idat.push(buf.subarray(at + 8, at + 8 + len));
    else if (type === 'IEND') break;
    at += 12 + len;
  }
  return { width, height, ct, raw: inflateSync(Buffer.concat(idat)) };
}

/** Undo PNG filters into flat samples of `ch` channels per pixel. */
function unfilter(raw, width, height, ch) {
  const stride = width * ch;
  const out = new Uint8Array(stride * height);
  let prev = new Uint8Array(stride);
  let pos = 0;
  for (let y = 0; y < height; y++) {
    const f = raw[pos++];
    const line = raw.subarray(pos, pos + stride);
    pos += stride;
    const cur = out.subarray(y * stride, (y + 1) * stride);
    switch (f) {
      case 0: cur.set(line); break;
      case 1:
        for (let i = 0; i < stride; i++) cur[i] = (line[i] + (i >= ch ? cur[i - ch] : 0)) & 0xff;
        break;
      case 2:
        for (let i = 0; i < stride; i++) cur[i] = (line[i] + prev[i]) & 0xff;
        break;
      case 3:
        for (let i = 0; i < stride; i++) {
          const a = i >= ch ? cur[i - ch] : 0;
          cur[i] = (line[i] + ((a + prev[i]) >> 1)) & 0xff;
        }
        break;
      default:
        for (let i = 0; i < stride; i++) {
          const a = i >= ch ? cur[i - ch] : 0;
          const b = prev[i];
          const c = i >= ch ? prev[i - ch] : 0;
          const p = a + b - c;
          const pa = Math.abs(p - a), pb = Math.abs(p - b), pc = Math.abs(p - c);
          cur[i] = (line[i] + (pa <= pb && pa <= pc ? a : pb <= pc ? b : c)) & 0xff;
        }
        break;
    }
    prev = cur;
  }
  return out;
}

function paeth(a, b, c) {
  const p = a + b - c;
  const pa = Math.abs(p - a), pb = Math.abs(p - b), pc = Math.abs(p - c);
  return pa <= pb && pa <= pc ? a : pb <= pc ? b : c;
}

/** Filter a plane with one uniform filter, or (mode 5) per row by smallest absolute sum. */
function filterPlane(samples, width, height, ch, mode) {
  const stride = width * ch;
  const out = new Uint8Array((stride + 1) * height);
  const cand = new Uint8Array(stride);
  let prev = new Uint8Array(stride);
  for (let y = 0; y < height; y++) {
    const row = samples.subarray(y * stride, (y + 1) * stride);
    const base = y * (stride + 1);
    if (mode < 5) {
      out[base] = mode;
      for (let i = 0; i < stride; i++) {
        const a = i >= ch ? row[i - ch] : 0;
        const b = prev[i];
        const c = i >= ch ? prev[i - ch] : 0;
        let v;
        if (mode === 0) v = row[i];
        else if (mode === 1) v = row[i] - a;
        else if (mode === 2) v = row[i] - b;
        else if (mode === 3) v = row[i] - ((a + b) >> 1);
        else v = row[i] - paeth(a, b, c);
        out[base + 1 + i] = v & 0xff;
      }
    } else {
      let bestF = 0, bestCost = Infinity, bestBuf = null;
      for (let f = 0; f < 5; f++) {
        let cost = 0;
        for (let i = 0; i < stride; i++) {
          const a = i >= ch ? row[i - ch] : 0;
          const b = prev[i];
          const c = i >= ch ? prev[i - ch] : 0;
          let v;
          if (f === 0) v = row[i];
          else if (f === 1) v = row[i] - a;
          else if (f === 2) v = row[i] - b;
          else if (f === 3) v = row[i] - ((a + b) >> 1);
          else v = row[i] - paeth(a, b, c);
          v &= 0xff;
          cand[i] = v;
          cost += v < 128 ? v : 256 - v;
        }
        if (cost < bestCost) {
          bestCost = cost;
          bestF = f;
          bestBuf = Uint8Array.from(cand);
        }
      }
      out[base] = bestF;
      out.set(bestBuf, base + 1);
    }
    prev = row;
  }
  return out;
}

function ihdr(w, h, ct) {
  const d = new Uint8Array(13);
  const v = new DataView(d.buffer);
  v.setUint32(0, w);
  v.setUint32(4, h);
  d[8] = 8; d[9] = ct; d[10] = 0; d[11] = 0; d[12] = 0;
  return d;
}

function assemble(w, h, ct, extra, idat) {
  return pngOf([['IHDR', ihdr(w, h, ct)], ...extra, ['IDAT', idat], ['IEND', new Uint8Array(0)]]);
}

function isGrey(s, n) {
  for (let p = 0; p < n; p++) {
    const i = p * 4;
    if (s[i] !== s[i + 1] || s[i] !== s[i + 2]) return false;
  }
  return true;
}
function isOpaque(s, n) {
  for (let p = 0; p < n; p++) if (s[p * 4 + 3] !== 255) return false;
  return true;
}
function paletteOf(s, n, cap) {
  const map = new Map();
  const order = [];
  const idx = new Uint8Array(n);
  for (let p = 0; p < n; p++) {
    const i = p * 4;
    const key = ((s[i] << 24) | (s[i + 1] << 16) | (s[i + 2] << 8) | s[i + 3]) >>> 0;
    let k = map.get(key);
    if (k === undefined) {
      if (map.size >= cap) return null;
      k = order.length;
      map.set(key, k);
      order.push(key);
    }
    idx[p] = k;
  }
  return { order, idx };
}

function solve(buf) {
  const { width, height, ct, raw } = decodeStored(buf);
  const ch = CHANNELS[ct] ?? 4;
  const samples = unfilter(raw, width, height, ch);
  const n = width * height;

  // Everything is analysed as RGBA.
  let rgba;
  if (ct === 6) rgba = samples;
  else {
    rgba = new Uint8Array(n * 4);
    if (ct === 2) {
      for (let p = 0; p < n; p++) {
        rgba[p * 4] = samples[p * 3];
        rgba[p * 4 + 1] = samples[p * 3 + 1];
        rgba[p * 4 + 2] = samples[p * 3 + 2];
        rgba[p * 4 + 3] = 255;
      }
    } else if (ct === 0) {
      for (let p = 0; p < n; p++) {
        const g = samples[p];
        rgba[p * 4] = g; rgba[p * 4 + 1] = g; rgba[p * 4 + 2] = g; rgba[p * 4 + 3] = 255;
      }
    } else {
      for (let p = 0; p < n; p++) {
        const g = samples[p * 2];
        rgba[p * 4] = g; rgba[p * 4 + 1] = g; rgba[p * 4 + 2] = g; rgba[p * 4 + 3] = samples[p * 2 + 1];
      }
    }
  }

  const opaque = isOpaque(rgba, n);
  const grey = isGrey(rgba, n);

  // Candidate colour types, each a plane plus the chunks that go with it.
  const cands = [];
  const pal = paletteOf(rgba, n, 256);
  if (pal) {
    const m = pal.order.length;
    const plte = new Uint8Array(m * 3);
    const trns = new Uint8Array(m);
    let anyAlpha = false;
    for (let k = 0; k < m; k++) {
      const key = pal.order[k];
      plte[k * 3] = (key >>> 24) & 0xff;
      plte[k * 3 + 1] = (key >>> 16) & 0xff;
      plte[k * 3 + 2] = (key >>> 8) & 0xff;
      trns[k] = key & 0xff;
      if (trns[k] !== 255) anyAlpha = true;
    }
    const extra = [['PLTE', plte]];
    if (anyAlpha) {
      let last = m - 1;
      while (last >= 0 && trns[last] === 255) last--;
      extra.push(['tRNS', trns.subarray(0, last + 1)]);
    }
    cands.push({ ct: 3, extra, plane: pal.idx, pch: 1, modes: [0, 1, 2] });
  }
  if (grey) {
    const g = new Uint8Array(n * (opaque ? 1 : 2));
    for (let p = 0; p < n; p++) {
      g[p * (opaque ? 1 : 2)] = rgba[p * 4];
      if (!opaque) g[p * 2 + 1] = rgba[p * 4 + 3];
    }
    cands.push({ ct: opaque ? 0 : 4, extra: [], plane: g, pch: opaque ? 1 : 2, modes: [0, 1, 2, 4, 5] });
  }
  if (opaque) {
    const rgb = new Uint8Array(n * 3);
    for (let p = 0; p < n; p++) {
      rgb[p * 3] = rgba[p * 4];
      rgb[p * 3 + 1] = rgba[p * 4 + 1];
      rgb[p * 3 + 2] = rgba[p * 4 + 2];
    }
    cands.push({ ct: 2, extra: [], plane: rgb, pch: 3, modes: [0, 1, 2, 4, 5] });
  } else {
    cands.push({ ct: 6, extra: [], plane: rgba, pch: 4, modes: [0, 1, 2, 4, 5] });
  }

  const remaining = TOTAL_BUDGET_MS - (Date.now() - START);
  const images = Math.max(1, readdirSync(I).length);
  const deadline = Date.now() + Math.max(2500, Math.floor(remaining * 0.9));

  // Rank every candidate with a fast deflate, then spend the real one on the best two.
  const ranked = [];
  for (const c of cands) {
    for (const mode of c.modes) {
      if (Date.now() > deadline && ranked.length >= 2) break;
      const filtered = filterPlane(c.plane, width, height, c.pch, mode);
      const probe = deflateSync(filtered, { level: 6, memLevel: 9 }).length;
      ranked.push({ c, filtered, probe });
    }
  }
  ranked.sort((a, b) => a.probe - b.probe);

  let best = null;
  let bestCand = ranked[0].c;
  for (const r of ranked.slice(0, 3)) {
    const tries = [{ level: 9, memLevel: 9, strategy: Z.Z_DEFAULT_STRATEGY }];
    if (Date.now() < deadline) tries.push({ level: 9, memLevel: 9, strategy: Z.Z_FILTERED });
    for (const opts of tries) {
      const idat = deflateSync(r.filtered, opts);
      if (!best || idat.length < best.length) {
        best = idat;
        bestCand = r.c;
      }
    }
    if (r !== ranked[0] && Date.now() > deadline) break;
  }

  return { width, height, cand: bestCand, idat: best, plane: ranked[0].filtered };
}

mkdirSync(O, { recursive: true });
const ids = readdirSync(I).sort();
const solved = [];
for (const id of ids) {
  const s = solve(readFileSync(join(I, id, 'image.png')));
  solved.push({ id, ...s });
}

// Second pass: the optimal-parse encoder costs seconds per megabyte, so it goes to
// the cheapest images first — they finish inside the wall and the rest keep zlib.
const order = solved.map((s, i) => ({ i, size: s.plane.length })).sort((a, b) => a.size - b.size);
for (const { i } of order) {
  const s = solved[i];
  const spent = Date.now() - START;
  const left = Math.max(1, TOTAL_BUDGET_MS - spent - 1200);
  if (left < 900) break;
  const mb = s.plane.length / 1e6;
  const chain = mb > 3 ? 256 : mb > 1.5 ? 512 : 1024;
  const iterations = mb > 3 ? 2 : 3;
  const opt = deflateOptimal(s.plane, { iterations, maxChain: chain, maxNodes: 4, deadline: Date.now() + left });
  if (opt && opt.length < s.idat.length) {
    s.idat = opt;
  }
}

for (const s of solved) {
  const out = join(O, s.id);
  mkdirSync(out, { recursive: true });
  writeFileSync(join(out, 'image.png'), assemble(s.width, s.height, s.cand.ct, s.cand.extra, s.idat));
}
