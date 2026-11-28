// png-squeeze-01 entry (v3): re-encode each screenshot as the smallest exact PNG we can find in the wall budget.
// Pipeline per instance: decode to RGBA, build the exact forms the image allows (palette / grey / RGB / RGBA,
// with a tRNS key when one transparent value covers every non-opaque pixel), screen every form x filter choice
// (fixed, minimum-sum, fewest-pairs, brute force for 1-byte forms) by zlib level 6 size, then run a strip-level
// Viterbi filter search (strips of 12 rows share one filter; the path is chosen by level-6 size with the previous
// strip as dictionary, so the LZ77 dictionary stays coherent across strips) for the two leading forms. The winning
// dataset is written with an optimal-parse deflate: hash-chain match finding with sublen candidates, shortest-path
// parse, statistical (-log2) Huffman-cost iteration with seeded randomization restarts, and greedy block splitting
// with per-block reparse. That deflate runs as an embedded WebAssembly module compiled from our own C; if it cannot
// run, an equivalent JavaScript deflate below takes over at reduced parameters. Deterministic: budgets are work
// counters (chain steps, raw bytes), never the clock; the only randomness is a fixed-seed PRNG inside the deflate.
import { mkdirSync, readdirSync, readFileSync, statSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { constants, deflateSync, inflateSync } from 'node:zlib';

// ---------------------------------------------------------------- PNG decode (own)
const SIG = [137, 80, 78, 71, 13, 10, 26, 10];
const CHAN = { 0: 1, 2: 3, 3: 1, 4: 2, 6: 4 };

function paethPred(a, b, c) {
  const p = a + b - c;
  const pa = Math.abs(p - a), pb = Math.abs(p - b), pc = Math.abs(p - c);
  if (pa <= pb && pa <= pc) return a;
  return pb <= pc ? b : c;
}

function decodePng(bytes) {
  for (let i = 0; i < 8; i++) if (bytes[i] !== SIG[i]) throw new Error('bad PNG signature');
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  let at = 8, width = 0, height = 0, colourType = -1;
  let palette = null, trns = null;
  const idat = [];
  while (at + 12 <= bytes.length) {
    const len = view.getUint32(at);
    const type = String.fromCharCode(bytes[at + 4], bytes[at + 5], bytes[at + 6], bytes[at + 7]);
    const data = bytes.subarray(at + 8, at + 8 + len);
    at += 12 + len;
    if (type === 'IHDR') {
      const dv = new DataView(data.buffer, data.byteOffset, 13);
      width = dv.getUint32(0); height = dv.getUint32(4); colourType = data[9];
      if (data[8] !== 8 || data[12] !== 0) throw new Error('unsupported IHDR');
    } else if (type === 'PLTE') palette = data;
    else if (type === 'tRNS') trns = data;
    else if (type === 'IDAT') idat.push(data);
    else if (type === 'IEND') break;
  }
  const bpp = CHAN[colourType];
  const stride = width * bpp;
  const raw = inflateSync(idat.length === 1 ? idat[0] : Buffer.concat(idat));
  const samples = new Uint8Array(height * stride);
  for (let y = 0; y < height; y++) {
    const ft = raw[y * (stride + 1)];
    const src = y * (stride + 1) + 1, o = y * stride, p = o - stride;
    if (ft === 0) samples.set(raw.subarray(src, src + stride), o);
    else if (ft === 1) for (let i = 0; i < stride; i++) samples[o + i] = raw[src + i] + (i >= bpp ? samples[o + i - bpp] : 0);
    else if (ft === 2) for (let i = 0; i < stride; i++) samples[o + i] = raw[src + i] + (y > 0 ? samples[p + i] : 0);
    else if (ft === 3) for (let i = 0; i < stride; i++) samples[o + i] = raw[src + i] + (((i >= bpp ? samples[o + i - bpp] : 0) + (y > 0 ? samples[p + i] : 0)) >> 1);
    else for (let i = 0; i < stride; i++) {
      const a = i >= bpp ? samples[o + i - bpp] : 0, b = y > 0 ? samples[p + i] : 0, c = y > 0 && i >= bpp ? samples[p + i - bpp] : 0;
      samples[o + i] = raw[src + i] + paethPred(a, b, c);
    }
  }
  const n = width * height;
  const rgba = new Uint8Array(n * 4);
  if (colourType === 6) rgba.set(samples);
  else if (colourType === 2) {
    const key = trns === null ? -1 : (trns[1] << 16) | (trns[3] << 8) | trns[5];
    for (let i = 0, s = 0, d = 0; i < n; i++, s += 3, d += 4) {
      rgba[d] = samples[s]; rgba[d + 1] = samples[s + 1]; rgba[d + 2] = samples[s + 2];
      rgba[d + 3] = ((samples[s] << 16) | (samples[s + 1] << 8) | samples[s + 2]) === key ? 0 : 255;
    }
  } else if (colourType === 0) {
    const key = trns === null ? -1 : trns[1];
    for (let i = 0, d = 0; i < n; i++, d += 4) {
      const g = samples[i];
      rgba[d] = rgba[d + 1] = rgba[d + 2] = g;
      rgba[d + 3] = g === key ? 0 : 255;
    }
  } else if (colourType === 4) {
    for (let i = 0, s = 0, d = 0; i < n; i++, s += 2, d += 4) {
      rgba[d] = rgba[d + 1] = rgba[d + 2] = samples[s];
      rgba[d + 3] = samples[s + 1];
    }
  } else {
    const entries = palette.length / 3;
    const lut = new Uint8Array(entries * 4);
    for (let e = 0; e < entries; e++) {
      lut[e * 4] = palette[e * 3]; lut[e * 4 + 1] = palette[e * 3 + 1]; lut[e * 4 + 2] = palette[e * 3 + 2];
      lut[e * 4 + 3] = trns !== null && e < trns.length ? trns[e] : 255;
    }
    for (let i = 0, d = 0; i < n; i++, d += 4) {
      const e = samples[i];
      rgba[d] = lut[e * 4]; rgba[d + 1] = lut[e * 4 + 1]; rgba[d + 2] = lut[e * 4 + 2]; rgba[d + 3] = lut[e * 4 + 3];
    }
  }
  return { width, height, rgba };
}

// ---------------------------------------------------------------- PNG encode (own)
const CRC_TABLE = (() => {
  const t = new Int32Array(256);
  for (let n = 0; n < 256; n++) { let c = n; for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1; t[n] = c; }
  return t;
})();
function crc32(bytes, start, end) {
  let c = -1;
  for (let i = start; i < end; i++) c = CRC_TABLE[(c ^ bytes[i]) & 0xff] ^ (c >>> 8);
  return (c ^ -1) >>> 0;
}
function encodePng(width, height, form, idat) {
  const chunks = [];
  const ihdr = new Uint8Array(13);
  const iv = new DataView(ihdr.buffer);
  iv.setUint32(0, width); iv.setUint32(4, height);
  ihdr[8] = 8; ihdr[9] = form.colourType;
  chunks.push(['IHDR', ihdr]);
  if (form.plte !== null) chunks.push(['PLTE', form.plte]);
  if (form.trns !== null) chunks.push(['tRNS', form.trns]);
  chunks.push(['IDAT', idat]);
  chunks.push(['IEND', new Uint8Array(0)]);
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

// ---------------------------------------------------------------- analysis + forms (own)
function wordsOf(rgba) {
  const at = rgba.byteOffset % 4 === 0 ? rgba : rgba.slice();
  return new Uint32Array(at.buffer, at.byteOffset, at.length >>> 2);
}
function analyse(rgba) {
  const n = rgba.length >>> 2;
  const u32 = wordsOf(rgba);
  let opaque = true, grey = true, many = false;
  const counts = new Map();
  for (let i = 0, d = 0; i < n; i++, d += 4) {
    if (rgba[d + 3] !== 255) opaque = false;
    if (rgba[d] !== rgba[d + 1] || rgba[d] !== rgba[d + 2]) grey = false;
    if (!many) {
      const c = u32[i], k = counts.get(c);
      if (k === undefined) { if (counts.size === 256) many = true; else counts.set(c, 1); }
      else counts.set(c, k + 1);
    }
  }
  const colours = many ? null : [...counts.keys()].map((c) => {
    const b = new Uint8Array(Uint32Array.of(c).buffer);
    return { rgba: [b[0], b[1], b[2], b[3]], word: c, count: counts.get(c) };
  });
  return { opaque, grey, colours };
}
function transparentKey(rgba, grey) {
  let key = -1;
  for (let d = 0; d < rgba.length; d += 4) {
    const a = rgba[d + 3];
    if (a === 255) continue;
    if (a !== 0) return null;
    const v = grey ? rgba[d] : (rgba[d] << 16) | (rgba[d + 1] << 8) | rgba[d + 2];
    if (key === -1) key = v; else if (key !== v) return null;
  }
  if (key === -1) return null;
  for (let d = 0; d < rgba.length; d += 4) {
    if (rgba[d + 3] !== 255) continue;
    const v = grey ? rgba[d] : (rgba[d] << 16) | (rgba[d + 1] << 8) | rgba[d + 2];
    if (v === key) return null;
  }
  return key;
}
function samplesOf(rgba, ct) {
  const n = rgba.length >>> 2;
  if (ct === 6) return rgba;
  const ch = ct === 0 ? 1 : ct === 4 ? 2 : 3;
  const out = new Uint8Array(n * ch);
  for (let i = 0, d = 0, s = 0; i < n; i++, d += 4, s += ch) {
    if (ct === 0) out[s] = rgba[d];
    else if (ct === 4) { out[s] = rgba[d]; out[s + 1] = rgba[d + 3]; }
    else { out[s] = rgba[d]; out[s + 1] = rgba[d + 1]; out[s + 2] = rgba[d + 2]; }
  }
  return out;
}
function paletteForm(rgba, colours, order) {
  const lum = (c) => 299 * c.rgba[0] + 587 * c.rgba[1] + 114 * c.rgba[2];
  const entries = [...colours].sort((x, y) => {
    const ta = x.rgba[3] === 255 ? 1 : 0, tb = y.rgba[3] === 255 ? 1 : 0;
    if (ta !== tb) return ta - tb;
    if (ta === 0 && x.rgba[3] !== y.rgba[3]) return x.rgba[3] - y.rgba[3];
    if (order === 'luminance') return lum(x) - lum(y) || x.word - y.word;
    return y.count - x.count || x.word - y.word;
  });
  const index = new Map(entries.map((c, i) => [c.word, i]));
  const plte = new Uint8Array(entries.length * 3);
  let transparent = 0;
  entries.forEach((c, i) => {
    plte[i * 3] = c.rgba[0]; plte[i * 3 + 1] = c.rgba[1]; plte[i * 3 + 2] = c.rgba[2];
    if (c.rgba[3] !== 255) transparent = i + 1;
  });
  const trns = transparent === 0 ? null : Uint8Array.from(entries.slice(0, transparent), (c) => c.rgba[3]);
  const u32 = wordsOf(rgba);
  const indices = new Uint8Array(u32.length);
  for (let i = 0; i < u32.length; i++) indices[i] = index.get(u32[i]);
  return { plte, trns, indices };
}
const FILTERS_PALETTE = [0];
const FILTERS_PALETTE_LUM = [0, 'brute'];
const FILTERS_CHANNELS = [0, 1, 2, 4, 'brute'];
function formsOf(rgba) {
  const { opaque, grey, colours } = analyse(rgba);
  const forms = [];
  if (colours !== null) {
    for (const [order, filters] of [['count', FILTERS_PALETTE], ['luminance', FILTERS_PALETTE_LUM]]) {
      const p = paletteForm(rgba, colours, order);
      forms.push({ colourType: 3, bpp: 1, samples: p.indices, plte: p.plte, trns: p.trns, filters });
    }
    if (!grey) return forms;
  }
  const key = opaque ? null : transparentKey(rgba, grey);
  let ct, trns = null;
  if (grey) {
    ct = opaque || key !== null ? 0 : 4;
    if (key !== null) trns = Uint8Array.of(0, key);
  } else {
    ct = opaque || key !== null ? 2 : 6;
    if (key !== null) trns = Uint8Array.of(0, key >>> 16, 0, (key >>> 8) & 0xff, 0, key & 0xff);
  }
  const bpp = { 0: 1, 2: 3, 4: 2, 6: 4 }[ct];
  forms.push({ colourType: ct, bpp, samples: samplesOf(rgba, ct), plte: null, trns, filters: FILTERS_CHANNELS });
  return forms;
}

// ---------------------------------------------------------------- filters + screen (own)
function filterRow(type, cur, prev, bpp, out) {
  const n = cur.length;
  if (type === 0) out.set(cur);
  else if (type === 1) for (let i = 0; i < n; i++) out[i] = cur[i] - (i >= bpp ? cur[i - bpp] : 0);
  else if (type === 2) for (let i = 0; i < n; i++) out[i] = cur[i] - (prev === null ? 0 : prev[i]);
  else if (type === 3) for (let i = 0; i < n; i++) out[i] = cur[i] - (((i >= bpp ? cur[i - bpp] : 0) + (prev === null ? 0 : prev[i])) >> 1);
  else for (let i = 0; i < n; i++) {
    const a = i >= bpp ? cur[i - bpp] : 0, b = prev === null ? 0 : prev[i], c = prev !== null && i >= bpp ? prev[i - bpp] : 0;
    out[i] = cur[i] - paethPred(a, b, c);
  }
}
function signedSum(row) {
  let s = 0;
  for (let i = 0; i < row.length; i++) { const v = row[i]; s += v < 128 ? v : 256 - v; }
  return s;
}
// Brute-force row trials compress after the previous 32 KiB (the kit's own scale.mjs context):
// at 8 KiB the screen mis-ranks brute vs heuristic choices on the alpha/rich instances (measured
// +557 practice points for ~1 s). Restored in v2 per the winner study (rich/alpha are where we
// lose most to the top-20 median: -75.6/-61.9 points).
const BRUTE_CONTEXT = 16384, BRUTE_LEVEL = 4;
function filtered(samples, width, height, bpp, choice) {
  const stride = width * bpp;
  const raw = new Uint8Array(height * (stride + 1));
  const trial = Array.from({ length: 5 }, (_, t) => { const r = new Uint8Array(stride + 1); r[0] = t; return r; });
  const seen = new Uint32Array(65536);
  let stamp = 0;
  for (let y = 0; y < height; y++) {
    const cur = samples.subarray(y * stride, (y + 1) * stride);
    const prev = y === 0 ? null : samples.subarray((y - 1) * stride, y * stride);
    const at = y * (stride + 1);
    if (typeof choice === 'number') {
      raw[at] = choice;
      filterRow(choice, cur, prev, bpp, raw.subarray(at + 1, at + 1 + stride));
      continue;
    }
    const before = raw.subarray(Math.max(0, at - BRUTE_CONTEXT), at);
    let type = 0, best = Infinity;
    for (let t = 0; t < 5; t++) {
      filterRow(t, cur, prev, bpp, trial[t].subarray(1));
      let cost;
      if (choice === 'minsum') cost = signedSum(trial[t].subarray(1));
      else if (choice === 'pairs') {
        const row = trial[t].subarray(1);
        let cnt = 0; stamp++;
        for (let i = 1; i < row.length; i++) { const pair = (row[i - 1] << 8) | row[i]; if (seen[pair] !== stamp) { seen[pair] = stamp; cnt++; } }
        cost = cnt;
      } else cost = deflateSync(trial[t], before.length === 0 ? { level: BRUTE_LEVEL, memLevel: 9 } : { level: BRUTE_LEVEL, memLevel: 9, dictionary: before }).length;
      if (cost < best) { best = cost; type = t; }
    }
    raw.set(trial[type], at);
  }
  return raw;
}

// Strip-Viterbi filter choice (winner-study finding: top entries use per-strip filter Viterbi with
// zlib-L6 costs; on i002 it took zopfli from 45,577 (filter 0) to 41,031 (strip-4), matching the
// board leader's 40,983). Each strip of `stripRows` rows shares one filter; the sequence is chosen
// by dynamic programming where the cost of a strip under filter f after a strip under filter g is
// the zlib level-6 size of the strip with the previous strip as dictionary. Greedy per-row choice
// (brute) loses because locally-good filters pollute the dictionary for neighbouring rows; the
// Viterbi sequence keeps the dictionary coherent. Deterministic: costs are compressed lengths,
// ties keep the earlier (lower) filter index via strict <.
function viterbiFiltered(samples, width, height, bpp, stripRows) {
  const stride = width * bpp;
  const nStrips = Math.ceil(height / stripRows);
  const D = [];
  for (let s = 0; s < nStrips; s++) {
    const y0 = s * stripRows, y1 = Math.min(height, y0 + stripRows), rows = y1 - y0;
    const per = [];
    for (let f = 0; f < 5; f++) {
      const buf = new Uint8Array(rows * (stride + 1));
      for (let y = y0; y < y1; y++) {
        const cur = samples.subarray(y * stride, (y + 1) * stride);
        const prev = y === 0 ? null : samples.subarray((y - 1) * stride, y * stride);
        const at = (y - y0) * (stride + 1);
        buf[at] = f;
        filterRow(f, cur, prev, bpp, buf.subarray(at + 1, at + 1 + stride));
      }
      per.push(buf);
    }
    D.push(per);
  }
  let dp = new Float64Array(5);
  const back = [new Int8Array(5).fill(-1)];
  for (let f = 0; f < 5; f++) dp[f] = deflateSync(D[0][f], { level: 6, memLevel: 9 }).length;
  for (let s = 1; s < nStrips; s++) {
    const ndp = new Float64Array(5).fill(Infinity), bk = new Int8Array(5);
    for (let f = 0; f < 5; f++) for (let g = 0; g < 5; g++) {
      const c = dp[g] + deflateSync(D[s][f], { level: 6, memLevel: 9, dictionary: D[s - 1][g] }).length;
      if (c < ndp[f]) { ndp[f] = c; bk[f] = g; }
    }
    dp = ndp; back.push(bk);
  }
  let bestF = 0;
  for (let f = 1; f < 5; f++) if (dp[f] < dp[bestF]) bestF = f;
  const seq = new Int8Array(nStrips);
  seq[nStrips - 1] = bestF;
  for (let s = nStrips - 1; s > 0; s--) seq[s - 1] = back[s][seq[s]];
  const raw = new Uint8Array(height * (stride + 1));
  for (let s = 0; s < nStrips; s++) raw.set(D[s][seq[s]], s * stripRows * (stride + 1));
  return raw;
}

const SCREEN_OPTS = { level: 6, memLevel: 8, strategy: constants.Z_DEFAULT_STRATEGY };
function screenWinner(rgba, width, height) {
  let best = null;
  const formBest = [];
  for (const form of formsOf(rgba)) {
    const chunks = (form.plte === null ? 0 : 12 + form.plte.length) + (form.trns === null ? 0 : 12 + form.trns.length);
    let fBest = Infinity;
    const consider = (choice) => {
      const data = filtered(form.samples, width, height, form.bpp, choice);
      const bytes = deflateSync(data, SCREEN_OPTS).length + chunks;
      if (bytes < fBest) fBest = bytes;
      if (best === null || bytes < best.bytes) best = { form, choice, data, bytes };
    };
    for (const choice of form.filters) {
      if (choice === 'brute' && form.bpp > 1) continue;
      consider(choice);
    }
    formBest.push({ form, chunks, fBest });
  }
  // Viterbi generation is the screen's priciest candidate: run it only for the two forms that
  // led the fixed-filter stage (a form far behind on fixed filters does not overtake with Viterbi).
  formBest.sort((a, b) => a.fBest - b.fBest);
  for (const { form, chunks } of formBest.slice(0, 2)) {
    const vitData = viterbiFiltered(form.samples, width, height, form.bpp, 12);
    const vitBytes = deflateSync(vitData, SCREEN_OPTS).length + chunks;
    if (best === null || vitBytes < best.bytes) best = { form, choice: 'viterbi12', data: vitData, bytes: vitBytes };
  }
  return best;
}


// ---------------------------------------------------------------- WASM deflate (own, C -> WebAssembly)
// The same optimal-parse deflate as the JS one below, compiled from C: hash-chain match finding,
// shortest-path parse with statistical (-log2) costs, seeded randomization restarts, greedy block
// splitting with per-block statistical reparse. It runs the full iteration schedule the JS version
// cannot afford in the wall budget. Deterministic: fixed RNG seed, work-counter budgets, no clock.
// If instantiation or a call fails, the JS deflate below runs instead (forced reduced parameters).
const WASM_B64 = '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IAZCgICAgICAgIrAADcDkDIgBkKAgICAgICAisAANwOIMiAGQoCAgICAgICKwAA3A4AyIAZCgICAgICAgIrAADcD+DEgBkKAgICAgICAisAANwPwMSAGQoCAgICAgICKwAA3A+gxIAZCgICAgICAgIrAADcD4DEgBkKAgICAgICAisAANwPYMSAGQoCAgICAgICKwAA3A9AxIAZCgICAgICAgIrAADcDyDEgBkKAgICAgICAisAANwPAMSAGQoCAgICAgICKwAA3A7gxIAZCgICAgICAgIrAADcDsDEgBkKAgICAgICAisAANwOoMSAGQoCAgICAgICKwAA3A6AxIAZCgICAgICAgIrAADcDmDEgBkKAgICAgICAisAANwOQMSAGQoCAgICAgICKwAA3A4gxIAZCgICAgICAgIrAADcDgDEgBkKAgICAgICAisAANwP4MCAGQoCAgICAgICKwAA3A/AwIAZCgICAgICAgIrAADcD6DAgBkKAgICAgICAisAANwPgMCAGQoCAgICAgICKwAA3A9gwIAZCgICAgICAgIrAADcD0DAgBkKAgICAgICAisAANwPIMCAGQoCAgICAgICKwAA3A8AwIAZCgICAgICAgIrAADcDuDAgBkKAgICAgICAisAANwOwMCAAIAZBgMUAakEAIAEgBkHgxABqIAZBsDJqIAZBsDBqIBggFiAGQcjEAGogBkGwxABqEIWAgIAAGiAGIAYoAthEIg02AqgmIAZBADYCpCYgBiAGQcjEAGo2AqAmIAZByMQAakEAIA0gBkGsJmogBkGsL2oQhoCAgAAhEEEAKAKglYCAACEKAkAgDUEBSA0AIAYoAtBEIQcgBigCzEQhCSAGKALIRCEIIA0hDANAAkACQCAIKAIAIgtBAEgNACALQQJ0QaCNgIAAaigCACELDAELIAkoAgBBAnQiC0HAnoCAAGooAgAgC0GwloCAAGooAgBBAnRBoI2AgABqKAIAaiAHKAIAQQJ0IgtB4K6AgABqKAIAQQJ0QZCvmIAAaigCAGogC0HwroiAAGooAgBqIQsLIAhBBGohCCAJQQRqIQkgB0EEaiEHIAsgCmohCiAMQX9qIgwNAAsLIAYgCkEDaiAQSDYCrDAgAUEBdiEHAkBBACgCkI2AgAAiCA0AQbD+6YAAIQhBAEGw/umAADYCkI2AgAALIAdBgAhqIS4CQCAHQZAIaiIvIAhqIgc/AEEQdCIJTQ0AIAcgCWtB//8DakEQdkAAGkEAKAKQjYCAACEICyAGIAhBD2pBcHEiCDYCjCYgBiAuNgKQJkEAIAggLmo2ApCNgIAAIAZBADYCnCYgBkIANwKUJiAGQYwmaiAGQaAmakEBEIeAgIAAAkAgBigCnCZBAUgNAAJAAkAgBigClCYiByAGKAKQJiIITw0AIAYoAowmIQwgByEIDAELIAhBAXRBAXIhCAJAQQAoApCNgIAAIgkNAEGw/umAACEJQQBBsP7pgAA2ApCNgIAACwJAIAhBACAIQQBKGyIKIAlqQRBqIgg/AEEQdCIMTQ0AIAggDGtB//8DakEQdkAAGkEAKAKQjYCAACEJIAYoApQmIQcLQQAhCEEAIAlBD2pBcHEiDCAKajYCkI2AgAACQCAHRQ0AIAYoAowmIQsgB0EDcSEKQQAhCAJAIAdBBEkNACAHQXxxIRBBACEIA0AgDCAIaiIHIAsgCGoiCS0AADoAACAHQQFqIAlBAWotAAA6AAAgB0ECaiAJQQJqLQAAOgAAIAdBA2ogCUEDai0AADoAACAQIAhBBGoiCEcNAAsLAkAgCkUNACALIAhqIQcgDCAIaiEIA0AgCCAHLQAAOgAAIAdBAWohByAIQQFqIQggCkF/aiIKDQALCyAGKAKUJiEICyAGIAw2AowmIAYgBigCkCZBAXRBAXI2ApAmCyAGIAhBAWo2ApQmIAwgCGogBigCmCY6AAAgBkIANwKYJgtB7NoAQcyrASADGyEHAkBBACgCkI2AgAAiCA0AQbD+6YAAIQhBAEGw/umAADYCkI2AgAALIAYoApQmITACQCAIIAdqQRBqIgk/AEEQdCIKTQ0AIAkgCmtB//8DakEQdkAAGkEAKAKQjYCAACEICyAIQQ9qQXBxIjEgDTYCBCAxQQA2AgBBACAxIAdqNgKQjYCAACAxIAZByMQAakEAIA0gMUEMciAxQYwJahCGgICAADYCCCAxQdBXaiEyQQAhMyAxITRBACE1QQEhNgJAA0BBACEnQX8hKUF/IRtBACEdQQAhHEEAISQDQCAGKALURCEIAkACQCAxICRBjApsaiIoKAIAIgcNAEEAIQcMAQsgCCAHQQJ0akF8aigCACEHCwJAIAggKCgCBEECdGpBfGooAgAgB2siCEGAgAFIDQAgKEEEaiEOIChBCGohLSAItyE3IAe3IThBACEQA0AgKCgCACILIA4oAgAiD04hCAJAAkAgNyAQQQN0QYCIgIAAaisDAKIgOKAiOZlEAAAAAAAA4EFjRQ0AIDmqIQwMAQtBgICAgHghDAsCQCAIDQAgBigC1EQhDSALIQcgDyEIA0AgByAHIAhqQQF1IglBAWogDSAJQQJ0aigCACAMSiIKGyIHIAkgCCAKGyIISA0ACyAHIAtMDQAgByAPTg0AQQAhCQNAIAZBkMcAaiAJaiIIQgA3AwAgCEHAAGpCADcDACAIQThqQgA3AwAgCEEwakIANwMAIAhBKGpCADcDACAIQSBqQgA3AwAgCEEYakIANwMAIAhBEGpCADcDACAIQQhqQgA3AwAgCUHIAGoiCUGAEkcNAAsgBkIANwP4AiAGQgA3A/ACIAZCADcD6AIgBkIANwPgAiAGQgA3A9gCIAZCADcD0AIgBkIANwPIAiAGQgA3A8ACIAZCADcDuAIgBkIANwOwAiAGQgA3A6gCIAZCADcDoAIgBkIANwOYAiAGQgA3A5ACIAZCADcDiAIgBkIANwOAAiAGQgA3A/gBIAZCADcD8AEgBkIANwPoASAGQgA3A+ABIAZCADcD2AEgBkIANwPQASAGQgA3A8gBIAZCADcDwAEgBkIANwO4ASAGQgA3A7ABIAZCADcDqAEgBkIANwOgASAGQgA3A5gBIAZCADcDkAEgBkIANwOIASAGQgA3A4ABIAYoAshEIAtBAnQiD2ohCCAGKALMRCAPaiEKIAYoAtBEIA9qIQwgCyENA0ACQAJAIAgoAgAiCUEASA0AIAZBkMcAaiAJQQN0aiEJDAELIAZBkMcAaiAKKAIAQQJ0QbCWgIAAaigCAEEDdGoiCSAJKwMARAAAAAAAAPA/oDkDACAGQYABaiAMKAIAQQJ0QeCugIAAaigCAEEDdGohCQsgCSAJKwMARAAAAAAAAPA/oDkDACAIQQRqIQggCkEEaiEKIAxBBGohDCAHIA1BAWoiDUcNAAsgBiAGKwOQV0QAAAAAAADwP6A5A5BXIAZBkMcAaiAGQYABaiAGQYALaiAGQYAKahCIgICAACAGQYALaiAGQYAKahCJgICAACEmIAYoAshEIhIgD2ohCCAGKALMRCIfIA9qIQkgBigC0EQiKiAPaiEKIAYoAoATIQwDQAJAAkAgCCgCACINQQBIDQAgBkGAC2ogDUECdGooAgAhDQwBCyAJKAIAQQJ0Ig1BwJ6AgABqKAIAIAZBgAtqIA1BsJaAgABqKAIAQQJ0aigCAGogBkGACmogCigCAEECdCINQeCugIAAaigCAEECdGooAgBqIA1B8K6IgABqKAIAaiENCyAIQQRqIQggCUEEaiEJIApBBGohCiANIAxqIQwgByALQQFqIgtHDQALIA4oAgAhD0EAIQkDQCAGQZDHAGogCWoiCEIANwMAIAhBwABqQgA3AwAgCEE4akIANwMAIAhBMGpCADcDACAIQShqQgA3AwAgCEEgakIANwMAIAhBGGpCADcDACAIQRBqQgA3AwAgCEEIakIANwMAIAlByABqIglBgBJHDQALIAZCADcDiEcgBkIANwOARyAGQgA3A/hGIAZCADcD8EYgBkIANwPoRiAGQgA3A+BGIAZCADcD2EYgBkIANwPQRiAGQgA3A8hGIAZCADcDwEYgBkIANwO4RiAGQgA3A7BGIAZCADcDqEYgBkIANwOgRiAGQgA3A5hGIAZCADcDkEYgBkIANwOIRiAGQgA3A4BGIAZCADcD+EUgBkIANwPwRSAGQgA3A+hFIAZCADcD4EUgBkIANwPYRSAGQgA3A9BFIAZCADcDyEUgBkIANwPARSAGQgA3A7hFIAZCADcDsEUgBkIANwOoRSAGQgA3A6BFIAZCADcDmEUgBkIANwOQRQJAIA8gB0wiIw0AIA8gB2shDSASIAdBAnQiCWohCCAfIAlqIQogKiAJaiELA0ACQAJAIAgoAgAiCUEASA0AIAZBkMcAaiAJQQN0aiEJDAELIAZBkMcAaiAKKAIAQQJ0QbCWgIAAaigCAEEDdGoiCSAJKwMARAAAAAAAAPA/oDkDACAGQZDFAGogCygCAEECdEHgroCAAGooAgBBA3RqIQkLIAkgCSsDAEQAAAAAAADwP6A5AwAgCEEEaiEIIApBBGohCiALQQRqIQsgDUF/aiINDQALCyAMICZqISYgBiAGKwOQV0QAAAAAAADwP6A5A5BXIAZBkMcAaiAGQZDFAGogBkGAAWogBhCIgICAACAGQYABaiAGEImAgIAAIRIgBigCgAkhDAJAICMNACAPIAdrIQsgBigCyEQgB0ECdCIKaiEIIAYoAsxEIApqIQkgBigC0EQgCmohCgNAAkACQCAIKAIAIg1BAEgNACAGQYABaiANQQJ0aigCACENDAELIAkoAgBBAnQiDUHAnoCAAGooAgAgBkGAAWogDUGwloCAAGooAgBBAnRqKAIAaiAGIAooAgBBAnQiDUHgroCAAGooAgBBAnRqKAIAaiANQfCuiIAAaigCAGohDQsgCEEEaiEIIAlBBGohCSAKQQRqIQogDSAMaiEMIAtBf2oiCw0ACwsgLSgCACAMIBJqIg0gJmprIg8gJ0wNAEEAIQgDQCAGQYAdaiAIaiIJIAZBgAtqIAhqIgooAgA2AgAgBkGAFGogCGoiDCAGQYABaiAIaiILKAIANgIAIAlBBGogCkEEaikCADcCACAMQQRqIAtBBGopAgA3AgAgCEEMaiIIQYAJRw0ACyAGKAJ8ITogBigC/AohICAGKAJ4ITsgBigC+AohHiAGKAJ0ITwgBigC9AohFyAGKAJwIT0gBigC8AohKyAGKAJsIT4gBigC7AohFCAGKAJoIT8gBigC6AohISAGKAJkIUAgBigC5AohIiAGKAJgIUEgBigC4AohJSAGKAJcIUIgBigC3AohESAGKAJYIUMgBigC2AohLCAGKAJUIUQgBigC1AohGSAGKAJQIUUgBigC0AohAiAGKAJMIUYgBigCzAohAyAGKAJIIUcgBigCyAohFiAGKAJEIUggBigCxAohGCAGKAJAIUkgBigCwAohSiAGKAI8IUsgBigCvAohTCAGKAI4IU0gBigCuAohTiAGKAI0IU8gBigCtAohUCAGKAIwIVEgBigCsAohUiAGKAIsIVMgBigCrAohVCAGKAIoIVUgBigCqAohViAGKAIkIVcgBigCpAohWCAGKAIgIVkgBigCoAohWiAGKAIcIVsgBigCnAohXCAGKAIYIV0gBigCmAohXiAGKAIUIV8gBigClAohYCAGKAIQIWEgBigCkAohYiAGKAIMIWMgBigCjAohZCAGKAIIIWUgBigCiAohZiAGKAIEIWcgBigChAohaCAGKAIAIWkgBigCgAohaiANIRwgJiEdIAchGyAkISkgDyEnCyAQQQFqIhBBB0cNAAsLICRBAWoiJCA2Rw0ACyApQQBIDQECQCA2IClBAWoiDEwNACA2IQcCQCA1IClrQQNxRQ0AIDMgKWtBA3EhCUEAIQcgNCEIA0AgCEGMCmogCEGMChCCgICAABogCEH0dWohCCAJIAdBAWoiB0cNAAsgNiAHayEHCyApIDVrQXxLDQAgMiAHQYwKbGohCANAIAhBsChqIAhBpB5qIglBjAoQgoCAgAAaIAkgCEGYFGoiCkGMChCCgICAABogCiAIQYwKaiIJQYwKEIKAgIAAGiAJIAhBjAoQgoCAgAAaIAhB0FdqIQggB0F8aiIHIAxKDQALCyAxIAxBjApsaiIMIBs2AgAgDCAcNgIIIAwgMSApQYwKbGoiBygCBDYCBCAHQQRqIQtBgHchCANAIAcgCGoiCUGYE2ogBkGAFGogCGoiCkGACWopAwA3AgAgCUGgE2ogCkGICWopAwA3AgAgCEEQaiIIDQALIAwgaTYCjAkgDEGICmogOjYCACAMQYQKaiA7NgIAIAxBgApqIDw2AgAgDEH8CWogPTYCACAMQfgJaiA+NgIAIAxB9AlqID82AgAgDEHwCWogQDYCACAMQewJaiBBNgIAIAxB6AlqIEI2AgAgDEHkCWogQzYCACAMQeAJaiBENgIAIAxB3AlqIEU2AgAgDEHYCWogRjYCACAMQdQJaiBHNgIAIAxB0AlqIEg2AgAgDEHMCWogSTYCACAMQcgJaiBLNgIAIAxBxAlqIE02AgAgDEHACWogTzYCACAMQbwJaiBRNgIAIAxBuAlqIFM2AgAgDEG0CWogVTYCACAMQbAJaiBXNgIAIAxBrAlqIFk2AgAgDEGoCWogWzYCACAMQaQJaiBdNgIAIAxBoAlqIF82AgAgDEGcCWogYTYCACAMQZgJaiBjNgIAIAxBlAlqIGU2AgAgDEGQCWogZzYCACAHIB02AgggCyAbNgIAQYB3IQgDQCAHIAhqIglBjAlqIAZBgB1qIAhqIgpBgAlqKQMANwIAIAlBlAlqIApBiAlqKQMANwIAIAhBEGoiCA0ACyAHIGo2AowJIAdBiApqICA2AgAgB0GECmogHjYCACAHQYAKaiAXNgIAIAdB/AlqICs2AgAgB0H4CWogFDYCACAHQfQJaiAhNgIAIAdB8AlqICI2AgAgB0HsCWogJTYCACAHQegJaiARNgIAIAdB5AlqICw2AgAgB0HgCWogGTYCACAHQdwJaiACNgIAIAdB2AlqIAM2AgAgB0HUCWogFjYCACAHQdAJaiAYNgIAIAdBzAlqIEo2AgAgB0HICWogTDYCACAHQcQJaiBONgIAIAdBwAlqIFA2AgAgB0G8CWogUjYCACAHQbgJaiBUNgIAIAdBtAlqIFY2AgAgB0GwCWogWDYCACAHQawJaiBaNgIAIAdBqAlqIFw2AgAgB0GkCWogXjYCACAHQaAJaiBgNgIAIAdBnAlqIGI2AgAgB0GYCWogZDYCACAHQZQJaiBmNgIAIAdBkAlqIGg2AgAgM0EBaiEzIDRBjApqITQgNUEBaiE1IDZBAWoiNiAVRw0ACyAVITYLIDZBkApsIQcCQEEAKAKQjYCAACIIDQBBsP7pgAAhCEEAQbD+6YAANgKQjYCAAAsCQCAHQQAgB0EAShsiByAIakEQaiIJPwBBEHQiCk0NACAJIAprQf//A2pBEHZAABpBACgCkI2AgAAhCAtBACAIQQ9qQXBxIlggB2pBsP7pgAAgWBsiCDYCkI2AgAACQCA2QRhsIgdBACAHQQBKGyIHIAhqQRBqIgk/AEEQdCIKTQ0AIAkgCmtB//8DakEQdkAAGkEAKAKQjYCAACEIC0EAIAhBD2pBcHEiYCAHajYCkI2AgAAgMUEUaiESIDZBAkkhWiBYIQsgMSENQQAhIwNAIFggI0GQCmxqIgogMSAjQYwKbGoiDCkCADcCBCAKIAZByMQAajYCACAKQQhqIQ8gDEEEaiEQIApBBGohDkGAdyEIA0AgCyAIaiIHQYwJaiANIAhqIglBjAlqKAIANgIAIAdBkAlqIAlBkAlqKAIANgIAIAdBlAlqIAlBlAlqKAIANgIAIAdBmAlqIAlBmAlqKAIANgIAIAhBEGoiCA0ACyAKIAwoAowJNgKMCSAKQZAJaiAMQZAJaiImKAIANgIAIApBlAlqIAxBlAlqIicoAgA2AgAgCkGYCWogDEGYCWoiHygCADYCACAKQZwJaiAMQZwJaiIqKAIANgIAIApBoAlqIAxBoAlqIiQoAgA2AgAgCkGkCWogDEGkCWoiLSgCADYCACAKQagJaiAMQagJaiIpKAIANgIAIApBrAlqIAxBrAlqIhsoAgA2AgAgCkGwCWogDEGwCWoiHSgCADYCACAKQbQJaiAMQbQJaiIcKAIANgIAIApBuAlqIAxBuAlqIiAoAgA2AgAgCkG8CWogDEG8CWoiHigCADYCACAKQcAJaiAMQcAJaiIXKAIANgIAIApBxAlqIAxBxAlqIisoAgA2AgAgCkHICWogDEHICWoiFCgCADYCACAKQcwJaiAMQcwJaiIhKAIANgIAIApB0AlqIAxB0AlqIiIoAgA2AgAgCkHUCWogDEHUCWoiJSgCADYCACAKQdgJaiAMQdgJaiIRKAIANgIAIApB3AlqIAxB3AlqIiwoAgA2AgAgCkHgCWogDEHgCWoiGSgCADYCACAKQeQJaiAMQeQJaiICKAIANgIAIApB6AlqIAxB6AlqIgMoAgA2AgAgCkHsCWogDEHsCWoiFigCADYCACAKQfAJaiAMQfAJaiIYKAIANgIAIApB9AlqIAxB9AlqIkooAgA2AgAgCkH4CWogDEH4CWoiTCgCADYCACAKQfwJaiAMQfwJaiJOKAIANgIAIApBgApqIAxBgApqIlAoAgA2AgAgCkGECmogDEGECmoiUigCADYCACAMQYgKaiJUKAIAIQggCkEANgKMCiAKQYgKaiAINgIAIApBjAlqISgCQCBaDQBBACEHIAYoAtREIQhBACFWAkAgDCgCACIJRQ0AIAggCUECdGpBfGooAgAhVgsgDEGMCWohXCAIIBAoAgBBAnRqQXxqKAIAIV4gEiEIA0AgBkGQxwBqIAdqIglBEGogCCgCACIQt0QAAAAAAAAuQCAQGzkDACAJIAhBeGooAgAiELdEAAAAAAAALkAgEBs5AwAgCUEIaiAIQXxqKAIAIgm3RAAAAAAAAC5AIAkbOQMAIAhBDGohCCAHQRhqIgdBgBJHDQALIAYgXCgCACIIt0QAAAAAAAAuQCAIGzkDgB0gBiAmKAIAIgi3RAAAAAAAAC5AIAgbOQOIHSAGICcoAgAiCLdEAAAAAAAALkAgCBs5A5AdIAYgHygCACIIt0QAAAAAAAAuQCAIGzkDmB0gBiAqKAIAIgi3RAAAAAAAAC5AIAgbOQOgHSAGICQoAgAiCLdEAAAAAAAALkAgCBs5A6gdIAYgLSgCACIIt0QAAAAAAAAuQCAIGzkDsB0gBiApKAIAIgi3RAAAAAAAAC5AIAgbOQO4HSAGIBsoAgAiCLdEAAAAAAAALkAgCBs5A8AdIAYgHSgCACIIt0QAAAAAAAAuQCAIGzkDyB0gBiAcKAIAIgi3RAAAAAAAAC5AIAgbOQPQHSAGICAoAgAiCLdEAAAAAAAALkAgCBs5A9gdIAYgHigCACIIt0QAAAAAAAAuQCAIGzkD4B0gBiAXKAIAIgi3RAAAAAAAAC5AIAgbOQPoHSAGICsoAgAiCLdEAAAAAAAALkAgCBs5A/AdIAYgFCgCACIIt0QAAAAAAAAuQCAIGzkD+B0gBiAhKAIAIgi3RAAAAAAAAC5AIAgbOQOAHiAGICIoAgAiCLdEAAAAAAAALkAgCBs5A4geIAYgJSgCACIIt0QAAAAAAAAuQCAIGzkDkB4gBiARKAIAIgi3RAAAAAAAAC5AIAgbOQOYHiAGICwoAgAiCLdEAAAAAAAALkAgCBs5A6AeIAYgGSgCACIIt0QAAAAAAAAuQCAIGzkDqB4gBiACKAIAIgi3RAAAAAAAAC5AIAgbOQOwHiAGIAMoAgAiCLdEAAAAAAAALkAgCBs5A7geIAYgFigCACIIt0QAAAAAAAAuQCAIGzkDwB4gBiAYKAIAIgi3RAAAAAAAAC5AIAgbOQPIHiAGIEooAgAiCLdEAAAAAAAALkAgCBs5A9AeIAYgTCgCACIIt0QAAAAAAAAuQCAIGzkD2B4gBiBOKAIAIgi3RAAAAAAAAC5AIAgbOQPgHiAGIFAoAgAiCLdEAAAAAAAALkAgCBs5A+geIAYgUigCACIIt0QAAAAAAAAuQCAIGzkD8B4gBiBUKAIAIgi3RAAAAAAAAC5AIAgbOQP4HgJAQQAoApCNgIAAIgcNAEGw/umAACEHQQBBsP7pgAA2ApCNgIAACyBgICNBGGxqIQgCQCAHQZAgaj8AQRB0IglNDQAgByAJa0GPoARqQRB2QAAaQQAoApCNgIAAIQcLQQAgB0EPakFwcSIHQYAgaiIJNgKQjYCAACAIIAc2AgACQCAHQZDAAGo/AEEQdCIHTQ0AIAkgB2tBj6AEakEQdkAAGkEAKAKQjYCAACEJC0EAIAlBD2pBcHEiB0GAIGoiCTYCkI2AgAAgCCAHNgIEAkAgB0GQwABqPwBBEHQiB00NACAJIAdrQY+gBGpBEHZAABpBACgCkI2AgAAhCQtBACAJQQ9qQXBxIgdBgCBqIgk2ApCNgIAAIAggBzYCCAJAIAdBkMAAaj8AQRB0IgdNDQAgCSAHa0GPoARqQRB2QAAaQQAoApCNgIAAIQkLQQAgCUEPakFwcSIHQYAgajYCkI2AgAAgCEKAgICAgIABNwMQIAggBzYCDCAAIAZBgMUAaiBWIF4gBkHgxABqIAZBkMcAaiAGQYAdakEBQQEgCCAGQbDEAGoQhYCAgAAgDCgCCE4NACAOQQA2AgAgCiAINgIAIA8gCEEQaigCACIHNgIAIAhBACAHIApBDGogKBCGgICAABoLIApBjApqIR8gCkEMaiImICgQiYCAgAAhKiAKQYwIaigCACEJAkACQCAPKAIAIiggDigCACInSg0AQQAoAqCVgIAAIQcMAQsgCigCACIOKAIAIQwgJ0ECdCIIIQcgJyEQA0ACQAJAIAwgB2ooAgAiD0EASA0AICYgD0ECdGooAgAhDwwBCyAOKAIEIAdqKAIAQQJ0Ig9BwJ6AgABqKAIAICYgD0GwloCAAGooAgBBAnRqKAIAaiAKIA4oAgggB2ooAgBBAnQiD0HgroCAAGooAgBBAnRqQYwJaigCAGogD0HwroiAAGooAgBqIQ8LIAdBBGohByAPIAlqIQkgKCAQQQFqIhBHDQALICggJ2shCkEAKAKglYCAACEHA0ACQAJAIAwgCGooAgAiEEEASA0AIBBBAnRBoI2AgABqKAIAIRAMAQsgDigCBCAIaigCAEECdCIQQcCegIAAaigCACAQQbCWgIAAaigCAEECdEGgjYCAAGooAgBqIA4oAgggCGooAgBBAnQiEEHgroCAAGooAgBBAnRBkK+YgABqKAIAaiAQQfCuiIAAaigCAGohEAsgCEEEaiEIIBAgB2ohByAKQX9qIgoNAAsLIB8gB0EDaiAJICpqSDYCACASQYwKaiESIAtBkApqIQsgDUGMCmohDSAjQQFqIiMgNkcNAAsCQEEAKAKQjYCAACIIDQBBsP7pgAAhCEEAQbD+6YAANgKQjYCAAAsCQCAvIAhqIgc/AEEQdCIJTQ0AIAcgCWtB//8DakEQdkAAGkEAKAKQjYCAACEICyAGIAhBD2pBcHEiCDYCkEcgBiAuNgKUR0EAIAggLmo2ApCNgIAAIAZBADYCoEcgBkIANwKYRyAGQZDHAGogWCA2EIeAgIAAAkAgBigCoEdBAUgNAAJAAkAgBigCmEciByAGKAKURyIITw0AIAYoApBHIQwgByEIDAELIAhBAXRBAXIhCAJAQQAoApCNgIAAIgkNAEGw/umAACEJQQBBsP7pgAA2ApCNgIAACwJAIAhBACAIQQBKGyIKIAlqQRBqIgg/AEEQdCIMTQ0AIAggDGtB//8DakEQdkAAGkEAKAKQjYCAACEJIAYoAphHIQcLQQAhCEEAIAlBD2pBcHEiDCAKajYCkI2AgAACQCAHRQ0AIAYoApBHIQsgB0EDcSEKQQAhCAJAIAdBBEkNACAHQXxxIQ1BACEIA0AgDCAIaiIHIAsgCGoiCS0AADoAACAHQQFqIAlBAWotAAA6AAAgB0ECaiAJQQJqLQAAOgAAIAdBA2ogCUEDai0AADoAACANIAhBBGoiCEcNAAsLAkAgCkUNACALIAhqIQcgDCAIaiEIA0AgCCAHLQAAOgAAIAdBAWohByAIQQFqIQggCkF/aiIKDQALCyAGKAKYRyEICyAGIAw2ApBHIAYgBigClEdBAXRBAXI2ApRHCyAGIAhBAWo2AphHIAwgCGogBigCnEc6AAAgBkIANwKcRwtBfyEIIAYoAphHIgcgMCAHIDBJIgcbIg9BBmoiDiAFSg0AIARB+LQDOwAAAkAgD0UNACAGQZDHAGogBkGMJmogBxsoAgAhDCAPQQNxIQpBACEIAkAgD0EESQ0AIA9BfHEhC0EAIQgDQCAEIAhqIgdBAmogDCAIaiIJLQAAOgAAIAdBA2ogCUEBai0AADoAACAHQQRqIAlBAmotAAA6AAAgB0EFaiAJQQNqLQAAOgAAIAsgCEEEaiIIRw0ACwsgCkUNACAMIAhqIQcgCCAEakECaiEIA0AgCCAHLQAAOgAAIAdBAWohByAIQQFqIQggCkF/aiIKDQALC0EAIQtBACEHQQEhCQNAAkAgCyABTw0AAkACQCALQbAraiIIIAEgCCABSRsiCCALQQFqIgogCCAKSxsiECALa0EDcSIIDQAgCyEMDAELQQAgCGshCiALIQgDQCAJIAAgCGotAABqIgkgB2ohByAIQQFqIgwhCCAKQQFqIgoNAAsLAkAgCyAQa0F8Sw0AIBAgDGshCiAAIAxqIQgDQCAJIAgtAABqIgwgCEEBai0AAGoiCyAIQQJqLQAAaiINIAhBA2otAABqIgkgDSALIAwgB2pqamohByAIQQRqIQggCkF8aiIKDQALCyAQIQsLIAdB8f8DcCEHIAlB8f8DcCEJIAsgAUkNAAsgBCAPaiIIQQVqIAk6AAAgCEEEaiAJQQh2OgAAIAhBA2ogBzoAACAIQQJqIAdBCHY6AAAgDiEICyAGQZDZAGokgICAgAAgCAvLSwQQfwF8EX9XfCOAgICAAEGA9ABrIgskgICAgABBgG4hDANAIAtBgOIAaiAMaiINQYASaiAFIAxqIg5BgBJqKwMAOQMAIA1BiBJqIA5BiBJqKwMAOQMAIA1BkBJqIA5BkBJqKwMAOQMAIA1BmBJqIA5BmBJqKwMAOQMAIAxBIGoiDA0ACyALIAYrAwA5A4BgIAsgBisDCDkDiGAgCyAGKwMQOQOQYCALIAYrAxg5A5hgIAsgBisDIDkDoGAgCyAGKwMoOQOoYCALIAYrAzA5A7BgIAsgBisDODkDuGAgCyAGKwNAOQPAYCALIAYrA0g5A8hgIAsgBisDUDkD0GAgCyAGKwNYOQPYYCALIAYrA2A5A+BgIAsgBisDaDkD6GAgCyAGKwNwOQPwYCALIAYrA3g5A/hgIAsgBisDgAE5A4BhIAsgBisDiAE5A4hhIAsgBisDkAE5A5BhIAsgBisDmAE5A5hhIAsgBisDoAE5A6BhIAsgBisDqAE5A6hhIAsgBisDsAE5A7BhIAsgBisDuAE5A7hhIAsgBisDwAE5A8BhIAsgBisDyAE5A8hhIAsgBisD0AE5A9BhIAsgBisD2AE5A9hhIAsgBisD4AE5A+BhIAsgBisD6AE5A+hhIAsgBisD8AE5A/BhIAsgBisD+AE5A/hhAkACQCAHQQFODQBB/////wchDwwBCyADIAJrIhBBKG0hESAQQQFqIgxBeHEhEiAMQQdxIRNB/////wchFEEAIRVBACEWQQAhF0EAIRhB/////wchD0EBIRlBAiEaA0BBACEMQQAhDQNAAkACQCALQYDiAGogDWoiDisDAEQAAAAAAABwQKJEAAAAAAAA4D+gIhuZRAAAAAAAAOBBY0UNACAbqiEFDAELQYCAgIB4IQULIAtBgDNqIAxqIgYgBTYCACAGQQRqIQUCQAJAIA5BCGorAwBEAAAAAAAAcECiRAAAAAAAAOA/oCIbmUQAAAAAAADgQWNFDQAgG6ohHAwBC0GAgICAeCEcCyAFIBw2AgAgBkEIaiEGAkACQCAOQRBqKwMARAAAAAAAAHBAokQAAAAAAADgP6AiG5lEAAAAAAAA4EFjRQ0AIBuqIQ4MAQtBgICAgHghDgsgBiAONgIAIAxBDGohDCANQRhqIg1BgBJHDQALAkACQCALKwOAYEQAAAAAAABwQKJEAAAAAAAA4D+gIhuZRAAAAAAAAOBBY0UNACAbqiEMDAELQYCAgIB4IQwLIAsgDDYCgDICQAJAIAsrA4hgRAAAAAAAAHBAokQAAAAAAADgP6AiG5lEAAAAAAAA4EFjRQ0AIBuqIQwMAQtBgICAgHghDAsgCyAMNgKEMgJAAkAgCysDkGBEAAAAAAAAcECiRAAAAAAAAOA/oCIbmUQAAAAAAADgQWNFDQAgG6ohDAwBC0GAgICAeCEMCyALIAw2AogyAkACQCALKwOYYEQAAAAAAABwQKJEAAAAAAAA4D+gIhuZRAAAAAAAAOBBY0UNACAbqiEMDAELQYCAgIB4IQwLIAsgDDYCjDICQAJAIAsrA6BgRAAAAAAAAHBAokQAAAAAAADgP6AiG5lEAAAAAAAA4EFjRQ0AIBuqIQwMAQtBgICAgHghDAsgCyAMNgKQMgJAAkAgCysDqGBEAAAAAAAAcECiRAAAAAAAAOA/oCIbmUQAAAAAAADgQWNFDQAgG6ohDAwBC0GAgICAeCEMCyALIAw2ApQyAkACQCALKwOwYEQAAAAAAABwQKJEAAAAAAAA4D+gIhuZRAAAAAAAAOBBY0UNACAbqiEMDAELQYCAgIB4IQwLIAsgDDYCmDICQAJAIAsrA7hgRAAAAAAAAHBAokQAAAAAAADgP6AiG5lEAAAAAAAA4EFjRQ0AIBuqIQwMAQtBgICAgHghDAsgCyAMNgKcMgJAAkAgCysDwGBEAAAAAAAAcECiRAAAAAAAAOA/oCIbmUQAAAAAAADgQWNFDQAgG6ohDAwBC0GAgICAeCEMCyALIAw2AqAyAkACQCALKwPIYEQAAAAAAABwQKJEAAAAAAAA4D+gIhuZRAAAAAAAAOBBY0UNACAbqiEMDAELQYCAgIB4IQwLIAsgDDYCpDICQAJAIAsrA9BgRAAAAAAAAHBAokQAAAAAAADgP6AiG5lEAAAAAAAA4EFjRQ0AIBuqIQwMAQtBgICAgHghDAsgCyAMNgKoMgJAAkAgCysD2GBEAAAAAAAAcECiRAAAAAAAAOA/oCIbmUQAAAAAAADgQWNFDQAgG6ohDAwBC0GAgICAeCEMCyALIAw2AqwyAkACQCALKwPgYEQAAAAAAABwQKJEAAAAAAAA4D+gIhuZRAAAAAAAAOBBY0UNACAbqiEMDAELQYCAgIB4IQwLIAsgDDYCsDICQAJAIAsrA+hgRAAAAAAAAHBAokQAAAAAAADgP6AiG5lEAAAAAAAA4EFjRQ0AIBuqIQwMAQtBgICAgHghDAsgCyAMNgK0MgJAAkAgCysD8GBEAAAAAAAAcECiRAAAAAAAAOA/oCIbmUQAAAAAAADgQWNFDQAgG6ohDAwBC0GAgICAeCEMCyALIAw2ArgyAkACQCALKwP4YEQAAAAAAABwQKJEAAAAAAAA4D+gIhuZRAAAAAAAAOBBY0UNACAbqiEMDAELQYCAgIB4IQwLIAsgDDYCvDICQAJAIAsrA4BhRAAAAAAAAHBAokQAAAAAAADgP6AiG5lEAAAAAAAA4EFjRQ0AIBuqIQwMAQtBgICAgHghDAsgCyAMNgLAMgJAAkAgCysDiGFEAAAAAAAAcECiRAAAAAAAAOA/oCIbmUQAAAAAAADgQWNFDQAgG6ohDAwBC0GAgICAeCEMCyALIAw2AsQyAkACQCALKwOQYUQAAAAAAABwQKJEAAAAAAAA4D+gIhuZRAAAAAAAAOBBY0UNACAbqiEMDAELQYCAgIB4IQwLIAsgDDYCyDICQAJAIAsrA5hhRAAAAAAAAHBAokQAAAAAAADgP6AiG5lEAAAAAAAA4EFjRQ0AIBuqIQwMAQtBgICAgHghDAsgCyAMNgLMMgJAAkAgCysDoGFEAAAAAAAAcECiRAAAAAAAAOA/oCIbmUQAAAAAAADgQWNFDQAgG6ohDAwBC0GAgICAeCEMCyALIAw2AtAyAkACQCALKwOoYUQAAAAAAABwQKJEAAAAAAAA4D+gIhuZRAAAAAAAAOBBY0UNACAbqiEMDAELQYCAgIB4IQwLIAsgDDYC1DICQAJAIAsrA7BhRAAAAAAAAHBAokQAAAAAAADgP6AiG5lEAAAAAAAA4EFjRQ0AIBuqIQwMAQtBgICAgHghDAsgCyAMNgLYMgJAAkAgCysDuGFEAAAAAAAAcECiRAAAAAAAAOA/oCIbmUQAAAAAAADgQWNFDQAgG6ohDAwBC0GAgICAeCEMCyALIAw2AtwyAkACQCALKwPAYUQAAAAAAABwQKJEAAAAAAAA4D+gIhuZRAAAAAAAAOBBY0UNACAbqiEMDAELQYCAgIB4IQwLIAsgDDYC4DICQAJAIAsrA8hhRAAAAAAAAHBAokQAAAAAAADgP6AiG5lEAAAAAAAA4EFjRQ0AIBuqIQwMAQtBgICAgHghDAsgCyAMNgLkMgJAAkAgCysD0GFEAAAAAAAAcECiRAAAAAAAAOA/oCIbmUQAAAAAAADgQWNFDQAgG6ohDAwBC0GAgICAeCEMCyALIAw2AugyAkACQCALKwPYYUQAAAAAAABwQKJEAAAAAAAA4D+gIhuZRAAAAAAAAOBBY0UNACAbqiEMDAELQYCAgIB4IQwLIAsgDDYC7DICQAJAIAsrA+BhRAAAAAAAAHBAokQAAAAAAADgP6AiG5lEAAAAAAAA4EFjRQ0AIBuqIQwMAQtBgICAgHghDAsgCyAMNgLwMgJAAkAgCysD6GFEAAAAAAAAcECiRAAAAAAAAOA/oCIbmUQAAAAAAADgQWNFDQAgG6ohDAwBC0GAgICAeCEMCyALIAw2AvQyAkACQCALKwPwYUQAAAAAAABwQKJEAAAAAAAA4D+gIhuZRAAAAAAAAOBBY0UNACAbqiEMDAELQYCAgIB4IQwLIAsgDDYC+DICQAJAIAsrA/hhRAAAAAAAAHBAokQAAAAAAADgP6AiG5lEAAAAAAAA4EFjRQ0AIBuqIQwMAQtBgICAgHghDAsgCyAMNgL8MiAEKAIIIR0gBCgCBCEeIAQoAgAhHwJAIBBBAEgNAEEAIQ0CQCAQQQdJDQBBACENIB8hDANAIAxC//////P///8/NwIAIAxBGGpC//////P///8/NwIAIAxBEGpC//////P///8/NwIAIAxBCGpC//////P///8/NwIAIAxBIGohDCASIA1BCGoiDUcNAAsLIBNFDQAgHyANQQJ0aiEMIBMhDQNAIAxB/////wM2AgAgDEEEaiEMIA1Bf2oiDQ0ACwtBACEMIB9BADYCAANAIAtBgCBqIAxqIg1BDGogDEHMnoCAAGooAgBBCHQgC0GAM2ogDEG8loCAAGooAgBBAnRqKAIAajYCACANQRBqIAxB0J6AgABqKAIAQQh0IAtBgDNqIAxBwJaAgABqKAIAQQJ0aigCAGo2AgAgDEEIaiIMQYAIRw0ACwJAIAMgAkwNAEEAKAKQspiAACEgIAIhIQNAAkAgHyAhIAJrIiJBAnRqKAIAIiNB/v///wNKDQACQCALQYAzaiAAICFqLQAAQQJ0aigCACAjaiIMIB8gIkEBaiINQQJ0aiIOKAIATg0AIB4gDUEBdCINakEBOwEAIA4gDDYCACAdIA1qQQA7AQALIAEoAgAgIUECdGoiDCgCACIkIAxBBGooAgAiJU4NACADICFrISYgASgCBCEnQQMhKANAAkAgJiAnICRBAXQiDWoiKS8BACIMICYgDEgbIipBA0gNACALQYAyaiABKAIIIA1qLwEAIitBAnQiDEHgroCAAGooAgBBAnRqKAIAICNqIAxB8K6IgABqKAIAQQh0aiEsAkAgIEEBSA0AQZCwmIAAIQ0gICEOA0AgDSgCACIMICpKDQECQCAMIChIDQAgHyAMICJqIgZBAnRqIhwgC0GAIGogDEECdGooAgAgLGoiBSAcKAIAIhwgBSAcSBs2AgACQAJAIAUgHE4NACAeIAZBAXRqIAw7AQAgKyEMDAELIB0gBkEBdGovAQAhDAsgHSAGQQF0aiAMOwEACyANQQRqIQ0gDkF/aiIODQALCwJAICpBAnQiDEGgspiAAGooAgANACAqIChIDQAgHyAqICJqIg1BAnRqIg4gC0GAIGogDGooAgAgLGoiDCAOKAIAIg4gDCAOSBs2AgACQAJAIAwgDk4NACAeIA1BAXRqICo7AQAMAQsgHSANQQF0ai8BACErCyAdIA1BAXRqICs7AQALICYgKS8BACIMTA0CCyAMQQFqISggJEEBaiIkICVHDQALCyAhQQFqIiEgA0cNAAsLIAQoAhghKiAEKAIUISggBCgCECEsAkACQCAQQQFODQBBACEfDAELQQAhBkEAIR8gECEiA0AgHiAiQQF0IitqLwEAISYCQCAfIAQoAhwiDEgNACAMQQN0IQ0CQEEAKAKQjYCAACIODQBBsP7pgAAhDkEAQbD+6YAANgKQjYCAAAsCQCANQQAgDUEAShsiDUEQaiIkIA5qIgU/AEEQdCIcTQ0AIAUgHGtB//8DakEQdkAAGkEAKAKQjYCAACEOC0EAIA5BD2pBcHEiBSANakGw/umAACAFGyIONgKQjYCAAAJAIA4gJGoiHD8AQRB0IilNDQAgHCApa0H//wNqQRB2QAAaQQAoApCNgIAAIQ4LQQAgDkEPakFwcSIcIA1qQbD+6YAAIBwbIg42ApCNgIAAAkAgDiAkaiIkPwBBEHQiKU0NACAkIClrQf//A2pBEHZAABpBACgCkI2AgAAhDgsgDEEBdCEpQQAgDkEPakFwcSIkIA1qNgKQjYCAAAJAIB9BAnRFDQBBACEMA0AgBSAMaiINICwgDGoiDi0AADoAACANQQFqIA5BAWotAAA6AAAgDUECaiAOQQJqLQAAOgAAIA1BA2ogDkEDai0AADoAACAGIAxBBGoiDEcNAAtBACEMA0AgHCAMaiINICggDGoiDi0AADoAACANQQFqIA5BAWotAAA6AAAgDUECaiAOQQJqLQAAOgAAIA1BA2ogDkEDai0AADoAACAGIAxBBGoiDEcNAAtBACEMA0AgJCAMaiINICogDGoiDi0AADoAACANQQFqIA5BAWotAAA6AAAgDUECaiAOQQJqLQAAOgAAIA1BA2ogDkEDai0AADoAACAGIAxBBGoiDEcNAAsLIAQgKTYCHCAEICQ2AhggBCAcNgIUIAQgBTYCECAkISogHCEoIAUhLAsgLCAfQQJ0IgxqICIgAmogJms2AgAgKCAMaiAmNgIAICogDGogHSArai8BADYCACAGQQRqIQYgH0EBaiEfICIgJmsiIkEASg0ACwsCQCAfIAooAhRMDQAgH0GACGoiBUECdCEMAkBBACgCkI2AgAAiDg0AQbD+6YAAIQ5BAEGw/umAADYCkI2AgAALAkAgDEEAIAxBAEobIgxBEGoiDSAOaiIGPwBBEHQiHE0NACAGIBxrQf//A2pBEHZAABpBACgCkI2AgAAhDgtBACAOQQ9qQXBxIgYgDGoiDjYCkI2AgAAgCiAGNgIAAkAgBg0AQbD+6YAAIQ5BAEGw/umAADYCkI2AgAALAkAgDSAOaiIGPwBBEHQiHE0NACAGIBxrQf//A2pBEHZAABpBACgCkI2AgAAhDgsgCiAOQQ9qQXBxIgY2AgRBACAGIAxqIg42ApCNgIAAAkAgBg0AQbD+6YAAIQ5BAEGw/umAADYCkI2AgAALAkAgDSAOaiIGPwBBEHQiHE0NACAGIBxrQf//A2pBEHZAABpBACgCkI2AgAAhDgsgCiAOQQ9qQXBxIgY2AghBACAGIAxqIg42ApCNgIAAAkAgBg0AQbD+6YAAIQ5BAEGw/umAADYCkI2AgAALAkAgDSAOaiINPwBBEHQiBk0NACANIAZrQf//A2pBEHZAABpBACgCkI2AgAAhDgsgCiAFNgIUIAogDkEPakFwcSINNgIMQQAgDSAMajYCkI2AgAALAkAgH0UNACAoIB9BAnQiDWpBfGohDCAqIA1qQXxqISogLCANakF8aiEoIAooAgghDSAKKAIEIQ4gCigCACEGIAooAgwhBSAfIR0gAiEsA0ACQAJAIAwoAgAiHEEBRw0AIAAgKCgCAGotAAAhJEEAISIMAQsgKigCACEiQX8hJAsgBiAkNgIAIA4gHDYCACANICI2AgAgBSAcICxqIiw2AgAgDEF8aiEMICpBfGohKiAoQXxqISggBkEEaiEGIA5BBGohDiANQQRqIQ0gBUEEaiEFIB1Bf2oiHQ0ACwsgCiAfNgIQIApBACAfIAtBgCBqIAtBgB5qEIqAgIAAIAggByAfIBFKGyEqIAtBgCBqIAtBgB5qIAtBgBVqIAtBgBRqEIiAgIAAIAtBgBVqIAtBgBRqEImAgIAAISggCygCgB0hDQJAIAooAhAiHEEBSA0AIAooAgAhBUEAIQwgHCEOA0ACQAJAIAUgDGooAgAiBkEASA0AIAtBgBVqIAZBAnRqKAIAIQYMAQsgCigCBCAMaigCAEECdCIGQcCegIAAaigCACALQYAVaiAGQbCWgIAAaigCAEECdGooAgBqIAtBgBRqIAooAgggDGooAgBBAnQiBkHgroCAAGooAgBBAnRqKAIAaiAGQfCuiIAAaigCAGohBgsgDEEEaiEMIAYgDWohDSAOQX9qIg4NAAsLICogByAHIAhIGyEdAkAgDSAoaiIqIA9ODQACQCAcIAkoAhRMDQAgHEGACGoiBUECdCEMAkBBACgCkI2AgAAiDg0AQbD+6YAAIQ5BAEGw/umAADYCkI2AgAALAkAgDEEAIAxBAEobIgxBEGoiDSAOaiIGPwBBEHQiHE0NACAGIBxrQf//A2pBEHZAABpBACgCkI2AgAAhDgtBACAOQQ9qQXBxIgYgDGoiDjYCkI2AgAAgCSAGNgIAAkAgBg0AQbD+6YAAIQ5BAEGw/umAADYCkI2AgAALAkAgDSAOaiIGPwBBEHQiHE0NACAGIBxrQf//A2pBEHZAABpBACgCkI2AgAAhDgsgCSAOQQ9qQXBxIgY2AgRBACAGIAxqIg42ApCNgIAAAkAgBg0AQbD+6YAAIQ5BAEGw/umAADYCkI2AgAALAkAgDSAOaiIGPwBBEHQiHE0NACAGIBxrQf//A2pBEHZAABpBACgCkI2AgAAhDgsgCSAOQQ9qQXBxIgY2AghBACAGIAxqIg42ApCNgIAAAkAgBg0AQbD+6YAAIQ5BAEGw/umAADYCkI2AgAALAkAgDSAOaiINPwBBEHQiBk0NACANIAZrQf//A2pBEHZAABpBACgCkI2AgAAhDgsgCSAFNgIUIAkgDkEPakFwcSINNgIMQQAgDSAMajYCkI2AgAAgCigCECEcCwJAIBxBAnQiBkUNACAKKAIAIQUgCSgCACEcQQAhDANAIBwgDGoiDSAFIAxqIg4tAAA6AAAgDUEBaiAOQQFqLQAAOgAAIA1BAmogDkECai0AADoAACANQQNqIA5BA2otAAA6AAAgBiAMQQRqIgxHDQALIAooAhAiHEECdCIGRQ0AIAooAgQhBSAJKAIEIRxBACEMA0AgHCAMaiINIAUgDGoiDi0AADoAACANQQFqIA5BAWotAAA6AAAgDUECaiAOQQJqLQAAOgAAIA1BA2ogDkEDai0AADoAACAGIAxBBGoiDEcNAAsgCigCECIcQQJ0IgZFDQAgCigCCCEFIAkoAgghHEEAIQwDQCAcIAxqIg0gBSAMaiIOLQAAOgAAIA1BAWogDkEBai0AADoAACANQQJqIA5BAmotAAA6AAAgDUEDaiAOQQNqLQAAOgAAIAYgDEEEaiIMRw0ACyAKKAIQIhxBAnQiBkUNACAKKAIMIQUgCSgCDCEcQQAhDANAIBwgDGoiDSAFIAxqIg4tAAA6AAAgDUEBaiAOQQFqLQAAOgAAIA1BAmogDkECai0AADoAACANQQNqIA5BA2otAAA6AAAgBiAMQQRqIgxHDQALIAooAhAhHAsgCSAcNgIQQYBuIQwDQCALQYDOAGogDGoiDUGAEmogC0GAIGogDGoiDkGAEmorAwA5AwAgDUGIEmogDkGIEmorAwA5AwAgDUGQEmogDkGQEmorAwA5AwAgDUGYEmogDkGYEmorAwA5AwAgDEEgaiIMDQALQQAhGCALKwP4HyEtIAsrA/AfIS4gCysD6B8hLyALKwPgHyEwIAsrA9gfITEgCysD0B8hMiALKwPIHyEzIAsrA8AfITQgCysDuB8hNSALKwOwHyE2IAsrA6gfITcgCysDoB8hOCALKwOYHyE5IAsrA5AfITogCysDiB8hOyALKwOAHyE8IAsrA/geIT0gCysD8B4hPiALKwPoHiE/IAsrA+AeIUAgCysD2B4hQSALKwPQHiFCIAsrA8geIUMgCysDwB4hRCALKwO4HiFFIAsrA7AeIUYgCysDqB4hRyALKwOgHiFIIAsrA5geIUkgCysDkB4hSiALKwOIHiFLIAsrA4AeIUwgKiEPCyAHIB0gFRshB0GAbiEMA0AgC0GAAmogDGoiDUGAEmogC0GAIGogDGoiDkGAEmorAwA5AwAgDUGIEmogDkGIEmorAwA5AwAgDUGQEmogDkGQEmorAwA5AwAgDUGYEmogDkGYEmorAwA5AwAgDEEgaiIMDQALIAsgCysDgB45AwAgCyALKwOIHjkDCCALIAsrA5AeOQMQIAsgCysDmB45AxggCyALKwOgHjkDICALIAsrA6geOQMoIAsgCysDsB45AzAgCyALKwO4HjkDOCALIAsrA8AeIhs5A0AgCyALKwPIHiJNOQNIIAsgCysD0B4iTjkDUCALIAsrA9geIk85A1ggCyALKwPgHiJQOQNgIAsgCysD6B4iUTkDaCALIAsrA/AeIlI5A3AgCyALKwP4HiJTOQN4IAsgCysDgB8iVDkDgAEgCyALKwOIHyJVOQOIASALIAsrA5AfIlY5A5ABIAsgCysDmB8iVzkDmAEgCyALKwOgHyJYOQOgASALIAsrA6gfIlk5A6gBIAsgCysDsB8iWjkDsAEgCyALKwO4HyJbOQO4ASALIAsrA8AfIlw5A8ABIAsgCysDyB8iXTkDyAEgCyALKwPQHyJeOQPQASALIAsrA9gfIl85A9gBIAsgCysD4B8iYDkD4AEgCyALKwPoHyJhOQPoASALIAsrA/AfImI5A/ABIAsgCysD+B8iYzkD+AECQCAXQX9zIBZFckEBcQ0AQQAhDANAIAtBgAJqIAxqIg0gC0GAPGogDGoiDisDAEQAAAAAAADgP6IgDSsDAKA5AwAgDUEIaiIGIA5BCGorAwBEAAAAAAAA4D+iIAYrAwCgOQMAIA1BEGoiDSAOQRBqKwMARAAAAAAAAOA/oiANKwMAoDkDACAMQRhqIgxBgBJHDQALIAsgZEQAAAAAAADgP6IgCysDAKA5AwAgCyBlRAAAAAAAAOA/oiALKwMIoDkDCCALIGZEAAAAAAAA4D+iIAsrAxCgOQMQIAsgZ0QAAAAAAADgP6IgCysDGKA5AxggCyBoRAAAAAAAAOA/oiALKwMgoDkDICALIGlEAAAAAAAA4D+iIAsrAyigOQMoIAsgakQAAAAAAADgP6IgCysDMKA5AzAgCyBrRAAAAAAAAOA/oiALKwM4oDkDOCALIGxEAAAAAAAA4D+iIGOgOQP4ASALIG1EAAAAAAAA4D+iIGKgOQPwASALIG5EAAAAAAAA4D+iIGGgOQPoASALIG9EAAAAAAAA4D+iIGCgOQPgASALIHBEAAAAAAAA4D+iIF+gOQPYASALIHFEAAAAAAAA4D+iIF6gOQPQASALIHJEAAAAAAAA4D+iIF2gOQPIASALIHNEAAAAAAAA4D+iIFygOQPAASALIHREAAAAAAAA4D+iIFugOQO4ASALIHVEAAAAAAAA4D+iIFqgOQOwASALIHZEAAAAAAAA4D+iIFmgOQOoASALIHdEAAAAAAAA4D+iIFigOQOgASALIHhEAAAAAAAA4D+iIFegOQOYASALIHlEAAAAAAAA4D+iIFagOQOQASALIHpEAAAAAAAA4D+iIFWgOQOIASALIHtEAAAAAAAA4D+iIFSgOQOAASALIHxEAAAAAAAA4D+iIFOgOQN4IAsgfUQAAAAAAADgP6IgUqA5A3AgCyB+RAAAAAAAAOA/oiBRoDkDaCALIH9EAAAAAAAA4D+iIFCgOQNgIAsggAFEAAAAAAAA4D+iIE+gOQNYIAsggQFEAAAAAAAA4D+iIE6gOQNQIAsgggFEAAAAAAAA4D+iIE2gOQNIIAsggwFEAAAAAAAA4D+iIBugOQNAIAtCgICAgICAgPg/NwOAEgsCQCAVQQZJDQAgKiAURw0AQYBuIQwDQCALQYACaiAMaiINQYASaiALQYDOAGogDGoiDkGAEmorAwA5AwAgDUGIEmogDkGIEmorAwA5AwAgDUGQEmogDkGQEmorAwA5AwAgDUGYEmogDkGYEmorAwA5AwAgDEEgaiIMDQALIAsgLTkD+AEgCyAuOQPwASALIC85A+gBIAsgMDkD4AEgCyAxOQPYASALIDI5A9ABIAsgMzkDyAEgCyA0OQPAASALIDU5A7gBIAsgNjkDsAEgCyA3OQOoASALIDg5A6ABIAsgOTkDmAEgCyA6OQOQASALIDs5A4gBIAsgPDkDgAEgCyA9OQN4IAsgPjkDcCALID85A2ggCyBAOQNgIAsgQTkDWCALIEI5A1AgCyBDOQNIIAsgRDkDQCALIEU5AzggCyBGOQMwIAsgRzkDKCALIEg5AyAgCyBJOQMYIAsgSjkDECALIEs5AwggCyBMOQMAQQAhDANAAkAgGkH//wNxQemgAmwgGkEQdmoiGkEQdCAZQf//A3FB0IwBbCAZQRB2aiIZakEEdkEDcA0AIAtBgAJqIAxqIAtBgAJqIBpB//8DcUHpoAJsIBpBEHZqIhpBEHQgGUH//wNxQdCMAWwgGUEQdmoiGWpBoAJwQQN0aisDADkDAAsgDEEIaiIMQYASRw0AC0EAIQwDQAJAIBpB//8DcUHpoAJsIBpBEHZqIhpBEHQgGUH//wNxQdCMAWwgGUEQdmoiGWpBBHZBA3ANACALIAxqIAsgGUH//wNxQdCMAWwgGUEQdmoiGUEfcUEDdGorAwA5AwAgGkH//wNxQemgAmwgGkEQdmohGgsgDEEIaiIMQYACRw0ACyALQoCAgICAgID4PzcDgBJBASEWC0GAbiEMA0AgC0GAPGogDGoiDUGAEmogC0GAIGogDGoiDkGAEmorAwA5AwAgDUGIEmogDkGIEmorAwA5AwAgDUGQEmogDkGQEmorAwA5AwAgDUGYEmogDkGYEmorAwA5AwAgDEEgaiIMDQALIAsrA7geIWsgCysDsB4haiALKwOoHiFpIAsrA6AeIWggCysDmB4hZyALKwOQHiFmIAsrA4geIWUgCysDgB4hZCALQYACakGgAiALQYDiAGoQi4CAgAAgC0EgIAtBgOAAahCLgICAAEEBIRcgFUEHSSAYICogD05qIhhBA0hyQQFHDQEgYyFsIGIhbSBhIW4gYCFvIF8hcCBeIXEgXSFyIFwhcyBbIXQgWiF1IFkhdiBYIXcgVyF4IFYheSBVIXogVCF7IFMhfCBSIX0gUSF+IFAhfyBPIYABIE4hgQEgTSGCASAbIYMBICohFCAVQQFqIhUgB0gNAAsLIAtBgPQAaiSAgICAACAPC6ECAQV/I4CAgIAAQYAUayIFJICAgIAAIAAgASACIAVBgAJqIAUQioCAgAAgBUGAAmogBSADIAQQiICAgAAgAyAEEImAgIAAIQYgAygCgAghBwJAIAIgAUwNACABQQJ0IQggAiABayEBIAAoAgAhCQNAAkACQCAJIAhqKAIAIgJBAEgNACADIAJBAnRqKAIAIQIMAQsgACgCBCAIaigCAEECdCICQcCegIAAaigCACADIAJBsJaAgABqKAIAQQJ0aigCAGogBCAAKAIIIAhqKAIAQQJ0IgJB4K6AgABqKAIAQQJ0aigCAGogAkHwroiAAGooAgBqIQILIAhBBGohCCACIAdqIQcgAUF/aiIBDQALCyAFQYAUaiSAgICAACAHIAZqC+NUARN/I4CAgIAAQcDSAGsiAySAgICAAAJAIAJBAUgNACABQRxqIQQgAkF/aiEFIANBwMgAakEQaiEGIAEhB0EAIQgDQCABIAhBkApsaiIJKAIAIQogACAIIAVGQQEQjICAgAACQAJAAkAgCSgCjApFDQAgAEEBQQIQjICAgABBoI2AgABBoAIgA0HANGoQjYCAgABBkK+YgABBICADQcAgahCNgICAACAJKAIEIgsgCSgCCE4NASAJQQhqIQwDQAJAAkAgCigCACALQQJ0Ig1qKAIAIg5BAEgNAAJAAkAgDkECdCINQaCNgIAAaigCACIPQQFODQBBACEODAELIA9BA3EhECADQcA0aiANaigCACENQQAhDgJAIA9BBEkNACAPQfz///8HcSERQQAhDgNAIA1BA3ZBAXEgDUECdkEBcSANQQJxIA5BA3QgDUECdEEEcXJyckEBdHIhDiANQQR2IQ0gEUF8aiIRDQALCyAQRQ0AA0AgDUEBcSAOQQF0ciEOIA1BAXYhDSAQQX9qIhANAAsLIAAgACgCECINIA9qIhE2AhAgACAAKAIMIA4gDXRyIhA2AgwgEUEISA0BA0ACQAJAIAAoAggiDiAAKAIEIg1PDQAgACgCACEPIA4hDQwBCyANQQF0IQ0CQEEAKAKQjYCAACIQDQBBsP7pgAAhEEEAQbD+6YAANgKQjYCAAAsCQCANQQAgDUEAShsiESAQakEQaiINPwBBEHQiD00NACANIA9rQf//A2pBEHZAABogACgCCCEOQQAoApCNgIAAIRALQQAhDUEAIBBBD2pBcHEiDyARajYCkI2AgAACQCAORQ0AIAAoAgAhEiAOQQNxIRFBACENAkAgDkEESQ0AIA5BfHEhE0EAIQ0DQCAPIA1qIg4gEiANaiIQLQAAOgAAIA5BAWogEEEBai0AADoAACAOQQJqIBBBAmotAAA6AAAgDkEDaiAQQQNqLQAAOgAAIBMgDUEEaiINRw0ACwsCQCARRQ0AIBIgDWohDiAPIA1qIQ0DQCANIA4tAAA6AAAgDkEBaiEOIA1BAWohDSARQX9qIhENAAsLIAAoAgghDQsgACAPNgIAIAAgACgCBEEBdDYCBCAAKAIMIRALIAAgDUEBajYCCCAPIA1qIBA6AAAgACAAKAIMQQh2IhA2AgwgACAAKAIQIg1BeGo2AhAgDUEPSg0ADAILCyAKKAIIIA1qIRICQAJAIAooAgQgDWooAgBBAnQiCUGwloCAAGooAgBBAnQiDUGgjYCAAGooAgAiD0EBTg0AQQAhDgwBCyAPQQNxIRAgA0HANGogDWooAgAhDUEAIQ4CQCAPQQRJDQAgD0H8////B3EhEUEAIQ4DQCANQQN2QQFxIA1BAnZBAXEgDUECcSAOQQN0IA1BAnRBBHFycnJBAXRyIQ4gDUEEdiENIBFBfGoiEQ0ACwsgEEUNAANAIA1BAXEgDkEBdHIhDiANQQF2IQ0gEEF/aiIQDQALCyASKAIAIRQgACAAKAIQIg0gD2oiETYCECAAIAAoAgwgDiANdHIiDjYCDAJAIBFBCEgNAANAAkACQCAAKAIIIhAgACgCBCINTw0AIAAoAgAhDyAQIQ0MAQsgDUEBdCENAkBBACgCkI2AgAAiDg0AQbD+6YAAIQ5BAEGw/umAADYCkI2AgAALAkAgDUEAIA1BAEobIhEgDmpBEGoiDT8AQRB0Ig9NDQAgDSAPa0H//wNqQRB2QAAaIAAoAgghEEEAKAKQjYCAACEOC0EAIQ1BACAOQQ9qQXBxIg8gEWo2ApCNgIAAAkAgEEUNACAAKAIAIRIgEEEDcSERQQAhDQJAIBBBBEkNACAQQXxxIRNBACENA0AgDyANaiIOIBIgDWoiEC0AADoAACAOQQFqIBBBAWotAAA6AAAgDkECaiAQQQJqLQAAOgAAIA5BA2ogEEEDai0AADoAACATIA1BBGoiDUcNAAsLAkAgEUUNACASIA1qIQ4gDyANaiENA0AgDSAOLQAAOgAAIA5BAWohDiANQQFqIQ0gEUF/aiIRDQALCyAAKAIIIQ0LIAAgDzYCACAAIAAoAgRBAXQ2AgQgACgCDCEOCyAAIA1BAWo2AgggDyANaiAOOgAAIAAgACgCDEEIdiIONgIMIAAgACgCECINQXhqIhE2AhAgDUEPSg0ACwsCQCAJQcCegIAAaigCACINRQ0AIAlB0KaAgABqKAIAIRAgACARIA1qIg02AhAgACAOIBAgEXRyIg42AgwCQCANQQhODQAgDSERDAELA0ACQAJAIAAoAggiECAAKAIEIg1PDQAgACgCACEPIBAhDQwBCyANQQF0IQ0CQEEAKAKQjYCAACIODQBBsP7pgAAhDkEAQbD+6YAANgKQjYCAAAsCQCANQQAgDUEAShsiESAOakEQaiINPwBBEHQiD00NACANIA9rQf//A2pBEHZAABogACgCCCEQQQAoApCNgIAAIQ4LQQAhDUEAIA5BD2pBcHEiDyARajYCkI2AgAACQCAQRQ0AIAAoAgAhEiAQQQNxIRFBACENAkAgEEEESQ0AIBBBfHEhE0EAIQ0DQCAPIA1qIg4gEiANaiIQLQAAOgAAIA5BAWogEEEBai0AADoAACAOQQJqIBBBAmotAAA6AAAgDkEDaiAQQQNqLQAAOgAAIBMgDUEEaiINRw0ACwsCQCARRQ0AIBIgDWohDiAPIA1qIQ0DQCANIA4tAAA6AAAgDkEBaiEOIA1BAWohDSARQX9qIhENAAsLIAAoAgghDQsgACAPNgIAIAAgACgCBEEBdDYCBCAAKAIMIQ4LIAAgDUEBajYCCCAPIA1qIA46AAAgACAAKAIMQQh2Ig42AgwgACAAKAIQIg1BeGoiETYCECANQQ9KDQALCwJAAkAgFEECdCIJQeCugIAAaigCAEECdCINQZCvmIAAaigCACITQQFODQBBACEQDAELIBNBA3EhDyADQcAgaiANaigCACENQQAhEAJAIBNBBEkNACATQfz///8HcSESQQAhEANAIA1BA3ZBAXEgDUECdkEBcSANQQJxIBBBA3QgDUECdEEEcXJyckEBdHIhECANQQR2IQ0gEkF8aiISDQALCyAPRQ0AA0AgDUEBcSAQQQF0ciEQIA1BAXYhDSAPQX9qIg8NAAsLIAAgESATaiIPNgIQIAAgDiAQIBF0ciIQNgIMAkAgD0EISA0AA0ACQAJAIAAoAggiDiAAKAIEIg1PDQAgACgCACEPIA4hDQwBCyANQQF0IQ0CQEEAKAKQjYCAACIQDQBBsP7pgAAhEEEAQbD+6YAANgKQjYCAAAsCQCANQQAgDUEAShsiESAQakEQaiINPwBBEHQiD00NACANIA9rQf//A2pBEHZAABogACgCCCEOQQAoApCNgIAAIRALQQAhDUEAIBBBD2pBcHEiDyARajYCkI2AgAACQCAORQ0AIAAoAgAhEiAOQQNxIRFBACENAkAgDkEESQ0AIA5BfHEhE0EAIQ0DQCAPIA1qIg4gEiANaiIQLQAAOgAAIA5BAWogEEEBai0AADoAACAOQQJqIBBBAmotAAA6AAAgDkEDaiAQQQNqLQAAOgAAIBMgDUEEaiINRw0ACwsCQCARRQ0AIBIgDWohDiAPIA1qIQ0DQCANIA4tAAA6AAAgDkEBaiEOIA1BAWohDSARQX9qIhENAAsLIAAoAgghDQsgACAPNgIAIAAgACgCBEEBdDYCBCAAKAIMIRALIAAgDUEBajYCCCAPIA1qIBA6AAAgACAAKAIMQQh2IhA2AgwgACAAKAIQIg1BeGoiDzYCECANQQ9KDQALCyAJQfCuiIAAaigCACINRQ0AIAlBgK+QgABqKAIAIQ4gACAPIA1qIg02AhAgACAQIA4gD3RyIhA2AgwgDUEISA0AA0ACQAJAIAAoAggiDiAAKAIEIg1PDQAgACgCACEPIA4hDQwBCyANQQF0IQ0CQEEAKAKQjYCAACIQDQBBsP7pgAAhEEEAQbD+6YAANgKQjYCAAAsCQCANQQAgDUEAShsiESAQakEQaiINPwBBEHQiD00NACANIA9rQf//A2pBEHZAABogACgCCCEOQQAoApCNgIAAIRALQQAhDUEAIBBBD2pBcHEiDyARajYCkI2AgAACQCAORQ0AIAAoAgAhEiAOQQNxIRFBACENAkAgDkEESQ0AIA5BfHEhE0EAIQ0DQCAPIA1qIg4gEiANaiIQLQAAOgAAIA5BAWogEEEBai0AADoAACAOQQJqIBBBAmotAAA6AAAgDkEDaiAQQQNqLQAAOgAAIBMgDUEEaiINRw0ACwsCQCARRQ0AIBIgDWohDiAPIA1qIQ0DQCANIA4tAAA6AAAgDkEBaiEOIA1BAWohDSARQX9qIhENAAsLIAAoAgghDQsgACAPNgIAIAAgACgCBEEBdDYCBCAAKAIMIRALIAAgDUEBajYCCCAPIA1qIBA6AAAgACAAKAIMQQh2IhA2AgwgACAAKAIQIg1BeGo2AhAgDUEPSg0ACwsgC0EBaiILIAwoAgBIDQAMAgsLIABBAkECEIyAgIAAQaACIQwCQCAJQYgJaigCAA0AQZ8CIQwgCUGECWooAgANAEGeAiEMIAlBgAlqKAIADQBBnQIhDCAJQfwIaigCAA0AQZwCIQwgCUH4CGooAgANAEGbAiEMIAlB9AhqKAIADQBBmgIhDCAJQfAIaigCAA0AQZkCIQwgCUHsCGooAgANAEGYAiEMIAlB6AhqKAIADQBBlwIhDCAJQeQIaigCAA0AQZYCIQwgCUHgCGooAgANAEGVAiEMIAlB3AhqKAIADQBBlAIhDCAJQdgIaigCAA0AQZMCIQwgCUHUCGooAgANAEGSAiEMIAlB0AhqKAIADQBBkQIhDCAJQcwIaigCAA0AQZACIQwgCUHICGooAgANAEGPAiEMIAlBxAhqKAIADQBBjgIhDCAJQcAIaigCAA0AQY0CIQwgCUG8CGooAgANAEGMAiEMIAlBuAhqKAIADQBBiwIhDCAJQbQIaigCAA0AQYoCIQwgCUGwCGooAgANAEGJAiEMIAlBrAhqKAIADQBBiAIhDCAJQagIaigCAA0AQYcCIQwgCUGkCGooAgANAEGGAiEMIAlBoAhqKAIADQBBhQIhDCAJQZwIaigCAA0AQYQCIQwgCUGYCGooAgANAEGDAiEMIAlBlAhqKAIADQBBggJBgQIgCUGQCGooAgAbIQwLQSAhCwJAIAlBiApqKAIADQBBHyELIAlBhApqKAIADQBBHiELIAlBgApqKAIADQBBHSELIAlB/AlqKAIADQBBHCELIAlB+AlqKAIADQBBGyELIAlB9AlqKAIADQBBGiELIAlB8AlqKAIADQBBGSELIAlB7AlqKAIADQBBGCELIAlB6AlqKAIADQBBFyELIAlB5AlqKAIADQBBFiELIAlB4AlqKAIADQBBFSELIAlB3AlqKAIADQBBFCELIAlB2AlqKAIADQBBEyELIAlB1AlqKAIADQBBEiELIAlB0AlqKAIADQBBESELIAlBzAlqKAIADQBBECELIAlByAlqKAIADQBBDyELIAlBxAlqKAIADQBBDiELIAlBwAlqKAIADQBBDSELIAlBvAlqKAIADQBBDCELIAlBuAlqKAIADQBBCyELIAlBtAlqKAIADQBBCiELIAlBsAlqKAIADQBBCSELIAlBrAlqKAIADQBBCCELIAlBqAlqKAIADQBBByELIAlBpAlqKAIADQBBBiELIAlBoAlqKAIADQBBBSELIAlBnAlqKAIADQBBBCELIAlBmAlqKAIADQBBAyELIAlBlAlqKAIADQBBAkEBIAlBkAlqKAIAGyELCyAAIAxB/31qQQUQjICAgAAgACALQX9qQQUQjICAgAAgDEEDcSESIAxBAnQiFEHwD3EhE0EAIQ0gBCERIAYhDwNAIANBwMgAaiANaiIOIAcgDWoiEEEMaikCADcDACAOQQhqIBBBFGopAgA3AwAgESIOQRBqIREgDyIQQRBqIQ8gEyANQRBqIg1HDQALAkAgEkUNAANAIBAgDigCADYCACAOQQRqIQ4gEEEEaiEQIBJBf2oiEg0ACwsgC0EDcSEOQQAhEAJAIAtBBEkNACALQQJ0QfABcSESIANBwMgAaiAUaiETQQAhDUEAIRADQCATIA1qIhEgByANaiIPQYwJaikCADcCACARQQhqIA9BlAlqKQIANwIAIBBBBGohECASIA1BEGoiDUcNAAsLAkAgDkUNACAQQQJ0IQ0gA0HAyABqIBRqIRADQCAQIA1qIAcgDWpBjAlqKAIANgIAIA1BBGohDSAOQX9qIg4NAAsLIANBwMgAaiALIAxqIANBwDRqIANBwCBqIANBwAxqEI6AgIAAIRQgA0GgC2pBAEGYARCDgICAABoCQCAUQQFIIhUNACAUQQNxIQ5BACEQAkAgFEEESQ0AIBRB/P///wdxIQ9BACEQIANBwDRqIQ0DQCADQaALaiANKAIAQQN0aiIRIBErAwBEAAAAAAAA8D+gOQMAIANBoAtqIA1BBGooAgBBA3RqIhEgESsDAEQAAAAAAADwP6A5AwAgA0GgC2ogDUEIaigCAEEDdGoiESARKwMARAAAAAAAAPA/oDkDACADQaALaiANQQxqKAIAQQN0aiIRIBErAwBEAAAAAAAA8D+gOQMAIA1BEGohDSAPIBBBBGoiEEcNAAsLIA5FDQAgA0HANGogEEECdGohDQNAIANBoAtqIA0oAgBBA3RqIhAgECsDAEQAAAAAAADwP6A5AwAgDUEEaiENIA5Bf2oiDg0ACwtBEyEMIANBoAtqQRNBByADQdAKahCPgICAAAJAIAMoAowLDQBBEiEMIAMoAtQKDQBBESEMIAMoAogLDQBBECEMIAMoAtgKDQBBDyEMIAMoAoQLDQBBDiEMIAMoAtwKDQBBDSEMIAMoAoALDQBBDCEMIAMoAuAKDQBBCyEMIAMoAvwKDQBBCiEMIAMoAuQKDQBBCSEMIAMoAvgKDQBBCCEMIAMoAugKDQBBByEMIAMoAvQKDQBBBiEMIAMoAuwKDQBBBUEEIAMoAvAKGyEMCyAAIAxBfGpBBBCMgICAACAAKAIMIRAgACgCECEOQQAhCwNAIAAgDkEDaiINNgIQIAAgECADQdAKaiALQQJ0QcCMgIAAaigCAEECdGooAgAgDnRyIhA2AgwCQAJAIA5BBU4NACANIQ4MAQsDQAJAAkAgACgCCCIOIAAoAgQiDU8NACAAKAIAIQ8gDiENDAELIA1BAXQhDQJAQQAoApCNgIAAIhANAEGw/umAACEQQQBBsP7pgAA2ApCNgIAACwJAIA1BACANQQBKGyIRIBBqQRBqIg0/AEEQdCIPTQ0AIA0gD2tB//8DakEQdkAAGiAAKAIIIQ5BACgCkI2AgAAhEAtBACENQQAgEEEPakFwcSIPIBFqNgKQjYCAAAJAIA5FDQAgACgCACESIA5BA3EhEUEAIQ0CQCAOQQRJDQAgDkF8cSETQQAhDQNAIA8gDWoiDiASIA1qIhAtAAA6AAAgDkEBaiAQQQFqLQAAOgAAIA5BAmogEEECai0AADoAACAOQQNqIBBBA2otAAA6AAAgEyANQQRqIg1HDQALCwJAIBFFDQAgEiANaiEOIA8gDWohDQNAIA0gDi0AADoAACAOQQFqIQ4gDUEBaiENIBFBf2oiEQ0ACwsgACgCCCENCyAAIA82AgAgACAAKAIEQQF0NgIEIAAoAgwhEAsgACANQQFqNgIIIA8gDWogEDoAACAAIAAoAgxBCHYiEDYCDCAAIAAoAhAiDUF4aiIONgIQIA1BD0oNAAsLIAtBAWoiCyAMRw0ACyADQdAKakETIANBgApqEI2AgIAAAkAgFQ0AQQAhCwNAQQAhDgJAIANB0ApqIANBwDRqIAtBAnQiDGooAgBBAnQiDWooAgAiD0EBSA0AIA9BA3EhECADQYAKaiANaigCACENQQAhDgJAIA9BBEkNACAPQfz///8HcSERQQAhDgNAIA1BA3ZBAXEgDUECdkEBcSANQQJxIA5BA3QgDUECdEEEcXJyckEBdHIhDiANQQR2IQ0gEUF8aiIRDQALCyAQRQ0AA0AgDUEBcSAOQQF0ciEOIA1BAXYhDSAQQX9qIhANAAsLIAAgACgCECINIA9qIhE2AhAgACAAKAIMIA4gDXRyIhA2AgwCQCARQQhIDQADQAJAAkAgACgCCCIOIAAoAgQiDU8NACAAKAIAIQ8gDiENDAELIA1BAXQhDQJAQQAoApCNgIAAIhANAEGw/umAACEQQQBBsP7pgAA2ApCNgIAACwJAIA1BACANQQBKGyIRIBBqQRBqIg0/AEEQdCIPTQ0AIA0gD2tB//8DakEQdkAAGiAAKAIIIQ5BACgCkI2AgAAhEAtBACENQQAgEEEPakFwcSIPIBFqNgKQjYCAAAJAIA5FDQAgACgCACESIA5BA3EhEUEAIQ0CQCAOQQRJDQAgDkF8cSETQQAhDQNAIA8gDWoiDiASIA1qIhAtAAA6AAAgDkEBaiAQQQFqLQAAOgAAIA5BAmogEEECai0AADoAACAOQQNqIBBBA2otAAA6AAAgEyANQQRqIg1HDQALCwJAIBFFDQAgEiANaiEOIA8gDWohDQNAIA0gDi0AADoAACAOQQFqIQ4gDUEBaiENIBFBf2oiEQ0ACwsgACgCCCENCyAAIA82AgAgACAAKAIEQQF0NgIEIAAoAgwhEAsgACANQQFqNgIIIA8gDWogEDoAACAAIAAoAgxBCHYiEDYCDCAAIAAoAhAiDUF4aiIRNgIQIA1BD0oNAAsLAkAgA0HADGogDGooAgAiDUUNACAAIBEgDWoiDTYCECAAIBAgA0HAIGogDGooAgAgEXRyIhA2AgwgDUEISA0AA0ACQAJAIAAoAggiDiAAKAIEIg1PDQAgACgCACEPIA4hDQwBCyANQQF0IQ0CQEEAKAKQjYCAACIQDQBBsP7pgAAhEEEAQbD+6YAANgKQjYCAAAsCQCANQQAgDUEAShsiESAQakEQaiINPwBBEHQiD00NACANIA9rQf//A2pBEHZAABogACgCCCEOQQAoApCNgIAAIRALQQAhDUEAIBBBD2pBcHEiDyARajYCkI2AgAACQCAORQ0AIAAoAgAhEiAOQQNxIRFBACENAkAgDkEESQ0AIA5BfHEhE0EAIQ0DQCAPIA1qIg4gEiANaiIQLQAAOgAAIA5BAWogEEEBai0AADoAACAOQQJqIBBBAmotAAA6AAAgDkEDaiAQQQNqLQAAOgAAIBMgDUEEaiINRw0ACwsCQCARRQ0AIBIgDWohDiAPIA1qIQ0DQCANIA4tAAA6AAAgDkEBaiEOIA1BAWohDSARQX9qIhENAAsLIAAoAgghDQsgACAPNgIAIAAgACgCBEEBdDYCBCAAKAIMIRALIAAgDUEBajYCCCAPIA1qIBA6AAAgACAAKAIMQQh2IhA2AgwgACAAKAIQIg1BeGo2AhAgDUEPSg0ACwsgC0EBaiILIBRHDQALCyAJQQxqQaACIANBgAFqEI2AgIAAIAlBjAlqQSAgAxCNgICAAAJAIAkoAgQiCyAJKAIITg0AIAlBCGohDANAAkACQCAKKAIAIAtBAnQiDWooAgAiDkEASA0AAkACQCAJIA5BAnQiDWpBDGooAgAiD0EBTg0AQQAhDgwBCyAPQQNxIRAgA0GAAWogDWooAgAhDUEAIQ4CQCAPQQRJDQAgD0H8////B3EhEUEAIQ4DQCANQQN2QQFxIA1BAnZBAXEgDUECcSAOQQN0IA1BAnRBBHFycnJBAXRyIQ4gDUEEdiENIBFBfGoiEQ0ACwsgEEUNAANAIA1BAXEgDkEBdHIhDiANQQF2IQ0gEEF/aiIQDQALCyAAIAAoAhAiDSAPaiIRNgIQIAAgACgCDCAOIA10ciIQNgIMIBFBCEgNAQNAAkACQCAAKAIIIg4gACgCBCINTw0AIAAoAgAhDyAOIQ0MAQsgDUEBdCENAkBBACgCkI2AgAAiEA0AQbD+6YAAIRBBAEGw/umAADYCkI2AgAALAkAgDUEAIA1BAEobIhEgEGpBEGoiDT8AQRB0Ig9NDQAgDSAPa0H//wNqQRB2QAAaIAAoAgghDkEAKAKQjYCAACEQC0EAIQ1BACAQQQ9qQXBxIg8gEWo2ApCNgIAAAkAgDkUNACAAKAIAIRIgDkEDcSERQQAhDQJAIA5BBEkNACAOQXxxIRNBACENA0AgDyANaiIOIBIgDWoiEC0AADoAACAOQQFqIBBBAWotAAA6AAAgDkECaiAQQQJqLQAAOgAAIA5BA2ogEEEDai0AADoAACATIA1BBGoiDUcNAAsLAkAgEUUNACASIA1qIQ4gDyANaiENA0AgDSAOLQAAOgAAIA5BAWohDiANQQFqIQ0gEUF/aiIRDQALCyAAKAIIIQ0LIAAgDzYCACAAIAAoAgRBAXQ2AgQgACgCDCEQCyAAIA1BAWo2AgggDyANaiAQOgAAIAAgACgCDEEIdiIQNgIMIAAgACgCECINQXhqNgIQIA1BD0oNAAwCCwsgCigCCCANaiESAkACQCAJIAooAgQgDWooAgBBAnQiFEGwloCAAGooAgBBAnQiDWpBDGooAgAiD0EBTg0AQQAhDgwBCyAPQQNxIRAgA0GAAWogDWooAgAhDUEAIQ4CQCAPQQRJDQAgD0H8////B3EhEUEAIQ4DQCANQQN2QQFxIA1BAnZBAXEgDUECcSAOQQN0IA1BAnRBBHFycnJBAXRyIQ4gDUEEdiENIBFBfGoiEQ0ACwsgEEUNAANAIA1BAXEgDkEBdHIhDiANQQF2IQ0gEEF/aiIQDQALCyASKAIAIRUgACAAKAIQIg0gD2oiETYCECAAIAAoAgwgDiANdHIiDjYCDAJAIBFBCEgNAANAAkACQCAAKAIIIhAgACgCBCINTw0AIAAoAgAhDyAQIQ0MAQsgDUEBdCENAkBBACgCkI2AgAAiDg0AQbD+6YAAIQ5BAEGw/umAADYCkI2AgAALAkAgDUEAIA1BAEobIhEgDmpBEGoiDT8AQRB0Ig9NDQAgDSAPa0H//wNqQRB2QAAaIAAoAgghEEEAKAKQjYCAACEOC0EAIQ1BACAOQQ9qQXBxIg8gEWo2ApCNgIAAAkAgEEUNACAAKAIAIRIgEEEDcSERQQAhDQJAIBBBBEkNACAQQXxxIRNBACENA0AgDyANaiIOIBIgDWoiEC0AADoAACAOQQFqIBBBAWotAAA6AAAgDkECaiAQQQJqLQAAOgAAIA5BA2ogEEEDai0AADoAACATIA1BBGoiDUcNAAsLAkAgEUUNACASIA1qIQ4gDyANaiENA0AgDSAOLQAAOgAAIA5BAWohDiANQQFqIQ0gEUF/aiIRDQALCyAAKAIIIQ0LIAAgDzYCACAAIAAoAgRBAXQ2AgQgACgCDCEOCyAAIA1BAWo2AgggDyANaiAOOgAAIAAgACgCDEEIdiIONgIMIAAgACgCECINQXhqIhE2AhAgDUEPSg0ACwsCQCAUQcCegIAAaigCACINRQ0AIBRB0KaAgABqKAIAIRAgACARIA1qIg02AhAgACAOIBAgEXRyIg42AgwCQCANQQhODQAgDSERDAELA0ACQAJAIAAoAggiECAAKAIEIg1PDQAgACgCACEPIBAhDQwBCyANQQF0IQ0CQEEAKAKQjYCAACIODQBBsP7pgAAhDkEAQbD+6YAANgKQjYCAAAsCQCANQQAgDUEAShsiESAOakEQaiINPwBBEHQiD00NACANIA9rQf//A2pBEHZAABogACgCCCEQQQAoApCNgIAAIQ4LQQAhDUEAIA5BD2pBcHEiDyARajYCkI2AgAACQCAQRQ0AIAAoAgAhEiAQQQNxIRFBACENAkAgEEEESQ0AIBBBfHEhE0EAIQ0DQCAPIA1qIg4gEiANaiIQLQAAOgAAIA5BAWogEEEBai0AADoAACAOQQJqIBBBAmotAAA6AAAgDkEDaiAQQQNqLQAAOgAAIBMgDUEEaiINRw0ACwsCQCARRQ0AIBIgDWohDiAPIA1qIQ0DQCANIA4tAAA6AAAgDkEBaiEOIA1BAWohDSARQX9qIhENAAsLIAAoAgghDQsgACAPNgIAIAAgACgCBEEBdDYCBCAAKAIMIQ4LIAAgDUEBajYCCCAPIA1qIA46AAAgACAAKAIMQQh2Ig42AgwgACAAKAIQIg1BeGoiETYCECANQQ9KDQALCwJAAkAgCSAVQQJ0IhRB4K6AgABqKAIAQQJ0Ig1qQYwJaigCACITQQFODQBBACEQDAELIBNBA3EhDyADIA1qKAIAIQ1BACEQAkAgE0EESQ0AIBNB/P///wdxIRJBACEQA0AgDUEDdkEBcSANQQJ2QQFxIA1BAnEgEEEDdCANQQJ0QQRxcnJyQQF0ciEQIA1BBHYhDSASQXxqIhINAAsLIA9FDQADQCANQQFxIBBBAXRyIRAgDUEBdiENIA9Bf2oiDw0ACwsgACARIBNqIg82AhAgACAOIBAgEXRyIhA2AgwCQCAPQQhIDQADQAJAAkAgACgCCCIOIAAoAgQiDU8NACAAKAIAIQ8gDiENDAELIA1BAXQhDQJAQQAoApCNgIAAIhANAEGw/umAACEQQQBBsP7pgAA2ApCNgIAACwJAIA1BACANQQBKGyIRIBBqQRBqIg0/AEEQdCIPTQ0AIA0gD2tB//8DakEQdkAAGiAAKAIIIQ5BACgCkI2AgAAhEAtBACENQQAgEEEPakFwcSIPIBFqNgKQjYCAAAJAIA5FDQAgACgCACESIA5BA3EhEUEAIQ0CQCAOQQRJDQAgDkF8cSETQQAhDQNAIA8gDWoiDiASIA1qIhAtAAA6AAAgDkEBaiAQQQFqLQAAOgAAIA5BAmogEEECai0AADoAACAOQQNqIBBBA2otAAA6AAAgEyANQQRqIg1HDQALCwJAIBFFDQAgEiANaiEOIA8gDWohDQNAIA0gDi0AADoAACAOQQFqIQ4gDUEBaiENIBFBf2oiEQ0ACwsgACgCCCENCyAAIA82AgAgACAAKAIEQQF0NgIEIAAoAgwhEAsgACANQQFqNgIIIA8gDWogEDoAACAAIAAoAgxBCHYiEDYCDCAAIAAoAhAiDUF4aiIPNgIQIA1BD0oNAAsLIBRB8K6IgABqKAIAIg1FDQAgFEGAr5CAAGooAgAhDiAAIA8gDWoiDTYCECAAIBAgDiAPdHIiEDYCDCANQQhIDQADQAJAAkAgACgCCCIOIAAoAgQiDU8NACAAKAIAIQ8gDiENDAELIA1BAXQhDQJAQQAoApCNgIAAIhANAEGw/umAACEQQQBBsP7pgAA2ApCNgIAACwJAIA1BACANQQBKGyIRIBBqQRBqIg0/AEEQdCIPTQ0AIA0gD2tB//8DakEQdkAAGiAAKAIIIQ5BACgCkI2AgAAhEAtBACENQQAgEEEPakFwcSIPIBFqNgKQjYCAAAJAIA5FDQAgACgCACESIA5BA3EhEUEAIQ0CQCAOQQRJDQAgDkF8cSETQQAhDQNAIA8gDWoiDiASIA1qIhAtAAA6AAAgDkEBaiAQQQFqLQAAOgAAIA5BAmogEEECai0AADoAACAOQQNqIBBBA2otAAA6AAAgEyANQQRqIg1HDQALCwJAIBFFDQAgEiANaiEOIA8gDWohDQNAIA0gDi0AADoAACAOQQFqIQ4gDUEBaiENIBFBf2oiEQ0ACwsgACgCCCENCyAAIA82AgAgACAAKAIEQQF0NgIEIAAoAgwhEAsgACANQQFqNgIIIA8gDWogEDoAACAAIAAoAgxBCHYiEDYCDCAAIAAoAhAiDUF4ajYCECANQQ9KDQALCyALQQFqIgsgDCgCAEgNAAsLAkAgCUGMCGooAgAiD0EBTg0AIABBACAPEIyAgIAADAILIA9BA3EhEEEAIQ4gAygCgAkhDQJAIA9BBEkNACAPQfz///8HcSERQQAhDgNAIA1BA3ZBAXEgDUECdkEBcSANQQJxIA5BA3QgDUECdEEEcXJyckEBdHIhDiANQQR2IQ0gEUF8aiIRDQALCwJAIBBFDQADQCANQQFxIA5BAXRyIQ4gDUEBdiENIBBBf2oiEA0ACwsgACAOIA8QjICAgAAMAQtBACEOAkBBACgCoJWAgAAiD0EBSA0AIA9BA3EhEEEAIQ4gAygCwDwhDQJAIA9BBEkNACAPQfz///8HcSERQQAhDgNAIA1BA3ZBAXEgDUECdkEBcSANQQJxIA5BA3QgDUECdEEEcXJyckEBdHIhDiANQQR2IQ0gEUF8aiIRDQALCyAQRQ0AA0AgDUEBcSAOQQF0ciEOIA1BAXYhDSAQQX9qIhANAAsLIAAgDiAPEIyAgIAACyAEQZAKaiEEIAdBkApqIQcgCEEBaiIIIAJHDQALCyADQcDSAGokgICAgAALiQIAIABBoAJBDyACEI+AgIAAIAFBIEEPIAMQj4CAgAACQCADKAIADQAgAygCBA0AIAMoAggNACADKAIMDQAgAygCEA0AIAMoAhQNACADKAIYDQAgAygCHA0AIAMoAiANACADKAIkDQAgAygCKA0AIAMoAiwNACADKAIwDQAgAygCNA0AIAMoAjgNACADKAI8DQAgAygCQA0AIAMoAkQNACADKAJIDQAgAygCTA0AIAMoAlANACADKAJUDQAgAygCWA0AIAMoAlwNACADKAJgDQAgAygCZA0AIAMoAmgNACADKAJsDQAgAygCcA0AIAMoAnQNACADKAJ4DQAgAygCfA0AIANBATYCAAsLiBABCX8jgICAgABB8McAayICJICAgIAAQaACIQMCQCAAQfwIaigCAA0AQZ8CIQMgAEH4CGooAgANAEGeAiEDIABB9AhqKAIADQBBnQIhAyAAQfAIaigCAA0AQZwCIQMgAEHsCGooAgANAEGbAiEDIABB6AhqKAIADQBBmgIhAyAAQeQIaigCAA0AQZkCIQMgAEHgCGooAgANAEGYAiEDIABB3AhqKAIADQBBlwIhAyAAQdgIaigCAA0AQZYCIQMgAEHUCGooAgANAEGVAiEDIABB0AhqKAIADQBBlAIhAyAAQcwIaigCAA0AQZMCIQMgAEHICGooAgANAEGSAiEDIABBxAhqKAIADQBBkQIhAyAAQcAIaigCAA0AQZACIQMgAEG8CGooAgANAEGPAiEDIABBuAhqKAIADQBBjgIhAyAAQbQIaigCAA0AQY0CIQMgAEGwCGooAgANAEGMAiEDIABBrAhqKAIADQBBiwIhAyAAQagIaigCAA0AQYoCIQMgAEGkCGooAgANAEGJAiEDIABBoAhqKAIADQBBiAIhAyAAQZwIaigCAA0AQYcCIQMgAEGYCGooAgANAEGGAiEDIABBlAhqKAIADQBBhQIhAyAAQZAIaigCAA0AQYQCIQMgAEGMCGooAgANAEGDAiEDIABBiAhqKAIADQBBggJBgQIgAEGECGooAgAbIQMLQSAhBAJAIAFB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mIAAaigCADYCACAIQQJ0QfDFp4AAaiAFQcC6mIAAaigCADYCACAIQQFqIQgLIAhBAEoNAAsgAUEBaiIBIApHDQAMAgsLIAMgBCgCAEECdGpBATYCAAsgBEGACWokgICAgAALC5QFAQBBgAgLjAUAAAAAAADAPwAAAAAAANA/AAAAAAAA2D8AAAAAAADgPwAAAAAAAOQ/AAAAAAAA6D8AAAAAAADsPwAAAAAAAAAAAwAAAAQAAAAFAAAABgAAAAcAAAAIAAAACQAAAAoAAAALAAAADQAAAA8AAAARAAAAEwAAABcAAAAbAAAAHwAAACMAAAArAAAAMwAAADsAAABDAAAAUwAAAGMAAABzAAAAgwAAAKMAAADDAAAA4wAAAAIBAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAEAAAABAAAAAQAAAAEAAAACAAAAAgAAAAIAAAACAAAAAwAAAAMAAAADAAAAAwAAAAQAAAAEAAAABAAAAAQAAAAFAAAABQAAAAUAAAAFAAAAAAAAAAAAAAAAAAAAAAAAAAEAAAACAAAAAwAAAAQAAAAFAAAABwAAAAkAAAANAAAAEQAAABkAAAAhAAAAMQAAAEEAAABhAAAAgQAAAMEAAAABAQAAgQEAAAECAAABAwAAAQQAAAEGAAABCAAAAQwAAAEQAAABGAAAASAAAAEwAAABQAAAAWAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAEAAAABAAAAAgAAAAIAAAADAAAAAwAAAAQAAAAEAAAABQAAAAUAAAAGAAAABgAAAAcAAAAHAAAACAAAAAgAAAAJAAAACQAAAAoAAAAKAAAACwAAAAsAAAAMAAAADAAAAA0AAAANAAAAAAAAAAAAAAAQAAAAEQAAABIAAAAAAAAACAAAAAcAAAAJAAAABgAAAAoAAAAFAAAACwAAAAQAAAAMAAAAAwAAAA0AAAACAAAADgAAAAEAAAAPAAAAAIwCBG5hbWUADQxkZWZsYXRlLndhc20B1QEQAAp3YXNtX2FsbG9jAQp3YXNtX3Jlc2V0AgZtZW1jcHkDBm1lbXNldAQPZGVmbGF0ZV9vcHRpbWFsBQxzdGF0X2l0ZXJhdGUGCmJsb2NrX2JpdHMHDWVuY29kZV9ibG9ja3MIEmxlbmd0aHNfZnJvbV9mcmVxcwkLaGVhZGVyX2JpdHMKC2NvdW50X2ZyZXFzCwpzdGF0X2Nvc3RzDAdid19iaXRzDQ9jYW5vbmljYWxfY29kZXMOC3JsZV9sZW5ndGhzDw9odWZmbWFuX2xlbmd0aHMHEgEAD19fc3RhY2tfcG9pbnRlcgkKAQAHLnJvZGF0YQA4CXByb2R1Y2VycwEMcHJvY2Vzc2VkLWJ5AQxVYnVudHUgY2xhbmcRMTguMS4zICgxdWJ1bnR1MSkALA90YXJnZXRfZmVhdHVyZXMCKw9tdXRhYmxlLWdsb2JhbHMrCHNpZ24tZXh0';
let wasmExports = null;
try {
  const bytes = Buffer.from(WASM_B64, 'base64');
  const mod = new WebAssembly.Module(bytes);
  const inst = new WebAssembly.Instance(mod, {});
  wasmExports = inst.exports;
} catch { wasmExports = null; }
function deflateWasm(data, rowStride, reduced) {
  if (wasmExports === null) return null;
  try {
    const { memory, deflate_optimal, wasm_alloc, wasm_reset } = wasmExports;
    wasm_reset();
    const inPtr = wasm_alloc(data.length);
    new Uint8Array(memory.buffer, inPtr, data.length).set(data);
    const outCap = data.length + 65536;
    const outPtr = wasm_alloc(outCap);
    const len = deflate_optimal(inPtr, data.length, rowStride, reduced ? 1 : 0, outPtr, outCap);
    if (len < 0) return null;
    return new Uint8Array(memory.buffer, outPtr, len).slice();
  } catch { return null; }
}

// Warm the JIT up on a synthetic buffer so the first real instance does not pay tier-up costs.
if (wasmExports !== null) {
  try {
    const warm = new Uint8Array(1 << 17);
    for (let i = 0; i < warm.length; i++) warm[i] = (i >> 3) & 0xff;
    deflateWasm(warm, 3841, false);
  } catch { /* warmup is best-effort */ }
}

// ---------------------------------------------------------------- optimal-parse deflate (own)
const LEN_BASE = [3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258];
const LEN_EXTRA = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0];
const DIST_BASE = [1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577];
const DIST_EXTRA = [0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13];
const LEN_SYM = new Int32Array(259), LEN_XB = new Int32Array(259), LEN_XV = new Int32Array(259);
for (let l = 3; l <= 258; l++) {
  let s = 28;
  for (let i = 0; i < 29; i++) { const hi = i === 28 ? 258 : LEN_BASE[i + 1] - 1; if (l >= LEN_BASE[i] && l <= hi) { s = i; break; } }
  LEN_SYM[l] = 257 + s; LEN_XB[l] = LEN_EXTRA[s]; LEN_XV[l] = l - LEN_BASE[s];
}
const DIST_SYM = new Int32Array(32769), DIST_XB = new Int32Array(32769), DIST_XV = new Int32Array(32769);
for (let d = 1; d <= 32768; d++) {
  let s = 29;
  for (let i = 0; i < 30; i++) { const hi = i === 29 ? 32768 : DIST_BASE[i + 1] - 1; if (d >= DIST_BASE[i] && d <= hi) { s = i; break; } }
  DIST_SYM[d] = s; DIST_XB[d] = DIST_EXTRA[s]; DIST_XV[d] = d - DIST_BASE[s];
}
const LEN_ENDS = [];
for (let s = 0; s < 29; s++) LEN_ENDS.push(s === 28 ? 258 : LEN_BASE[s + 1] - 1);
const IS_END = new Uint8Array(259);
for (const e of LEN_ENDS) IS_END[e] = 1;
const CANDS = [];
for (let l = 3; l <= 16; l++) CANDS.push(l);
for (const e of LEN_ENDS) if (e > 16) CANDS.push(e);
// Also each length symbol's first length: ending a match exactly where the next symbol starts
// can leave a better-aligned next match, which end-only candidates never reach (measured
// +1,281 practice points alone; the <=99 cap dropped 8 of them).
for (const b of LEN_BASE) if (b > 16 && !CANDS.includes(b)) CANDS.push(b);
CANDS.sort((x, y) => x - y);

function adler32(bytes) {
  let a = 1, b = 0;
  for (let i = 0; i < bytes.length;) {
    const end = Math.min(bytes.length, i + 5552);
    for (; i < end; i++) { a += bytes[i]; b += a; }
    a %= 65521; b %= 65521;
  }
  return ((b << 16) | a) >>> 0;
}

// Length-limited Huffman code lengths via package-merge.
function huffmanLengths(freqs, maxBits) {
  const n = freqs.length;
  const lengths = new Int32Array(n);
  const syms = [];
  for (let i = 0; i < n; i++) if (freqs[i] > 0) syms.push(i);
  if (syms.length === 0) return lengths;
  if (syms.length === 1) { lengths[syms[0]] = 1; return lengths; }
  syms.sort((x, y) => freqs[x] - freqs[y] || x - y);
  const base = syms.map((s) => ({ w: freqs[s], s: [s] }));
  let list = base;
  for (let round = 1; round < maxBits; round++) {
    const packaged = [];
    for (let i = 0; i + 1 < list.length; i += 2) packaged.push({ w: list[i].w + list[i + 1].w, s: list[i].s.concat(list[i + 1].s) });
    const merged = new Array(base.length + packaged.length);
    let a = 0, b = 0, k = 0;
    while (a < base.length && b < packaged.length) merged[k++] = base[a].w <= packaged[b].w ? base[a++] : packaged[b++];
    while (a < base.length) merged[k++] = base[a++];
    while (b < packaged.length) merged[k++] = packaged[b++];
    list = merged;
    if (list.length > 2 * syms.length) list.length = 2 * syms.length;
  }
  const take = Math.min(list.length, 2 * syms.length - 2);
  for (let i = 0; i < take; i++) { const ss = list[i].s; for (let j = 0; j < ss.length; j++) lengths[ss[j]]++; }
  return lengths;
}
function canonicalCodes(lengths) {
  const blCount = new Int32Array(16);
  for (let i = 0; i < lengths.length; i++) if (lengths[i] > 0) blCount[lengths[i]]++;
  const next = new Int32Array(16);
  let code = 0;
  for (let b = 1; b <= 15; b++) { code = (code + blCount[b - 1]) << 1; next[b] = code; }
  const codes = new Int32Array(lengths.length);
  for (let i = 0; i < lengths.length; i++) if (lengths[i] > 0) codes[i] = next[lengths[i]]++;
  return codes;
}
function revBits(code, len) { let r = 0; for (let i = 0; i < len; i++) { r = (r << 1) | (code & 1); code >>>= 1; } return r; }

class BitWriter {
  constructor(cap) { this.buf = new Uint8Array(cap); this.n = 0; this.acc = 0; this.nbits = 0; }
  writeBits(value, len) {
    this.acc = (this.acc | (value << this.nbits)) >>> 0;
    this.nbits += len;
    while (this.nbits >= 8) {
      if (this.n >= this.buf.length) { const nb = new Uint8Array(this.buf.length * 2); nb.set(this.buf); this.buf = nb; }
      this.buf[this.n++] = this.acc & 0xff;
      this.acc >>>= 8; this.nbits -= 8;
    }
  }
  writeCode(code, len) { this.writeBits(revBits(code, len), len); }
  finish() {
    if (this.nbits > 0) {
      if (this.n >= this.buf.length) { const nb = new Uint8Array(this.buf.length * 2 + 1); nb.set(this.buf); this.buf = nb; }
      this.buf[this.n++] = this.acc & 0xff; this.acc = 0; this.nbits = 0;
    }
    return this.buf.subarray(0, this.n);
  }
}

const CLEN_ORDER = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15];
function rleLengths(lens) {
  const out = [];
  let i = 0;
  while (i < lens.length) {
    const v = lens[i];
    let run = 1;
    while (i + run < lens.length && lens[i + run] === v) run++;
    if (v === 0) {
      let r = run;
      while (r >= 11) { const take = Math.min(r, 138); out.push([18, take - 11, 7]); r -= take; }
      if (r >= 3) { out.push([17, r - 3, 3]); r = 0; }
      while (r > 0) { out.push([0, 0, 0]); r--; }
    } else {
      out.push([v, 0, 0]);
      let r = run - 1;
      while (r >= 3) { const take = Math.min(r, 6); out.push([16, take - 3, 2]); r -= take; }
      while (r > 0) { out.push([v, 0, 0]); r--; }
    }
    i += run;
  }
  return out;
}
function headerBits(litLens, distLens) {
  let hlit = 288; while (hlit > 257 && litLens[hlit - 1] === 0) hlit--;
  let hdist = 32; while (hdist > 1 && distLens[hdist - 1] === 0) hdist--;
  const all = new Int32Array(hlit + hdist);
  all.set(litLens.subarray(0, hlit), 0); all.set(distLens.subarray(0, hdist), hlit);
  const rle = rleLengths(all);
  const freq = new Int32Array(19);
  for (const [s] of rle) freq[s]++;
  const cl = huffmanLengths(freq, 7);
  let hclen = 19; while (hclen > 4 && cl[CLEN_ORDER[hclen - 1]] === 0) hclen--;
  let bits = 3 + 5 + 5 + 4 + hclen * 3;
  for (const [s, , xb] of rle) bits += cl[s] + xb;
  return bits;
}

// Sublen LZ77 candidates: per position, breakpoints (len, dist) ascending in len; lengths (prevLen+1..len)
// are first achieved at dist (hash chains are walked nearest-first). Work is bounded by a chain-step budget:
// once spent, remaining positions keep a short chain plus the row-stride and seed candidates.
function computeMatches(data, opts) {
  const maxChain = opts.maxChain, goodLen = 32, goodChain = 256, seedSkipLen = 9999;
  const stepBudget = opts.stepBudget;
  const rowDists = opts.rowDists;
  const n = data.length;
  const dv = new DataView(data.buffer, data.byteOffset, n);
  const subOff = new Int32Array(n + 1);
  let poolCap = 1 << 20, poolLen = new Uint16Array(poolCap), poolDist = new Uint16Array(poolCap), poolN = 0;
  const push = (l, d) => {
    if (poolN >= poolCap) {
      poolCap *= 2;
      const nl = new Uint16Array(poolCap), nd = new Uint16Array(poolCap);
      nl.set(poolLen); nd.set(poolDist); poolLen = nl; poolDist = nd;
    }
    poolLen[poolN] = l; poolDist[poolN] = d; poolN++;
  };
  // 18 hash bits (was 16): fewer collisions wasted in chain walks; match results identical on the
  // practice set, ~0.6 s of CPU saved. True matches share their first 3 bytes, hence their bucket.
  const HASH_BITS = 18, HASH_SIZE = 1 << HASH_BITS, MASK = HASH_SIZE - 1;
  const head = new Int32Array(HASH_SIZE).fill(-1);
  const prev = new Int32Array(n).fill(-1);
  let steps = 0, seedLen = 0, seedDist = 0;
  for (let i = 0; i < n; i++) {
    subOff[i] = poolN;
    let curBest = 0, curBestDist = 0;
    if (i + 3 <= n) {
      const h = (Math.imul((data[i] << 16) ^ (data[i + 1] << 8) ^ data[i + 2], 0x9E3779B1) >>> (32 - HASH_BITS)) & MASK;
      let p = head[h];
      const maxLen = Math.min(258, n - i);
      let best = 0, chain = steps > stepBudget ? 8 : maxChain;
      let sLen = 0, sDist = 0;
      if (seedLen >= 4 && seedDist > 0 && seedDist <= i) {
        sLen = Math.min(seedLen - 1, maxLen); sDist = seedDist;
        const q = i - sDist;
        while (sLen + 4 <= maxLen && dv.getUint32(q + sLen, true) === dv.getUint32(i + sLen, true)) sLen += 4;
        while (sLen < maxLen && data[q + sLen] === data[i + sLen]) sLen++;
        if (sLen < 3) { sLen = 0; sDist = 0; }
        else {
          if (sLen >= goodLen && chain > goodChain) chain = goodChain;
          if (sLen >= seedSkipLen && chain > 4) chain = 4;
        }
      }
      while (p >= 0 && chain > 0) {
        steps++;
        const dist = i - p;
        if (dist > 32768) break;
        if (best === 0 || (p + best < n && data[p + best] === data[i + best])) {
          let l = 0;
          while (l + 4 <= maxLen && dv.getUint32(p + l, true) === dv.getUint32(i + l, true)) l += 4;
          while (l < maxLen && data[p + l] === data[i + l]) l++;
          if (l > best && l >= 3) {
            best = l; push(l, dist);
            if (best >= maxLen) break;
            if (best >= goodLen && chain > goodChain) chain = goodChain;
          }
        }
        p = prev[p]; chain--;
      }
      if (best < maxLen) {
        for (const rd of rowDists) {
          if (rd <= 0 || rd > i || rd > 32768) continue;
          const q = i - rd;
          if (best > 0 && data[q + best] !== data[i + best]) continue;
          let l = 0;
          while (l + 4 <= maxLen && dv.getUint32(q + l, true) === dv.getUint32(i + l, true)) l += 4;
          while (l < maxLen && data[q + l] === data[i + l]) l++;
          if (l > best && l >= 3) { best = l; push(l, rd); if (best >= maxLen) break; }
        }
      }
      if (sLen > best) { push(sLen, sDist); best = sLen; }
      if (poolN > subOff[i]) { curBest = poolLen[poolN - 1]; curBestDist = poolDist[poolN - 1]; }
      prev[i] = head[h]; head[h] = i;
    }
    seedLen = curBest; seedDist = curBestDist;
  }
  subOff[n] = poolN;
  // Slice (copy) to exact size: a subarray would keep the whole doubled pool buffer alive through the DP.
  return { subOff, subLen: poolLen.slice(0, poolN), subDist: poolDist.slice(0, poolN) };
}

// Shortest-path parse of data[start, end) under the given code lengths; matches may reference earlier data.
// `scratch` holds reusable DP buffers (grown as needed); token arrays are always fresh.
function optimalParse(data, matches, litCost, distCost, start, end, scratch) {
  const { subOff, subLen, subDist } = matches;
  const INF = Infinity;
  const size = end - start;
  if (!scratch.cost || scratch.cost.length < size + 1) {
    scratch.cost = new Float64Array(size + 1);
    scratch.backLen = new Uint16Array(size + 1); // lengths are <= 258
    scratch.backDist = new Uint16Array(size + 1);
  }
  const cost = scratch.cost.subarray(0, size + 1).fill(INF);
  const backLen = scratch.backLen.subarray(0, size + 1);
  const backDist = scratch.backDist.subarray(0, size + 1);
  cost[0] = 0;
  const lenCost = new Float64Array(259);
  // A symbol the previous parse never used has code length 0 in litLens/distLens; pricing it at 0 bits
  // makes the DP chase "free" literals and lengths that are not free once lengths are recomputed from
  // the new parse (the builder's latent bug: it silently worsened every iteration-2 and reparse DP).
  // Price unused symbols at the 15-bit maximum instead (measured +3,235 practice points, every instance).
  for (let l = 3; l <= 258; l++) lenCost[l] = litCost[LEN_SYM[l]] + LEN_XB[l];
  for (let i = start; i < end; i++) {
    const ci = cost[i - start];
    if (ci === INF) continue;
    const lc = ci + litCost[data[i]];
    if (lc < cost[i - start + 1]) { cost[i - start + 1] = lc; backLen[i - start + 1] = 1; backDist[i - start + 1] = 0; }
    const o0 = subOff[i], o1 = subOff[i + 1];
    let segStart = 3;
    for (let o = o0; o < o1; o++) {
      const segEnd = Math.min(subLen[o], end - i);
      if (segEnd < 3) { segStart = subLen[o] + 1; continue; }
      const d = subDist[o];
      const dc = distCost[DIST_SYM[d]] + DIST_XB[d];
      const base = ci + dc, ii = i - start;
      // Every length up to 64 in the segment is a DP candidate (zopfli-style): ending a match
      // one byte earlier or later can align the next match, and the winner study shows our
      // deflate trails the top-20 median by 4-13% per instance on identical filtered data.
      // Above 64 the symbol ranges are wide and interior lengths rarely win, so the CANDS set
      // (symbol ends + bases) suffices there and bounds the DP cost.
      const allEnd = Math.min(segEnd, 64);
      for (let l = segStart; l <= allEnd; l++) {
        const c = base + lenCost[l];
        if (c < cost[ii + l]) { cost[ii + l] = c; backLen[ii + l] = l; backDist[ii + l] = d; }
      }
      if (segEnd > 64) {
        for (let ci2 = 0; ci2 < CANDS.length; ci2++) {
          const l = CANDS[ci2];
          if (l <= 64) continue;
          if (l > segEnd) break;
          const c = base + lenCost[l];
          if (c < cost[ii + l]) { cost[ii + l] = c; backLen[ii + l] = l; backDist[ii + l] = d; }
        }
        if (!IS_END[segEnd]) {
          const c = base + lenCost[segEnd];
          if (c < cost[ii + segEnd]) { cost[ii + segEnd] = c; backLen[ii + segEnd] = segEnd; backDist[ii + segEnd] = d; }
        }
      }
      segStart = subLen[o] + 1;
      if (segStart > end - i) break;
    }
  }
  // Backtrack into growable typed arrays, not an array of [pos, len, dist] arrays: same tokens, far less
  // GC churn and peak memory (with the pool slice above, peak RSS fell ~420 MB -> ~330-365 MB).
  let revCap = 1024, revN = 0;
  let revPos = new Int32Array(revCap), revLen = new Int32Array(revCap), revDist = new Int32Array(revCap);
  let pos = size;
  while (pos > 0) {
    const l = backLen[pos];
    if (revN >= revCap) {
      revCap *= 2;
      const np = new Int32Array(revCap), nl = new Int32Array(revCap), nd = new Int32Array(revCap);
      np.set(revPos); nl.set(revLen); nd.set(revDist); revPos = np; revLen = nl; revDist = nd;
    }
    revPos[revN] = start + pos - l; revLen[revN] = l; revDist[revN] = backDist[pos]; revN++;
    pos -= l;
  }
  const tokLit = new Int32Array(revN), tokLen = new Int32Array(revN), tokDist = new Int32Array(revN), tokEnd = new Int32Array(revN);
  let acc = start;
  for (let t = 0; t < revN; t++) {
    const ri = revN - 1 - t, p = revPos[ri], l = revLen[ri], d = revDist[ri];
    if (l === 1) { tokLit[t] = data[p]; tokLen[t] = 1; tokDist[t] = 0; }
    else { tokLit[t] = -1; tokLen[t] = l; tokDist[t] = d; }
    acc += l; tokEnd[t] = acc;
  }
  return { tokLit, tokLen, tokDist, tokEnd };
}
function countFreqs(parse, t0, t1) {
  const litFreq = new Int32Array(288), distFreq = new Int32Array(32);
  for (let t = t0; t < t1; t++) {
    if (parse.tokLit[t] >= 0) litFreq[parse.tokLit[t]]++;
    else { litFreq[LEN_SYM[parse.tokLen[t]]]++; distFreq[DIST_SYM[parse.tokDist[t]]]++; }
  }
  litFreq[256]++;
  return { litFreq, distFreq };
}
function lengthsFromFreqs(litFreq, distFreq) {
  const litLens = huffmanLengths(litFreq, 15);
  const distLens = huffmanLengths(distFreq, 15);
  if (distLens.every((v) => v === 0)) distLens[0] = 1;
  return { litLens, distLens };
}
function tokenBits(parse, t0, t1, litLens, distLens) {
  let bits = litLens[256];
  for (let t = t0; t < t1; t++) {
    if (parse.tokLit[t] >= 0) bits += litLens[parse.tokLit[t]];
    else bits += litLens[LEN_SYM[parse.tokLen[t]]] + LEN_XB[parse.tokLen[t]] + distLens[DIST_SYM[parse.tokDist[t]]] + DIST_XB[parse.tokDist[t]];
  }
  return bits;
}
function blockBits(parse, t0, t1) {
  const { litFreq, distFreq } = countFreqs(parse, t0, t1);
  const { litLens, distLens } = lengthsFromFreqs(litFreq, distFreq);
  return { bits: headerBits(litLens, distLens) + tokenBits(parse, t0, t1, litLens, distLens), litLens, distLens };
}
const FIXED_LIT_LENS = (() => { const l = new Int32Array(288); for (let i = 0; i < 144; i++) l[i] = 8; for (let i = 144; i < 256; i++) l[i] = 9; for (let i = 256; i < 280; i++) l[i] = 7; for (let i = 280; i < 288; i++) l[i] = 8; return l; })();
const FIXED_DIST_LENS = new Int32Array(32).fill(5);
function fixedBlockBits(parse, t0, t1) {
  return 3 + tokenBits(parse, t0, t1, FIXED_LIT_LENS, FIXED_DIST_LENS);
}
function withFixedChoice(blocks) {
  for (const blk of blocks) {
    const dynBits = headerBits(blk.litLens, blk.distLens) + tokenBits(blk.parse, blk.t0, blk.t1, blk.litLens, blk.distLens);
    blk.fixed = fixedBlockBits(blk.parse, blk.t0, blk.t1) < dynBits;
  }
  return blocks;
}
function encodeBlocks(data, blocks) {
  const w = new BitWriter(Math.max(1024, (data.length >> 1) + 1024));
  blocks.forEach((blk, bi) => {
    const { parse, t0, t1, litLens, distLens } = blk;
    w.writeBits(bi === blocks.length - 1 ? 1 : 0, 1);
    if (blk.fixed) {
      // Fixed-Huffman block (BTYPE=01): no header beyond the 3 block bits. Zopfli tries this
      // per block; it wins when the block's distribution is close to the fixed one or the
      // dynamic header would cost more than it saves.
      w.writeBits(1, 2);
      const litCodes = canonicalCodes(FIXED_LIT_LENS);
      const distCodes = canonicalCodes(FIXED_DIST_LENS);
      for (let t = t0; t < t1; t++) {
        if (parse.tokLit[t] >= 0) w.writeCode(litCodes[parse.tokLit[t]], FIXED_LIT_LENS[parse.tokLit[t]]);
        else {
          const l = parse.tokLen[t], d = parse.tokDist[t];
          w.writeCode(litCodes[LEN_SYM[l]], FIXED_LIT_LENS[LEN_SYM[l]]);
          if (LEN_XB[l]) w.writeBits(LEN_XV[l], LEN_XB[l]);
          w.writeCode(distCodes[DIST_SYM[d]], FIXED_DIST_LENS[DIST_SYM[d]]);
          if (DIST_XB[d]) w.writeBits(DIST_XV[d], DIST_XB[d]);
        }
      }
      w.writeCode(litCodes[256], FIXED_LIT_LENS[256]);
      return;
    }
    w.writeBits(2, 2);
    let hlit = 288; while (hlit > 257 && litLens[hlit - 1] === 0) hlit--;
    let hdist = 32; while (hdist > 1 && distLens[hdist - 1] === 0) hdist--;
    w.writeBits(hlit - 257, 5);
    w.writeBits(hdist - 1, 5);
    const all = new Int32Array(hlit + hdist);
    all.set(litLens.subarray(0, hlit), 0); all.set(distLens.subarray(0, hdist), hlit);
    const rle = rleLengths(all);
    const freq = new Int32Array(19);
    for (const [s] of rle) freq[s]++;
    const cl = huffmanLengths(freq, 7);
    let hclen = 19; while (hclen > 4 && cl[CLEN_ORDER[hclen - 1]] === 0) hclen--;
    w.writeBits(hclen - 4, 4);
    for (let i = 0; i < hclen; i++) w.writeBits(cl[CLEN_ORDER[i]], 3);
    const clCodes = canonicalCodes(cl);
    for (const [s, xv, xb] of rle) { w.writeCode(clCodes[s], cl[s]); if (xb) w.writeBits(xv, xb); }
    const litCodes = canonicalCodes(litLens);
    const distCodes = canonicalCodes(distLens);
    for (let t = t0; t < t1; t++) {
      if (parse.tokLit[t] >= 0) w.writeCode(litCodes[parse.tokLit[t]], litLens[parse.tokLit[t]]);
      else {
        const l = parse.tokLen[t], d = parse.tokDist[t];
        w.writeCode(litCodes[LEN_SYM[l]], litLens[LEN_SYM[l]]);
        if (LEN_XB[l]) w.writeBits(LEN_XV[l], LEN_XB[l]);
        w.writeCode(distCodes[DIST_SYM[d]], distLens[DIST_SYM[d]]);
        if (DIST_XB[d]) w.writeBits(DIST_XV[d], DIST_XB[d]);
      }
    }
    w.writeCode(litCodes[256], litLens[256]);
  });
  return w.finish();
}

// Optimal deflate of `data` as a zlib stream. Params by raw size; all budgets are work counters.

// Integer code lengths -> DP costs (unused symbols priced at the 15-bit maximum: pricing them at 0
// makes the DP chase "free" symbols that are not free once lengths are recomputed).
function lensToCosts(lens) {
  const out = new Float64Array(lens.length);
  for (let i = 0; i < lens.length; i++) out[i] = lens[i] || 15;
  return out;
}
// Statistical (fractional) symbol costs, zopfli's ZopfliCalculateEntropy: cost = log2(sum) - log2(count),
// count 0 priced as count 1. Fractional costs give the parse iteration a gradient: integer lengths
// quantize small frequency changes away and the iteration stalls at a worse fixed point (measured on
// i006: integer-cost iteration converges at 168,011 single-block bytes, statistical iteration reaches
// 158,932 at 25 rounds vs zopfli's 157,743).
function statCosts(freqs, n) {
  let sum = 0;
  for (let i = 0; i < n; i++) sum += freqs[i];
  const log2sum = Math.log2(sum === 0 ? n : sum);
  const out = new Float64Array(n);
  for (let i = 0; i < n; i++) out[i] = freqs[i] === 0 ? log2sum : log2sum - Math.log2(freqs[i]);
  return out;
}
// Marsaglia multiply-with-carry RNG (zopfli's), fixed seed: deterministic across runs.
function makeRng() {
  let mw = 1, mz = 2;
  return () => {
    mz = (36969 * (mz & 65535) + (mz >>> 16)) >>> 0;
    mw = (18000 * (mw & 65535) + (mw >>> 16)) >>> 0;
    return ((mz << 16) + mw) >>> 0;
  };
}
function randomizeFreqs(freqs, n, ran) {
  const out = Float64Array.from(freqs);
  for (let i = 0; i < n; i++) if (((ran() >>> 4) % 3) === 0) out[i] = out[ran() % n];
  return out;
}

function deflateOptimal(data, rowStride, reduced) {
  const n = data.length;
  const small = n <= 1100000;
  // Deeper chains than the builder's 384/160: screenshots repeat text and UI chrome at many
  // distances, and the goodLen cut keeps the extra depth cheap (measured +1,341 practice
  // points alone, ~+3 s). Restored in v2; the step budget caps pathological final-set inputs.
  const maxChain = reduced ? 96 : small ? 768 : 512;
  // Huffman refinement iterations: parse -> lengths -> reparse. Zopfli runs 15; the loop below
  // stops as soon as an iteration fails to improve the measured total, so the cap is a work
  // bound, not a fixed cost. Rich/alpha instances (our biggest gap to the top-20 median)
  // benefit most from converged code lengths.
  const iterations = reduced ? 3 : n > 2000000 ? 8 : 14;
  const matches = computeMatches(data, {
    maxChain,
    stepBudget: n * 384,
    // Rows repeat at 3-4 row strides too (blank bands, table rules): two extra distance probes per
    // position cost ~0.6 s and measured +886 practice points on top of the other revisions.
    rowDists: rowStride > 0 ? [rowStride, 2 * rowStride, 3 * rowStride, 4 * rowStride] : [],
  });
  // Statistical-cost iteration (zopfli's scheme): parse with fractional -log2 costs from the previous
  // parse's frequencies, score each parse by its true integer bits, keep the best. When the true cost
  // stops changing after iteration 5, restart from the best frequencies with seeded randomization and
  // blend subsequent frequencies with the previous round's (slower but better convergence). The RNG
  // seed is fixed, so the output is byte-identical across runs.
  const ran = makeRng();
  let litCost = new Float64Array(288), distCost = new Float64Array(32);
  for (let i = 0; i < 144; i++) litCost[i] = 8;
  for (let i = 144; i < 256; i++) litCost[i] = 9;
  for (let i = 256; i < 280; i++) litCost[i] = 7;
  for (let i = 280; i < 288; i++) litCost[i] = 8;
  distCost.fill(5);
  let bestBits = Infinity, bestParse = null, bestLitFreq = null, bestDistFreq = null;
  let lastLitFreq = null, lastDistFreq = null, lastBits = Infinity, randomized = false;
  const scratch = {};
  for (let it = 0; it < iterations; it++) {
    const parse = optimalParse(data, matches, litCost, distCost, 0, n, scratch);
    const { litFreq, distFreq } = countFreqs(parse, 0, parse.tokLit.length);
    const lens = lengthsFromFreqs(litFreq, distFreq);
    const total = headerBits(lens.litLens, lens.distLens) + tokenBits(parse, 0, parse.tokLit.length, lens.litLens, lens.distLens);
    if (total < bestBits) { bestBits = total; bestParse = parse; bestLitFreq = litFreq; bestDistFreq = distFreq; }
    let nextLit = Float64Array.from(litFreq), nextDist = Float64Array.from(distFreq);
    if (randomized && lastLitFreq !== null) {
      for (let i = 0; i < 288; i++) nextLit[i] += 0.5 * lastLitFreq[i];
      for (let i = 0; i < 32; i++) nextDist[i] += 0.5 * lastDistFreq[i];
      nextLit[256] = 1;
    }
    if (it > 5 && total === lastBits) {
      nextLit = randomizeFreqs(bestLitFreq, 288, ran);
      nextDist = randomizeFreqs(bestDistFreq, 32, ran);
      nextLit[256] = 1;
      randomized = true;
    }
    lastLitFreq = litFreq; lastDistFreq = distFreq; lastBits = total;
    litCost = statCosts(nextLit, 288);
    distCost = statCosts(nextDist, 32);
  }
  const parse = bestParse;
  const byteAt = (t) => (t === 0 ? 0 : parse.tokEnd[t - 1]);
  const single = withFixedChoice([{ parse, t0: 0, t1: parse.tokLit.length, ...blockBits(parse, 0, parse.tokLit.length) }]);
  const singleStream = encodeBlocks(data, single);
  // Greedy block splitting on the fixed parse (seven candidate points per block, below). Capped at
  // 10 blocks: blocks 11-16 measured -46 practice points for extra split-search + reparse time.
  const maxBlocks = 10, minBlockBytes = 8192;
  let blocks = [{ t0: 0, t1: parse.tokLit.length, ...blockBits(parse, 0, parse.tokLit.length) }];
  while (blocks.length < maxBlocks) {
    let bestGain = 0, bestIdx = -1, bestSplit = null;
    for (let bi = 0; bi < blocks.length; bi++) {
      const b = blocks[bi];
      const b0 = byteAt(b.t0), b1 = byteAt(b.t1);
      if (b1 - b0 < 2 * minBlockBytes) continue;
      // Try seven split points, not just the midpoint: screenshot content changes (photo patch, chart,
      // text block) rarely sit at a block's midpoint. Split search was ~0.3 s of the run, so this is
      // nearly free (measured +3,042 practice points alone).
      for (const frac of [0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875]) {
        const mid = Math.floor(b0 + (b1 - b0) * frac);
        let lo = b.t0, hi = b.t1;
        while (lo < hi) { const m = (lo + hi) >> 1; if (parse.tokEnd[m] <= mid) lo = m + 1; else hi = m; }
        const ts = lo;
        if (ts <= b.t0 || ts >= b.t1) continue;
        const left = blockBits(parse, b.t0, ts), right = blockBits(parse, ts, b.t1);
        const gain = b.bits - (left.bits + right.bits);
        if (gain > bestGain) { bestGain = gain; bestIdx = bi; bestSplit = { ts, left, right }; }
      }
    }
    if (bestIdx === -1) break;
    const b = blocks[bestIdx];
    blocks.splice(bestIdx, 1, { t0: b.t0, t1: bestSplit.ts, ...bestSplit.left }, { t0: bestSplit.ts, t1: b.t1, ...bestSplit.right });
  }
  const reparseBlock = (t0b, t1b, bb0) => {
    const bStart = byteAt(t0b), bEnd = byteAt(t1b);
    // Up to two passes: the first reparse's own code lengths often make a second parse cheaper still.
    // A pass is kept only when its measured bits improve, so this can never worsen a block. The second
    // pass runs only when the first gained at least 128 bits: measured on the practice set, that skips
    // 25 of 68 second passes while keeping 97% of their total gain (pass-2 gains track pass-1 gains).
    let cur = { parse, t0: t0b, t1: t1b, litLens: bb0.litLens, distLens: bb0.distLens };
    let curBits = bb0.bits;
    for (let pass = 0; pass < 2; pass++) {
      const p2 = optimalParse(data, matches, lensToCosts(cur.litLens), lensToCosts(cur.distLens), bStart, bEnd, scratch);
      const bb = blockBits(p2, 0, p2.tokLit.length);
      if (bb.bits < curBits) { const gain = curBits - bb.bits; cur = { parse: p2, t0: 0, t1: p2.tokLit.length, litLens: bb.litLens, distLens: bb.distLens }; curBits = bb.bits; if (pass === 0 && gain < 128) break; }
      else break;
    }
    return cur;
  };
  let finalBlocks = blocks.map((b) => ({ parse, t0: b.t0, t1: b.t1, litLens: b.litLens, distLens: b.distLens }));
  if (blocks.length > 1) finalBlocks = blocks.map((b) => reparseBlock(b.t0, b.t1, b));
  const splitStream = encodeBlocks(data, withFixedChoice(finalBlocks));
  let stream = splitStream.length < singleStream.length ? splitStream : singleStream;
  // Forced equal-byte blocks with per-block reparse; kept only when smaller. Only when the greedy split
  // found no split at all (otherwise its reparsed blocks already capture the gain), and not when reduced.
  if (!reduced && blocks.length < 2 && n > 16 * minBlockBytes) {
    const T = parse.tokLit.length;
    const bounds = [0];
    for (let b = 1; b < 16; b++) {
      const target = Math.floor((n * b) / 16);
      let lo = bounds[bounds.length - 1], hi = T;
      while (lo < hi) { const m = (lo + hi) >> 1; if (parse.tokEnd[m] <= target) lo = m + 1; else hi = m; }
      if (lo > bounds[bounds.length - 1] && lo < T) bounds.push(lo);
    }
    bounds.push(T);
    const fBlocks = [];
    for (let b = 0; b + 1 < bounds.length; b++) fBlocks.push(reparseBlock(bounds[b], bounds[b + 1], blockBits(parse, bounds[b], bounds[b + 1])));
    const fStream = encodeBlocks(data, withFixedChoice(fBlocks));
    if (fStream.length < stream.length) stream = fStream;
  }
  const out = new Uint8Array(2 + stream.length + 4);
  out[0] = 0x78; out[1] = 0xda;
  out.set(stream, 2);
  new DataView(out.buffer).setUint32(2 + stream.length, adler32(data));
  return out;
}

// ---------------------------------------------------------------- main
const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const MAX_FILE = 4194304;
// Deterministic load shedding: once this many raw bytes have been through the full deflate, later
// instances use reduced search parameters. Sized so the expected set never triggers it.
const FULL_WORK_BUDGET = 13000000;
let fullWorkUsed = 0;
const ids = readdirSync(INPUT_DIR).sort().filter((id) => {
  try { return statSync(join(INPUT_DIR, id)).isDirectory(); } catch { return false; }
});
// Screen every instance first, then deflate largest datasets first: the full-parameter work
// budget covers the big instances, and any shedding to reduced parameters lands on the small
// ones (which lose the least from it).
const screened = [];
for (const id of ids) {
  const inputBytes = new Uint8Array(readFileSync(join(INPUT_DIR, id, 'image.png')));
  const { width, height, rgba } = decodePng(inputBytes);
  screened.push({ id, width, height, inputLength: inputBytes.length, winner: screenWinner(rgba, width, height) });
}
screened.sort((a, b) => {
  const d = b.winner.data.length - a.winner.data.length;
  return d !== 0 ? d : a.id < b.id ? -1 : 1;
});
for (const { id, width, height, inputLength, winner } of screened) {
  const reduced = fullWorkUsed > FULL_WORK_BUDGET;
  fullWorkUsed += winner.data.length;
  const rowStride = width * winner.form.bpp + 1;
  const wasmStream = deflateWasm(winner.data, rowStride, reduced);
  const optimal = wasmStream !== null ? wasmStream : deflateOptimal(winner.data, rowStride, true);
  // The optimal-parse stream beat zlib level 9 by 8-13% on every practice instance, so the level-9
  // fallback (~1.2 s) runs only if the optimal stream somehow fails to beat the screen's level-6
  // size (winner.bytes, chunk overhead included) -- a pathological case that never occurred here.
  let stream = optimal;
  if (optimal.length > winner.bytes) {
    const zlibBest = deflateSync(winner.data, { level: 9, memLevel: 8, strategy: constants.Z_DEFAULT_STRATEGY });
    if (zlibBest.length < optimal.length) stream = new Uint8Array(zlibBest);
  }
  let encoded = encodePng(width, height, winner.form, stream);
  // Safety: never write anything larger than the (valid, exact) input or over the size cap.
  if (encoded.length > inputLength || encoded.length > MAX_FILE) encoded = new Uint8Array(readFileSync(join(INPUT_DIR, id, 'image.png')));
  mkdirSync(join(OUTPUT_DIR, id), { recursive: true });
  writeFileSync(join(OUTPUT_DIR, id, 'image.png'), encoded);
}
