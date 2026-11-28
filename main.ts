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
function viterbiFiltered(samples, width, height, bpp, stripRows, level) {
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
  for (let f = 0; f < 5; f++) dp[f] = deflateSync(D[0][f], { level, memLevel: 9 }).length;
  for (let s = 1; s < nStrips; s++) {
    const ndp = new Float64Array(5).fill(Infinity), bk = new Int8Array(5);
    for (let f = 0; f < 5; f++) for (let g = 0; g < 5; g++) {
      const c = dp[g] + deflateSync(D[s][f], { level, memLevel: 9, dictionary: D[s - 1][g] }).length;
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
      if (choice === 'brute') continue;  // deferred: brute runs only on the best bpp=1 form
      consider(choice);
    }
    formBest.push({ form, chunks, fBest, consider });
  }
  // The brute row-trial is the screen's most expensive fixed candidate and the winning form's
  // brute data dominates the other bpp=1 forms' brute data in practice: run it only on the
  // bpp=1 form that led the fixed-filter stage.
  {
    const bpp1 = formBest.filter((f) => f.form.bpp === 1 && f.form.filters.includes('brute')).sort((a, b) => a.fBest - b.fBest);
    if (bpp1.length > 0) bpp1[0].consider('brute');
  }
  // Viterbi generation is the screen's priciest candidate: run it only for the two forms that
  // led the fixed-filter stage (a form far behind on fixed filters does not overtake with Viterbi).
  formBest.sort((a, b) => a.fBest - b.fBest);
  // A second form more than 2% behind on fixed filters does not overtake with Viterbi either;
  // skip its (expensive) Viterbi candidate in that case.
  const vitForms = formBest.length > 1 && formBest[1].fBest > formBest[0].fBest * 1.02 ? formBest.slice(0, 1) : formBest.slice(0, 2);
  for (const { form, chunks, fBest } of vitForms) {
    // On dense (poorly compressible) multi-byte data the level-6 Viterbi cost model is the
    // screen's biggest time sink and filter choice matters least there: use level-4 costs.
    const density = fBest / (height * (width * form.bpp + 1));
    const vlevel = form.bpp >= 3 && density > 0.12 ? 4 : 6;
    const vitData = viterbiFiltered(form.samples, width, height, form.bpp, 12, vlevel);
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
const WASM_B64 = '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QRBqQn83AwAgCUEIakJ/NwMAIAlBIGohCSALIApBCGoiCkcNAAsLAkAgCEUNACAfIApBAnRqIQkDQCAJQX82AgAgCUEEaiEJIAhBf2oiCA0ACwtBACEJAkAgAkEATA0AIAcgAjYCkEcgByACQQJ0NgKcRyAHIAJBA2w2AphHIAcgAkEBdDYClEdBBCEJCyAJQQEgCUEBSxshIEIAIRJBgIDAACEhIAAhDCABISJBACEjQgAhJEEAIQhBACElQQAhEQNAIBYgEUECdCImaiInICM2AgACQAJAIBFBA2ogAUwNAEEAISVBACEIDAELICJBggIgIkGCAkgbISggASARayIJQYICIAlBggJIGyENIBggACARaiIpQQFqLQAAQQh0ICktAABBEHRyIClBAmotAAByQbHz3fF5bEEKdkH8//8BcWoiKigCACEPQQggHiASIBVVGyErQQAhCQJAAkAgCEEESQ0AICVFDQAgJSARSw0AIAhBf2oiCCANIAggDUgbIQggACARICVraiEKAkADQCAIIhBBCGoiCCANSg0BIAogEGopAAAgKSAQaikAAFENAAsLAkAgECANTg0AIAwgJWshCANAIAggEGotAAAgDCAQai0AAEcNASAQQQFqIhAgDUgNAAsgKCEQCyASQgF8IRIgJCAQQQhqrHwhJCAQQQNIDQAgKyAbICsgG0gbICsgEEEfSxshKwwBC0EAIRBBACElCwJAIA9BAEgNAEEAISwDQCASQgF8IRICQCARIA9rIi1BgIACTA0AICwhCQwCCwJAAkACQCAsRQ0AIA8gLGoiCSABTg0BIAAgCWotAAAgKSAsai0AAEcNAQsgACAPaiEOQQAhCiAMIQsCQANAIAshCCAKIglBCGoiCiANSg0BIAhBCGohCyAOIAlqKQAAIAwgCWopAABRDQALCwJAIAkgDU4NAANAIA4gCWotAAAgCC0AAEcNASAIQQFqIQggKCAJQQFqIglHDQALIA0hCQsgJCAJQQhqrHwhJCAJICxMDQAgCUEDSA0AAkAgIyAhSA0AAkBBACgCkI2AgAAiCA0AQcD+rYAAIQhBAEHA/q2AADYCkI2AgAALAkAgIUECdCIKQQAgCkEAShsiCkEQaiILIAhqIg4/AEEQdCIsTQ0AIA4gLGtB//8DakEQdkAAGkEAKAKQjYCAACEIC0EAIAhBD2pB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EHZAABpBACgCkI2AgAAhCAsgByAIQQ9qQXBxIgk2ArxEQQAhCkEAIAlBgCBqNgKQjYCAACAHQoCAgICAgAE3AsBEQYB3IQkDQCAHQbAyaiAKaiIIIAlBsJaAgABqKAIAtzkDACAIQQhqIAlBtJaAgABqKAIAtzkDACAIQRBqIAlBuJaAgABqKAIAtzkDACAIQRhqIAlBvJaAgABqKAIAtzkDACAKQSBqIQogCUEQaiIJDQALIAdCgICAgICAgIrAADcDqDIgB0KAgICAgICAisAANwOgMiAHQoCAgICAgICKwAA3A5gyIAdCgICAgICAgIrAADcDkDIgB0KAgICAgICAisAANwOIMiAHQoCAgICAgICKwAA3A4AyIAdCgICAgICAgIrAADcD+DEgB0KAgICAgICAisAANwPwMSAHQoCAgICAgICKwAA3A+gxIAdCgICAgICAgIrAADcD4DEgB0KAgICAgICAisAANwPYMSAHQoCAgICAgICKwAA3A9AxIAdCgICAgICAgIrAADcDyDEgB0KAgICAgICAisAANwPAMSAHQoCAgICAgICKwAA3A7gxIAdCgICAgICAgIrAADcDsDEgB0KAgICAgICAisAANwOoMSAHQoCAgICAgICKwAA3A6AxIAdCgICAgICAgIrAADcDmDEgB0KAgICAgICAisAANwOQMSAHQoCAgICAgICKwAA3A4gxIAdCgICAgICAgIrAADcDgDEgB0KAgICAgICAisAANwP4MCAHQoCAgICAgICKwAA3A/AwIAdCgICAgICAgIrAADcD6DAgB0KAgICAgICAisAANwPgMCAHQoCAgICAgICKwAA3A9gwIAdCgICAgICAgIrAADcD0DAgB0KAgICAgICAisAANwPIMCAHQoCAgICAgICKwAA3A8AwIAdCgICAgICAgIrAADcDuDAgB0KAgICAgICAisAANwOwMCAAIAdBgMUAakEAIAEgB0HgxABqIAdBsDJqIAdBsDBqIB0gGiAHQcjEAGogB0GwxABqEIWAgIAAGiAHIAcoAthEIg42AqgmIAdBADYCpCYgByAHQcjEAGo2AqAmIAdByMQAakEAIA4gB0GsJmogB0GsL2oQhoCAgAAhEUEAKAKwlYCAACELAkAgDkEBSA0AIAcoAtBEIQggBygCzEQhCiAHKALIRCEJIA4hDQNAAkAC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AgA2AgAgCUEQaiIJDQALIAsgDSgCjAk2AowJIAtBkAlqIA1BkAlqIigoAgA2AgAgC0GUCWogDUGUCWoiFygCADYCACALQZgJaiANQZgJaiIjKAIANgIAIAtBnAlqIA1BnAlqIi4oAgA2AgAgC0GgCWogDUGgCWoiKSgCADYCACALQaQJaiANQaQJaiIxKAIANgIAIAtBqAlqIA1BqAlqIi0oAgA2AgAgC0GsCWogDUGsCWoiHygCADYCACALQbAJaiANQbAJaiIhKAIANgIAIAtBtAlqIA1BtAlqIiAoAgA2AgAgC0G4CWogDUG4CWoiJSgCADYCACALQbwJaiANQbwJaiIiKAIANgIAIAtBwAlqIA1BwAlqIi8oAgA2AgAgC0HECWogDUHECWoiGCgCADYCACALQcgJaiANQcgJaiImKAIANgIAIAtBzAlqIA1BzAlqIicoAgA2AgAgC0HQCWogDUHQCWoiKigCADYCACALQdQJaiANQdQJaiIbKAIANgIAIAtB2AlqIA1B2AlqIhYoAgA2AgAgC0HcCWogDUHcCWoiMCgCADYCACALQeAJaiANQeAJaiIeKAIANgIAIAtB5AlqIA1B5AlqIgIoAgA2AgAgC0HoCWogDUHoCWoiAygCADYCACALQewJaiANQewJaiIaKAIANgIAIAtB8AlqIA1B8AlqIh0oAgA2AgAgC0H0CWogDUH0CWoiTigCADYCACALQfgJaiANQfgJaiJQKAIANgIAIAtB/AlqIA1B/AlqIlIoAgA2AgAgC0GACmogDUGACmoiVCgCADYCACALQYQKaiANQYQKaiJWKAIANgIAIA1BiApqIlgoAgAhCSALQQA2AowKIAtBiApqIAk2AgAgC0GMCWohDwJAIFwNAAJAIBQNAEEAKQOYjYCAACATVQ0BC0EAIQggBygC1EQhCUEAIV4CQCANKAIAIgpFDQAgCSAKQQJ0akF8aigCACFeCyANQYwJaiFgIAkgESgCAEECdGpBfGooAgAhYiArIQkDQCAHQZDHAGogCGoiCkEQaiAJKAIAIhG3RAAAAAAAAC5AIBEbOQMAIAogCUF4aigCACIRt0QAAAAAAAAuQCARGzkDACAKQQhqIAlBfGooAgAiCrdEAAAAAAAALkAgChs5AwAgCUEMaiEJIAhBGGoiCEGAEkcNAAsgByBgKAIAIgm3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aiIMRw0ACyAKKAIQIh5BAnQiBkUNACAKKAIIIQUgCSgCCCEeQQAhDANAIB4gDGoiDSAFIAxqIg4tAAA6AAAgDUEBaiAOQQFqLQAAOgAAIA1BAmogDkECai0AADoAACANQQNqIA5BA2otAAA6AAAgBiAMQQRqIgxHDQALIAooAhAiHkECdCIGRQ0AIAooAgwhBSAJKAIMIR5BACEMA0AgHiAMaiINIAUgDGoiDi0AADoAACANQQFqIA5BAWotAAA6AAAgDUECaiAOQQJqLQAAOgAAIA1BA2ogDkEDai0AADoAACAGIAxBBGoiDEcNAAsgCigCECEeCyAJIB42AhBBgG4hDANAIAtBgM4AaiAMaiINQYASaiALQYAgaiAMaiIOQYASaisDADkDACANQYgSaiAOQYgSaisDADkDACANQZASaiAOQZASaisDADkDACANQZgSaiAOQZgSaisDADkDACAMQSBqIgwNAAtBACEYIAsrA/gfITAgCysD8B8hMSALKwPoHyEyIAsrA+AfITMgCysD2B8hNCALKwPQHyE1IAsrA8gfITYgCysDwB8hNyALKwO4HyE4IAsrA7AfITkgCysDqB8hOiALKwOgHyE7IAsrA5gfITwgCysDkB8hPSALKwOIHyE+IAsrA4AfIT8gCysD+B4hQCALKwPwHiFBIAsrA+geIUIgCysD4B4hQyALKwPYHiFEIAsrA9AeIUUgCysDyB4hRiALKwPAHiFHIAsrA7geIUggCysDsB4hSSALKwOoHiFKIAsrA6AeIUsgCysDmB4hTCALKwOQHiFNIAsrA4geIU4gCysDgB4hTyAjIQ8LIAcgHyAVGyEHQYBuIQwDQCALQYACaiAMaiINQYASaiALQYAgaiAMaiIOQYASaisDADkDACANQYgSaiAOQYgSaisDADkDACANQZASaiAOQZASaisDADkDACANQZgSaiAOQZgSaisDADkDACAMQSBqIgwNAAsgCyALKwOAHjkDACALIAsrA4geOQMIIAsgCysDkB45AxAgCyALKwOYHjkDGCALIAsrA6AeOQMgIAsgCysDqB45AyggCyALKwOwHjkDMCALIAsrA7geOQM4IAsgCysDwB4iHTkDQCALIAsrA8geIlA5A0ggCyALKwPQHiJROQNQIAsgCysD2B4iUjkDWCALIAsrA+AeIlM5A2AgCyAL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aiALQYAgaiAMaiIOQYASaisDADkDACANQYgSaiAOQYgSaisDADkDACANQZASaiAOQZASaisDADkDACANQZgSaiAOQZgSaisDADkDACAMQSBqIgwNAAsgCysDuB4hbiALKwOwHiFtIAsrA6geIWwgCysDoB4hayALKwOYHiFqIAsrA5AeIWkgCysDiB4haCALKwOAHiFnIAtBgAJqQaACIAtBgOIAahCLgICAACALQSAgC0GA4ABqEIuAgIAAQQEhFyAVQQdJIBggIyAPTmoiGEEDSHJBAUcNASBmIW8gZSFwIGQhcSBjIXIgYiFzIGEhdCBgIXUgXyF2IF4hdyBdIXggXCF5IFsheiBaIXsgWSF8IFghfSBXIX4gViF/IFUhgAEgVCGBASBTIYIBIFIhgwEgUSGEASBQIYUBIB0hhgEgIyEUIBVBAWoiFSAHSA0ACwsgC0GA9ABqJICAgIAAIA8LuAIBBX8jgICAgABBgBRrIgUkgICAgABBAEEAKQOYjYCAACACIAFrIgasQgN+fDcDmI2AgAAgACABIAIgBUGAAmogBRCKgICAACAFQYACaiAFIAMgBBCIgICAACADIAQQiYCAgAAhByADKAKACCEIAkAgAiABTA0AIAFBAnQhASAAKAIAIQkDQAJAAkAgCSABaigCACICQQBIDQAgAyACQQJ0aigCACECDAELIAAoAgQgAWooAgBBAnQiAkHQnoCAAGooAgAgAyACQcCWgIAAaigCAEECdGooAgBqIAQgACgCCCABaigCAEECdCICQfCugIAAaigCAEECdGooAgBqIAJBgK+IgABqKAIAaiECCyABQQRqIQEgAiAIaiEIIAZBf2oiBg0ACwsgBUGAFGokgICAgAAgCCAHagvjVAETfyOAgICAAEHA0gBrIgMkgICAgAACQCACQQFIDQAgAUEcaiEEIAJBf2ohBSADQcDIAGpBEGohBiABIQdBACEIA0AgASAIQZAKbGoiCSgCACEKIAAgCCAFRkEBEIyAgIAAAkACQAJAIAkoAowKRQ0AIABBAUECEIyAgIAAQbCNgIAAQaACIANBwDRqEI2AgIAAQaCvmIAAQSAgA0HAIGoQjYCAgAAgCSgCBCILIAkoAghODQEgCUEIaiEMA0ACQAJAIAooAgAgC0ECdCINaigCACIOQQBIDQACQAJAIA5BAnQiDUGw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aigCADYCACANQQRqIQ0gDkF/aiIODQALCyADQcDIAGogCyAMaiADQcA0aiADQcAgaiADQcAMahCOgICAACEUIANBoAtqQQBBmAEQg4CAgAAaAkAgFEEBSCIVDQAgFEEDcSEOQQAhEAJAIBRBBEkNACAUQfz///8HcSEPQQAhECADQcA0aiENA0AgA0GgC2ogDSgCAEEDdGoiESARKwMARAAAAAAAAPA/oDkDACADQaALaiANQQRqKAIAQQN0aiIRIBErAwBEAAAAAAAA8D+gOQMAIANBoAtqIA1BCGooAgBBA3RqIhEgESsDAEQAAAAAAADwP6A5AwAgA0GgC2ogDUEMaigCAEEDdGoiESARKwMARAAAAAAAAPA/oDkDACANQRBqIQ0gDyAQQQRqIhBHDQALCyAORQ0AIANBwDRqIBBBAnRqIQ0DQCADQaALaiANKAIAQQN0aiIQIBArAwBEAAAAAAAA8D+gOQMAIA1BBGohDSAOQX9qIg4NAAsLQRMhDCADQaALakETQQcgA0HQCmoQj4CAgAACQCADKAKMCw0AQRIhDCADKALUCg0AQREhDCADKAKICw0AQRAhDCADKALYCg0AQQ8hDCADKAKECw0AQQ4hDCADKALcCg0AQQ0hDCADKAKACw0AQQwhDCADKALgCg0AQQshDCADKAL8Cg0AQQohDCADKALkCg0AQQkhDCADKAL4Cg0AQQghDCADKALoCg0AQQchDCADKAL0Cg0AQQYhDCADKALsCg0AQQVBBCADKALwChshDAsgACAMQXxqQQQQjICAgAAgACgCDCEQIAAoAhAhDkEAIQsDQCAAIA5BA2oiDTYCECAAIBAgA0HQCmogC0ECdEHAjICAAGooAgBBAnRqKAIAIA50ciIQNgIMAkACQCAOQQVODQAgDSEODAELA0ACQAJAIAAoAggiDiAAKAIEIg1PDQAgACgCACEPIA4hDQwBCyANQQF0IQ0CQEEAKAKQjYCAACIQDQBBwP6tgAAhEEEAQcD+rYAANgKQjYCAAAsCQCANQQAgDUEAShsiESAQakEQaiINPwBBEHQiD00NACANIA9rQf//A2pBEHZAABogACgCCCEOQQAoApCNgIAAIRALQQAhDUEAIBBBD2pBcHEiDyARajYCkI2AgAACQCAORQ0AIAAoAgAhEiAOQQNxIRFBACENAkAgDkEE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DQAgAygCVA0AIAMoAlgNACADKAJcDQAgAygCYA0AIAMoAmQNACADKAJoDQAgAygCbA0AIAMoAnANACADKAJ0DQAgAygCeA0AIAMoAnwNACADQQE2AgALC4gQAQl/I4CAgIAAQfDHAGsiAiSAgICAAEGgAiEDAkAgAEH8CGooAgANAEGfAiEDIABB+AhqKAIADQBBngIhAyAAQfQIaigCAA0AQZ0CIQMgAEHwCGooAgANAEGcAiEDIABB7AhqKAIADQBBmwIhAyAAQegIaigCAA0AQZoCIQMgAEHkCGooAgANAEGZAiEDIABB4AhqKAIADQBBmAIhAyAAQdwIaigCAA0AQZcCIQMgAEHYCGooAgANAEGWAiEDIABB1AhqKAIADQBBlQIhAyAAQdAIaigCAA0AQZQCIQMgAEHMCGooAgANAEGTAiEDIABByAhqKAIADQBBkgIhAyAAQcQIaigCAA0AQZECIQMgAEHACGooAgANAEGQAiEDIABBvAhqKAIADQBBjwIhAyAAQbgIaigCAA0AQY4CIQMgAEG0CGooAgANAEGNAiEDIABBsAhqKAIADQBBjAIhAyAAQawIaigCAA0AQYsCIQMgAEGoCGooAgANAEGKAiEDIABBpAhqKAIADQBBiQIhAyAAQaAIaigCAA0AQYgCIQMgAEGcCGooAgANAEGHAiEDIABBmAhqKAIADQBBhgIhAyAAQZQIaigCAA0AQYUCIQMgAEGQCGooAgANAEGEAiEDIABBjAhqKAIADQBBgwIhAyAAQYgIaigCAA0AQYICQYECIABBhAhqKAIAGyEDC0EgIQQCQCABQfwAaigCAA0AQR8hBCABQfgAaigCAA0AQR4hBCABQfQAaigCAA0AQR0hBCABQfAAaigCAA0AQRwhBCABQewAaigCAA0AQRshBCABQegAaigCAA0AQRohBCABQeQAaigCAA0AQRkhBCABQeAAaigCAA0AQRghBCABQdwAaigCAA0AQRchBCABQdgAaigCAA0AQRYhBCABQdQAaigCAA0AQRUhBCABQdAAaigCAA0AQRQhBCABQcwAaigCAA0AQRMhBCABQcgAaigCAA0AQRIhBCABQcQAaigCAA0AQREhBCABQcAAaigCAA0AQRAhBCABQTxqKAIADQBBDyEEIAFBOGooAgANAEEOIQQgAUE0aigCAA0AQQ0hBCABQTBqKAIADQBBDCEEIAFBLGooAgANAEELIQQgAUEoaigCAA0AQQohBCABQSRqKAIADQBBCSEEIAFBIGooAgANAEEIIQQgAUEcaigCAA0AQQchBCABQRhqKAIADQBBBiEEIAFBFGooAgANAEEFIQQgAUEQaigCAA0AQQQhBCABQQxqKAIADQBBAyEEIAFBCGooAgANAEECQQEgAUEEaigCABshBAsgA0EDcSEFIANBAnRB8A9xIQZBACEHA0AgAkHwPWogB2oiCCAAIAdqIgkpAgA3AwAgCEEIaiAJQQhqKQIANwMAIAYgB0EQaiIHRw0ACwJAIAVFDQAgACAHaiEIIAJB8D1qIAdqIQcDQCAHIAgoAgA2AgAgCEEEaiEIIAdBBGohByAFQX9qIgUNAAsLIARBA3EhCUEAIQgCQCAEQQRJDQAgBEECdEHwAXEhBiACQfA9aiADQQJ0aiEKQQAhB0EAIQgDQCAKIAdqIgUgASAHaiIAKQIANwIAIAVBCGogAEEIaikCADcCACAIQQRqIQggBiAHQRBqIgdHDQALCwJAIAlFDQAgASAIQQJ0aiEHIAJB8D1qIAMgCGpBAnRqIQgDQCAIIAcoAgA2AgAgB0EEaiEHIAhBBGohCCAJQX9qIgkNAAsLIAJB8D1qIAQgA2ogAkHwKWogAkHwFWogAkHwAWoQjoCAgAAhBkEAIQkgAkHQAGpBAEGYARCDgICAABoCQCAGQQFIDQAgBkEDcSEIAkAgBkEESQ0AIAZB/P///wdxIQBBACEJIAJB8ClqIQcDQCACQdAAaiAHKAIAQQN0aiIFIAUrAwBEAAAAAAAA8D+gOQMAIAJB0ABqIAdBBGooAgBBA3RqIgUgBSsDAEQAAAAAAADwP6A5AwAgAkHQAGogB0EIaigCAEEDdGoiBSAFKwMARAAAAAAAAPA/oDkDACACQdAAaiAHQQxqKAIAQQN0aiIFIAUrAwBEAAAAAAAA8D+gOQMAIAdBEGohByAAIAlBBGoiCUcNAAsLIAhFDQAgAkHwKWogCUECdGohBwNAIAJB0ABqIAcoAgBBA3RqIgkgCSsDAEQAAAAAAADwP6A5AwAgB0EEaiEHIAhBf2oiCA0ACwsgAkHQAGpBE0EHIAIQj4CAgABBygAhCQJAIAIoAjwNAEHHACEJIAIoAgQNAEHEACEJIAIoAjgNAEHBACEJIAIoAggNAEE+IQkgAigCNA0AQTshCSACKAIMDQBBOCEJIAIoAjANAEE1IQkgAigCEA0AQTIhCSACKAIsDQBBLyEJIAIoAhQNAEEsIQkgAigCKA0AQSkhCSACKAIYDQBBJiEJIAIoAiQNAEEjIQkgAigCHA0AQSBBHSACKAIgGyEJCwJAIAZBAUgNACAGQQFxIQECQAJAIAZBAUcNAEEAIQUMAQsgBkH+////B3EhAEEAIQUgAkHwKWohByACQfABaiEIA0AgAiAHQQRqKAIAQQJ0aigCACACIAcoAgBBAnRqKAIAIAlqIAgoAgBqaiAIQQRqKAIAaiEJIAhBCGohCCAHQQhqIQcgACAFQQJqIgVHDQALCyABRQ0AIAIgAkHwKWogBUECdCIHaigCAEECdGooAgAgCWogAkHwAWogB2ooAgBqIQkLIAJB8McAaiSAgICAACAJC70EAQJ/QYBuIQUDQCADIAVqIgZBwBJqQgA3AwAgBkG4EmpCADcDACAGQbASakIANwMAIAZBqBJqQgA3AwAgBkGgEmpCADcDACAGQZgSakIANwMAIAZBkBJqQgA3AwAgBkGIEmpCADcDACAGQYASakIANwMAIAVByABqIgUNAAsgBEIANwP4ASAEQgA3A/ABIARCADcD6AEgBEIANwPgASAEQgA3A9gBIARCADcD0AEgBEIANwPIASAEQgA3A8ABIARCADcDuAEgBEIANwOwASAEQgA3A6gBIARCADcDoAEgBEIANwOYASAEQgA3A5ABIARCADcDiAEgBEIANwOAASAEQgA3A3ggBEIANwNwIARCADcDaCAEQgA3A2AgBEIANwNYIARCADcDUCAEQgA3A0ggBEIANwNAIARCADcDOCAEQgA3AzAgBEIANwMoIARCADcDICAEQgA3AxggBEIANwMQIARCADcDCCAEQgA3AwACQCACIAFMDQAgAiABayECIAFBAnQhBiAAKAIAIQEDQAJAAkAgASAGaigCACIFQQBIDQAgAyAFQQN0aiEFDAELIAMgACgCBCAGaigCAEECdEHAloCAAGooAgBBA3RqIgUgBSsDAEQAAAAAAADwP6A5AwAgBCAAKAIIIAZqKAIAQQJ0QfCugIAAaigCAEEDdGohBQsgBSAFKwMARAAAAAAAAPA/oDkDACAGQQRqIQYgAkF/aiICDQALCyAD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';
let wasmExports = null;
try {
  const bytes = Buffer.from(WASM_B64, 'base64');
  const mod = new WebAssembly.Module(bytes);
  const inst = new WebAssembly.Instance(mod, {});
  wasmExports = inst.exports;
} catch { wasmExports = null; }
let lastWasmWork = 0;
function deflateWasm(data, rowStride, reduced, workCapM) {
  if (wasmExports === null) return null;
  try {
    const { memory, deflate_optimal, wasm_alloc, wasm_reset, wasm_work } = wasmExports;
    wasm_reset();
    const inPtr = wasm_alloc(data.length);
    new Uint8Array(memory.buffer, inPtr, data.length).set(data);
    const outCap = data.length + 65536;
    const outPtr = wasm_alloc(outCap);
    const len = deflate_optimal(inPtr, data.length, rowStride, reduced ? 1 : 0, outPtr, outCap, workCapM | 0);
    if (len < 0) return null;
    lastWasmWork = typeof wasm_work === 'function' ? wasm_work() : 0;
    return new Uint8Array(memory.buffer, outPtr, len).slice();
  } catch { return null; }
}

// Warm the JIT up on a synthetic buffer so the first real instance does not pay tier-up costs.
if (wasmExports !== null) {
  try {
    const warm = new Uint8Array(1 << 17);
    for (let i = 0; i < warm.length; i++) warm[i] = (i >> 3) & 0xff;
    deflateWasm(warm, 3841, false, 0);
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
  const maxChain = opts.maxChain, goodLen = 32, goodChain = 320, seedSkipLen = 9999;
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
  const maxChain = reduced ? 96 : small ? 1024 : 768;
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
// Deterministic work budget: the WASM deflate counts work units (hash-chain steps + DP
// evaluations, a pure function of the input bytes) and stops its statistical iteration when
// the per-instance cap is spent, so total CPU is bounded without reading any clock. Instances
// run smallest-first (highest score leverage per work unit); each cap is the remaining budget
// clamped to [450, 1250] units per data byte. On the practice set the caps never bind; they
// exist so a denser final set degrades gracefully instead of timing out (timeout scores 0).
const TOTAL_WORK_BUDGET = 12000000000;
let workUsed = 0;
const ids = readdirSync(INPUT_DIR).sort().filter((id) => {
  try { return statSync(join(INPUT_DIR, id)).isDirectory(); } catch { return false; }
});
// Screen every instance first, then deflate smallest datasets first: small instances have the
// highest score leverage per work unit, so if the work budget ever binds, the shedding lands
// on the large instances (which lose the least score per unit shed).
const screened = [];
for (const id of ids) {
  const inputBytes = new Uint8Array(readFileSync(join(INPUT_DIR, id, 'image.png')));
  const { width, height, rgba } = decodePng(inputBytes);
  screened.push({ id, width, height, inputLength: inputBytes.length, winner: screenWinner(rgba, width, height) });
}
screened.sort((a, b) => {
  const d = a.winner.data.length - b.winner.data.length;
  return d !== 0 ? d : a.id < b.id ? -1 : 1;
});
for (const { id, width, height, inputLength, winner } of screened) {
  const n = winner.data.length;
  const capUnits = Math.max(n * 500, Math.min(n * 1600, TOTAL_WORK_BUDGET - workUsed));
  const workCapM = Math.ceil(capUnits / 1000000);
  const rowStride = width * winner.form.bpp + 1;
  const wasmStream = deflateWasm(winner.data, rowStride, false, workCapM);
  if (wasmStream !== null) workUsed += lastWasmWork;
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
