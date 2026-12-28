// The "Sing" tab of the website: guess the ragam of what you sing, all inside the browser.
//
// The same steps the training songs went through (game/own.py), in the same order,
// with the same numbers. Each function names the Python it copies, so a change
// there should be made here too.
//   1. the melody, with Essentia's Melodia (the same C++ code as the Python, built for browsers)
//   2. Sa, with Essentia's TonicIndianArtMusic, which hears the tanpura, and from the voice
//      alone for when there is none (core/tonic.py best_sa, core/voice_sa.py), then nudged
//   3. notes (core/notes.py)
//   4. snippets and movement pictures, every 30 seconds (game/features.py, game/movement.py)
//   5. the two trained opinions, averaged (game/train.py, game/identify.py)
//
// It runs in a worker, so the page doesn't freeze. Pieces of the recording arrive
// while you sing, and step 1 is done on each straight away.
//
// One step the training songs didn't have, from the notebook (core/pitch.py): parts
// 20 dB quieter than the loud parts are not singing. A microphone's hiss would
// otherwise be read as a melody.

var exports = {};      // Essentia's browser build expects a module system; this is enough
try {          // the website's own copy, saved with the rest for offline (game/essentia)
  importScripts("essentia/essentia-wasm.umd.js", "essentia/essentia.js-core.umd.js");
} catch (e) {   // the local game doesn't serve that folder
  importScripts("https://cdn.jsdelivr.net/npm/essentia.js@0.1.3/dist/essentia-wasm.umd.js",
                "https://cdn.jsdelivr.net/npm/essentia.js@0.1.3/dist/essentia.js-core.umd.js");
}

const RATE = 44100, HOP = 441;            // a reading every 10 ms, as in game/own.py
const STEP = 0.01;
const CONTEXT = 2;                        // seconds of the piece before, done again so the joins are clean
const SWARAS = ["S", "R1", "R2", "G2", "G3", "M1", "M2", "P", "D1", "D2", "N2", "N3"];

let essentia = null, model = null;
const QUIET = -20;                        // dB below the loud parts: not singing (core/pitch.py)
let mix = [], total = 0, done = 0, hz = new Float32Array(0), level = new Float32Array(0), sa = null, choices = [];

// ---- Python's habits, so the numbers come out the same ----
const pyMod = (a, n) => ((a % n) + n) % n;                 // Python's %, never negative
function roundHalfEven(x) {                                  // Python's round()
  const r = Math.round(x);
  return Math.abs(x % 1) === 0.5 ? 2 * Math.round(x / 2) : r;
}
function median(values) {
  const s = Float64Array.from(values).sort();
  return s[(s.length - 1) >> 1] * 0.5 + s[s.length >> 1] * 0.5;
}

// ---- 1. The melody ----
function melody(samples) {
  // es.PredominantPitchMelodia(sampleRate=44100, hopSize=441)(es.EqualLoudness()(audio))
  const frames = Math.floor(samples.length / HOP), fitted = new Float32Array(frames);
  if (!samples.some(v => v !== 0)) return fitted;     // silence: no melody (the browser build throws on it)
  const input = essentia.arrayToVector(samples), loud = essentia.EqualLoudness(input, RATE);
  let out;
  try {
    out = essentia.PredominantPitchMelodia(loud.signal, 10, 3, 2048, false, 0.8, HOP, 1, 40, 20000, 100, 80, 20,
                                           0.9, 0.9, 27.5625, 55, RATE, 100, false, 0.2);
  } catch (e) {        // nothing it can follow, as in near silence
    input.delete(); loud.signal.delete();
    return fitted;
  }
  const pitch = essentia.vectorToArray(out.pitch);
  input.delete(); loud.signal.delete(); out.pitch.delete(); out.pitchConfidence.delete();
  fitted.set(pitch.subarray(0, frames));                     // a frame or two extra or short, so line them up
  return fitted;
}

function loudness(samples) {
  // core/pitch.py: loudness in dB of each 10 ms
  const frames = Math.floor(samples.length / HOP), out = new Float32Array(frames);
  for (let f = 0; f < frames; f++) {
    let power = 0;
    for (let i = f * HOP; i < (f + 1) * HOP; i++) power += samples[i] * samples[i];
    out[f] = 10 * Math.log10(power / HOP + 1e-12);
  }
  return out;
}

function percentile(values, p) {     // numpy's, with straight lines between the sorted values
  const s = Float64Array.from(values).sort(), at = (s.length - 1) * p / 100, k = Math.floor(at);
  return k + 1 < s.length ? s[k] + (s[k + 1] - s[k]) * (at - k) : s[k];
}

function sung() {
  // the melody with the quiet bits taken out, as core/pitch.py does: 20 dB below the loud parts is not singing
  if (!level.length) return hz;
  const loud = percentile(level, 95) + QUIET;
  return hz.map((v, i) => level[i] < loud ? 0 : v);
}

function all() {
  const joined = new Float32Array(total);
  let at = 0;
  for (const m of mix) { joined.set(m, at); at += m.length; }
  return joined;
}

function catchUp() {
  const audio = all();
  if (audio.length <= done) return;
  const begin = Math.max(0, done - CONTEXT * RATE);
  const keep = Math.round(done / HOP), skip = Math.round((done - begin) / HOP);
  const add = (old, found) => {
    const joined = new Float32Array(keep + Math.max(0, found.length - skip));
    joined.set(old.subarray(0, keep)); joined.set(found.subarray(skip), keep);
    return joined;
  };
  const piece = audio.subarray(begin);
  hz = add(hz, melody(piece)); level = add(level, loudness(piece));
  done = audio.length; sa = null;
}

// ---- 2. Sa (core/tonic.py) ----
function toCents(values, tonic) {
  const cents = new Float64Array(values.length);
  for (let i = 0; i < values.length; i++) cents[i] = values[i] > 0 ? 1200 * Math.log2(values[i] / tonic) : NaN;
  return cents;
}
function timeOnSaAndPa(cents, shift) {
  let n = 0;
  for (const c of cents) {
    if (isNaN(c)) continue;
    for (const swara of [0, 702]) if (Math.abs(pyMod(c - shift - swara + 600, 1200) - 600) < 15) n++;
  }
  return n;
}
function fineTune(values, tonic, furthest = 40) {
  const cents = toCents(values, tonic).filter(c => !isNaN(c));
  if (!cents.length) return tonic;
  let best = -1, ties = [];
  for (let s = -furthest; s <= furthest; s++) {
    const score = timeOnSaAndPa(cents, s);
    if (score > best) { best = score; ties = [s]; } else if (score === best) ties.push(s);
  }
  return tonic * 2 ** (median(ties) / 1200);
}
// ---- 2b. Sa from the voice alone (core/voice_sa.py; its weights come with the model) ----
const REF = 55, LOWEST = 90, HIGHEST = 400, SA_STEP = 10, HELD_FOR = 5, HELD_WITHIN = 30, FEWEST_HELD = 100;
const DRONE = -21, TRUST_WITH_DRONE = 6, TRUST_WITHOUT = 2;
function absolute(values) {
  const cents = new Float64Array(values.length);
  for (let i = 0; i < values.length; i++) cents[i] = values[i] > 0 ? 1200 * Math.log2(values[i] / REF) : NaN;
  return cents;
}
function held(cents) {
  // frames where the pitch stays within HELD_WITHIN cents for HELD_FOR frames either side
  const out = [];
  for (let i = 0; i < cents.length; i++) {
    if (isNaN(cents[i])) continue;
    let still = true;
    for (let lag = 1; lag <= HELD_FOR && still; lag++)
      for (const j of [i + lag, i - lag])
        if (!(j >= 0 && j < cents.length && Math.abs(cents[j] - cents[i]) < HELD_WITHIN)) { still = false; break; }
    if (still) out.push(cents[i]);
  }
  return out;
}
function possibleSas() {
  const low = 1200 * Math.log2(LOWEST / REF), high = 1200 * Math.log2(HIGHEST / REF), start = Math.ceil(low / SA_STEP) * SA_STEP;
  return Array.from({length: Math.ceil((high - start) / SA_STEP)}, (_, i) => start + i * SA_STEP);
}
const BELL = Array.from({length: 11}, (_, k) => Math.exp(-0.5 * ((k - 5) / 2) ** 2));
function octavePicture(stillCents, sa) {
  const counts = new Array(120).fill(0);
  for (const c of stillCents) counts[Math.min(119, Math.floor(pyMod(c - sa, 1200) / SA_STEP))]++;
  const blurred = counts.map((_, i) => { let v = 0; for (let k = 0; k < 11; k++) v += counts[pyMod(i + k - 5, 120)] * BELL[k]; return v; });
  const sum = blurred.reduce((a, b) => a + b, 0) + 1e-9;
  return blurred.map(v => v / sum);
}
function voiceScores(values) {
  // voice_sa.scores: [possible Sa's in Hz, how much each looks like Sa], or null with too little held singing
  const cents = absolute(values), still = held(cents), sungCents = [...cents].filter(c => !isNaN(c));
  if (still.length < FEWEST_HELD) return null;
  const ranks = [5, 25, 50, 75, 95].map(p => percentile(sungCents, p)), middle = median(sungCents);
  const sas = possibleSas(), w = model.sa.w;
  const score = sas.map(sa => {
    const steps = octavePicture(still, sa), spread = ranks.map(r => (r - sa) / 1200);
    const height = sa / 1200 - 2, voice = middle / 1200 - 2;
    const picture = [...steps, ...steps.map(Math.sqrt), ...spread, ...spread.map(x => x * x), height, height * height, voice, height * voice];
    return picture.reduce((total, x, k) => total + x * w[k], model.sa.b);
  });
  return [sas.map(sa => REF * 2 ** (sa / 1200)), score];
}
const sameNote = (a, b) => Math.abs(pyMod(1200 * Math.log2(a / b) + 600, 1200) - 600) < 50;
function voiceTop([sas, score], count = 3) {
  const picks = [];
  for (const i of score.map((v, i) => [v, i]).sort((a, b) => b[0] - a[0]).map(p => p[1])) {
    if (!picks.some(p => Math.abs(pyMod(1200 * Math.log2(sas[i] / p) + 600, 1200) - 600) < 100)) picks.push(sas[i]);
    if (picks.length === count) break;
  }
  return picks;
}
function droneHeard(audio, values) {
  // voice_sa.drone_heard: are the gaps between phrases loud (a tanpura) or nearly silent?
  const frames = Math.min(values.length, Math.floor(audio.length / HOP));
  const gaps = [], singing = [];
  for (let f = 0; f < frames; f++) {
    let power = 0;
    for (let i = f * HOP; i < (f + 1) * HOP; i++) power += audio[i] * audio[i];
    (values[f] > 0 ? singing : gaps).push(20 * Math.log10(Math.sqrt(power / HOP) + 1e-9));
  }
  if (singing.length < 100 || gaps.length < 50) return true;
  return median(gaps) - median(singing) > DRONE;
}
function choose([sas, score], heard, drone) {
  // heard: Essentia's guess
  if (!heard) return sas[score.indexOf(Math.max(...score))];
  const bonus = drone ? TRUST_WITH_DRONE : TRUST_WITHOUT, near = sas.map(s => sameNote(s, heard));
  let best = 0;
  for (let i = 1; i < sas.length; i++) if (score[i] + bonus * near[i] > score[best] + bonus * near[best]) best = i;
  return near[best] ? heard : sas[best];
}

function findSa(audio, hz, raw) {
  // estimate_tonic: listen at a few spots in a long recording, one for a short one, then best_sa
  const EXCERPT = 180, SPOTS = 5, seconds = audio.length / RATE;
  const count = seconds > SPOTS * EXCERPT ? SPOTS : Math.max(1, Math.floor(seconds / EXCERPT));
  const guesses = [];
  for (let k = 0; k < count; k++) {
    const start = count === 1 ? 0 : k * Math.max(0, seconds - EXCERPT) / (count - 1);
    const input = essentia.arrayToVector(audio.subarray(Math.floor(start * RATE), Math.floor((start + EXCERPT) * RATE)));
    try { guesses.push(essentia.TonicIndianArtMusic(input, 10, 2048, 0.85, 512, 1, 40, 375, 100, 20, 5, 55, RATE).tonic); }
    catch (e) { /* too little sound */ }
    input.delete();
  }
  const SA_RANGE = [90, 400];     // Hz. Outside this it heard something other than a singer and tanpura
  // best_sa: Essentia's guesses voted on (most_agreed), then weighed against the voice model
  const heard = guesses.length ? mostAgreed(guesses, hz) : null, found = voiceScores(hz);
  const tonic = found ? fineTune(hz, choose(found, heard, droneHeard(audio, raw))) : heard ? fineTune(hz, heard) : null;
  return tonic && tonic > SA_RANGE[0] && tonic < SA_RANGE[1] ? tonic : null;
}
function mostAgreed(guesses, hz) {
  // most_agreed: the guess most others agree with (within 50 cents); a tie goes to the one the voice rests on more
  const votes = guesses.map(a => guesses.filter(b => Math.abs(1200 * Math.log2(a / b)) < 50).length);
  const most = Math.max(...votes);
  const tied = [...new Set(guesses.filter((_, i) => votes[i] === most)
    .map(a => median(guesses.filter(b => Math.abs(1200 * Math.log2(a / b)) < 50))))].sort((a, b) => a - b);
  const rests = t => timeOnSaAndPa(toCents(hz, fineTune(hz, t)).filter(c => !isNaN(c)), 0);
  let pick = tied[0];
  for (const t of tied) if (rests(t) > rests(pick)) pick = t;
  return pick;
}
function saChoices(values, found, count = 3) {
  // tonic.choices: the Sa found, then the voice model's next best, then the notes the voice rests on most
  const folded = [...toCents(values, found)].filter(c => !isNaN(c)).map(c => pyMod(c, 1200));
  if (!folded.length) return [found];
  const options = [found];
  const offer = here => {
    if (options.length < count && options.every(o => { const d = Math.abs(1200 * Math.log2(here / o)) % 1200; return d > 150 && d < 1050; }))
      options.push(fineTune(values, here));
  };
  const voice = voiceScores(values);
  for (const here of voice ? voiceTop(voice, count) : []) offer(here);
  const counts = new Array(120).fill(0);
  for (const c of folded) counts[Math.min(119, Math.floor(c / 10))]++;
  const near = counts.map((_, i) => { let n = 0; for (let d = -5; d <= 5; d++) n += counts[pyMod(i + d, 120)]; return n; });
  const order = near.map((n, i) => [n, i]).sort((a, b) => b[0] - a[0] || b[1] - a[1]).map(p => p[1]);
  for (const i of order) {
    let here = found * 2 ** (i * 10 / 1200);
    if (i * 10 > 600) here /= 2;
    offer(here);
    if (options.length === count) break;
  }
  return options;
}

// ---- 3. Notes (core/notes.py, find_notes) ----
const SMOOTH = 0.15, SHORTEST = 0.10, STICKY = 15, SMALL_GAP = 0.10;
function stretches(flags) {
  const out = [];
  for (let a = 0; a < flags.length;) {
    let b = a + 1;
    while (b < flags.length && flags[b] === flags[a]) b++;
    out.push([flags[a], a, b]); a = b;
  }
  return out;
}
function snap(cents) {
  const result = new Int32Array(cents.length);
  let current = null;
  for (let i = 0; i < cents.length; i++) {
    if (current === null || Math.abs(cents[i] - 100 * current) > 50 + STICKY) current = roundHalfEven(cents[i] / 100);
    result[i] = current;
  }
  return result;
}
function absorbShort(notes, shortest) {
  notes = notes.map(n => n.slice());
  const length = k => notes[k][2] - notes[k][1];
  while (notes.length > 1) {
    let i = 0;
    for (let k = 1; k < notes.length; k++) if (length(k) < length(i)) i = k;
    if (length(i) >= shortest) break;
    const sides = [i - 1, i + 1].filter(k => k >= 0 && k < notes.length);
    let keep = sides[0];
    for (const k of sides) if (length(k) > length(keep)) keep = k;
    notes[keep][1] = Math.min(notes[keep][1], notes[i][1]);
    notes[keep][2] = Math.max(notes[keep][2], notes[i][2]);
    notes.splice(i, 1);
    for (let k = notes.length - 1; k > 0; k--)
      if (notes[k][0] === notes[k - 1][0]) { notes[k - 1][2] = notes[k][2]; notes.splice(k, 1); }
  }
  return notes;
}
function findNotes(input) {
  const cents = Float64Array.from(input);
  for (const [silent, a, b] of stretches(Array.from(cents, isNaN)))
    if (silent && a > 0 && b < cents.length && (b - a) * STEP <= SMALL_GAP)
      for (let k = a; k < b; k++) cents[k] = cents[a - 1] + (cents[b] - cents[a - 1]) * (k - a + 1) / (b - a + 1);
  const window = Math.max(1, roundHalfEven(SMOOTH / STEP)) | 1, half = window >> 1;
  const found = [];
  for (const [silent, a, b] of stretches(Array.from(cents, isNaN))) {
    if (silent || (b - a) * STEP < SHORTEST) continue;
    const part = cents.subarray(a, b), smooth = new Float64Array(part.length);
    for (let i = 0; i < part.length; i++) {      // scipy's median_filter, mode="nearest"
      const w = [];
      for (let d = -half; d <= half; d++) w.push(part[Math.min(part.length - 1, Math.max(0, i + d))]);
      smooth[i] = median(w);
    }
    const runs = stretches(Array.from(snap(smooth)));
    for (const [semitone, start, end] of absorbShort(runs, SHORTEST / STEP))
      found.push([semitone, Math.round((a + start) * STEP * 100) / 100, Math.round((a + end) * STEP * 100) / 100]);
  }
  return found;
}

// ---- 4. What the classifier looks at (game/features.py, game/movement.py) ----
function snippets(notes) {
  // Plain snippets up to 4 notes, then again up to 3 with resting notes (held 0.5 s or longer) marked "G3_".
  const counts = new Map(), phrases = [], marked = [];
  let lastEnd = null;
  for (const [semitone, start, end] of notes) {
    if (lastEnd === null || start - lastEnd > 0.5) { phrases.push([]); marked.push([]); }
    const swara = SWARAS[pyMod(semitone, 12)];
    phrases[phrases.length - 1].push(swara);
    marked[marked.length - 1].push(end - start >= 0.5 ? swara + "_" : swara);
    lastEnd = end;
  }
  const count = (groups, longest, prefix) => {
    for (const p of groups)
      for (let size = 1; size <= longest; size++)
        for (let i = 0; i + size <= p.length; i++) {
          const s = prefix + p.slice(i, i + size).join(" ");
          counts.set(s, (counts.get(s) || 0) + 1);
        }
  };
  count(phrases, 4, "");
  count(marked, 3, "h ");
  return counts;
}
function clips(notes) {
  const groups = new Map();
  for (const n of notes) {
    const k = Math.floor(n[1] / 30);
    if (!groups.has(k)) groups.set(k, []);
    groups.get(k).push(n);
  }
  return [...groups.entries()].sort((a, b) => a[0] - b[0]).filter(([, g]) => g.length >= 20).map(([k, g]) => [k * 30, g]);
}
function pictures(cents) {
  return [10, 30].map(shift => {
    const counts = new Float64Array(576);
    const square = c => pyMod(Math.floor((c + 25) / 50), 24);
    for (let i = 0; i + shift < cents.length; i++)
      if (!isNaN(cents[i]) && !isNaN(cents[i + shift])) counts[square(cents[i]) * 24 + square(cents[i + shift])]++;
    return counts;
  });
}

// ---- 5. The two opinions (game/train.py: Learned, Movement, both; game/identify.py) ----
function logSoftmax(z) {
  const top = Math.max(...z);
  const sum = z.reduce((s, v) => s + Math.exp(v - top), 0);
  return z.map(v => v - top - Math.log(sum));
}
function unitLength(values) {
  const size = Math.hypot(...values);
  return size > 0 ? values.map(v => v / size) : values;
}
function notesOpinion(counts) {
  // DictVectorizer, then TF-IDF with sublinear_tf (1 + log count), scaled to length 1, then logistic regression
  const cols = [], vals = [];
  for (const [snippet, n] of counts) {
    const c = model.column.get(snippet);
    if (c !== undefined) { cols.push(c); vals.push((1 + Math.log(n)) * model.idf[c]); }
  }
  const unit = unitLength(vals), R = model.ragams.length, V = model.idf.length;
  const z = Array.from(model.notesBias);
  for (let r = 0; r < R; r++) {
    let s = 0;
    for (let j = 0; j < cols.length; j++) s += model.notesWeights[r * V + cols[j]] * unit[j];
    z[r] += s * model.notesScale[r];
  }
  return logSoftmax(z);
}
function movementOpinion(pics) {
  // each picture: square root of the counts, scaled to length 1, then logistic regression; the two are averaged
  const R = model.ragams.length;
  const each = pics.map((pic, k) => {
    const x = unitLength(Array.from(pic, Math.sqrt)), w = model.movement[k];
    const z = Array.from(w.bias);
    for (let r = 0; r < R; r++) { let s = 0; for (let j = 0; j < 576; j++) s += w.weights[r * 576 + j] * x[j]; z[r] += s; }
    return logSoftmax(z);
  });
  return each[0].map((v, r) => (v + each[1][r]) / 2);
}
function opinion(group, cents, start) {
  const b = notesOpinion(snippets(group));
  const c = movementOpinion(pictures(cents.subarray(roundHalfEven(start / STEP), roundHalfEven((start + 30) / STEP))));
  return logSoftmax(b.map((v, r) => (v + c[r]) / 2));
}

function guess(chosen) {
  const seconds = Math.round(total / RATE * 10) / 10, voice = sung();
  if (voice.filter(v => v > 0).length < 300) return {seconds, ready: false, why: "Not enough singing yet."};
  if (sa === null) {
    sa = findSa(all(), voice, hz);
    choices = sa ? saChoices(voice, sa) : [];
  }
  const using = chosen || sa;
  if (!using) return {seconds, ready: false, why: "Couldn't find Sa yet. Keep singing, and hold Sa now and then."};
  const cents = toCents(voice, using);
  const pieces = clips(findNotes(cents));
  if (!pieces.length) return {seconds, ready: false, why: "Not enough notes yet: it needs about 20 within 30 seconds."};
  const points = pieces.map(([start, group]) => opinion(group, cents, start));
  const R = model.ragams.length;
  const mean = new Array(R).fill(0).map((_, r) => points.reduce((s, p) => s + p[r], 0) / points.length);
  // Honest percentages (game/calibrate.py): the average, times scale x clips ^ power.
  const cal = model.calibration, factor = cal ? cal.song_scale * points.length ** cal.song_power : 1;
  for (let r = 0; r < R; r++) mean[r] *= factor;
  const top = Math.max(...mean), chance = mean.map(v => Math.exp(v - top)), sum = chance.reduce((a, b) => a + b, 0);
  const order = chance.map((c, r) => [c / sum, r]).sort((a, b) => b[0] - a[0]);
  return {seconds, ready: true, sa: using, choices,
          top: order.slice(0, 5).map(([c, r]) => ({ragam: model.ragams[r], chance: c})),
          by_clip: pieces.map(([start], i) => ({at: `${Math.floor(start / 60)}:${String(start % 60).padStart(2, "0")}`,
                                                ragam: model.ragams[points[i].indexOf(Math.max(...points[i]))]}))};
}

// ---- The model, as game/website.py packs it ----
function unpack(text) {
  const raw = JSON.parse(text);
  const bytes = b64 => Uint8Array.from(atob(b64), c => c.charCodeAt(0)).buffer;
  return {ragams: raw.ragams, column: new Map(raw.vocabulary.map((s, i) => [s, i])),
          idf: new Float32Array(bytes(raw.idf)),
          notesWeights: new Int8Array(bytes(raw.notes.weights)), notesScale: new Float32Array(bytes(raw.notes.scale)),
          notesBias: new Float32Array(bytes(raw.notes.bias)),
          movement: raw.movement.map(m => ({weights: new Float32Array(bytes(m.weights)), bias: new Float32Array(bytes(m.bias))})),
          sa: raw.sa, calibration: raw.calibration};
}

function startEssentia() {
  const wasm = exports.EssentiaWASM;
  return new Promise(resolve => {
    const go = () => { essentia = new Essentia(wasm); resolve(); };
    if (wasm.calledRun || wasm.EssentiaJS) go(); else wasm.onRuntimeInitialized = go;
  });
}

let ready = null;
onmessage = async ({data}) => {
  try {
    if (data.type === "model") {
      ready = startEssentia().then(() => { model = unpack(new TextDecoder().decode(data.model)); postMessage({type: "ready"}); });
      return;
    }
    await ready;
    if (data.type === "start") { mix = []; total = 0; done = 0; hz = level = new Float32Array(0); sa = null; choices = []; }
    if (data.type === "piece") {
      mix.push(data.samples); total += data.samples.length;
      catchUp();
      postMessage({type: "guess", final: false, result: guess()});
    }
    if (data.type === "stop") { catchUp(); sa = null; postMessage({type: "guess", final: true, result: guess()}); }
    if (data.type === "sa") postMessage({type: "guess", final: true, result: guess(data.hz)});
    if (data.type === "test") {        // for checking against the Python: the steps on a whole recording
      mix = [data.samples]; total = data.samples.length; done = 0; hz = level = new Float32Array(0); sa = null;
      catchUp();
      const result = guess(data.sa);
      const cents = toCents(sung(), result.sa || data.sa);
      const voice = voiceScores(sung());
      postMessage({type: "test", result, hz: Array.from(sung()), raw: Array.from(hz), notes: findNotes(cents), foundSa: sa,
                   voiceScores: voice && voice[1], drone: droneHeard(all(), hz)});
    }
  } catch (e) {
    postMessage({type: "error", message: `${data.type}: ` + (typeof e === "number" ? "Essentia stopped (" + e + ")" : String(e && e.message || e))});
  }
};
