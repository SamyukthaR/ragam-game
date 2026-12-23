// The Sing tab's microphone, drone and results, shared by the local game (gui.html)
// and the website (website.html). Where the guessing happens differs: the local game
// sends the recording to game/listen.py, the website guesses in game/sing-worker.js.

const SING_RATE = 44100;     // what both guessers expect

// Linear in-between values, for a microphone that won't record at 44100.
function to44100(samples, rate) {
  if (rate === SING_RATE) return samples;
  const out = new Float32Array(Math.round(samples.length * SING_RATE / rate));
  for (let i = 0; i < out.length; i++) {
    const at = i * rate / SING_RATE, k = Math.floor(at), f = at - k;
    out[i] = (samples[k] || 0) * (1 - f) + (samples[k + 1] || 0) * f;
  }
  return out;
}

// Records the microphone and hands the sound over every `seconds`, as float32 at 44100 a second.
class Recorder {
  constructor({onPiece, onLevel, seconds = 10}) {
    Object.assign(this, {onPiece, onLevel, seconds});
  }
  async start() {
    // The voice processing meant for calls would treat the tanpura as noise and remove it, so turn it all off.
    this.stream = await navigator.mediaDevices.getUserMedia(
      {audio: {echoCancellation: false, noiseSuppression: false, autoGainControl: false}});
    try {
      this.context = new AudioContext({sampleRate: SING_RATE});
      this.source = this.context.createMediaStreamSource(this.stream);
    } catch (e) {               // some browsers only record at the microphone's own rate
      this.context = new AudioContext();
      this.source = this.context.createMediaStreamSource(this.stream);
    }
    await this.context.resume();       // some browsers start it paused
    this.rate = this.context.sampleRate;
    this.held = []; this.count = 0; this.total = 0;
    this.node = this.context.createScriptProcessor(4096, 1, 1);
    this.node.onaudioprocess = e => {
      const input = new Float32Array(e.inputBuffer.getChannelData(0));
      this.held.push(input); this.count += input.length; this.total += input.length;
      let peak = 0;
      for (const v of input) peak = Math.max(peak, Math.abs(v));
      this.onLevel && this.onLevel(peak, this.total / this.rate);
      if (this.count >= this.seconds * this.rate) this.hand(this.seconds * this.rate);
    };
    this.source.connect(this.node);
    this.node.connect(this.context.destination);      // it only runs when connected; it outputs silence
  }
  hand(size) {
    const joined = new Float32Array(this.count);
    let at = 0;
    for (const h of this.held) { joined.set(h, at); at += h.length; }
    this.held = [joined.slice(size)]; this.count = joined.length - size;
    if (size > 0) this.onPiece(to44100(joined.subarray(0, size), this.rate));
  }
  stop() {
    this.node.disconnect(); this.source.disconnect();
    this.stream.getTracks().forEach(t => t.stop());
    this.context.close();
    this.hand(this.count);       // whatever is left
    return this.total / this.rate;
  }
}

// A few seconds of Sa, Pa and upper Sa, to check a Sa by ear.
function drone(hz, seconds = 3) {
  const context = new AudioContext(), gain = context.createGain();
  gain.connect(context.destination);
  gain.gain.setValueAtTime(0, context.currentTime);
  gain.gain.linearRampToValueAtTime(0.12, context.currentTime + 0.2);
  gain.gain.linearRampToValueAtTime(0, context.currentTime + seconds);
  for (const f of [hz, hz * 1.5, hz * 2]) {
    const tone = context.createOscillator();
    tone.type = "triangle"; tone.frequency.value = f;
    tone.connect(gain); tone.start(); tone.stop(context.currentTime + seconds);
  }
  setTimeout(() => context.close(), seconds * 1000 + 200);
}

// The level meter, in decibels: -60 dB (a whisper) is empty, 0 dB (as loud as it can record) is full.
const singMeter = peak => Math.max(0, Math.min(100, (20 * Math.log10(peak + 1e-9) + 60) / 60 * 100));

const singClock = s => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`;

// Fill in the Sing card: the likeliest ragams, Sa (with other Sa's to try) and each 30 seconds.
// onSa(hz) is called when another Sa is chosen.
function showSung(result, final, onSa) {
  const $ = id => document.getElementById(id);
  $("sing-out").classList.remove("hidden");
  $("sing-head").textContent = final ? "The computer's guess" : "So far…";
  if (!result.ready) {
    $("sing-bars").innerHTML = `<div class="note">${result.why}</div>`;
    $("sing-sa").innerHTML = ""; $("sing-clips").textContent = "";
    return;
  }
  $("sing-bars").innerHTML = result.top.map(c => `
    <div class="row"><span>${c.ragam}</span><div class="fill" style="width:${Math.max(2, c.chance * 100)}%"></div>
      <span class="pct">${Math.round(c.chance * 100)}%</span></div>`).join("");
  const others = result.choices.filter(hz => Math.abs(1200 * Math.log2(hz / result.sa)) > 20);
  $("sing-sa").innerHTML = `Sa = ${result.sa.toFixed(1)} Hz <button class="link" data-hear="${result.sa}">hear it</button>` +
    (final && others.length ? ` · Doesn't match your Sa? Try ` +
      others.map(hz => `<button class="link" data-sa="${hz}">${hz.toFixed(1)} Hz</button>`).join(" or ") : "");
  $("sing-sa").querySelectorAll("[data-hear]").forEach(b => b.onclick = () => drone(Number(b.dataset.hear)));
  $("sing-sa").querySelectorAll("[data-sa]").forEach(b => b.onclick = () => { drone(Number(b.dataset.sa)); onSa(Number(b.dataset.sa)); });
  $("sing-clips").textContent = result.by_clip.length > 1 ?
    "Every 30 seconds: " + result.by_clip.map(c => `${c.at} ${c.ragam}`).join(" · ") : "";
}
