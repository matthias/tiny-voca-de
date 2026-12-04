// Module worker: eSpeak NG (espeak.js, in espeak-worker.js), the text front end (frontend.js), tiny-voca-de and the Vocos post-filter in
// ONNX Runtime Web, and the reading loop of tiny_voca.infer.speak_text, sentence by sentence, so that the page can
// play the first sentence while the rest is being made.
//
// in : {type: "load", vocos: "big" | "small" | null, ep: "webgpu" | "wasm" | "auto"}
//      {type: "speak", id, text, voice, speed, vocos: bool}      {type: "cancel", id}
// out: {type: "status", text}   {type: "ready", info}   {type: "error", id, message}
//      {type: "chunk", id, text, audio, stats}   {type: "done", id, stats}
// stats: seconds of audio and milliseconds spent on phonemes, model and post-filter; done adds firstChunkMs, totalMs.

import { Inventory, NothingToPronounce, sentences, finished, shorter } from "./frontend.js";

const BASE = new URL("./", import.meta.url);
const PEAK = 0.99;                    // tiny_voca.infer.PEAK, applied per sentence here
const RUNS = 150;                     // eSpeak NG calls per espeak-worker.js thread (the build fails after about 300)

let ort, espeak, inventory, meta, tts, vocos;
const cancelled = new Set();
const status = (text) => postMessage({type: "status", text});

/** espeak.js's many() in espeak-worker.js, on a new thread every RUNS calls. */
class EspeakThread {
  constructor(factory, wasm) { this.factory = factory; this.wasm = wasm; this.calls = 0; this.id = 0; }

  async start() {
    this.worker?.terminate();
    this.worker = new Worker(new URL("espeak-worker.js", import.meta.url), {type: "module"});
    this.calls = 0;
    await this.ask({type: "init", factory: this.factory, wasm: this.wasm}, (data) => data.type === "ready");
  }

  ask(message, isAnswer) {
    return new Promise((resolve, reject) => {
      this.worker.onmessage = ({data}) => {
        if (!isAnswer(data)) return;
        if (data.error) reject(new Error(data.error)); else resolve(data);
      };
      this.worker.onerror = (e) => reject(new Error(e.message || "eSpeak NG worker failed"));
      this.worker.postMessage(message);
    });
  }

  async many(pieces) {
    if (!this.worker || this.calls >= RUNS) await this.start();
    this.calls += 1 + pieces.length;    // a batch can fall back to one run per piece
    const id = ++this.id;
    return (await this.ask({id, pieces}, (data) => data.id === id)).ipas;
  }
}

async function bytes(path) {
  const response = await fetch(new URL(path, BASE));
  if (!response.ok) throw new Error(`${path}: HTTP ${response.status}`);
  return new Uint8Array(await response.arrayBuffer());
}
const json = async (path) => JSON.parse(new TextDecoder().decode(await bytes(path)));

async function hasWebGPU() {
  try { return !!(navigator.gpu && await navigator.gpu.requestAdapter()); } catch { return false; }
}

async function load({vocos: size = "big", ep = "auto"}) {
  const t0 = performance.now();
  const gpu = await hasWebGPU();
  const provider = ep === "auto" ? (gpu ? "webgpu" : "wasm") : ep;
  status("Loading ONNX Runtime");
  ort = await import(new URL(provider === "webgpu" ? "vendor/ort.webgpu.min.mjs" : "vendor/ort.wasm.min.mjs", BASE).href);
  ort.env.wasm.wasmPaths = new URL("vendor/", BASE).href;
  // Creating ONNX Runtime's WASM thread pool inside a worker did not finish in Chrome; WebGPU is the fast path.
  ort.env.wasm.numThreads = 1;
  ort.env.logLevel = "error";
  status("Loading eSpeak NG and the models");
  const [espeakWasm, model, symbols, vocosModel] = await Promise.all([
    bytes("vendor/espeak-ng.wasm").then((wasm) => WebAssembly.compile(wasm)),
    bytes("models/tiny-voca-de.onnx"),
    json("models/de_symbols.json"),
    size ? bytes(`models/tiny-voca-de-vocos-${size}.onnx`) : null,
  ]);
  meta = await json("models/tiny-voca-de.json");
  espeak = new EspeakThread(new URL("vendor/espeak-ng.js", BASE).href, espeakWasm);
  inventory = new Inventory(meta.symbols, symbols);
  status("Starting the sessions");
  const options = {executionProviders: [provider], graphOptimizationLevel: "all", logSeverityLevel: 3};
  tts = await ort.InferenceSession.create(model, options);
  vocos = vocosModel ? await ort.InferenceSession.create(vocosModel, options) : null;
  status("Warming up");                // the first run of a session compiles its kernels
  const warm = await synthesize(await phonemize("Hallo."), 0, 1);
  if (vocos) await postFilter(warm.audio);
  return {provider, webgpu: gpu, vocos: size, voices: meta.voices, ms: performance.now() - t0};
}

async function phonemize(text) {
  try { return await inventory.phonemize(text, (pieces) => espeak.many(pieces)); }
  catch (e) { if (e instanceof NothingToPronounce) return null; throw e; }
}

async function synthesize(phones, voice, speed) {
  const ints = (v) => new ort.Tensor("int64", BigInt64Array.from(v.map(BigInt)), [1, v.length]);
  const one = (v) => new ort.Tensor("float32", Float32Array.from([v]), [1]);
  const out = await tts.run({tokens: ints(phones.ids), stress: ints(phones.stress),
    voice: new ort.Tensor("int64", BigInt64Array.from([BigInt(voice)]), [1]),
    speed: one(speed), pitch_shift: one(0), pitch_range: one(1)});
  return {audio: out.audio.data.slice()};
}

// The post-filter's graph (tiny_voca.export_vocos) adds the AI-generated mark itself.
async function postFilter(audio) {
  const out = await vocos.run({audio: new ort.Tensor("float32", audio, [1, audio.length])});
  return out.audio_out.data.slice();
}

function limitPeak(audio) {
  let loudest = 0;
  for (const v of audio) loudest = Math.max(loudest, Math.abs(v));
  if (loudest > PEAK) { const g = PEAK / loudest; for (let i = 0; i < audio.length; i++) audio[i] *= g; }
  return audio;
}

/** tiny_voca.infer.speak_text, one chunk message per piece of audio. */
async function speak({id, text, voice = 0, speed = 1, vocos: useVocos = true}) {
  const limit = meta.max_tokens - 12, maxSamples = meta.max_frames * meta.hop;
  const t0 = performance.now();
  const totals = {seconds: 0, phonemizeMs: 0, modelMs: 0, vocosMs: 0, firstChunkMs: null};
  async function read(piece) {
    if (cancelled.has(id)) return;
    const tp = performance.now();
    const phones = await phonemize(piece);
    const phonemizeMs = performance.now() - tp;
    if (!phones) return;
    if (phones.ids.length <= limit) {
      const tm = performance.now();
      let {audio} = await synthesize(phones, voice, speed);
      const modelMs = performance.now() - tm;
      if (audio.length <= maxSamples) {
        const tv = performance.now();
        if (useVocos && vocos) audio = await postFilter(audio);
        const vocosMs = performance.now() - tv;
        limitPeak(audio);
        const stats = {seconds: audio.length / meta.sample_rate, phonemizeMs, modelMs, vocosMs};
        for (const key in stats) totals[key] += stats[key];
        totals.firstChunkMs ??= performance.now() - t0;
        if (!cancelled.has(id)) postMessage({type: "chunk", id, text: piece, audio, stats}, [audio.buffer]);
        return;
      }
    }
    const pieces = shorter(piece);
    if (!pieces.length) throw new Error(`a word is too long to speak: ${piece.slice(0, 40)}`);
    for (const part of pieces) await read(part);
  }
  for (const sentence of sentences(finished(text))) await read(sentence);
  totals.totalMs = performance.now() - t0;
  cancelled.delete(id);
  postMessage({type: "done", id, stats: totals});
}

// Messages are handled one after another, so speak requests queue up in order.
let queue = Promise.resolve();
onmessage = ({data}) => {
  if (data.type === "cancel") { cancelled.add(data.id); return; }
  queue = queue.then(async () => {
    try {
      if (data.type === "load") postMessage({type: "ready", info: await load(data)});
      else if (data.type === "speak") await speak(data);
    } catch (e) {
      postMessage({type: "error", id: data.id, message: String(e?.message ?? e)});
    }
  });
};
