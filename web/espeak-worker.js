// Module worker of tts-worker.js: espeak.js in a thread of its own. The eSpeak NG WebAssembly build stops answering
// after about 300 runs in one thread, even with a fresh instance or a fresh import each run; a new thread starts
// clean, so tts-worker.js replaces this worker every RUNS runs.
//
// in : {type: "init", factory: URL of espeak-ng.js, wasm: WebAssembly.Module}   {id, pieces}
// out: {type: "ready"}   {id, ipas} or {id, error}

import { Espeak } from "./espeak.js";

let espeak;
onmessage = async ({data}) => {
  if (data.type === "init") {
    espeak = await Espeak.create((await import(data.factory)).default, data.wasm);
    postMessage({type: "ready"});
    return;
  }
  try { postMessage({id: data.id, ipas: await espeak.many(data.pieces)}); }
  catch (e) { postMessage({id: data.id, error: String(e?.message ?? e)}); }
};
