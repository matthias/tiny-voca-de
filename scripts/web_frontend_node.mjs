// Helper of check_web_frontend.py: stdin JSON {symbols, de_symbols, texts} -> stdout JSON list of {ids, sentences}
// from web/frontend.js and web/espeak.js, with eSpeak NG from node_modules (npm install in the repo root).
import { readFileSync } from "node:fs";
import { Inventory, NothingToPronounce, sentences, finished } from "../web/frontend.js";
import { Espeak } from "../web/espeak.js";

const dist = new URL("../node_modules/espeak-ng/dist/", import.meta.url);
const factory = (await import(new URL("espeak-ng.js", dist))).default;
const espeak = await Espeak.create(factory, readFileSync(new URL("espeak-ng.wasm", dist)));
const {symbols, de_symbols, texts} = JSON.parse(readFileSync(0, "utf8"));
const inventory = new Inventory(symbols, de_symbols);
const out = [];
for (const text of texts) {
  let ids = null;
  try { ids = (await inventory.phonemize(text, (pieces) => espeak.many(pieces))).ids; }
  catch (e) { if (!(e instanceof NothingToPronounce)) throw e; }
  out.push({ids, sentences: sentences(finished(text))});
}
process.stdout.write(JSON.stringify(out));
