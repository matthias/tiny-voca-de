// eSpeak NG (npm espeak-ng 1.0.2, the WebAssembly build tiny-voca-de was trained on) in the browser or in Node.
// Same flags and the same batching as tools/espeak-de.mjs: pieces separated by a blank line in one
// run, one run per piece if the line count does not match. Every run instantiates the compiled module afresh
// (the build misbehaves after a few hundred runs in one instance); even so it stops answering after about 300 runs
// in one thread, so the browser demo runs it in espeak-worker.js and replaces that worker.

const FLAGS = ["--phonout", "out", "--sep=_", "-q", "-b", "1", "--ipa", "-v", "de", "-f", "in.txt"];
const clean = (ipa) => ipa.trim().replaceAll("??", "ʊɐ");     // the build has no IPA for German UR ('durch')

export class Espeak {
  /** factory: the default export of espeak-ng.js; wasm: its bytes (ArrayBuffer / Uint8Array) or WebAssembly.Module. */
  static async create(factory, wasm) {
    const e = new Espeak();
    e.factory = factory;
    e.compiled = wasm instanceof WebAssembly.Module ? wasm : await WebAssembly.compile(wasm);
    e.runs = 0;
    return e;
  }

  async run(text) {
    this.runs++;
    const instantiateWasm = (imports, done) => {
      WebAssembly.instantiate(this.compiled, imports).then((instance) => done(instance, this.compiled));
      return {};
    };
    const m = await this.factory({preRun: [(m) => m.FS.writeFile("in.txt", text)], arguments: FLAGS, instantiateWasm,
      print: () => {}, printErr: () => {}});
    try { return m.FS.readFile("out", {encoding: "utf8"}); } catch { return ""; }
  }

  async one(text) { return clean(await this.retry(text.replace(/\n*$/, "\n"))); }

  // Like tiny_voca.text_de: an empty answer (or an abort) for text with letters is tried once more.
  async retry(text) {
    let out;
    try { out = await this.run(text); } catch { out = ""; }
    if (!out.trim() && /[\p{L}\p{N}]/u.test(text)) out = await this.run(text);
    return out;
  }

  /** IPA for several text pieces (tiny_voca.text_de.espeak_ipa_many). */
  async many(pieces) {
    pieces = pieces.map((p) => p.replace(/^\n+|\n+$/g, ""));
    if (!pieces.length) return [];
    if (pieces.length > 1 && pieces.every((p) => p.trim() && !p.includes("\n"))) {
      const lines = (await this.retry(pieces.join("\n\n") + "\n")).split("\n").map((l) => l.trim()).filter(Boolean);
      if (lines.length === pieces.length) return lines.map(clean);
    }
    const out = [];
    for (const p of pieces) out.push(await this.one(p));
    return out;
  }
}
