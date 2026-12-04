"""The browser's text front end (web/frontend.js + web/espeak.js, run in Node.js) against tiny_voca.text.phonemize.

    TINY_VOCA_FRONTEND=de TINY_VOCA_ESPEAK=wasm python scripts/check_web_frontend.py [--count 1000]

Texts: a few normalizer and sentence-splitting cases, then the first --count texts of voice-design/scripts.jsonl.
Compares the token ids and the sentence splits (tiny_voca.infer.sentences); prints the differences and a summary.
Needs Node.js 20+ and `npm install`. The Python side must use the same eSpeak NG build: TINY_VOCA_ESPEAK=wasm.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from tiny_voca.infer import finished, sentences
from tiny_voca.text import SYMBOLS, NothingToPronounce, phonemize

ROOT = Path(__file__).resolve().parents[1]
CASES = [
    "Hallo! Das ist tiny voca auf Deutsch.",
    "Hast du wirklich 42,50 Euro dafür bezahlt, am 3. März 2024?",
    "Fischers Fritz fischt frische Fische; frische Fische fischt Fischers Fritz.",
    "Am 24.12.2025 um 18:30 Uhr gibt es z. B. 1.250 kg Kekse für ca. 20 % weniger, d.h. 3,5 km/h.",
    "Dr. Müller wohnt in der Hauptstr. 5 – das ist „ganz“ nah… oder?",
    "Treffen am 3.5. ist abgesagt; Nr. 7 & 8 kommen trotzdem (vgl. S. 12).",
    "Die Temperatur liegt bei 21°C und 1.013 hPa, sagt Prof. Weber.",
    "Er sagte: »Ich komme um 9:05.« Dann ging er. Bis 1.000.000 €!",
    "Durch den Wald.",
    "Preise: 42,50 €, 42,50 Euro, 3,99€, 0,50 €, 42 €, € 42,50, EUR 12,90 und €42,50.",
    "Du hast 42,50 € bezahlt, ich 1,05 Euro und sie € 0,99; 12,– € oder 1.250,00 EUR, in Wien € 42.50.",
    ":-)",
]
# The eSpeak NG WebAssembly build fails after about 370 runs in one Node.js process, so each process gets fewer texts.
BATCH = 100


def compare(texts):
    """[(text, same ids, same sentences, python ids, js ids)]"""
    de_symbols = json.loads((ROOT / "src" / "tiny_voca" / "de_symbols.json").read_text(encoding="utf-8"))
    js = []
    for start in range(0, len(texts), BATCH):
        request = json.dumps({"symbols": list(SYMBOLS), "de_symbols": de_symbols, "texts": texts[start:start + BATCH]})
        node = subprocess.run(["node", str(ROOT / "scripts" / "web_frontend_node.mjs")], input=request,
                              capture_output=True, text=True, encoding="utf-8")
        if node.returncode:
            raise RuntimeError(node.stderr[-3000:])
        js += json.loads(node.stdout)
    rows = []
    for text, j in zip(texts, js):
        try:
            ids = list(phonemize(text).ids)
        except NothingToPronounce:
            ids = None
        rows.append((text, ids == j["ids"], sentences(finished(text)) == j["sentences"], ids, j["ids"]))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--count", type=int, default=1000)
    args = parser.parse_args()
    if os.environ.get("TINY_VOCA_ESPEAK") != "wasm":
        sys.exit("set TINY_VOCA_ESPEAK=wasm: the browser runs the eSpeak NG WebAssembly build")
    scripts = [json.loads(line)["written"] for line in open(ROOT / "voice-design" / "scripts.jsonl", encoding="utf-8")]
    rows = compare(CASES + scripts[:args.count])
    for text, same_ids, same_sentences, py, js in rows:
        if not (same_ids and same_sentences):
            print("DIFF", text, "\n  python", py, "\n  js    ", js, file=sys.stderr)
    print(json.dumps({"texts": len(rows), "same_ids": sum(r[1] for r in rows), "same_sentences": sum(r[2] for r in rows)}))


if __name__ == "__main__":
    main()
