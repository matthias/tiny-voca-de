"""The g2p back end (apptor-g2p-de, no eSpeak NG) against the eSpeak NG build tiny-voca-de was trained on.

    TINY_VOCA_FRONTEND=de python scripts/check_g2p_de.py [--field text|written] [--limit N] [--native]

Texts: voice-design/scripts.jsonl; ``text`` has the numbers spelled out, ``written`` is the text as written (digits,
abbreviations). Both sides run the whole of tiny_voca.text.phonemize; only TINY_VOCA_ESPEAK differs: ``wasm``
(the reference, needs Node.js and `npm install`), ``g2p`` and, with --native, ``native`` for scale.

Per back end: texts with the same tokens and stress, texts with the same phones, the phone error rate (edit
distance over the reference's phones) and the speed of the words -> phonemes step (cold: first use of each word).
"""
import argparse
import json
import os
from pathlib import Path
import time

from tiny_voca.text import PHONE_SET, NothingToPronounce, phonemize

ROOT = Path(__file__).resolve().parents[1]


def run(texts, backend):
    os.environ["TINY_VOCA_ESPEAK"] = backend
    out, start = [], time.perf_counter()
    for text in texts:
        try:
            out.append(phonemize(text))
        except NothingToPronounce:
            out.append(None)
    return out, time.perf_counter() - start


def edit(a, b):
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        previous, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            previous, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, previous + (x != y))
    return row[-1]


def compare(reference, other):
    pairs = [(r, o) for r, o in zip(reference, other) if r is not None and o is not None]
    phones = lambda p: [s for s in p.symbols if s in PHONE_SET]
    errors = sum(edit(phones(r), phones(o)) for r, o in pairs)
    return {"texts": len(pairs),
            "same_tokens_and_stress": round(100 * sum(r.ids == o.ids and r.stress == o.stress for r, o in pairs) / len(pairs), 1),
            "same_phones": round(100 * sum(phones(r) == phones(o) for r, o in pairs) / len(pairs), 1),
            "phone_error_rate": round(100 * errors / sum(len(phones(r)) for r, _ in pairs), 2)}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--field", default="text", choices=["text", "written"])
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--native", action="store_true", help="also eSpeak NG native (espeakng-loader)")
    args = parser.parse_args()
    rows = [json.loads(line) for line in (ROOT / "voice-design" / "scripts.jsonl").read_text(encoding="utf-8").splitlines()]
    texts = [row[args.field] for row in rows][:args.limit or None]
    reference, _ = run(texts, "wasm")
    report = {"field": args.field}
    for backend in ["g2p"] + (["native"] if args.native else []):
        got, seconds = run(texts, backend)
        report[backend] = {**compare(reference, got), "ms_per_text": round(1000 * seconds / len(texts), 2)}
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
