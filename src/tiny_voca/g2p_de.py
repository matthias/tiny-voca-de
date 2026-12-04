"""German letters to phonemes without eSpeak NG (``TINY_VOCA_ESPEAK=g2p``).

apptor's letter-to-sound network ``apptor-g2p-de.onnx`` (12 MB, Apache-2.0, from
https://huggingface.co/apptor/apptor-tiny-tts-at at a fixed revision) was trained to write eSpeak NG's German
phonemes for a word. It replaces eSpeak NG for the words -> phonemes step only: ``normalize_de``, ``chunks`` and
``tokenize`` stay as they are, and the answer has eSpeak NG's format (``_`` between phonemes, spaces between
words), so the model reads it with no retraining and the front-end fingerprint stays.

The network reads letters, one word at a time (CTC, greedy). Digits, which eSpeak NG reads itself, are spelled
out first the way eSpeak NG says them: ``2024`` -> ``zwei tausend vier und+zwanzig`` (``number_words``),
``3,5`` -> ``drei Komma fünf``.

The files come from Hugging Face (``pip install 'tiny-voca-de[g2p]'``; cached by huggingface_hub), or from the
folder in ``TINY_VOCA_G2P_DIR``, which must hold ``apptor-g2p-de.onnx`` and ``apptor-g2p-de.json``.
"""

import json
import os
from pathlib import Path
import re
import threading

REPOSITORY = "apptor/apptor-tiny-tts-at"
REVISION = "e28eb444250b4d06162e6ba8e5090c4284345913"
FILES = ("apptor-g2p-de.onnx", "apptor-g2p-de.json")
DIR_VARIABLE = "TINY_VOCA_G2P_DIR"
NAME = f"apptor-g2p-de ({REPOSITORY}@{REVISION[:7]})"

_ONES = ["null", "eins", "zwei", "drei", "vier", "fünf", "sechs", "sieben", "acht", "neun"]
_TEENS = _ONES + ["zehn", "elf", "zwölf", "dreizehn", "vierzehn", "fünfzehn", "sechzehn", "siebzehn", "achtzehn",
                  "neunzehn"]
_TENS = ["", "", "zwanzig", "dreißig", "vierzig", "fünfzig", "sechzig", "siebzig", "achtzig", "neunzig"]
_NUMBER = re.compile(r"\d+(?:([,.])(\d+))?")

_lock = threading.Lock()
_model = None


def _files():
    folder = os.environ.get(DIR_VARIABLE)
    if folder:
        paths = [Path(folder) / name for name in FILES]
        missing = [str(path) for path in paths if not path.is_file()]
        if missing:
            raise RuntimeError(f"{DIR_VARIABLE} lacks {', '.join(missing)}")
        return paths
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as error:
        raise RuntimeError("the g2p backend needs huggingface-hub and onnxruntime: pip install 'tiny-voca-de[g2p]'") from error
    return [Path(hf_hub_download(REPOSITORY, name, revision=REVISION)) for name in FILES]


class _Model:
    def __init__(self):
        try:
            import numpy as np
            import onnxruntime as ort
        except ImportError as error:
            raise RuntimeError("the g2p backend needs huggingface-hub and onnxruntime: pip install 'tiny-voca-de[g2p]'") from error
        onnx_path, meta_path = _files()
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        self.np = np
        self.session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        self.chars = {c: i for i, c in enumerate(meta["chars"])}
        self.units = meta["units"]
        self.max_len = meta["max_len"]
        self.cache = {}

    def word(self, word):
        """eSpeak-style phonemes of one word: units with their stress marks, joined by ``_``."""
        if word not in self.cache:
            letters = list(word)
            if len(letters) > self.max_len:
                half = len(letters) // 2
                parts = [self.word("".join(letters[:half])), self.word("".join(letters[half:]))]
                self.cache[word] = "_".join(part for part in parts if part)
            else:
                ids = self.np.array([[self.chars.get(c, 1) for c in letters]], dtype=self.np.int64)
                best = self.session.run(None, {"chars": ids})[0][0].argmax(-1)
                units, previous = [], -1
                for b in best:
                    if b != previous and b < len(self.units):
                        units.append(self.units[b])
                    previous = b
                # "??" is eSpeak's German UR, as in text_de._native_ipa; "1" is not a phoneme
                units = [u.replace("??", "ʊɐ") for u in units if u.replace("ˈ", "").replace("ˌ", "") not in ("", "1")]
                self.cache[word] = "_".join(units)
        return self.cache[word]


def _model_once():
    global _model
    if _model is None:
        _model = _Model()
    return _model


def _below_thousand(n):
    """1-999 in eSpeak NG's words; ``+`` joins parts that eSpeak NG writes as one word."""
    words = []
    hundreds, rest = divmod(n, 100)
    if hundreds:
        words.append(("ein" if hundreds == 1 else _ONES[hundreds]) + "+hundert")
    if rest:
        ones, tens = rest % 10, rest // 10
        if rest < 20:
            words.append(_TEENS[rest])
        elif ones:
            words.append(("ein" if ones == 1 else _ONES[ones]) + " und+" + _TENS[tens])
        else:
            words.append(_TENS[tens])
    return " ".join(words)


def number_words(n):
    """``n`` as eSpeak NG's German says it, word by word: ``2024`` -> ``zwei tausend vier und+zwanzig``.

    The network reads each part between spaces and ``+`` on its own (it drops the t of "und" in
    "vierundzwanzig" and the h of "hundert" in "achthundert" when they come in one word); ``+`` keeps the parts
    that eSpeak NG writes as one word together in the answer."""
    if n == 0:
        return "null"
    if n < 1000:
        return _below_thousand(n)
    if n < 1_000_000:
        thousands, rest = divmod(n, 1000)
        return ("ein" if thousands == 1 else _below_thousand(thousands)) + " tausend" + (" " + _below_thousand(rest) if rest else "")
    if n < 1_000_000_000:
        millions, rest = divmod(n, 1_000_000)
        head = "eine Million" if millions == 1 else number_words(millions) + " Millionen"
        return head + (" " + number_words(rest) if rest else "")
    return " ".join(_ONES[int(d)] for d in str(n))


def spell_numbers(piece):
    """Digits as words; decimals with ``Komma`` (``Punkt`` after a point) and their digits one by one."""
    def spell(m):
        mark, decimals = m[1], m[2]
        whole = m[0].split(mark)[0] if mark else m[0]
        words = (" ".join(_ONES[int(d)] for d in whole) if len(whole) > 1 and whole.startswith("0")
                 else number_words(int(whole)))
        if decimals:
            words += (" Komma " if mark == "," else " Punkt ") + " ".join(_ONES[int(d)] for d in decimals)
        return f" {words} "
    return re.sub(r"\s+", " ", _NUMBER.sub(spell, piece)).strip()


def ipa(piece):
    """eSpeak NG's IPA format for one text piece: words separated by spaces, phonemes by ``_``."""
    with _lock:
        model = _model_once()
        words = ("_".join(filter(None, map(model.word, word.split("+")))) for word in spell_numbers(piece).split())
        return " ".join(word for word in words if word)


def ipa_many(pieces):
    return [ipa(piece) for piece in pieces]
