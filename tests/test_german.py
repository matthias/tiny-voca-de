"""The German front end: text normalisation, sentence splitting and the two eSpeak NG back ends.

The German symbol table is chosen at import time, so these checks run in a child process with
TINY_VOCA_FRONTEND=de.
"""

import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]


def german(code, **env):
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, encoding="utf-8", check=True,
                          env={**os.environ, "TINY_VOCA_FRONTEND": "de", "PYTHONPATH": str(ROOT / "src"), **env})
    return json.loads(done.stdout)


class GermanTextTests(unittest.TestCase):
    def test_numbers_dates_and_abbreviations_are_spelled_out(self):
        cases = {
            "Am 3. Mai um 18:30 Uhr.": "Am dritten Mai um achtzehn Uhr dreißig.",
            "Das kostet ca. 20 €.": "Das kostet circa 20 Euro.",
            "z. B. Nr. 5": "zum Beispiel Nummer 5",
            "Du hast 42,50 € bezahlt, ich 1,05 Euro und sie € 0,99.": "Du hast 42 Euro 50 bezahlt, ich ein Euro 5 und sie 99 Cent.",
            "Es kostet 12,– € oder € 42.50 oder 3,5 km.": "Es kostet 12 Euro oder 42 Euro 50 oder 3,5 Kilometer.",
            "42,50 €, 42,50 Euro, 3,99€, 0,50 €, 42 €, € 42,50, EUR 12,90, €42,50":
                "42 Euro 50, 42 Euro 50, 3 Euro 99, 50 Cent, 42 Euro, 42 Euro 50, 12 Euro 90, 42 Euro 50",
        }
        # Through normalize_text first, as tiny_voca.text.phonemize does.
        out = german("import json; from tiny_voca.text import normalize_text; from tiny_voca.text_de import normalize_de; "
                     f"print(json.dumps([normalize_de(normalize_text(t)) for t in {list(cases)!r}]))")
        self.assertEqual(out, list(cases.values()))

    def test_sentences_do_not_break_after_ordinals_or_abbreviations(self):
        cases = {
            "Alles klar. Am 3. Mai um 18:30 Uhr.": ["Alles klar.", "Am 3. Mai um 18:30 Uhr."],
            "Das kostet ca. 20 Euro, z. B. im Laden Nr. 5.": ["Das kostet ca. 20 Euro, z. B. im Laden Nr. 5."],
            "Gut. Übermorgen geht es weiter.": ["Gut.", "Übermorgen geht es weiter."],
            "Das war's. 5 Leute kamen.": ["Das war's.", "5 Leute kamen."],
            "Dr. Meier kommt. Er sagte „Hallo.“ Dann ging er.": ["Dr. Meier kommt.", "Er sagte „Hallo.“", "Dann ging er."],
            # known trade-off: a number with a full stop counts as an ordinal, also at the end of a sentence
            "Das war 2024. Danach kam mehr.": ["Das war 2024. Danach kam mehr."],
        }
        out = german("import json; from tiny_voca.infer import sentences, finished; "
                     f"print(json.dumps([sentences(finished(t)) for t in {list(cases)!r}]))")
        self.assertEqual(out, list(cases.values()))


PIECES = ["ich schreibe einen kürzeren Titel", "durch den Wald", "Alles klar ich mache die Schrift etwas größer"]
EXPECTED = ["_ɪ_ç ʃ_r_ˈaɪ_b_ə _ˌaɪ_n_ə_n k_ˈy_ɾ_ts_ə_r_ə_n t_ˈiː_t_ə_l", "d_ʊɐ_ç d_eː_n v_ˈa_l_t",
            "_ˈa_l_ə_s k_l_ˈɑː_ɾ _ɪ_ç m_ˈa_x_ə d_iː ʃ_r_ˈɪ_f_t _ˈɛ_t_v_ɑː_s ɡ_ɾ_ˈøː_s_ɜ"]
ASK = f"import json; from tiny_voca.text_de import espeak_ipa_many; print(json.dumps(espeak_ipa_many({PIECES!r})))"


class GermanPhonemeTests(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("espeakng_loader"), "needs espeakng-loader")
    def test_native_espeak_writes_like_the_training_build(self):
        self.assertEqual(german(ASK, TINY_VOCA_ESPEAK="native"), EXPECTED)

    @unittest.skipUnless(shutil.which("node") and (ROOT / "node_modules" / "espeak-ng").is_dir(), "needs node and npm install")
    def test_the_training_build(self):
        self.assertEqual(german(ASK, TINY_VOCA_ESPEAK="wasm"), EXPECTED)


if __name__ == "__main__":
    unittest.main()
