"""The German front end: text normalisation, sentence splitting and the three phoneme back ends.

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
        }
        out = german("import json; from tiny_voca.text_de import normalize_de; "
                     f"print(json.dumps([normalize_de(t) for t in {list(cases)!r}]))")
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


def g2p_files():
    """Environment for the g2p back end if its files are here without a download, else {}."""
    if not importlib.util.find_spec("onnxruntime"):
        return {}
    folder = os.environ.get("TINY_VOCA_G2P_DIR")
    if folder:
        return {"TINY_VOCA_G2P_DIR": folder}
    if importlib.util.find_spec("huggingface_hub"):
        from huggingface_hub import try_to_load_from_cache
        sys.path.insert(0, str(ROOT / "src"))
        from tiny_voca.g2p_de import FILES, REPOSITORY, REVISION
        paths = [try_to_load_from_cache(REPOSITORY, name, revision=REVISION) for name in FILES]
        if all(isinstance(path, str) for path in paths):
            return {"TINY_VOCA_G2P_DIR": str(Path(paths[0]).parent)}
    return {}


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

    @unittest.skipUnless(g2p_files(), "needs onnxruntime and apptor-g2p-de: TINY_VOCA_G2P_DIR or the Hugging Face cache")
    def test_g2p_writes_the_training_builds_phonemes(self):
        # Same phonemes and stress as the training build for these pieces; eSpeak's empty first unit is the only
        # difference in the text, so the comparison is on parse_espeak's words.
        code = ("import json; from tiny_voca.text import parse_espeak; from tiny_voca.text_de import espeak_ipa_many; "
                f"print(json.dumps([parse_espeak(x) for x in espeak_ipa_many({PIECES!r})]))")
        want = german("import json; from tiny_voca.text import parse_espeak; "
                      f"print(json.dumps([parse_espeak(x) for x in {EXPECTED!r}]))")
        self.assertEqual(german(code, TINY_VOCA_ESPEAK="g2p", **g2p_files()), want)

    def test_g2p_spells_numbers_as_espeak_says_them(self):
        cases = {"1": "eins", "21": "ein und+zwanzig", "2024": "zwei tausend vier und+zwanzig", "3,5": "drei Komma fünf",
                 "1,25": "eins Komma zwei fünf", "1.5": "eins Punkt fünf", "007": "null null sieben", "101": "ein+hundert eins",
                 "2500000": "zwei Millionen fünf+hundert tausend", "1000000": "eine Million", "A4 und 3er": "A vier und drei er"}
        out = german(f"import json; from tiny_voca.g2p_de import spell_numbers; print(json.dumps([spell_numbers(t) for t in {list(cases)!r}]))")
        self.assertEqual(out, list(cases.values()))


if __name__ == "__main__":
    unittest.main()
