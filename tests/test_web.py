"""The browser's text front end (web/frontend.js, web/espeak.js) gives the ids of tiny_voca.text.phonemize.

Runs scripts/check_web_frontend.py's comparison in a child process with TINY_VOCA_FRONTEND=de and the eSpeak NG
WebAssembly build on both sides, like tests/test_german.py.
"""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]

CODE = r"""
import json, sys
sys.path.insert(0, "scripts")
import check_web_frontend as C
rows = C.compare(C.CASES)
print(json.dumps([[text, same_ids, same_sentences] for text, same_ids, same_sentences, _, _ in rows]))
"""


@unittest.skipUnless(shutil.which("node") and (ROOT / "node_modules" / "espeak-ng").is_dir(), "needs node and npm install")
class WebFrontendTests(unittest.TestCase):
    def test_javascript_front_end_matches_python(self):
        done = subprocess.run([sys.executable, "-c", CODE], capture_output=True, text=True, encoding="utf-8", check=True,
                              cwd=ROOT, env={**os.environ, "TINY_VOCA_FRONTEND": "de", "TINY_VOCA_ESPEAK": "wasm",
                                             "PYTHONPATH": str(ROOT / "src")})
        for text, same_ids, same_sentences in json.loads(done.stdout):
            with self.subTest(text=text):
                self.assertTrue(same_ids, "token ids differ")
                self.assertTrue(same_sentences, "sentence splits differ")


if __name__ == "__main__":
    unittest.main()
