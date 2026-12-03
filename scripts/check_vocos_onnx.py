"""Compare the Vocos post-filter's ONNX export (tiny_voca.export_vocos) with the PyTorch post-filter on German text.

    TINY_VOCA_FRONTEND=de python scripts/check_vocos_onnx.py --checkpoint weights/tiny-voca-de.pt \
        --vocos weights/tiny-voca-de-vocos-big.pt --onnx tiny-voca-de-vocos-big.onnx [--threads 4]

The sentences of check_onnx_de.py are spoken by the PyTorch model in both voices; the same audio then goes through
``Vocos`` and through the ONNX graph. Reported per voice: the worst signal-to-difference ratio in dB, the lowest
AI-generated mark score (``watermark.score``, detected from ``watermark.THRESHOLD``) of the ONNX output for
sentences of 1.5 s or more, and the ONNX post-filter's speed as audio seconds per second.
"""

import argparse
import json
import time

import numpy as np
import onnxruntime as ort
import torch

from check_onnx_de import CASES
from tiny_voca import watermark
from tiny_voca.infer import load_model, match_frontend, speak_text
from tiny_voca.vocos import load_vocos


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--vocos", required=True)
    parser.add_argument("--onnx", required=True)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    model = load_model(args.checkpoint)
    match_frontend(args.checkpoint)
    vocos = load_vocos(args.vocos)
    options = ort.SessionOptions()
    options.intra_op_num_threads = args.threads
    session = ort.InferenceSession(args.onnx, options, providers=["CPUExecutionProvider"])
    session.run(None, {"audio": np.zeros((1, watermark.SAMPLE_RATE), np.float32)})      # not timed: the first run sets up
    report = {}
    for voice in model.config.speakers:
        worst, lowest, seconds, spent = np.inf, np.inf, 0.0, 0.0
        for text, speed, shift, spread in CASES:
            audio, _ = speak_text(model, text, voice, speed, shift, pitch_range=spread)
            with torch.inference_mode():
                reference = vocos(audio[None])[0].numpy()
            start = time.perf_counter()
            output = session.run(None, {"audio": audio[None].numpy()})[0][0]
            spent += time.perf_counter() - start
            seconds += len(output) / watermark.SAMPLE_RATE
            worst = min(worst, 10 * np.log10(np.sum(reference ** 2) / np.sum((output - reference) ** 2)))
            if len(output) >= 1.5 * watermark.SAMPLE_RATE:      # detection needs about a second of audio
                lowest = min(lowest, watermark.score(output))
        report[voice] = {"worst_snr_db": round(float(worst), 1), "lowest_mark_score": round(float(lowest), 1),
                         "marked": bool(lowest >= watermark.THRESHOLD), "realtime": round(seconds / spent, 1)}
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
