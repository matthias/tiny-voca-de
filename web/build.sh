#!/usr/bin/env bash
# Fills web/models and web/vendor for the browser demo (both ignored by git). Run from anywhere; needs the
# package with the onnx extra (pip install -e '.[onnx]'), `npm install` in the repo root, and the release files in
# weights/: tiny-voca-de.pt (v0.1.1) and tiny-voca-de-vocos-big.pt (v0.1.2).
#   models/  tiny-voca-de.onnx + .json, de_symbols.json, tiny-voca-de-vocos-big.onnx (float16 weights) + .json
#   vendor/  espeak-ng.js + .wasm (npm espeak-ng 1.0.2, the build the model was trained on),
#            ONNX Runtime Web (WebAssembly and WebGPU builds)
set -euo pipefail
cd "$(dirname "$0")/.."
ORT_WEB=1.31.1
PYTHON=${PYTHON:-python}
mkdir -p web/models web/vendor
TINY_VOCA_FRONTEND=de TINY_VOCA_ESPEAK=wasm "$PYTHON" -m tiny_voca.export --checkpoint weights/tiny-voca-de.pt \
  --output web/models/tiny-voca-de.onnx
cp src/tiny_voca/de_symbols.json web/models/
"$PYTHON" -m tiny_voca.export_vocos --vocos weights/tiny-voca-de-vocos-big.pt --output web/models/tiny-voca-de-vocos-big.onnx --fp16
[ -d node_modules/espeak-ng ] || npm install
cp node_modules/espeak-ng/dist/espeak-ng.js node_modules/espeak-ng/dist/espeak-ng.wasm web/vendor/
TMP=$(mktemp -d)
(cd "$TMP" && npm init -y >/dev/null && npm install --silent "onnxruntime-web@$ORT_WEB")
D=$TMP/node_modules/onnxruntime-web/dist
cp "$D"/ort.wasm.min.mjs "$D"/ort.webgpu.min.mjs "$D"/ort-wasm-simd-threaded.{mjs,wasm} \
  "$D"/ort-wasm-simd-threaded.asyncify.{mjs,wasm} web/vendor/
rm -rf "$TMP"
ls -l web/models web/vendor
echo "serve the repo root, e.g. python -m http.server, and open http://localhost:8000/web/"
