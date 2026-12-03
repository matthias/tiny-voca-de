"""ONNX export of the Vocos post-filter (``tiny_voca.vocos``).

    python -m tiny_voca.export_vocos --vocos weights/tiny-voca-de-vocos-big.pt --output tiny-voca-de-vocos-big.onnx [--fp16]

The graph is the whole of ``Vocos.forward``: audio in, marked audio out, so it runs behind the speech model's
ONNX graph (``tiny_voca.export``) with nothing in between. ONNX has no inverse STFT, and its STFT is not available
everywhere, so ``Exportable`` writes both as convolutions with one windowed DFT basis:

- the STFT (1024 / 256, periodic Hann, ``center=True`` with reflect padding) is a strided Conv over the padded
  audio, the inverse STFT a ConvTranspose of the same basis, divided by the overlap-added squared window and cut
  to the samples ``torch.istft`` returns;
- log-mel, the network (backbone, head, ``exp`` / clamp, ``cos`` / ``sin``) are as in ``Vocos``, with the
  complex spectrum kept as real and imaginary parts;
- the AI-generated mark is added before the inverse STFT as in ``Vocos.mark``: the pattern rows of
  ``watermark.pattern_spectrum`` times the envelope of the predicted spectrum (an AveragePool over 9 bins),
  ``watermark.LEVEL_DB`` below it. There is no input or option that leaves it out.

``--fp16`` stores the network's weights as float16 and casts them back to float32 when the graph is loaded: half
the download, float32 arithmetic. The DFT basis, filterbank and mark table stay float32.

Inputs
    audio  float32 [1, samples]   24 kHz, the speech model's output
Outputs
    audio  float32 [1, samples]   the same length, resynthesised and marked
"""
import argparse
import json
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from . import watermark
from .vocos import Vocos, load_vocos


class Exportable(nn.Module):
    """``Vocos.forward`` with operations every ONNX Runtime backend has (no STFT, no complex numbers)."""

    def __init__(self, vocos: Vocos):
        super().__init__()
        n, hop = vocos.n_fft, vocos.hop
        self.n_fft, self.hop, self.smooth_bins = n, hop, vocos.smooth_bins
        self.backbone, self.out = vocos.backbone, vocos.head.out
        bins = n // 2 + 1
        window = vocos.window.double()
        angle = 2 * math.pi * torch.outer(torch.arange(bins, dtype=torch.float64), torch.arange(n, dtype=torch.float64)) / n
        basis = torch.cat([torch.cos(angle), torch.sin(angle)]) * window                 # [2 * bins, n]
        self.register_buffer("basis", basis.float()[:, None], persistent=False)            # [2 * bins, 1, n]
        # irfft: bins 0 and n / 2 count once, the others twice (their mirror images); 1 / n; the sine part negated.
        scale = torch.full((bins,), 2.0 / n, dtype=torch.float64)
        scale[0] = scale[-1] = 1.0 / n
        self.register_buffer("inverse_scale", torch.cat([scale, -scale]).float()[None, :, None], persistent=False)
        self.register_buffer("window_square", (window ** 2).float()[None, None], persistent=False)
        self.register_buffer("filterbank", vocos.filterbank.T.contiguous(), persistent=False)   # [n_mels, bins]
        table = vocos.mark_table * 10 ** (watermark.LEVEL_DB / 20)                         # [rows, bins] complex
        self.register_buffer("mark_real", table.real.contiguous(), persistent=False)
        self.register_buffer("mark_imaginary", table.imag.contiguous(), persistent=False)

    def forward(self, audio):
        n, hop, bins = self.n_fft, self.hop, self.n_fft // 2 + 1
        length = audio.shape[-1]
        padded = F.pad(audio[:, None], (n // 2, n // 2), mode="reflect")                  # [1, 1, samples + n]
        spectrum = F.conv1d(padded, self.basis, stride=hop)                                # [1, 2 * bins, frames]
        real, imaginary = spectrum[:, :bins], spectrum[:, bins:]                           # imaginary part negated
        magnitude = torch.sqrt(real * real + imaginary * imaginary)
        mel = torch.log(torch.clamp(torch.matmul(self.filterbank, magnitude), min=1e-7))

        log_magnitude, phase = self.out(self.backbone(mel)).transpose(1, 2).chunk(2, dim=1)
        magnitude = torch.exp(log_magnitude).clamp(max=1e2)
        real, imaginary = magnitude * torch.cos(phase), magnitude * torch.sin(phase)       # [1, bins, frames]

        # The AI-generated mark, as Vocos.mark.
        power = (real * real + imaginary * imaginary).transpose(1, 2)                     # [1, frames, bins]
        k = self.smooth_bins
        envelope = torch.sqrt(F.avg_pool1d(power, k, 1, k // 2, count_include_pad=False)).transpose(1, 2)
        frames = real.shape[2]
        rows = torch.remainder(torch.arange(frames), self.mark_real.shape[0])
        real = real + envelope * self.mark_real.index_select(0, rows).T[None]
        imaginary = imaginary + envelope * self.mark_imaginary.index_select(0, rows).T[None]

        # Inverse STFT, as torch.istft(center=True): overlap-add, divided by the overlap-added squared window.
        signal = F.conv_transpose1d(torch.cat([real, imaginary], 1) * self.inverse_scale, self.basis, stride=hop)
        norm = F.conv_transpose1d(torch.ones_like(real[:, :1]), self.window_square, stride=hop)
        signal = (signal / torch.clamp(norm, min=1e-11))[:, 0, n // 2:]
        # torch.istft gives hop * (frames - 1) samples; Vocos.forward pads them with zeros to the input's length.
        kept = (torch.arange(length) < hop * (frames - 1)).to(signal.dtype)
        return signal[:, :length] * kept


def export(vocos, path, opset=17):
    model = Exportable(vocos).eval()
    with torch.no_grad():
        torch.onnx.export(model, (torch.randn(1, 24000) * 0.1,), str(path), input_names=["audio"],
                          output_names=["audio_out"], dynamic_axes={"audio": {1: "samples"}, "audio_out": {1: "samples"}},
                          opset_version=opset, do_constant_folding=True, dynamo=False)
    return share_constants(path)


def share_constants(path):
    """The exporter writes the DFT basis once per use (Conv and ConvTranspose); keep one copy (4 MB)."""
    import onnx

    model = onnx.load(str(path))
    first, renamed, nodes = {}, {}, []
    for node in model.graph.node:
        if node.op_type == "Constant" and node.attribute[0].name == "value" and len(node.attribute[0].t.raw_data) >= 4096:
            key = node.attribute[0].t.SerializeToString()
            if key in first:
                renamed[node.output[0]] = first[key]
                continue
            first[key] = node.output[0]
        nodes.append(node)
    for node in nodes:
        node.input[:] = [renamed.get(name, name) for name in node.input]
    del model.graph.node[:]
    model.graph.node.extend(nodes)
    onnx.save(model, str(path))
    return path


def store_fp16(vocos, path):
    """Rewrite the export at ``path`` with the network's weights stored as float16, cast to float32 at load."""
    import numpy as np
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    # A linear layer's weight is in the graph as it is (Gemm) or transposed (MatMul).
    weights = [p.detach().numpy() for p in vocos.parameters() if p.numel() >= 1024]
    wanted = {w.tobytes(): i for i, w in enumerate(weights)} | {np.ascontiguousarray(w.T).tobytes(): i for i, w in enumerate(weights)}
    model = onnx.load(str(path))
    graph = model.graph
    casts, kept, found = [], [], set()
    for tensor in graph.initializer:
        array = numpy_helper.to_array(tensor)
        if tensor.data_type == TensorProto.FLOAT and array.tobytes() in wanted:
            half = numpy_helper.from_array(array.astype(np.float16), tensor.name + "_fp16")
            kept.append(half)
            casts.append(helper.make_node("Cast", [half.name], [tensor.name], to=TensorProto.FLOAT, name=tensor.name + "_cast"))
            found.add(wanted[array.tobytes()])
        else:
            kept.append(tensor)
    if len(found) != len(weights):
        raise ValueError(f"found {len(found)} of {len(weights)} weights to store as float16")
    nodes = list(graph.node)
    del graph.initializer[:], graph.node[:]
    graph.initializer.extend(kept)
    graph.node.extend(casts + nodes)
    onnx.save(model, str(path))
    return path


def metadata(vocos, source):
    state = torch.load(source, map_location="cpu", weights_only=True)
    return {"sample_rate": watermark.SAMPLE_RATE, "size": state.get("size"), "n_fft": vocos.n_fft, "hop": vocos.hop,
            "inputs": ["audio"], "outputs": ["audio_out"]}


def main():
    parser = argparse.ArgumentParser(description="Export a tiny-voca-de Vocos post-filter to ONNX")
    parser.add_argument("--vocos", type=Path, required=True, help="tiny-voca-de-vocos-*.pt from the release")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fp16", action="store_true", help="Store the network's weights as float16 (float32 arithmetic)")
    args = parser.parse_args()
    vocos = load_vocos(args.vocos)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    export(vocos, args.output)
    if args.fp16:
        store_fp16(vocos, args.output)
    details = metadata(vocos, args.vocos) | {"fp16_weights": args.fp16}
    args.output.with_suffix(".json").write_text(json.dumps(details, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {args.output} ({args.output.stat().st_size / 1e6:.1f} MB) and {args.output.with_suffix('.json').name}")


if __name__ == "__main__":
    main()
