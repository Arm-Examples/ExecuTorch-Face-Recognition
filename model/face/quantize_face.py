#!/usr/bin/env python3
# Copyright 2026 Arm Limited and/or its affiliates.
# SPDX-License-Identifier: Apache-2.0
"""Quantize the face detector and the face embedder into FaceRecognition.pt2.

    .venv/bin/python model/face/quantize_face.py

The archive is the `.pt2` input of the csolution's mlops: node
(cmsis-u85/cmsis-u85.csolution.yml). It holds two int8 programs, `detect`
(YOLO26n, trained on faces, with five landmarks) and `embed`
(MobileFaceNet), and create_ai_layer.py lowers both for the Ethos-U85 into
one .pte with two methods (cmsis-u85/ai_layer/).

The model-specific part of the export lives here, as the template's .pt2
contract wants it:

- Calibration (face.py): the detector on COCO128 images, those with the
  surest faces first; the embedder on the faces the float detector finds in
  them, aligned by their landmarks as on the board. The Arm quantizer's
  observers are moving averages, so the order matters: the first samples pin
  the ranges.
- The image input is int8. Both methods take the picture as the camera
  delivers it, one byte per colour, q = pixel - 128, which is RGB in [0, 1]
  at a scale of 1/255 with the zero point -128. The program starts with that
  dequantization, which the Ethos-U delegate takes in: no float picture
  (2 MB at 416x416) and no quantization on the CPU.
- The outputs stay float: the CPU dequantizes the detector's 50 k values and
  the embedding, which is little work.
- constant_methods.json carries the input sizes and the anchors, which the
  firmware checks against its own.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
from torch import nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import face  # noqa: E402

OUTPUT = HERE / "FaceRecognition.pt2"
# The picture as int8: q = pixel - 128 = round(x / (1/255)) - 128 for x = pixel / 255.
INPUT_SCALE = 1.0 / 255.0
INPUT_ZERO_POINT = -128


class Int8Image(nn.Module):
    """A float module behind an int8 picture input (q = pixel - 128)."""

    def __init__(self, inner: nn.Module) -> None:
        super().__init__()
        self.inner = inner

    def forward(self, image: torch.Tensor):
        x = torch.ops.quantized_decomposed.dequantize_per_tensor.default(
            image, INPUT_SCALE, INPUT_ZERO_POINT, -128, 127, torch.int8
        )
        return self.inner(x)


def to_int8(sample: torch.Tensor) -> torch.Tensor:
    """A float picture in [0, 1] as the int8 input."""
    return torch.clamp(torch.round(sample / INPUT_SCALE) + INPUT_ZERO_POINT, -128, 127).to(torch.int8)


def quantize(module: nn.Module, samples: list[tuple[torch.Tensor]]) -> torch.export.ExportedProgram:
    """PT2E int8 quantization for the Ethos-U85, calibrated in the samples' order."""
    from executorch.backends.arm.ethosu import EthosUCompileSpec
    from executorch.backends.arm.quantizer import EthosUQuantizer, get_symmetric_quantization_config
    from torchao.quantization.pt2e.quantize_pt2e import convert_pt2e, prepare_pt2e

    model = Int8Image(module).eval()
    inputs = [(to_int8(s[0]),) for s in samples]
    example = inputs[0]
    graph = torch.export.export(model, example).module(check_guards=False)
    quantizer = EthosUQuantizer(EthosUCompileSpec(target="ethos-u85-256"))
    quantizer.set_global(get_symmetric_quantization_config(is_per_channel=True))
    prepared = prepare_pt2e(graph, quantizer)
    with torch.no_grad():
        for sample in inputs:
            prepared(*sample)
    program = torch.export.export(convert_pt2e(prepared), example)
    # The stack traces name the files of this machine (the workspace, the
    # Python environment): the .pt2 is committed, so it keeps none of them.
    for node in program.graph.nodes:
        node.meta.pop("stack_trace", None)
    return program


def load_quantized(path: Path = OUTPUT) -> tuple:
    """(detect, embed) of the archive as host modules that take a float picture in [0, 1], for eval_faces.py --int8."""
    import torchao.quantization.quant_primitives  # noqa: F401 (registers the quantized_decomposed ops)
    from torch.export.pt2_archive._package import load_pt2

    programs = load_pt2(path).exported_programs

    class Runner:
        def __init__(self, program) -> None:
            self.module = program.module(check_guards=False)

        def __call__(self, picture: torch.Tensor):
            return self.module(to_int8(picture))

    return Runner(programs["detect"]), Runner(programs["embed"])


def main() -> None:
    from torch.export.pt2_archive._package import package_pt2

    torch.manual_seed(0)
    methods = face.get_face_methods()
    programs = {name: quantize(module, samples) for name, (module, samples) in methods.items()}
    constants = {
        "DETECT_SIZE": face.IMAGE_SIZE,
        "DETECT_ANCHORS": face.num_anchors(face.IMAGE_SIZE),
        "EMBED_SIZE": face.FACE_SIZE,
        "EMBED_DIM": face.EMBEDDING,
    }
    package_pt2(
        OUTPUT,
        exported_programs=programs,
        extra_files={"constant_methods.json": json.dumps(constants)},
    )
    print(f"[face] wrote {OUTPUT}: methods {', '.join(programs)}, constants {constants}")


if __name__ == "__main__":
    main()
