#!/usr/bin/env python3
# Copyright 2026 Arm Limited and/or its affiliates.
# SPDX-License-Identifier: Apache-2.0
"""Write the test image of the face recognition as a C array: cmsis-u85/src/test_image.c.

    .venv/bin/python model/face/make_test_image.py [<same person 1> <same person 2> <somebody else>]

Three faces on one model input (face.py: IMAGE_SIZE): the same person
from two different photos, the first one the largest, and somebody else. The
application without a camera (the Corstone-320 FVP) enrols the largest
face of the first frame and passes when it then knows that person in the
second photo too and not in the third.

Each argument is an image file or a URL. The defaults are NASA portraits
from Wikimedia Commons, in the public domain: Sunita Williams in 2004 and in
2018, and Peggy Whitson. The generated file is committed; run this again
only to change the picture.

The float detector finds the face in each photo; a square of TILE_FACE times
its size around it becomes a tile of the picture. The script prints what the
float models make of the result, the reference for the board: the faces, and
the cosine similarity of each with the first.
"""

from __future__ import annotations

import ssl
import sys
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
SRC = HERE.parent.parent / "cmsis-u85" / "src"

COMMONS = "https://commons.wikimedia.org/wiki/Special:FilePath/{name}?width=960"
DEFAULT = (
    COMMONS.format(name=urllib.parse.quote("Sunita Williams.jpg")),
    COMMONS.format(name=urllib.parse.quote("Sunita Williams in 2018.jpg")),
    COMMONS.format(name=urllib.parse.quote("Peggy Whitson.jpg")),
)
# The tiles on the 416 x 416 picture: left, top, side.
TILES = ((0, 0, 232), (232, 24, 184), (116, 232, 184))
TILE_FACE = 2.0  # a tile shows this many face sizes


def fetch(source: str) -> bytes:
    if "://" not in source:
        return Path(source).read_bytes()
    import certifi

    context = ssl.create_default_context(cafile=certifi.where())
    request = urllib.request.Request(source, headers={"User-Agent": "face-test-image/1.0"})
    with urllib.request.urlopen(request, context=context) as response:
        return response.read()


def main() -> None:
    import cv2
    import torch

    import face

    if len(sys.argv) not in (1, 4):
        sys.exit(__doc__)
    sources = sys.argv[1:] or DEFAULT
    size = face.IMAGE_SIZE
    detector = face.YoloFaces(face.load_detection_model()).eval()
    embedder = face.FaceEmbedder().eval()

    def faces(rgb: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            box, score, kpt = detector(face.to_input(rgb))
        return face.decode(box[0].numpy(), score[0].numpy(), kpt[0].numpy())

    picture = np.full((size, size, 3), face.LETTERBOX_FILL, np.uint8)
    for source, (left, top, side) in zip(sources, TILES):
        bgr = cv2.imdecode(np.frombuffer(fetch(source), np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            sys.exit(f"{source}: not an image")
        rgb, scale, (px, py) = face.letterbox(bgr, size)
        found = faces(rgb)
        if len(found) == 0:
            sys.exit(f"{source}: no face found")
        f = max(found, key=lambda d: (d[2] - d[0]) * (d[3] - d[1]))
        # The face in the photo's own pixels, and the square around it.
        x1, y1, x2, y2 = (f[0] - px) / scale, (f[1] - py) / scale, (f[2] - px) / scale, (f[3] - py) / scale
        crop = TILE_FACE * max(x2 - x1, y2 - y1)
        s = crop / side
        m = np.array([[s, 0, (x1 + x2) / 2 - crop / 2], [0, s, (y1 + y2) / 2 - crop / 2]], np.float32)
        tile = cv2.warpAffine(
            cv2.GaussianBlur(bgr, (0, 0), max(s / 2, 0.01)) if s > 1 else bgr,
            m,
            (side, side),
            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_REPLICATE,
        )
        picture[top : top + side, left : left + side] = tile[:, :, ::-1]

    found = faces(picture)
    centres = [((l + s / 2), (t + s / 2)) for l, t, s in TILES]
    order = [int(np.argmin([(c[0] - (d[0] + d[2]) / 2) ** 2 + (c[1] - (d[1] + d[3]) / 2) ** 2 for d in found])) for c in centres]
    if len(found) != 3 or sorted(order) != [0, 1, 2]:
        sys.exit(f"the float detector finds {len(found)} faces in the picture, not one per tile")
    found = found[order]
    areas = [(d[2] - d[0]) * (d[3] - d[1]) for d in found]
    if areas[0] <= max(areas[1:]):
        sys.exit("the first face is not the largest: the application would enrol another one")
    with torch.no_grad():
        crops = np.stack([face.face_crop(picture, d) for d in found])
        e = face.normalize(embedder(torch.from_numpy(crops).float() / 255).numpy())
    similarity = e @ e[0]
    reference = [
        f"face x1 {d[0]:.0f} y1 {d[1]:.0f} x2 {d[2]:.0f} y2 {d[3]:.0f} score {d[4]:.2f}, eyes at {d[5]:.0f},{d[6]:.0f} and {d[7]:.0f},{d[8]:.0f}, "
        f"similarity with the first {s:.2f}"
        for d, s in zip(found, similarity)
    ]
    print("float models on the host:", *reference, sep="\n  ")
    if not (similarity[1] >= face.MATCH_THRESHOLD > similarity[2]):
        sys.exit(f"the float embedder does not tell the faces apart at the threshold {face.MATCH_THRESHOLD}")

    data = picture.tobytes()
    rows = [", ".join(f"0x{b:02x}" for b in data[i : i + 24]) for i in range(0, len(data), 24)]
    comment = "\n".join(f"//   {r}" for r in reference)
    listing = "\n".join(f"//   {s}" for s in sources)
    (SRC / "test_image.c").write_text(
        "// Generated by model/face/make_test_image.py -- do not edit.\n"
        f"// Three faces on {size} x {size}, RGB888: the same person twice, and somebody else, from\n{listing}\n"
        f"// The float models on the host find:\n{comment}\n"
        '#include "test_image.h"\n'
        f"__attribute__((aligned(16))) const unsigned char test_image[{len(data)}] = {{\n  "
        + ",\n  ".join(rows)
        + "\n};\n",
        newline="\n",
    )
    (SRC / "test_image.h").write_text(
        "// Generated by model/face/make_test_image.py -- do not edit.\n"
        "#pragma once\n"
        f"#define TEST_IMAGE_SIZE {size}\n"
        "#ifdef __cplusplus\n"
        'extern "C" {\n'
        "#endif\n"
        "extern const unsigned char test_image[];  // TEST_IMAGE_SIZE x TEST_IMAGE_SIZE x 3, RGB888\n"
        "#ifdef __cplusplus\n"
        "}\n"
        "#endif\n",
        newline="\n",
    )
    print(f"wrote {SRC / 'test_image.c'} ({len(data)} bytes)")


if __name__ == "__main__":
    main()
