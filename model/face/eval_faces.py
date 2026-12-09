#!/usr/bin/env python3
# Copyright 2026 Arm Limited and/or its affiliates.
# SPDX-License-Identifier: Apache-2.0
"""How well the face recognition of face.py tells people apart, in float and int8.

    .venv/bin/python model/face/eval_faces.py [--pairs 6000] [--int8]

The test is the verification benchmark of Labeled Faces in the Wild (LFW,
http://vis-www.cs.umass.edu/lfw/): 6000 pairs of photos in ten folds, half of
them the same person, and the question for each pair is "the same person?".
Every photo goes the way a camera frame goes on the board: letterboxed to the
detector's input, the detector finds the face (the one nearest to the middle,
where LFW has its subject) and its five landmarks, face.py's face_crop
aligns the face by them, the embedder returns the embedding, and the pair's
cosine similarity is compared with a threshold. Reported:

  accuracy    the LFW protocol: the best threshold of nine folds applied to
              the tenth, averaged over the ten
  at T        accuracy, false accepts and false rejects at the application's
              threshold (face.py MATCH_THRESHOLD)

for the float modules and, with --int8, for the quantized programs of
FaceRecognition.pt2 (quantize_face.py), which create_ai_layer.py hands to
Vela (their fake quantization runs on the host, so this is the int8 accuracy
without the board). A photo in which the
detector finds no face counts as a wrong answer for its pairs.

LFW (the funneled images, 233 MB) is downloaded by scikit-learn into
model/face/.cache/lfw on first use.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

LFW = HERE / ".cache" / "lfw"


def lfw_pairs(count: int) -> list[tuple[Path, Path, bool]]:
    """The pairs of pairs.txt, fold by fold: (photo, photo, same person)."""
    home = LFW / "lfw_home"
    if not (home / "pairs.txt").is_file():
        import os

        import certifi
        from sklearn.datasets import fetch_lfw_pairs

        os.environ.setdefault("SSL_CERT_FILE", certifi.where())
        fetch_lfw_pairs(subset="10_folds", data_home=str(LFW), funneled=True)

    def photo(name: str, index: str) -> Path:
        return home / "lfw_funneled" / name / f"{name}_{int(index):04d}.jpg"

    pairs = []
    for line in (home / "pairs.txt").read_text().splitlines()[1:]:
        f = line.split()
        if len(f) == 3:
            pairs.append((photo(f[0], f[1]), photo(f[0], f[2]), True))
        elif len(f) == 4:
            pairs.append((photo(f[0], f[1]), photo(f[2], f[3]), False))
    return pairs[:count]


def find_faces(detector, photos: list[Path]) -> dict[Path, tuple[np.ndarray, np.ndarray | None]]:
    """Per photo: the detector's input and the face nearest to its middle, a row of face.decode() (None: no face)."""
    import cv2
    import torch

    import face

    found = {}
    for i, path in enumerate(photos):
        rgb = face.letterbox(cv2.imread(str(path)), face.IMAGE_SIZE)[0]
        with torch.no_grad():
            box, score, kpt = detector(face.to_input(rgb))
        faces = face.decode(box[0].numpy(), score[0].numpy(), kpt[0].numpy())
        middle = face.IMAGE_SIZE / 2
        best = min(faces, key=lambda d: ((d[0] + d[2]) / 2 - middle) ** 2 + ((d[1] + d[3]) / 2 - middle) ** 2, default=None)
        found[path] = (rgb, best)
        if (i + 1) % 1000 == 0:
            print(f"  detector: {i + 1} of {len(photos)} photos", flush=True)
    return found


def embed(embedder, found: dict, batch: bool) -> dict[Path, np.ndarray | None]:
    import torch

    import face

    paths = [p for p, (_, box) in found.items() if box is not None]
    crops = np.stack([face.face_crop(found[p][0], found[p][1]) for p in paths])
    out: dict[Path, np.ndarray | None] = {p: None for p in found}
    with torch.no_grad():
        step = 256 if batch else 1  # the quantized module is exported for one face
        e = np.concatenate([embedder(torch.from_numpy(crops[i : i + step]).float() / 255).numpy() for i in range(0, len(crops), step)])
    for p, v in zip(paths, face.normalize(e)):
        out[p] = v
    return out


def verify(pairs: list[tuple[Path, Path, bool]], embeddings: dict, threshold: float) -> dict:
    """LFW's ten-fold accuracy, and the numbers at the application's threshold. No face: similarity -1."""
    sim = np.array([float(embeddings[a] @ embeddings[b]) if embeddings[a] is not None and embeddings[b] is not None else -1.0 for a, b, _ in pairs])
    same = np.array([s for _, _, s in pairs])
    missing = np.array([embeddings[a] is None or embeddings[b] is None for a, b, _ in pairs])
    folds = np.arange(len(pairs)) * 10 // len(pairs)
    grid = np.arange(0.0, 0.8, 0.005)
    accuracies, thresholds = [], []
    for k in range(10):
        train, test = folds != k, folds == k
        best = grid[int(np.argmax([np.mean(((sim[train] > t) == same[train]) & ~missing[train]) for t in grid]))]
        thresholds.append(best)
        accuracies.append(np.mean(((sim[test] > best) == same[test]) & ~missing[test]))
    said = sim >= threshold
    return {
        "accuracy": float(np.mean(accuracies)),
        "std": float(np.std(accuracies)),
        "threshold": float(np.mean(thresholds)),
        "at": float(np.mean((said == same) & ~missing)),
        "false_accept": float(np.mean(said[~same])),
        "false_reject": float(np.mean(~said[same])),
        "no_face": int(sum(e is None for e in embeddings.values())),
        "same": float(np.mean(sim[same & ~missing])),
        "different": float(np.mean(sim[~same & ~missing])),
    }


def report(name: str, r: dict, threshold: float) -> None:
    print(
        f"{name}: accuracy {100 * r['accuracy']:.2f} % +- {100 * r['std']:.2f} (best threshold {r['threshold']:.3f}); "
        f"at {threshold:.2f}: {100 * r['at']:.2f} %, false accepts {100 * r['false_accept']:.2f} %, "
        f"false rejects {100 * r['false_reject']:.2f} %; mean similarity same {r['same']:.3f}, different {r['different']:.3f}; "
        f"photos without a face: {r['no_face']}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pairs", type=int, default=6000, help="the first N pairs (default: all 6000)")
    parser.add_argument("--int8", action="store_true", help="the quantized modules too")
    args = parser.parse_args()

    import face

    pairs = lfw_pairs(args.pairs)
    # Whole folds of 300 same and 300 different pairs each; verify() splits the list into ten parts.
    photos = sorted({p for a, b, _ in pairs for p in (a, b)})
    print(f"{len(pairs)} pairs, {len(photos)} photos")

    detector = face.YoloFaces(face.load_detection_model()).eval()
    embedder = face.FaceEmbedder().eval()
    if args.int8:
        from quantize_face import load_quantized

        detector_q, embedder_q = load_quantized()

    found = find_faces(detector, photos)
    report("float", verify(pairs, embed(embedder, found, True), face.MATCH_THRESHOLD), face.MATCH_THRESHOLD)
    if args.int8:
        found_q = find_faces(detector_q, photos)
        report("int8 ", verify(pairs, embed(embedder_q, found_q, False), face.MATCH_THRESHOLD), face.MATCH_THRESHOLD)


if __name__ == "__main__":
    main()
