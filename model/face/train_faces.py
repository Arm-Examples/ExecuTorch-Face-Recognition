#!/usr/bin/env python3
# Copyright 2026 Arm Limited and/or its affiliates.
# SPDX-License-Identifier: Apache-2.0
"""Train YOLO26n without its attention blocks as a face detector with landmarks on WIDER FACE.

    python model/face/train_faces.py prepare          # images and labels -> tmp/train_faces/
    python model/face/train_faces.py train [--epochs 25]
    python model/face/train_faces.py train --resume   # continue an interrupted run from its last.pt

yolo26n-noattn-face.yaml is the YOLO26n pose model with plain C3k2
blocks in place of its two attention blocks (the whole network then runs on
the Ethos-U as one command stream), one class, the face, and five keypoints
per face: the eyes, the nose and the corners of the mouth. The recognition
needs them: the embedder was trained on faces warped onto a fixed five-point
template, and from a box alone it tells people apart far worse
(eval_faces.py). The weights of the backbone and the neck start from
the COCO-trained yolo26n.pt.

Data (prepare): the training images of WIDER FACE
(http://shuoyang1213.me/WIDERFACE/, the archive from the Hugging Face copy
CUHK-CSE/wider_face) with the annotations of RetinaFace (Deng et al.,
arXiv 1905.00641): the WIDER FACE boxes, and for the faces large and clear
enough the five landmarks, marked by hand (label.txt from the Hugging Face
copy yuuMQ/Retinaface_WiderFaceDataset). Every VAL_EVERY-th image is the
validation set, because the landmarks exist for the training images only.
The boxes smaller than MIN_FACE pixels once the picture is scaled to the
model's input size are left out: nobody can recognize a face of four pixels,
and the detector need not find it. A face without landmarks keeps its box,
its keypoints count as not labelled.

WIDER FACE is for non-commercial research (the Hugging Face copy is tagged
CC BY-NC-ND 4.0); the weights trained on it, yolo26n-noattn-faces.pt,
carry that origin.

Train: Ultralytics on this Mac's GPU (MPS), 416 x 416, batch 32. The best
weights are copied to yolo26n-noattn-faces.pt (committed), which
face.py then uses.
"""

from __future__ import annotations

import argparse
import sys
import urllib.request
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORK = HERE.parent.parent / "tmp" / "train_faces"
DOWNLOAD = WORK / "download"
MODEL_YAML = HERE / "yolo26n-noattn-face.yaml"
WEIGHTS = HERE / ".cache" / "yolo26n.pt"
INSTALLED = HERE / "yolo26n-noattn-faces.pt"  # face.py's default, committed
IMAGES_URL = "https://huggingface.co/datasets/CUHK-CSE/wider_face/resolve/main/data/WIDER_train.zip"
LABELS_URL = "https://huggingface.co/datasets/yuuMQ/Retinaface_WiderFaceDataset/resolve/main/widerface/train/label.txt"
IMAGE_SIZE = 416
MIN_FACE = 4.0  # pixels at IMAGE_SIZE
VAL_EVERY = 20
FLIP = [1, 0, 2, 4, 3]  # the landmarks of the mirrored face: the eyes and the mouth corners change sides


def fetch(url: str, dest: Path) -> Path:
    if not dest.is_file():
        dest.parent.mkdir(parents=True, exist_ok=True)
        print(f"downloading {url}")
        urllib.request.urlretrieve(url, dest)
    return dest


def annotations(text: str) -> dict[str, list[list[float]]]:
    """RetinaFace's label.txt: "# <image>", then per face x y w h, five landmarks as x y flag (-1 -1 -1: none), blur."""
    out: dict[str, list[list[float]]] = {}
    name = None
    for line in text.splitlines():
        if line.startswith("#"):
            name = line[1:].strip()
            out[name] = []
        elif line.strip() and name is not None:
            out[name].append([float(v) for v in line.split()])
    return out


def prepare() -> None:
    from PIL import Image

    extracted = WORK / "images" / "all"
    with zipfile.ZipFile(fetch(IMAGES_URL, DOWNLOAD / "WIDER_train.zip")) as z:
        prefix = "WIDER_train/images/"
        for info in z.infolist():
            if info.is_dir() or not info.filename.startswith(prefix) or ".." in info.filename:
                continue
            dest = extracted / info.filename[len(prefix):]
            if not dest.is_file():
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(z.read(info))
    faces = annotations(fetch(LABELS_URL, DOWNLOAD / "retinaface" / "label.txt").read_text())

    total = kept = marked = 0
    lists: dict[str, list[str]] = {"train": [], "val": []}
    for index, (name, rows) in enumerate(sorted(faces.items())):
        with Image.open(extracted / name) as im:
            w, h = im.size
        scale = IMAGE_SIZE / max(w, h)
        lines = []
        for row in rows:
            x, y, bw, bh = row[:4]
            total += 1
            if bw <= 0 or bh <= 0 or max(bw, bh) * scale < MIN_FACE:
                continue
            kept += 1
            points = row[4:19] if len(row) >= 19 and row[4] >= 0 else None
            marked += points is not None
            keypoints = []
            for k in range(5):
                if points is None:
                    keypoints.append("0 0 0")
                else:
                    px, py, hidden = points[3 * k : 3 * k + 3]
                    keypoints.append(f"{min(max(px / w, 0), 1):.6f} {min(max(py / h, 0), 1):.6f} {1 if hidden > 0 else 2}")
            lines.append(f"0 {(x + bw / 2) / w:.6f} {(y + bh / 2) / h:.6f} {bw / w:.6f} {bh / h:.6f} " + " ".join(keypoints))
        # Ultralytics finds the labels of images/<...> under labels/<...>.
        label = WORK / "labels" / "all" / Path(name).with_suffix(".txt")
        label.parent.mkdir(parents=True, exist_ok=True)
        label.write_text("\n".join(lines) + ("\n" if lines else ""))
        lists["val" if index % VAL_EVERY == 0 else "train"].append(str(extracted / name))
    for split, images in lists.items():
        (WORK / f"{split}.txt").write_text("\n".join(images) + "\n")
    print(f"{len(lists['train'])} training and {len(lists['val'])} validation images")
    print(f"{kept} of {total} faces kept (at least {MIN_FACE:g} pixels at {IMAGE_SIZE}), {marked} of them with landmarks")

    import yaml

    (WORK / "faces.yaml").write_text(
        yaml.safe_dump(
            {"path": str(WORK), "train": "train.txt", "val": "val.txt", "names": {0: "face"}, "kpt_shape": [5, 3], "flip_idx": FLIP}
        )
    )


def train(epochs: int, batch: int, resume: bool) -> None:
    from ultralytics import YOLO

    if resume:
        YOLO(str(WORK / "runs" / "noattn" / "weights" / "last.pt")).train(resume=True)
        install()
        return
    model = YOLO(str(MODEL_YAML)).load(str(WEIGHTS))
    model.train(
        data=str(WORK / "faces.yaml"),
        imgsz=IMAGE_SIZE,
        epochs=epochs,
        batch=batch,
        device="mps",
        workers=8,
        amp=False,
        project=str(WORK / "runs"),
        name="noattn",
        exist_ok=True,
    )
    install()


def install() -> None:
    """The best weights next to this file, where face.py takes them from."""
    import shutil

    best = WORK / "runs" / "noattn" / "weights" / "best.pt"
    shutil.copyfile(best, INSTALLED)
    print(f"installed {best} as {INSTALLED}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("prepare")
    t = sub.add_parser("train")
    t.add_argument("--epochs", type=int, default=25)
    t.add_argument("--batch", type=int, default=32)
    t.add_argument("--resume", action="store_true")
    sub.add_parser("install")
    args = parser.parse_args()
    if args.command == "prepare":
        prepare()
    elif args.command == "install":
        install()
    else:
        train(args.epochs, args.batch, args.resume)


if __name__ == "__main__":
    sys.exit(main())
