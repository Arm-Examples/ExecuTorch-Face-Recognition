# Copyright 2026 Arm Limited and/or its affiliates.
# SPDX-License-Identifier: Apache-2.0
#
# MobileFaceNet below follows the layer layout of foamliu/MobileFaceNet
# (Apache-2.0, https://github.com/foamliu/MobileFaceNet) so that its released
# weights load unchanged.
"""Face recognition on the Ethos-U85: a YOLO26n face detector and a MobileFaceNet embedder.

Two methods in one ExecuTorch program, both whole on the NPU:

  detect: the YOLO26n pose model without attention, trained on WIDER FACE
          with five landmarks per face (train_faces.py,
          yolo26n-noattn-faces.pt), cut at its NMS-free one-to-one head
          (yolo.py):

            image  int8 (1, S, S, 3)   RGB in [0, 1], interleaved, S = IMAGE_SIZE
            -> box int8 (1, N, 4)      left, top, right, bottom distances from
                                       each anchor, in anchor strides
            -> cls int8 (1, N, 1)      sigmoid face score
            -> kpt int8 (1, N, 10)     x, y of the left eye, the right eye, the
                                       nose and the left and right corner of
                                       the mouth (left as the picture shows
                                       it), relative to the anchor, in strides

          The N anchors are the cells of the stride 8 and 16 maps, row by row,
          stride 8 first (the model has no stride 32 output: with it the
          program does not fit the MRAM, yolo26n-noattn-face.yaml). The CPU
          (cmsis-u85/src/detector.cpp) thresholds the scores and turns the
          distances into boxes and points.

  embed:  MobileFaceNet (Chen et al., arXiv 1804.07573), the weights of
          foamliu/MobileFaceNet (trained on the refined MS-Celeb-1M with the
          ArcFace loss, 99.48 % on LFW there, with a mirrored copy of each face):

            face   int8 (1, F, F, 3)   RGB in [0, 1], interleaved, F = FACE_SIZE
            -> embedding int8 (1, EMBEDDING)

          The CPU (cmsis-u85/src/recognizer.c) turns, scales and moves each detected
          face so that its five landmarks land on the template the embedder
          was trained with (TEMPLATE, align below), F x F, normalizes the
          embedding to length 1 and compares it with the enrolled ones by
          their dot product, the cosine similarity.

The landmarks are what makes the recognition work: the embedder's last layer
weighs every position of its 7 x 7 map on its own, so it wants the eyes and
the mouth where they were in training. A square placed on the box alone, the
best one of a sweep over its size and place, gave 91 % on the first 1200
pairs of LFW; the faces aligned by their landmarks give the accuracy
eval_faces.py reports.

The outputs are anchor-major, (1, N, 4), (1, N, 1) and (1, N, 10), which is
the NPU's NHWC order flattened.
"""

from __future__ import annotations

import hashlib
import os
import urllib.request
from pathlib import Path

import numpy as np
import torch
from torch import nn

from yolo import (  # noqa: F401  (re-exported for the scripts next to this file)
    LETTERBOX_FILL,
    STRIDES,
    anchors,
    coco128_images,
    letterbox,
    num_anchors,
    to_input,
)
import yolo

CLASS_NAMES = ["face"]
IMAGE_SIZE = int(os.environ.get("YOLO_IMGSZ", "416"))  # the detector's square input, a multiple of 32
FACE_SIZE = 112  # the embedder's square input
EMBEDDING = 128
CALIBRATION_IMAGES = 64
CALIBRATION_FACES = 96
SCORE_THRESHOLD = 0.35  # cmsis-u85/src/detector.cpp kScoreThreshold

# Where the five landmarks are in the embedder's input (pixel indices of the
# F x F face): the template of the aligned training faces (ArcFace's, as
# foamliu/MobileFaceNet's align_faces.py uses it). cmsis-u85/src/recognizer.c has the
# same numbers.
TEMPLATE = np.array(
    [[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366], [41.5493, 92.3655], [70.7299, 92.2041]], np.float32
)
# A match: cosine similarity of two embeddings at or above this (eval_faces.py).
MATCH_THRESHOLD = 0.40

CACHE = Path(__file__).resolve().parent / ".cache"

# The detector's weights: FACE_WEIGHTS, else yolo26n-noattn-faces.pt next to this file.
TRAINED = Path(__file__).resolve().parent / "yolo26n-noattn-faces.pt"
WEIGHTS = os.environ.get("FACE_WEIGHTS") or str(TRAINED)

# The embedder's weights: downloaded once into .cache/ next to this file, checked by hash.
EMBEDDER_URL = "https://github.com/foamliu/MobileFaceNet/releases/download/v1.0/mobilefacenet.pt"
EMBEDDER_SHA256 = "90a00ba1d8b0b688af3deb731ed53dca582e6106805d1bc3cfdef55f570493f4"
# What foamliu/MobileFaceNet trains with (torchvision's ImageNet normalization).
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


# ---------------------------------------------------------------------------
# The detector.
# ---------------------------------------------------------------------------
class YoloFaces(nn.Module):
    """The YOLO26n pose model up to the raw one-to-one head outputs; see the module docstring."""

    def __init__(self, detection_model: nn.Module) -> None:
        super().__init__()
        self.layers = detection_model.model[:-1]
        self.save = set(detection_model.save)
        head = detection_model.model[-1]
        self.from_ = list(head.f)
        self.box_head = head.one2one_cv2
        self.cls_head = head.one2one_cv3
        assert self.cls_head[0][-1].out_channels == len(CLASS_NAMES), "the weights are not a one-class face detector"
        assert tuple(head.kpt_shape)[0] == len(TEMPLATE), "the weights have no five face landmarks"
        self.kpt_features = head.one2one_cv4
        # Of each keypoint's channels (x, y and, in training, its visibility) the position only.
        dims = tuple(head.kpt_shape)[1]
        keep = [k * dims + d for k in range(len(TEMPLATE)) for d in (0, 1)]
        self.kpt_head = nn.ModuleList()
        for full in head.one2one_cv4_kpts:
            xy = nn.Conv2d(full.in_channels, len(keep), kernel_size=1, bias=True)
            xy.weight.data = full.weight.data[keep].clone()
            xy.bias.data = full.bias.data[keep].clone()
            self.kpt_head.append(xy)

    def forward(self, image: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = image.permute(0, 3, 1, 2)  # NHWC -> NCHW
        saved: list[torch.Tensor | None] = []
        for m in self.layers:
            if m.f != -1:
                x = saved[m.f] if isinstance(m.f, int) else [x if j == -1 else saved[j] for j in m.f]
            x = m(x)
            saved.append(x if m.i in self.save else None)
        feats = [saved[j] for j in self.from_]

        # Anchor-major: each map's NHWC order flattened, (1, N, 4), (1, N, 1) and (1, N, 10).
        def anchor_major(heads, maps):
            return torch.cat([h(f).permute(0, 2, 3, 1).flatten(1, 2) for h, f in zip(heads, maps)], dim=1)

        box = anchor_major(self.box_head, feats)
        cls = anchor_major(self.cls_head, feats)
        kpt = anchor_major(self.kpt_head, [f(x) for f, x in zip(self.kpt_features, feats)])
        return box, torch.sigmoid(cls), kpt


def load_detection_model(weights: str | Path | None = None) -> nn.Module:
    weights = weights or WEIGHTS
    if not Path(weights).is_file():
        raise SystemExit(f"{weights}: no face detector weights; train them with train_faces.py")
    print(f"[face] detector weights: {weights}")
    return yolo.load_detection_model(weights)


def _iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    w = np.minimum(a[2], b[:, 2]) - np.maximum(a[0], b[:, 0])
    h = np.minimum(a[3], b[:, 3]) - np.maximum(a[1], b[:, 1])
    inter = np.clip(w, 0, None) * np.clip(h, 0, None)
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]) - inter)


def decode(
    box: np.ndarray, score: np.ndarray, kpt: np.ndarray, threshold: float = SCORE_THRESHOLD, size: int | None = None
) -> np.ndarray:
    """Head outputs of one image, (N, 4), (N, 1) and (N, 10), to faces (K, 15), strongest first:
    x1, y1, x2, y2 in input pixels, the score, and x, y of the five landmarks.

    What cmsis-u85/src/detector.cpp does on the board: the threshold, the boxes and
    the points, and an IoU check that drops the rare duplicate of the
    NMS-free head."""
    size = size or IMAGE_SIZE
    centre, stride = anchors(size)
    conf = score[:, 0]
    keep = np.nonzero(conf > threshold)[0]
    keep = keep[np.argsort(-conf[keep], kind="stable")]
    ltrb = box[keep]
    c = centre[keep]
    xyxy = np.concatenate([c - ltrb[:, :2], c + ltrb[:, 2:]], 1) * stride[keep, None]
    points = (kpt[keep].reshape(-1, 5, 2) + c[:, None, :]) * stride[keep, None, None]
    faces = np.concatenate([xyxy, conf[keep, None], points.reshape(-1, 10)], 1)
    kept: list[np.ndarray] = []
    for f in faces:
        if not kept or _iou(f, np.stack(kept)).max() <= 0.70:
            kept.append(f)
    return np.stack(kept) if kept else np.zeros((0, 15), np.float32)


# ---------------------------------------------------------------------------
# The embedder.
# ---------------------------------------------------------------------------
class ConvBNReLU(nn.Sequential):
    def __init__(self, inp: int, out: int, kernel_size: int = 3, stride: int = 1, groups: int = 1) -> None:
        super().__init__(
            nn.Conv2d(inp, out, kernel_size, stride, (kernel_size - 1) // 2, groups=groups, bias=False),
            nn.BatchNorm2d(out),
            nn.ReLU6(),
        )


class DepthwiseSeparableConv(nn.Module):
    def __init__(self, inp: int, out: int) -> None:
        super().__init__()
        self.depthwise = nn.Conv2d(inp, inp, 3, padding=1, groups=inp, bias=False)
        self.pointwise = nn.Conv2d(inp, out, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(inp)
        self.bn2 = nn.BatchNorm2d(out)
        self.relu = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.relu(self.bn1(self.depthwise(x)))
        return self.relu(self.bn2(self.pointwise(x)))


class GDConv(nn.Module):
    """The global depthwise convolution: one 7 x 7 kernel per channel over the whole 7 x 7 map."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.depthwise = nn.Conv2d(channels, channels, 7, groups=channels, bias=False)
        self.bn = nn.BatchNorm2d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.bn(self.depthwise(x))


class InvertedResidual(nn.Module):
    def __init__(self, inp: int, out: int, stride: int, expand: int) -> None:
        super().__init__()
        hidden = inp * expand
        self.residual = stride == 1 and inp == out
        layers: list[nn.Module] = [ConvBNReLU(inp, hidden, kernel_size=1)] if expand != 1 else []
        layers += [ConvBNReLU(hidden, hidden, stride=stride, groups=hidden), nn.Conv2d(hidden, out, 1, bias=False), nn.BatchNorm2d(out)]
        self.conv = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.conv(x) if self.residual else self.conv(x)


class MobileFaceNet(nn.Module):
    """(B, 3, 112, 112) normalized RGB -> (B, 128); 1.0 M parameters, 0.23 GMAC."""

    SETTING = ((2, 64, 5, 2), (4, 128, 1, 2), (2, 128, 6, 1), (4, 128, 1, 2), (2, 128, 2, 1))  # expand, channels, blocks, stride

    def __init__(self) -> None:
        super().__init__()
        self.conv1 = ConvBNReLU(3, 64, stride=2)
        self.dw_conv = DepthwiseSeparableConv(64, 64)
        features, inp = [], 64
        for t, c, n, s in self.SETTING:
            for i in range(n):
                features.append(InvertedResidual(inp, c, s if i == 0 else 1, t))
                inp = c
        self.features = nn.Sequential(*features)
        self.conv2 = ConvBNReLU(inp, 512, kernel_size=1)
        self.gdconv = GDConv(512)
        self.conv3 = nn.Conv2d(512, EMBEDDING, 1)
        self.bn = nn.BatchNorm2d(EMBEDDING)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(self.dw_conv(self.conv1(x)))
        x = self.bn(self.conv3(self.gdconv(self.conv2(x))))
        return x.flatten(1)


def _fold_batchnorm(module: nn.Module) -> None:
    """Every Conv2d followed by its BatchNorm2d into one convolution with a bias (the network is in eval mode)."""
    from torch.nn.utils.fusion import fuse_conv_bn_eval

    for child in module.children():
        _fold_batchnorm(child)
    if isinstance(module, nn.Sequential):
        for i in range(len(module) - 1):
            if isinstance(module[i], nn.Conv2d) and isinstance(module[i + 1], nn.BatchNorm2d):
                module[i], module[i + 1] = fuse_conv_bn_eval(module[i], module[i + 1]), nn.Identity()
    for conv, bn in (("depthwise", "bn1"), ("pointwise", "bn2"), ("depthwise", "bn"), ("conv3", "bn")):
        if isinstance(getattr(module, conv, None), nn.Conv2d) and isinstance(getattr(module, bn, None), nn.BatchNorm2d):
            setattr(module, conv, fuse_conv_bn_eval(getattr(module, conv), getattr(module, bn)))
            setattr(module, bn, nn.Identity())


def embedder_weights() -> Path:
    path = CACHE / "mobilefacenet.pt"
    if not path.is_file():
        import ssl

        import certifi

        CACHE.mkdir(exist_ok=True)
        print(f"[face] downloading {EMBEDDER_URL}")
        context = ssl.create_default_context(cafile=certifi.where())
        with urllib.request.urlopen(EMBEDDER_URL, context=context) as response:
            path.write_bytes(response.read())
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != EMBEDDER_SHA256:
        raise SystemExit(f"{path}: SHA-256 {digest}, expected {EMBEDDER_SHA256}")
    return path


class FaceEmbedder(nn.Module):
    """MobileFaceNet behind the application's input: (1, F, F, 3) RGB in [0, 1] -> (1, EMBEDDING), not normalized."""

    def __init__(self, net: MobileFaceNet | None = None) -> None:
        super().__init__()
        if net is None:
            net = MobileFaceNet()
            net.load_state_dict(torch.load(embedder_weights(), map_location="cpu", weights_only=True))
        net.eval()
        _fold_batchnorm(net)
        self.net = net
        self.register_buffer("mean", torch.tensor(MEAN).view(1, 3, 1, 1))
        self.register_buffer("inv_std", (1.0 / torch.tensor(STD)).view(1, 3, 1, 1))

    def forward(self, face: torch.Tensor) -> torch.Tensor:
        x = face.permute(0, 3, 1, 2)  # NHWC -> NCHW
        return self.net((x - self.mean) * self.inv_std)


def align(points: np.ndarray) -> np.ndarray:
    """The similarity transform (turn, scale, move) that takes a face's five landmarks, (5, 2) in
    input pixels, onto TEMPLATE in the least-squares sense: (2, 3), [x', y'] = M [x, y, 1] for pixel indices."""
    p = points.reshape(5, 2).astype(np.float64) - 0.5  # a pixel's index is its centre's coordinate - 0.5
    q = TEMPLATE.astype(np.float64)
    pm, qm = p.mean(0), q.mean(0)
    pc, qc = p - pm, q - qm
    d = (pc**2).sum()
    a = (pc * qc).sum() / d
    b = (pc[:, 0] * qc[:, 1] - pc[:, 1] * qc[:, 0]).sum() / d
    m = np.array([[a, -b], [b, a]])
    return np.concatenate([m, (qm - m @ pm)[:, None]], 1).astype(np.float32)


def face_crop(rgb: np.ndarray, face: np.ndarray) -> np.ndarray:
    """The embedder's input for one face of decode(): aligned by its landmarks, bilinear, FACE_SIZE x FACE_SIZE RGB uint8.

    What cmsis-u85/src/recognizer.c does; outside the picture the nearest edge pixel repeats."""
    import cv2

    return cv2.warpAffine(rgb, align(face[5:15]), (FACE_SIZE, FACE_SIZE), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def normalize(embedding: np.ndarray) -> np.ndarray:
    return embedding / np.maximum(np.linalg.norm(embedding, axis=-1, keepdims=True), 1e-9)


# ---------------------------------------------------------------------------
# Calibration data and the methods.
# ---------------------------------------------------------------------------
def _detect_samples(detector: YoloFaces) -> list[tuple[torch.Tensor]]:
    """Letterboxed COCO128 images, those with the surest faces first.

    They pin the range of the score output: a calibration set whose best
    face scores 0.6 gives an int8 output that cannot say more than 0.6."""
    import cv2

    scored = []
    with torch.no_grad():
        for p in coco128_images():
            sample = to_input(letterbox(cv2.imread(str(p)), IMAGE_SIZE)[0])
            scored.append((float(detector(sample)[1].max()), sample))
    scored.sort(key=lambda item: -item[0])
    print(f"[face] calibration: the surest face of COCO128 scores {scored[0][0]:.2f}")
    return [(sample,) for _, sample in scored[:CALIBRATION_IMAGES]]


def _embed_samples(detector: YoloFaces) -> list[tuple[torch.Tensor]]:
    """The faces the float detector finds in the COCO128 images, largest first, as the embedder sees them."""
    import cv2

    found: list[tuple[float, np.ndarray]] = []
    with torch.no_grad():
        for p in coco128_images():
            rgb = letterbox(cv2.imread(str(p)), IMAGE_SIZE)[0]
            box, score, kpt = detector(to_input(rgb))
            for f in decode(box[0].numpy(), score[0].numpy(), kpt[0].numpy()):
                found.append((float(min(f[2] - f[0], f[3] - f[1])), face_crop(rgb, f)))
    found.sort(key=lambda item: -item[0])
    if len(found) < 16:
        raise SystemExit(f"only {len(found)} faces in COCO128 to calibrate the embedder with")
    return [(to_input(crop),) for _, crop in found[:CALIBRATION_FACES]]


def get_face_methods() -> dict[str, tuple[nn.Module, list[tuple[torch.Tensor]]]]:
    """The two methods of the program: name -> (float module, calibration samples, the first also the example input)."""
    yolo.IMAGE_SIZE = IMAGE_SIZE
    detector = YoloFaces(load_detection_model()).eval()
    return {
        "detect": (detector, _detect_samples(detector)),
        "embed": (FaceEmbedder().eval(), _embed_samples(detector)),
    }
