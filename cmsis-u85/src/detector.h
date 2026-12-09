/*
 * Copyright 2026 Arm Limited and/or its affiliates.
 * SPDX-License-Identifier: Apache-2.0
 *
 * The two networks of the face recognition on the Ethos-U85, both methods of
 * the one ExecuTorch program in ai_layer/ (model/face/face.py,
 * model/face/quantize_face.py):
 *
 *   detect  YOLO26n, trained on faces: the picture to face boxes, each with
 *           five landmarks (the eyes, the nose, the corners of the mouth).
 *           The CPU does what is left of its head: the threshold, the boxes
 *           and the points.
 *   embed   MobileFaceNet: one face, aligned by its landmarks and scaled to
 *           EMBEDDER_INPUT_SIZE (recognizer.c), to an embedding of
 *           EMBEDDER_DIM numbers. Two pictures of the same person give
 *           embeddings that point the same way.
 */
#ifndef FACE_DETECTOR_H_
#define FACE_DETECTOR_H_

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define DETECTOR_MAX_DETECTIONS 16
#define DETECTOR_SIZE           416  /* model/face/face.py IMAGE_SIZE: the detector's square input */
#define EMBEDDER_INPUT_SIZE     112  /* model/face/face.py FACE_SIZE */
#define EMBEDDER_DIM            128  /* model/face/face.py EMBEDDING */

#define DETECTOR_LANDMARKS      5    /* left eye, right eye, nose, left and right corner of the mouth */

typedef struct {
    float x1, y1, x2, y2;  /* input pixels (DETECTOR_INPUT_SIZE square) */
    float score;
    float point[DETECTOR_LANDMARKS][2];  /* x, y of each landmark, input pixels; left as the picture shows it */
} detection_t;

/* The faces of one frame, strongest first. */
typedef struct {
    uint32_t    count;     /* valid entries in det[] */
    uint32_t    npu_us;    /* NPU job, command stream start to interrupt */
    uint32_t    total_us;  /* module.execute() and the decode */
    detection_t det[DETECTOR_MAX_DETECTIONS];
} detections_t;

/* Input size in pixels: the detector takes DETECTOR_INPUT_SIZE x DETECTOR_INPUT_SIZE RGB888. */
extern const int DETECTOR_INPUT_SIZE;

/* Anchors of the detector: the cells of the stride 8 and 16 maps, row by row, stride 8 first. */
extern const int DETECTOR_ANCHORS;

/* The face scores of the last detector_run. */
typedef struct {
    float         threshold;  /* the detection threshold */
    uint32_t      candidates; /* anchors at or above the threshold, before the duplicate check */
    float         max;        /* the highest score */
    uint32_t      anchors;    /* entries of score */
    const float  *score;      /* the score per anchor, valid until the next detector_run */
} detector_scores_t;

/* Load the program and both methods. 0 on success. */
int32_t detector_init(void);

/* Run the detector on an interleaved RGB888 image of the input size; fills
   `out`. 0 on success, else the ExecuTorch error. */
int32_t detector_run(const uint8_t *rgb, detections_t *out);

/* The scores of the last successful run. 0 on success, -1 before the first. */
int32_t detector_last_scores(detector_scores_t *out);

/* Run the embedder on one face, interleaved RGB888 of EMBEDDER_INPUT_SIZE
   square: `embedding` gets EMBEDDER_DIM numbers of length 1, *npu_us (may be
   NULL) the NPU job's time. 0 on success, else the ExecuTorch error. */
int32_t embedder_run(const uint8_t *face_rgb, float *embedding, uint32_t *npu_us);

#ifdef __cplusplus
}
#endif

#endif /* FACE_DETECTOR_H_ */
