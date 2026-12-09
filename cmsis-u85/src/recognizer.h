/*
 * Copyright 2026 Arm Limited and/or its affiliates.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Who a face belongs to. The detected face becomes the embedder's input:
 * turned, scaled and moved so that its five landmarks land where the embedder
 * was trained to find them. The embedding that comes back is compared with
 * those of the people enrolled on the board: the
 * dot product of two embeddings of length 1 is the cosine of the angle
 * between them, near 1 for two pictures of one person, near 0 for strangers.
 *
 * The gallery lives in RAM: up to RECOGNIZER_MAX_PEOPLE people, each the mean
 * of the embeddings taken while enrolling. A reset empties it. The debugger
 * can read and write it (`face_gallery`), names included.
 */
#ifndef FACE_RECOGNIZER_H_
#define FACE_RECOGNIZER_H_

#include <stdint.h>

#include "detector.h"

#ifdef __cplusplus
extern "C" {
#endif

#define RECOGNIZER_MAX_PEOPLE 8
#define RECOGNIZER_NAME_SIZE  12

/* Cosine similarity at or above which a face is the enrolled person
   (model/face/face.py MATCH_THRESHOLD, model/face/eval_faces.py). */
#define RECOGNIZER_MATCH 0.40f

/* A face smaller than this (the shorter box side, input pixels) is not embedded. */
#define RECOGNIZER_MIN_FACE 24.0f

typedef struct {
    char     name[RECOGNIZER_NAME_SIZE];  /* "PERSON 1" until the debugger writes another */
    uint32_t samples;                     /* embeddings enrolled; 0: a free entry */
    float    mean[EMBEDDER_DIM];          /* their mean, length 1 */
    float    sum[EMBEDDER_DIM];
} person_t;

/* The gallery, for the debugger too. */
extern person_t face_gallery[RECOGNIZER_MAX_PEOPLE];

void recognizer_init(void);

/* The embedder's input for one face of the picture (RGB888, size x size): the
   similarity transform that takes its five landmarks onto the embedder's
   template in the least-squares sense, bilinear, to `face` (RGB888,
   EMBEDDER_INPUT_SIZE square). Outside the picture the nearest edge pixel
   repeats. model/face/face.py: TEMPLATE, align(), face_crop(). */
void recognizer_align(const uint8_t *rgb, int size, const detection_t *det, uint8_t *face);

/* The cosine similarity of an embedding with every enrolled person
   (`similarity[RECOGNIZER_MAX_PEOPLE]`, -1 for a free entry). Returns the
   best person, -1 with nobody enrolled. */
int32_t recognizer_compare(const float *embedding, float *similarity);

/* A free entry for a new person, named "PERSON <n>": its index, -1 when the gallery is full. */
int32_t recognizer_new_person(void);

/* One more embedding of `person`. */
void recognizer_enroll(int32_t person, const float *embedding);

/* Forget one person, or with -1 everybody. */
void recognizer_remove(int32_t person);

/* People enrolled. */
uint32_t recognizer_people(void);

#ifdef __cplusplus
}
#endif

#endif /* FACE_RECOGNIZER_H_ */
