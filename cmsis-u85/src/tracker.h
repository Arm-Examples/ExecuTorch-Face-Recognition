/*
 * Copyright 2026 Arm Limited and/or its affiliates.
 * SPDX-License-Identifier: Apache-2.0
 *
 * The face tracks. The detections of each frame are matched to the tracks of
 * the frame before by overlap, so a face keeps its number while it stays in
 * the picture, and its identity is decided over several frames: the track
 * keeps a running mean of its similarity with every enrolled person, and it
 * is the best of them once that mean reaches RECOGNIZER_MATCH (and until it
 * falls TRACKER_HYSTERESIS below it). One blurred frame neither names a
 * stranger nor loses a known face.
 *
 * Nothing here is learned: the YOLO26 one-to-one head gives one box per
 * face, so a greedy match by IoU with a short constant-velocity prediction
 * follows it at the 30 to 40 frames a second the NPU delivers.
 */
#ifndef FACE_TRACKER_H_
#define FACE_TRACKER_H_

#include <stdint.h>

#include "detector.h"
#include "recognizer.h"

#ifdef __cplusplus
extern "C" {
#endif

#define TRACKER_MAX_TRACKS 16
#define TRACKER_HYSTERESIS 0.05f

typedef struct {
    uint32_t id;               /* 1, 2, 3, ...: 0 is a free entry */
    float    x1, y1, x2, y2;   /* the box, input pixels */
    float    vx, vy;           /* the centre's motion per frame, input pixels */
    float    score;            /* the detector's score of the last detection */
    uint16_t hits;             /* frames with a detection */
    uint16_t misses;           /* frames without one, in a row */
    uint8_t  confirmed;        /* hits >= TRACKER_CONFIRM_HITS */
    uint8_t  embedded;         /* embeddings taken so far, saturating */
    int8_t   person;           /* the enrolled person, -1 unknown */
    uint32_t embedded_frame;   /* the frame of the last embedding */
    float    similarity[RECOGNIZER_MAX_PEOPLE];  /* running mean per person */
} track_t;

/* One face of a frame as the application reports it. */
typedef struct {
    float    x1, y1, x2, y2;   /* input pixels */
    float    score;            /* the detector's */
    uint32_t track;            /* the track's id */
    int32_t  person;           /* the enrolled person 0 .. RECOGNIZER_MAX_PEOPLE - 1, -1 unknown */
    float    similarity;       /* the track's running mean with that person, or with
                                  the nearest one when unknown; 0 with nobody enrolled */
} face_t;

/* The result of one frame. */
typedef struct {
    uint32_t frame;      /* frame counter of the application */
    uint32_t count;      /* valid entries in face[] */
    uint32_t npu_us;     /* the detector's NPU job */
    uint32_t embed_us;   /* the embedder's NPU jobs of this frame, together */
    uint32_t embedded;   /* faces embedded in this frame */
    uint32_t enrolled;   /* people in the gallery */
    face_t   face[DETECTOR_MAX_DETECTIONS];
} faces_t;

/* The record of the SDS stream "Detections" (sds/Detections.sds.yml),
   one per frame: only who each face is. The layout is fixed: little endian,
   no padding, 192 bytes. Entries after the frame's faces have person -1,
   score 0 and similarity 0; a face of the frame always has a score above 0. */
typedef struct {
    int32_t  person;       /* face_t.person: 0 .. RECOGNIZER_MAX_PEOPLE - 1, -1 unknown */
    float    score;        /* face_t.score: the detector's */
    float    similarity;   /* face_t.similarity */
} face_record_t;

typedef struct {
    face_record_t face[DETECTOR_MAX_DETECTIONS];
} faces_record_t;

/* `size`: the input size. */
void tracker_init(int size);

/* One frame: match, update, prune. track_of[k] gets the index (into
   tracker_tracks()) of the track of detection k, -1 when the tracks are full. */
void tracker_update(const detections_t *det, int8_t track_of[DETECTOR_MAX_DETECTIONS]);

/* The similarities of this frame's embedding of a track's face
   (recognizer_compare) into its running means, and its identity from them. */
void tracker_identify(int track, const float *similarity, uint32_t frame);

/* The gallery changed: every track forgets what it knew about `person` (-1: about everybody). */
void tracker_forget(int32_t person);

/* The tracks (free entries have id 0). */
const track_t *tracker_tracks(void);

/* The similarity a track shows: with its person, or with the nearest one; 0 with nobody enrolled. */
float tracker_similarity(const track_t *t);

#ifdef __cplusplus
}
#endif

#endif /* FACE_TRACKER_H_ */
