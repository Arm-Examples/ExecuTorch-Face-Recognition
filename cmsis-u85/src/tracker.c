/*
 * Copyright 2026 Arm Limited and/or its affiliates.
 * SPDX-License-Identifier: Apache-2.0
 *
 * The face tracks and their identity, see tracker.h.
 */

#include <string.h>

#include "tracker.h"

#define TRACKER_CONFIRM_HITS 3     /* detections before a track is drawn as a face */
#define TRACKER_MAX_MISSES   10    /* frames without a detection before a track ends */
#define TRACKER_MATCH_IOU    0.30f /* least overlap of a detection with a track's predicted box */
#define TRACKER_VELOCITY_MIX 0.5f  /* new velocity = mix * measured + (1 - mix) * old */
#define TRACKER_SIMILARITY_MIX 0.30f /* new mean = mix * this frame + (1 - mix) * old */

static track_t tracks[TRACKER_MAX_TRACKS];
static uint32_t next_id = 1;
static int input_size;

static float iou(float ax1, float ay1, float ax2, float ay2, const detection_t *d)
{
    const float w = (ax2 < d->x2 ? ax2 : d->x2) - (ax1 > d->x1 ? ax1 : d->x1);
    const float h = (ay2 < d->y2 ? ay2 : d->y2) - (ay1 > d->y1 ? ay1 : d->y1);
    if (w <= 0.0f || h <= 0.0f) {
        return 0.0f;
    }
    const float inter = w * h;
    return inter / ((ax2 - ax1) * (ay2 - ay1) + (d->x2 - d->x1) * (d->y2 - d->y1) - inter);
}

void tracker_init(int size)
{
    input_size = size;
    memset(tracks, 0, sizeof(tracks));
    next_id = 1;
}

void tracker_update(const detections_t *det, int8_t track_of[DETECTOR_MAX_DETECTIONS])
{
    memset(track_of, -1, DETECTOR_MAX_DETECTIONS);

    /* Each live track: its box moved on by its velocity is what this frame's
       detection is compared with; the best overlapping unclaimed detection is its. */
    for (int i = 0; i < TRACKER_MAX_TRACKS; i++) {
        track_t *t = &tracks[i];
        if (t->id == 0U) {
            continue;
        }
        const float px1 = t->x1 + t->vx, py1 = t->y1 + t->vy, px2 = t->x2 + t->vx, py2 = t->y2 + t->vy;
        int best = -1;
        float best_iou = TRACKER_MATCH_IOU;
        for (uint32_t k = 0; k < det->count && k < DETECTOR_MAX_DETECTIONS; k++) {
            if (track_of[k] >= 0) {
                continue;
            }
            const float o = iou(px1, py1, px2, py2, &det->det[k]);
            if (o > best_iou) {
                best_iou = o;
                best     = (int)k;
            }
        }
        if (best < 0) {
            /* Not seen: coast on the prediction. */
            t->x1 = px1;
            t->y1 = py1;
            t->x2 = px2;
            t->y2 = py2;
            t->misses++;
            if (t->misses > TRACKER_MAX_MISSES || t->x2 <= 0.0f || t->y2 <= 0.0f || t->x1 >= (float)input_size ||
                t->y1 >= (float)input_size) {
                t->id = 0U;  /* gone, or coasted off the picture */
            }
            continue;
        }
        track_of[best] = (int8_t)i;
        const detection_t *d = &det->det[best];
        const float mvx = 0.5f * (d->x1 + d->x2) - 0.5f * (t->x1 + t->x2);
        const float mvy = 0.5f * (d->y1 + d->y2) - 0.5f * (t->y1 + t->y2);
        t->vx = TRACKER_VELOCITY_MIX * mvx + (1.0f - TRACKER_VELOCITY_MIX) * t->vx;
        t->vy = TRACKER_VELOCITY_MIX * mvy + (1.0f - TRACKER_VELOCITY_MIX) * t->vy;
        t->x1 = d->x1;
        t->y1 = d->y1;
        t->x2 = d->x2;
        t->y2 = d->y2;
        t->score  = d->score;
        t->misses = 0;
        if (t->hits < 0xFFFFU) {
            t->hits++;
        }
        t->confirmed = t->hits >= TRACKER_CONFIRM_HITS;
    }

    /* Unclaimed detections start tracks. */
    for (uint32_t k = 0; k < det->count && k < DETECTOR_MAX_DETECTIONS; k++) {
        if (track_of[k] >= 0) {
            continue;
        }
        int free_entry = -1;
        for (int i = 0; i < TRACKER_MAX_TRACKS; i++) {
            if (tracks[i].id == 0U) {
                free_entry = i;
                break;
            }
        }
        if (free_entry < 0) {
            break;  /* full: the rest waits for the next frame */
        }
        track_t *t = &tracks[free_entry];
        const detection_t *d = &det->det[k];
        memset(t, 0, sizeof(*t));
        t->id     = next_id++;
        t->x1     = d->x1;
        t->y1     = d->y1;
        t->x2     = d->x2;
        t->y2     = d->y2;
        t->score  = d->score;
        t->hits   = 1U;
        t->person = -1;
        track_of[k] = (int8_t)free_entry;
    }
}

void tracker_identify(int track, const float *similarity, uint32_t frame)
{
    if (track < 0 || track >= TRACKER_MAX_TRACKS || tracks[track].id == 0U) {
        return;
    }
    track_t *t = &tracks[track];
    int best = -1;
    for (int p = 0; p < RECOGNIZER_MAX_PEOPLE; p++) {
        if (similarity[p] < -0.5f) {  /* a free gallery entry */
            t->similarity[p] = 0.0f;
            continue;
        }
        t->similarity[p] = t->embedded == 0U
                               ? similarity[p]
                               : t->similarity[p] + TRACKER_SIMILARITY_MIX * (similarity[p] - t->similarity[p]);
        if (best < 0 || t->similarity[p] > t->similarity[best]) {
            best = p;
        }
    }
    if (t->embedded < 0xFFU) {
        t->embedded++;
    }
    t->embedded_frame = frame;
    if (best < 0) {
        t->person = -1;
    } else if (t->similarity[best] >= RECOGNIZER_MATCH) {
        t->person = (int8_t)best;
    } else if (t->person != best || t->similarity[best] < RECOGNIZER_MATCH - TRACKER_HYSTERESIS) {
        t->person = -1;
    }
}

void tracker_forget(int32_t person)
{
    for (int i = 0; i < TRACKER_MAX_TRACKS; i++) {
        track_t *t = &tracks[i];
        if (person < 0) {
            memset(t->similarity, 0, sizeof(t->similarity));
            t->person   = -1;
            t->embedded = 0U;
        } else if (person < RECOGNIZER_MAX_PEOPLE) {
            /* The next embedding sets this person's mean anew: start all of
               the track's means over, they are one frame old then. */
            t->embedded = 0U;
            if (t->person == person) {
                t->person = -1;
            }
        }
    }
}

const track_t *tracker_tracks(void)
{
    return tracks;
}

float tracker_similarity(const track_t *t)
{
    if (t->embedded == 0U) {
        return 0.0f;
    }
    if (t->person >= 0) {
        return t->similarity[t->person];
    }
    float best = 0.0f;
    for (int p = 0; p < RECOGNIZER_MAX_PEOPLE; p++) {
        if (face_gallery[p].samples != 0U && t->similarity[p] > best) {
            best = t->similarity[p];
        }
    }
    return best;
}
