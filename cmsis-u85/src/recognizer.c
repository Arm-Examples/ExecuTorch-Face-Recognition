/*
 * Copyright 2026 Arm Limited and/or its affiliates.
 * SPDX-License-Identifier: Apache-2.0
 *
 * The face crop and the gallery, see recognizer.h.
 */

#include <math.h>
#include <stdio.h>
#include <string.h>

#include "recognizer.h"

person_t face_gallery[RECOGNIZER_MAX_PEOPLE];

void recognizer_init(void)
{
    memset(face_gallery, 0, sizeof(face_gallery));
}

/* Where the five landmarks are in the embedder's input, pixel indices
   (model/face/face.py TEMPLATE: the template of the aligned training faces). */
static const float template_points[DETECTOR_LANDMARKS][2] = {
    {38.2946f, 51.6963f}, {73.5318f, 51.5014f}, {56.0252f, 71.7366f}, {41.5493f, 92.3655f}, {70.7299f, 92.2041f},
};

void recognizer_align(const uint8_t *rgb, int size, const detection_t *det, uint8_t *face)
{
    /* Least squares over turn, scale and move: with both point sets taken
       about their means, [a -b; b a] maps the face's points onto the
       template's, a = sum(p . q) / sum(p . p), b = sum(p x q) / sum(p . p).
       A pixel's index is its centre's coordinate - 0.5. */
    float pmx = 0.0f, pmy = 0.0f, qmx = 0.0f, qmy = 0.0f;
    for (int k = 0; k < DETECTOR_LANDMARKS; k++) {
        pmx += det->point[k][0] - 0.5f;
        pmy += det->point[k][1] - 0.5f;
        qmx += template_points[k][0];
        qmy += template_points[k][1];
    }
    pmx /= DETECTOR_LANDMARKS;
    pmy /= DETECTOR_LANDMARKS;
    qmx /= DETECTOR_LANDMARKS;
    qmy /= DETECTOR_LANDMARKS;
    float dot = 0.0f, cross = 0.0f, norm = 0.0f;
    for (int k = 0; k < DETECTOR_LANDMARKS; k++) {
        const float px = det->point[k][0] - 0.5f - pmx, py = det->point[k][1] - 0.5f - pmy;
        const float qx = template_points[k][0] - qmx, qy = template_points[k][1] - qmy;
        dot   += px * qx + py * qy;
        cross += px * qy - py * qx;
        norm  += px * px + py * py;
    }
    if (norm <= 0.0f || (dot == 0.0f && cross == 0.0f)) {
        memset(face, 0, EMBEDDER_INPUT_SIZE * EMBEDDER_INPUT_SIZE * 3);
        return;
    }
    /* The other way, from the face to the picture: p = [c s; -s c] (q - qm) + pm. */
    const float a = dot / norm, b = cross / norm, inv = 1.0f / (a * a + b * b);
    const float c = a * inv, s = b * inv;
    /* One step along a row of the face is (c, -s) in the picture: the
       position in 16.16 fixed point, so a pixel costs integer work only. */
    const int32_t dx = (int32_t)(c * 65536.0f), dy = (int32_t)(-s * 65536.0f);
    const int32_t limit = (int32_t)(size - 1) << 16;
    for (int i = 0; i < EMBEDDER_INPUT_SIZE; i++) {
        const float qy = (float)i - qmy;
        /* Rows that start far outside the picture stay in int32 range: clamped here, the pixels clamp again. */
        float fx = c * (0.0f - qmx) + s * qy + pmx, fy = -s * (0.0f - qmx) + c * qy + pmy;
        fx = fx < -8192.0f ? -8192.0f : (fx > 8192.0f ? 8192.0f : fx);
        fy = fy < -8192.0f ? -8192.0f : (fy > 8192.0f ? 8192.0f : fy);
        int32_t x = (int32_t)(fx * 65536.0f), y = (int32_t)(fy * 65536.0f);
        for (int j = 0; j < EMBEDDER_INPUT_SIZE; j++, x += dx, y += dy) {
            const int32_t cx = x < 0 ? 0 : (x > limit ? limit : x);
            const int32_t cy = y < 0 ? 0 : (y > limit ? limit : y);
            const int x0 = cx >> 16, y0 = cy >> 16;
            const int x1 = x0 + 1 < size ? x0 + 1 : x0, y1 = y0 + 1 < size ? y0 + 1 : y0;
            const uint32_t wx = ((uint32_t)cx >> 8) & 0xFFU, wy = ((uint32_t)cy >> 8) & 0xFFU;
            const uint8_t *p00 = rgb + ((uint32_t)y0 * (uint32_t)size + (uint32_t)x0) * 3U;
            const uint8_t *p01 = rgb + ((uint32_t)y0 * (uint32_t)size + (uint32_t)x1) * 3U;
            const uint8_t *p10 = rgb + ((uint32_t)y1 * (uint32_t)size + (uint32_t)x0) * 3U;
            const uint8_t *p11 = rgb + ((uint32_t)y1 * (uint32_t)size + (uint32_t)x1) * 3U;
            for (int ch = 0; ch < 3; ch++) {
                const uint32_t upper = p00[ch] * (256U - wx) + p01[ch] * wx;
                const uint32_t lower = p10[ch] * (256U - wx) + p11[ch] * wx;
                *face++ = (uint8_t)((upper * (256U - wy) + lower * wy + 32768U) >> 16);
            }
        }
    }
}

int32_t recognizer_compare(const float *embedding, float *similarity)
{
    int32_t best = -1;
    for (int p = 0; p < RECOGNIZER_MAX_PEOPLE; p++) {
        if (face_gallery[p].samples == 0U) {
            similarity[p] = -1.0f;
            continue;
        }
        float dot = 0.0f;
        for (int i = 0; i < EMBEDDER_DIM; i++) {
            dot += embedding[i] * face_gallery[p].mean[i];
        }
        similarity[p] = dot;
        if (best < 0 || dot > similarity[best]) {
            best = p;
        }
    }
    return best;
}

int32_t recognizer_new_person(void)
{
    for (int p = 0; p < RECOGNIZER_MAX_PEOPLE; p++) {
        if (face_gallery[p].samples == 0U) {
            memset(&face_gallery[p], 0, sizeof(face_gallery[p]));
            snprintf(face_gallery[p].name, sizeof(face_gallery[p].name), "PERSON %d", p + 1);
            return p;
        }
    }
    return -1;
}

void recognizer_enroll(int32_t person, const float *embedding)
{
    if (person < 0 || person >= RECOGNIZER_MAX_PEOPLE) {
        return;
    }
    person_t *p = &face_gallery[person];
    float norm = 0.0f;
    for (int i = 0; i < EMBEDDER_DIM; i++) {
        p->sum[i] += embedding[i];
        norm += p->sum[i] * p->sum[i];
    }
    norm = norm > 0.0f ? 1.0f / sqrtf(norm) : 0.0f;
    for (int i = 0; i < EMBEDDER_DIM; i++) {
        p->mean[i] = p->sum[i] * norm;
    }
    p->samples++;
}

void recognizer_remove(int32_t person)
{
    if (person < 0) {
        memset(face_gallery, 0, sizeof(face_gallery));
    } else if (person < RECOGNIZER_MAX_PEOPLE) {
        memset(&face_gallery[person], 0, sizeof(face_gallery[person]));
    }
}

uint32_t recognizer_people(void)
{
    uint32_t n = 0;
    for (int p = 0; p < RECOGNIZER_MAX_PEOPLE; p++) {
        n += face_gallery[p].samples != 0U;
    }
    return n;
}
