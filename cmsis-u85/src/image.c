/*
 * Copyright 2026 Arm Limited and/or its affiliates.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Pixel work of the face recognition on the CPU, see image.h.
 *
 * The ISP delivers planar RGB888, one plane per colour (the Corstone-320
 * simulator's capture peripheral interleaved RGB888). The model input is
 * RGB888, three bytes per pixel, R first. The panel frame is the CDC200's
 * RGB888, one 24-bit word per pixel with R in bits 23:16 and B in 7:0 (HWRM,
 * CDC_Ln_PIX_FORMAT), so in memory B first: image_input_to_view() and
 * image_fill() write B, G, R.
 */

#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "image.h"

#if defined(__ARM_FEATURE_MVE) && (__ARM_FEATURE_MVE & 1)
#include <arm_mve.h>
#define IMAGE_HELIUM 1
#else
#define IMAGE_HELIUM 0
#endif

/* White balance on the way to the model input: the E8's ISP has no working
   auto white balance for the OV5675 (the pack's calibration leaves the
   picture grey or purple), so the CPU does a
   gray-world balance: per colour a lookup table with the gain that makes the
   channel means equal, a tenth of the way per frame. */
static uint8_t wb_lut[3][256];
static uint8_t wb_q7[3];  /* the gains in 1.7 fixed point, for the Helium path */
static float   wb_gain[3];

static void wb_build(void)
{
    for (int c = 0; c < 3; c++) {
        for (int v = 0; v < 256; v++) {
            const int o = (int)((float)v * wb_gain[c] + 0.5f);
            wb_lut[c][v] = (uint8_t)(o > 255 ? 255 : o);
        }
        const int q = (int)(wb_gain[c] * 128.0f + 0.5f);
        wb_q7[c] = (uint8_t)(q > 255 ? 255 : q);
    }
}

static void wb_adapt(uint32_t sr, uint32_t sg, uint32_t sb)
{
    /* Next frame's gains: green stays, red and blue move a tenth of the way
       towards the green mean, within 0.5 .. 2. */
    const float mg = (float)sg + 1.0f;
    const float target[3] = {mg / ((float)sr + 1.0f), 1.0f, mg / ((float)sb + 1.0f)};
    for (int c = 0; c < 3; c += 2) {
        float t = target[c] < 0.5f ? 0.5f : (target[c] > 2.0f ? 2.0f : target[c]);
        wb_gain[c] += 0.1f * (t - wb_gain[c]);
    }
    wb_build();
}

void image_wb_gains(float gains[3])
{
    for (int c = 0; c < 3; c++) {
        gains[c] = wb_gain[c];
    }
}

/* The kit's panel hangs upside down and its controller ignores the
   MADCTL turn bits in video mode: with IMAGE_PANEL_TURN_180 everything drawn
   into the panel buffer goes to the opposite x and y, here and in image_fill,
   which every other drawing routine (boxes, line, score maps, text) uses. */
#ifndef IMAGE_PANEL_TURN_180
#define IMAGE_PANEL_TURN_180 0
#endif

#if IMAGE_HELIUM
/* v * gain / 128, saturated: the even and odd lanes widened to 16 bits, then narrowed back in place. */
static inline uint8x16_t gain_q7(uint8x16_t v, uint8_t gain)
{
    const uint8x16_t g = vdupq_n_u8(gain);
    const uint8x16_t even = vqshrnbq_n_u16(vdupq_n_u8(0), vmullbq_int_u8(v, g), 7);
    return vqshrntq_n_u16(even, vmulltq_int_u8(v, g), 7);
}

/* Interleaved with Helium, as delivered or turned 180 degrees (input pixel i
   is output pixel n - 1 - i). 16 input pixels a step, read top to bottom, so
   the read stays ahead of the ISP writing the next frame into the same
   buffer; interleaved, forwards or backwards, by three scatter stores. 3.2 ms
   for 416 x 416 on the E8 (the LUT and tile walk of the quarter turns: 8.1 ms). */
static void planar_to_input_helium(const uint8_t *r, const uint8_t *g, const uint8_t *b, uint8_t *rgb, int n,
                                   int turned_180, uint32_t sums[3])
{
    static const uint8_t forwards[16] = {0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 36, 39, 42, 45};
    static const uint8_t backwards[16] = {45, 42, 39, 36, 33, 30, 27, 24, 21, 18, 15, 12, 9, 6, 3, 0};
    const uint8x16_t offset = vld1q_u8(turned_180 ? backwards : forwards);
    const uint8_t qr = wb_q7[0], qg = wb_q7[1], qb = wb_q7[2];
    uint32_t sr = 0U, sg = 0U, sb = 0U;
    uint8_t *d = turned_180 ? rgb + 3 * (n - 16) : rgb;
    const int dstep = turned_180 ? -48 : 48;
    for (int i = 0; i < n; i += 16, d += dstep) {
        const uint8x16_t vr = vld1q_u8(r + i), vg = vld1q_u8(g + i), vb = vld1q_u8(b + i);
        sr = vaddvaq_u8(sr, vr);
        sg = vaddvaq_u8(sg, vg);
        sb = vaddvaq_u8(sb, vb);
        vstrbq_scatter_offset_u8(d, offset, gain_q7(vr, qr));
        vstrbq_scatter_offset_u8(d + 1, offset, gain_q7(vg, qg));
        vstrbq_scatter_offset_u8(d + 2, offset, gain_q7(vb, qb));
    }
    sums[0] = sr;
    sums[1] = sg;
    sums[2] = sb;
}
#endif

void image_planar_to_input(const uint8_t *planes, int w, int h, uint8_t *rgb, int size, int quarter_turns)
{
    if (wb_gain[1] == 0.0f) {
        wb_gain[0] = wb_gain[1] = wb_gain[2] = 1.0f;
        wb_build();
    }
    const uint8_t *r = planes, *g = planes + w * h, *b = planes + 2 * w * h;
    const uint8_t *lr = wb_lut[0], *lg = wb_lut[1], *lb = wb_lut[2];
    uint32_t sr = 0U, sg = 0U, sb = 0U;
    quarter_turns &= 3;
#if IMAGE_HELIUM
    if (w == size && h == size && (quarter_turns & 1) == 0 && (size * size) % 16 == 0) {
        uint32_t sums[3];
        planar_to_input_helium(r, g, b, rgb, size * size, quarter_turns == 2, sums);
        sr = sums[0];
        sg = sums[1];
        sb = sums[2];
    } else
#endif
    if (w == size && h == size && quarter_turns != 0) {
        /* Turned counter-clockwise: output (x, y) is input pixel
           base + x * dx + y * dy. In 32 x 32 tiles: a column walk over whole
           rows misses the D-cache on every pixel (34 ms a frame; tiled 8 ms). */
        int base, dx, dy;
        switch (quarter_turns) {
        case 1:  base = size - 1;          dx = size;  dy = -1;    break;  /* 90 degrees  */
        case 2:  base = size * size - 1;   dx = -1;    dy = -size; break;  /* 180 degrees */
        default: base = (size - 1) * size; dx = -size; dy = 1;     break;  /* 270 degrees */
        }
        enum { T = 32 };
        for (int ty = 0; ty < size; ty += T) {
            for (int tx = 0; tx < size; tx += T) {
                for (int y = ty; y < ty + T && y < size; y++) {
                    uint8_t *d = rgb + (y * size + tx) * 3;
                    int i = base + tx * dx + y * dy;
                    for (int x = tx; x < tx + T && x < size; x++, d += 3, i += dx) {
                        const uint8_t vr = r[i], vg = g[i], vb = b[i];
                        sr += vr;
                        sg += vg;
                        sb += vb;
                        d[0] = lr[vr];
                        d[1] = lg[vg];
                        d[2] = lb[vb];
                    }
                }
            }
        }
    } else {
        for (int y = 0; y < size; y++) {
            for (int x = 0; x < size; x++, rgb += 3) {
                const int i = (y * h / size) * w + x * w / size;
                const uint8_t vr = r[i], vg = g[i], vb = b[i];
                sr += vr;
                sg += vg;
                sb += vb;
                rgb[0] = lr[vr];
                rgb[1] = lg[vg];
                rgb[2] = lb[vb];
            }
        }
    }
    wb_adapt(sr, sg, sb);
}

void image_rgb_to_input(const uint8_t *src, int w, int h, uint8_t *rgb, int size)
{
    const int side = w < h ? w : h;
    const int x0 = (w - side) / 2, y0 = (h - side) / 2;
    if (side == size) {
        for (int y = 0; y < size; y++) {
            memcpy(rgb + y * size * 3, src + ((y0 + y) * w + x0) * 3, (size_t)size * 3U);
        }
        return;
    }
    for (int y = 0; y < size; y++) {
        const uint8_t *row = src + ((y0 + y * side / size) * w + x0) * 3;
        for (int x = 0; x < size; x++, rgb += 3) {
            memcpy(rgb, row + (x * side / size) * 3, 3);
        }
    }
}

void image_input_to_view(const uint8_t *rgb, int size, uint8_t *panel)
{
    /* 1:1, centred in the view, no scaling. The margins stay as they are. */
    const int x0 = (IMAGE_VIEW - size) / 2, y0 = IMAGE_VIEW_TOP + (IMAGE_VIEW - size) / 2;
    for (int y = 0; y < size; y++) {
        const uint8_t *s = rgb + y * size * 3;
#if IMAGE_PANEL_TURN_180
        /* Row y of the picture lands on panel row H-1-(y0+y), pixels reversed. */
        uint8_t *d = panel + ((IMAGE_PANEL_H - 1 - (y0 + y)) * IMAGE_PANEL_W + (IMAGE_PANEL_W - 1 - x0)) * 3;
        const int step = -3;
#else
        uint8_t *d = panel + ((y0 + y) * IMAGE_PANEL_W + x0) * 3;
        const int step = 3;
#endif
        for (int x = 0; x < size; x++, s += 3, d += step) {
            d[0] = s[2]; /* R, G, B to the panel's B, G, R */
            d[1] = s[1];
            d[2] = s[0];
        }
    }
}

uint32_t image_person_colour(int person)
{
    static const uint32_t colours[RECOGNIZER_MAX_PEOPLE] = {
        0x00FF40U, /* green */
        0x00E0FFU, /* cyan */
        0xFFE000U, /* yellow */
        0xFF40FFU, /* magenta */
        0xFF8000U, /* orange */
        0x4080FFU, /* blue */
        0xFF4060U, /* red */
        0xA0FF00U, /* lime */
    };
    return person >= 0 && person < RECOGNIZER_MAX_PEOPLE ? colours[person] : 0xA0A0A0U;
}

static void box(uint8_t *panel, int x1, int y1, int x2, int y2, int t, uint32_t rgb)
{
    image_fill(panel, x1, y1, x2, y1 + t, rgb);
    image_fill(panel, x1, y2 - t, x2, y2, rgb);
    image_fill(panel, x1, y1, x1 + t, y2, rgb);
    image_fill(panel, x2 - t, y1, x2, y2, rgb);
}

void image_draw_faces(uint8_t *panel, const faces_t *faces, const char (*names)[RECOGNIZER_NAME_SIZE], int size,
                      uint32_t marked)
{
    const int x0 = (IMAGE_VIEW - size) / 2, y0 = IMAGE_VIEW_TOP + (IMAGE_VIEW - size) / 2;
    char label[RECOGNIZER_NAME_SIZE + 8];
    for (uint32_t i = 0; i < faces->count; i++) {
        const face_t *f = &faces->face[i];
        const int known = f->person >= 0 && f->person < RECOGNIZER_MAX_PEOPLE;
        const uint32_t colour = image_person_colour(known ? f->person : -1);
        int x1 = x0 + (int)f->x1, x2 = x0 + (int)f->x2, y1 = y0 + (int)f->y1, y2 = y0 + (int)f->y2;
        x1 = x1 < x0 ? x0 : x1;
        y1 = y1 < y0 ? y0 : y1;
        x2 = x2 > x0 + size ? x0 + size : x2;
        y2 = y2 > y0 + size ? y0 + size : y2;
        if (x2 <= x1 || y2 <= y1) {
            continue;
        }
        if (marked != 0U && f->track == marked) {
            box(panel, x1 - 3 < x0 ? x0 : x1 - 3, y1 - 3 < y0 ? y0 : y1 - 3, x2 + 3 > x0 + size ? x0 + size : x2 + 3,
                y2 + 3 > y0 + size ? y0 + size : y2 + 3, 2, 0xFFFFFFU);
        }
        box(panel, x1, y1, x2, y2, known ? 3 : 1, colour);
        if (known) {
            snprintf(label, sizeof(label), "%.*s %.2f", RECOGNIZER_NAME_SIZE - 1, names[f->person], (double)f->similarity);
        } else if (faces->enrolled != 0U) {
            snprintf(label, sizeof(label), "? %.2f", (double)f->similarity);
        } else {
            continue;  /* nobody to compare with: the box alone */
        }
        /* Above the box, or inside it at the top edge; shifted left and up to
           stay inside the picture: the margins around it are never redrawn,
           so a label that ran into them stayed there. */
        const int lw = 12 * (int)strlen(label) + 2;
        int lx = x1 + lw <= x0 + size ? x1 : x0 + size - lw;
        lx = lx < x0 ? x0 : lx;
        int ly = y1 - 16 >= y0 + 1 ? y1 - 16 : y1 + 4;
        ly = ly + 15 <= y0 + size ? ly : y0 + size - 15;
        image_fill(panel, lx, ly - 1, lx + lw, ly + 15, 0x000000U);
        image_text(panel, lx + 2, ly, 2, label, colour);
    }
}

void image_draw_landmarks(uint8_t *panel, const detections_t *det, int size, uint32_t rgb)
{
    const int x0 = (IMAGE_VIEW - size) / 2, y0 = IMAGE_VIEW_TOP + (IMAGE_VIEW - size) / 2;
    for (uint32_t i = 0; i < det->count; i++) {
        for (int k = 0; k < DETECTOR_LANDMARKS; k++) {
            const int x = (int)det->det[i].point[k][0], y = (int)det->det[i].point[k][1];
            if (x >= 1 && y >= 1 && x < size - 1 && y < size - 1) {
                image_fill(panel, x0 + x - 1, y0 + y - 1, x0 + x + 2, y0 + y + 2, rgb);
            }
        }
    }
}

void image_fill(uint8_t *panel, int x0, int y0, int x1, int y1, uint32_t rgb)
{
    const uint8_t r = (uint8_t)(rgb >> 16), g = (uint8_t)(rgb >> 8), b = (uint8_t)rgb;
    x0 = x0 < 0 ? 0 : x0;
    y0 = y0 < 0 ? 0 : y0;
    x1 = x1 > IMAGE_PANEL_W ? IMAGE_PANEL_W : x1;
    y1 = y1 > IMAGE_PANEL_H ? IMAGE_PANEL_H : y1;
#if IMAGE_PANEL_TURN_180
    {   /* the same rectangle at the opposite x and y */
        const int tx0 = IMAGE_PANEL_W - x1, ty0 = IMAGE_PANEL_H - y1;
        x1 = IMAGE_PANEL_W - x0;
        y1 = IMAGE_PANEL_H - y0;
        x0 = tx0;
        y0 = ty0;
    }
#endif
    for (int y = y0; y < y1; y++) {
        uint8_t *p = panel + (y * IMAGE_PANEL_W + x0) * 3;
        for (int x = x0; x < x1; x++, p += 3) {
            p[0] = b; /* the panel's byte order */
            p[1] = g;
            p[2] = r;
        }
    }
}

void image_score_maps(uint8_t *panel, int x, int y, const detector_scores_t *scores, int size, int px)
{
    /* Colour per score: black, blue, red, yellow; white at the threshold and above. */
    uint32_t lut[64];
    for (int q = 0; q < 64; q++) {
        const float v = (float)q / 64.0f;
        const int r = (int)(255.0f * (v < 0.25f ? 0.0f : (v < 0.6f ? (v - 0.25f) / 0.35f : 1.0f)));
        const int gr = (int)(255.0f * (v < 0.6f ? 0.0f : (v - 0.6f) / 0.4f));
        const int bl = (int)(255.0f * (v < 0.25f ? v / 0.25f : (v < 0.6f ? 1.0f - (v - 0.25f) / 0.35f : 0.0f)));
        lut[q] = ((uint32_t)r << 16) | ((uint32_t)gr << 8) | (uint32_t)bl;
    }
    /* The stride 8 and 16 maps side by side, each drawn `px`-per-cell times
       the stride / 8, so both are the same size. */
    int base = 0;
    for (int stride = 8; stride <= 16; stride *= 2) {
        const int cells = size / stride, cell = px * stride / 8;
        for (int cy = 0; cy < cells; cy++) {
            for (int cx = 0; cx < cells; cx++) {
                const int x0 = x + cx * cell, y0 = y + cy * cell;
                const float v = scores->score[base + cy * cells + cx] / scores->threshold;
                const uint32_t c = v >= 1.0f ? 0xFFFFFFU : lut[v <= 0.0f ? 0 : (int)(v * 64.0f)];
                image_fill(panel, x0, y0, x0 + cell, y0 + cell, c);
            }
        }
        base += cells * cells;
        x += cells * cell + px * 4;
    }
}

/* The classic 5x7 font, ASCII 0x20 to 0x7A: five columns per glyph, bit 0 at the top. */
static const uint8_t font5x7[][5] = {
    {0x00, 0x00, 0x00, 0x00, 0x00}, {0x00, 0x00, 0x5F, 0x00, 0x00}, {0x00, 0x07, 0x00, 0x07, 0x00},
    {0x14, 0x7F, 0x14, 0x7F, 0x14}, {0x24, 0x2A, 0x7F, 0x2A, 0x12}, {0x23, 0x13, 0x08, 0x64, 0x62},
    {0x36, 0x49, 0x55, 0x22, 0x50}, {0x00, 0x05, 0x03, 0x00, 0x00}, {0x00, 0x1C, 0x22, 0x41, 0x00},
    {0x00, 0x41, 0x22, 0x1C, 0x00}, {0x08, 0x2A, 0x1C, 0x2A, 0x08}, {0x08, 0x08, 0x3E, 0x08, 0x08},
    {0x00, 0x50, 0x30, 0x00, 0x00}, {0x08, 0x08, 0x08, 0x08, 0x08}, {0x00, 0x60, 0x60, 0x00, 0x00},
    {0x20, 0x10, 0x08, 0x04, 0x02}, {0x3E, 0x51, 0x49, 0x45, 0x3E}, {0x00, 0x42, 0x7F, 0x40, 0x00},
    {0x42, 0x61, 0x51, 0x49, 0x46}, {0x21, 0x41, 0x45, 0x4B, 0x31}, {0x18, 0x14, 0x12, 0x7F, 0x10},
    {0x27, 0x45, 0x45, 0x45, 0x39}, {0x3C, 0x4A, 0x49, 0x49, 0x30}, {0x01, 0x71, 0x09, 0x05, 0x03},
    {0x36, 0x49, 0x49, 0x49, 0x36}, {0x06, 0x49, 0x49, 0x29, 0x1E}, {0x00, 0x36, 0x36, 0x00, 0x00},
    {0x00, 0x56, 0x36, 0x00, 0x00}, {0x00, 0x08, 0x14, 0x22, 0x41}, {0x14, 0x14, 0x14, 0x14, 0x14},
    {0x41, 0x22, 0x14, 0x08, 0x00}, {0x02, 0x01, 0x51, 0x09, 0x06}, {0x32, 0x49, 0x79, 0x41, 0x3E},
    {0x7E, 0x11, 0x11, 0x11, 0x7E}, {0x7F, 0x49, 0x49, 0x49, 0x36}, {0x3E, 0x41, 0x41, 0x41, 0x22},
    {0x7F, 0x41, 0x41, 0x22, 0x1C}, {0x7F, 0x49, 0x49, 0x49, 0x41}, {0x7F, 0x09, 0x09, 0x01, 0x01},
    {0x3E, 0x41, 0x41, 0x51, 0x32}, {0x7F, 0x08, 0x08, 0x08, 0x7F}, {0x00, 0x41, 0x7F, 0x41, 0x00},
    {0x20, 0x40, 0x41, 0x3F, 0x01}, {0x7F, 0x08, 0x14, 0x22, 0x41}, {0x7F, 0x40, 0x40, 0x40, 0x40},
    {0x7F, 0x02, 0x04, 0x02, 0x7F}, {0x7F, 0x04, 0x08, 0x10, 0x7F}, {0x3E, 0x41, 0x41, 0x41, 0x3E},
    {0x7F, 0x09, 0x09, 0x09, 0x06}, {0x3E, 0x41, 0x51, 0x21, 0x5E}, {0x7F, 0x09, 0x19, 0x29, 0x46},
    {0x46, 0x49, 0x49, 0x49, 0x31}, {0x01, 0x01, 0x7F, 0x01, 0x01}, {0x3F, 0x40, 0x40, 0x40, 0x3F},
    {0x1F, 0x20, 0x40, 0x20, 0x1F}, {0x7F, 0x20, 0x18, 0x20, 0x7F}, {0x63, 0x14, 0x08, 0x14, 0x63},
    {0x03, 0x04, 0x78, 0x04, 0x03}, {0x61, 0x51, 0x49, 0x45, 0x43}, {0x00, 0x7F, 0x41, 0x41, 0x00},
    {0x02, 0x04, 0x08, 0x10, 0x20}, {0x00, 0x41, 0x41, 0x7F, 0x00}, {0x04, 0x02, 0x01, 0x02, 0x04},
    {0x40, 0x40, 0x40, 0x40, 0x40}, {0x00, 0x01, 0x02, 0x04, 0x00}, {0x20, 0x54, 0x54, 0x54, 0x78},
    {0x7F, 0x48, 0x44, 0x44, 0x38}, {0x38, 0x44, 0x44, 0x44, 0x20}, {0x38, 0x44, 0x44, 0x48, 0x7F},
    {0x38, 0x54, 0x54, 0x54, 0x18}, {0x08, 0x7E, 0x09, 0x01, 0x02}, {0x0C, 0x52, 0x52, 0x52, 0x3E},
    {0x7F, 0x08, 0x04, 0x04, 0x78}, {0x00, 0x44, 0x7D, 0x40, 0x00}, {0x20, 0x40, 0x44, 0x3D, 0x00},
    {0x7F, 0x10, 0x28, 0x44, 0x00}, {0x00, 0x41, 0x7F, 0x40, 0x00}, {0x7C, 0x04, 0x18, 0x04, 0x78},
    {0x7C, 0x08, 0x04, 0x04, 0x78}, {0x38, 0x44, 0x44, 0x44, 0x38}, {0x7C, 0x14, 0x14, 0x14, 0x08},
    {0x08, 0x14, 0x14, 0x18, 0x7C}, {0x7C, 0x08, 0x04, 0x04, 0x08}, {0x48, 0x54, 0x54, 0x54, 0x20},
    {0x04, 0x3F, 0x44, 0x40, 0x20}, {0x3C, 0x40, 0x40, 0x20, 0x7C}, {0x1C, 0x20, 0x40, 0x20, 0x1C},
    {0x3C, 0x40, 0x30, 0x40, 0x3C}, {0x44, 0x28, 0x10, 0x28, 0x44}, {0x0C, 0x50, 0x50, 0x50, 0x3C},
    {0x44, 0x64, 0x54, 0x4C, 0x44},
};

int image_text(uint8_t *panel, int x, int y, int scale, const char *text, uint32_t rgb)
{
    for (; *text != '\0'; text++) {
        int c = (unsigned char)*text;
        if (c < 0x20 || c > 0x7A) {
            c = '?';
        }
        const uint8_t *glyph = font5x7[c - 0x20];
        for (int col = 0; col < 5; col++) {
            for (int row = 0; row < 7; row++) {
                if (glyph[col] & (1U << row)) {
                    image_fill(panel, x + col * scale, y + row * scale, x + (col + 1) * scale, y + (row + 1) * scale, rgb);
                }
            }
        }
        x += 6 * scale;
    }
    return x;
}
