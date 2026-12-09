/*
 * Copyright 2026 Arm Limited and/or its affiliates.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Pixel work of the face recognition on the CPU: the camera frame to the model
 * input, the picture to the panel, the face boxes with their names and text.
 *
 * The panel frame is APP_DISPLAY_WIDTH x APP_DISPLAY_HEIGHT RGB888 (480 x 800,
 * portrait), in the CDC200's byte order B, G, R; colours given as uint32_t are
 * 0xRRGGBB. The picture goes in a square view of the panel width, 480 x 480,
 * centred vertically; above and below it are the status lines.
 */
#ifndef FACE_IMAGE_H_
#define FACE_IMAGE_H_

#include <stdint.h>

#include "detector.h"
#include "tracker.h"

#ifdef __cplusplus
extern "C" {
#endif

#define IMAGE_PANEL_W   APP_DISPLAY_WIDTH
#define IMAGE_PANEL_H   APP_DISPLAY_HEIGHT
#define IMAGE_VIEW      APP_DISPLAY_WIDTH                     /* the square picture on the panel */
#define IMAGE_VIEW_TOP  ((APP_DISPLAY_HEIGHT - APP_DISPLAY_WIDTH) / 2)

/* Planar RGB888 (three w x h planes: R, G, B), as the E8's ISP writes it, to
   the interleaved model input (RGB888, size x size); scaled when w, h != size.
   quarter_turns turns the picture that many times 90 degrees counter-clockwise
   (square, unscaled input only; 2, upside down, has a Helium path). The
   gray-world white balance is applied on the way (image_wb_gains). */
void image_planar_to_input(const uint8_t *planes, int w, int h, uint8_t *rgb, int size, int quarter_turns);

/* The white-balance gains (R, G, B) image_planar_to_input applies, adapted every frame. */
void image_wb_gains(float gains[3]);

/* Interleaved RGB888 (w x h, R first), as the Corstone-320 simulator's
   capture peripheral writes it, to the model input (RGB888, size x size): the
   centre square of the frame, copied when its side is `size`, else scaled to
   it (nearest pixel). No white balance: the host's camera has its own. */
void image_rgb_to_input(const uint8_t *src, int w, int h, uint8_t *rgb, int size);

/* A model input (RGB888, size x size), 1:1 in the middle of the view of the panel. */
void image_input_to_view(const uint8_t *rgb, int size, uint8_t *panel);

/* The colour of an enrolled person (0xRRGGBB); grey for -1, nobody known. */
uint32_t image_person_colour(int person);

/* The faces of a frame on the view (the picture is `size` pixels square, 1:1,
   centred): a box in the person's colour with the name and the similarity
   above it, a thin grey one with the similarity to the nearest person for a
   face nobody knows. `names` are the gallery's (RECOGNIZER_MAX_PEOPLE of
   RECOGNIZER_NAME_SIZE bytes). The face of track `marked` (0: none) gets a
   white frame around its box: the one being enrolled. */
void image_draw_faces(uint8_t *panel, const faces_t *faces, const char (*names)[RECOGNIZER_NAME_SIZE], int size,
                      uint32_t marked);

/* The five landmarks of every face of the frame, a dot each. */
void image_draw_landmarks(uint8_t *panel, const detections_t *det, int size, uint32_t rgb);

/* The face score of every anchor of the last run as two heat maps (stride 8
   and 16) side by side from (x, y), each (size / 8) * px pixels square with
   4 * px between them: dark (low) through blue and red to yellow, white at
   or above the detection threshold. */
void image_score_maps(uint8_t *panel, int x, int y, const detector_scores_t *scores, int size, int px);

/* Filled rectangle on the panel, clipped: [x0, x1) x [y0, y1). */
void image_fill(uint8_t *panel, int x0, int y0, int x1, int y1, uint32_t rgb);

/* Text in a 5x7 font scaled by `scale` (printable ASCII up to "z", other bytes as "?"). Returns the x after it. */
int image_text(uint8_t *panel, int x, int y, int scale, const char *text, uint32_t rgb);

#ifdef __cplusplus
}
#endif

#endif /* FACE_IMAGE_H_ */
