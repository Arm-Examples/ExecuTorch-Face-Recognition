/*
 * Copyright 2026 Arm Limited and/or its affiliates.
 * SPDX-License-Identifier: Apache-2.0
 *
 * The camera of the face recognition on the AppKit-E8 (camera_isp.c): the
 * OV5675's RAW10 Bayer frame over MIPI CSI-2 into the CPI and the E8's ISP,
 * which demosaics it, runs the auto exposure and the colour correction, cuts
 * the centre square and scales it to the model input: planar RGB888, three
 * planes R, G, B of CAMERA_WIDTH x CAMERA_HEIGHT, captured continuously into
 * one buffer that the application reads at each frame end
 * (image_planar_to_input) and hands back with camera_release().

 */
#ifndef FACE_CAMERA_H_
#define FACE_CAMERA_H_

#include <stdint.h>

#include "RTE_Components.h"
#include "RTE_Device.h"

#ifdef __cplusplus
extern "C" {
#endif

#if !defined(RTE_ISP) || !RTE_ISP
#error "the camera path is the E8's ISP: the board layer's RTE_Device.h must set RTE_ISP 1"
#endif

/* The ISP output: planar RGB888, one plane per colour, the model input size
   (RTE_ISP_OUTPUT_WIDTH x RTE_ISP_OUTPUT_HEIGHT in the board layer's
   RTE_Device.h, 416 x 416). */
#define CAMERA_WIDTH  RTE_ISP_OUTPUT_WIDTH
#define CAMERA_HEIGHT RTE_ISP_OUTPUT_HEIGHT

/* The OV5675's frame length in lines (0 keeps the pack's 2000, 31.7 fps):
   1016 is 972 lines of picture plus a short blanking, 62 fps. The ISP's auto
   exposure is capped to fit it (camera_isp.c). */
#ifndef CAMERA_OV5675_VTS
#define CAMERA_OV5675_VTS 1016
#endif

/* How the picture is turned on the way to the model input (and the panel),
   in quarter turns counter-clockwise, for a camera module mounted turned. */
#ifndef CAMERA_QUARTER_TURNS
#define CAMERA_QUARTER_TURNS 0
#endif

/* Power the sensor, configure CSI-2 and the CPI (and the ISP), start capturing.
   0 on success, else the step that failed (1 initialize, 2 power: no sensor
   answering on I2C, 3 CPI configuration, 4 sensor configuration, 5 events,
   6 auto exposure or the ISP buffers, 7 capture start). On the simulator:
   1 no capture peripheral (another model), 2 no camera source (--camera none). */
int32_t camera_init(void);

/* The newest completed frame (three planes of CAMERA_WIDTH x CAMERA_HEIGHT
   bytes; on the simulator CAMERA_WIDTH x CAMERA_HEIGHT pixels of three
   bytes), the D-cache invalidated; waits up to `timeout_ms` for a new one.
   NULL on a timeout. The buffer stays the application's until camera_release(). */
const void *camera_frame(uint32_t timeout_ms);

/* Done with the frame of camera_frame(): the ISP's frame-end work (its auto
   exposure written to the sensor) and the buffer back to it. */
void camera_release(void);

/* 1 when the ISP captures continuously, 0 when it fell back to a snapshot per frame. */
uint32_t camera_video_mode(void);

/* Frames completed since the start, and camera errors (FIFO overruns, bus or CSI-2 errors). */
uint32_t camera_frame_count(void);
uint32_t camera_error_count(void);

/* The gain the auto exposure last set, in 16.16 fixed point (0x10000 = 1.0). */
uint32_t camera_gain(void);

#ifdef __cplusplus
}
#endif

#endif /* FACE_CAMERA_H_ */
