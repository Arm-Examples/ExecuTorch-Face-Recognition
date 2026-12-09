/*
 * Copyright 2026 Arm Limited and/or its affiliates.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Face recognition on the Ethos-U85 of the Alif Ensemble E8 (M55-HP,
 * AppKit-E8): a YOLO26n face detector and a MobileFaceNet embedder, live from
 * the camera to the panel, with SDS recording and playback.
 *
 * Each frame:
 *   1. the input: the newest camera frame (the E8's planar RGB from its ISP,
 *      white-balanced and turned upright) as the 416x416 RGB888 model input
 *      by the camera thread; or, in playback, the next CameraIn record from
 *      SDSIO-Server; on the FVP, the test image (test_image.c)
 *   2. recording: the input goes into the CameraIn stream
 *   3. the detector: YOLO26n on the NPU, the head's decode on the CPU (detector.cpp)
 *   4. the tracks: the faces matched to those of the frame before (tracker.c)
 *   5. the recognition, with somebody enrolled or being enrolled: new faces
 *      (up to FACE_EMBED_PER_FRAME a frame) and, in turn, one of the faces
 *      the tracks already know are aligned by their landmarks
 *      (recognizer.c), embedded by MobileFaceNet on the NPU and compared
 *      with the gallery; each track decides who it is over several frames
 *   6. who each face is (person, score, similarity) goes into the Detections
 *      stream while recording or playing back
 *   7. the panel: the picture in a 480x480 view; the boxes with the names,
 *      the gallery and the score maps around it in the display thread, while
 *      the NPU works on the next frame; double-buffered. With SDSIO-Server's
 *      flag 0 set the shown frame goes into the Panel stream too.
 *
 * Enrolling: the joystick's centre takes the largest face in the picture as a
 * new person, FACE_ENROLL_SAMPLES embeddings from as many frames; right adds
 * as many to the selected person, up and down select, left held for a second
 * deletes the selected person. The gallery is in RAM (`face_gallery`,
 * recognizer.h): a reset empties it. The debugger does the same through
 * `face_command` (1 enrol a new person, 2 add to the selected one, 3 delete
 * the selected one, 4 delete everybody) and `face_selected`, and can write
 * the names.
 *
 * SDSIO-Server's user flags 1 .. 6 (keys B .. G, or the SDS view's flag
 * buttons) press the joystick from the host, one press per set: 1 centre
 * (enrol), 2 right (add samples), 3 up, 4 down, 5 delete the selected person
 * (left held), 6 delete everybody. demo/nasa_demo.py plays a demo with them.
 *
 * The console is a log buffer that the debugger reads (board layer); the
 * latest result and the frame timing are in the global `face_status`.
 *
 * On the Corstone-320 FVP (target-type SSE-320-U85) there is no camera,
 * panel, joystick or SDS: the target leaves out their APP_HAS_* defines and
 * the board layer sets FACE_FRAMES, so the test image goes through the same
 * loop for that many frames. The test image (model/face/make_test_image.py) shows
 * one person twice, in two different photos, and somebody else: the first
 * frame enrols the largest face, and the run passes when the last frame
 * knows that person in both photos and not in the third.
 */

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "RTE_Components.h"
#include CMSIS_device_header

#include "cmsis_os2.h"
// The Ensemble's Secure Enclave powers and clocks the SRAM1; the FVP has
// neither, nor the Alif services component.
#if __has_include("se_services_port.h")
#define FACE_SE_SERVICES 1
#include "se_services_port.h"
#include "services_lib_api.h"
#else
#define FACE_SE_SERVICES 0
#endif

#include "detector.h"
#include "image.h"
#ifdef FACE_LCD_MADCTL
extern "C" {
#include "DSI_DCS.h"  // the pack header has no C++ guard
}
#endif
// The test image: the input of a target without a camera (the Corstone-320
// FVP) and of the fixed run (FACE_FRAMES) when the camera has no source.
#if !defined(APP_HAS_CAMERA) || defined(FACE_FRAMES)
#define FACE_HAS_TEST_IMAGE 1
#include "test_image.h"
#endif
#include "recognizer.h"
#include "tracker.h"

static_assert(sizeof(faces_record_t) == 12 * DETECTOR_MAX_DETECTIONS,
              "sds/Detections.sds.yml describes this record");
#ifdef APP_HAS_DISPLAY
#include "board_display.h"
#endif
#ifdef APP_HAS_CAMERA
#include "camera.h"
#endif
#ifdef APP_HAS_SDS
#include "rec_play.h"
#endif
#ifdef APP_HAS_JOYSTICK
#include "joystick.h"
#endif

// Embeddings an enrolment takes, one per frame, and the faces embedded per frame at most.
#ifndef FACE_ENROLL_SAMPLES
#define FACE_ENROLL_SAMPLES 10
#endif
#ifndef FACE_EMBED_PER_FRAME
#define FACE_EMBED_PER_FRAME 4
#endif

#define FACE_NPU_NAME "Ethos-U85"

// ---------------------------------------------------------------------------
// What the debugger reads.
// ---------------------------------------------------------------------------
struct FaceStatus {
  uint32_t frames;          // frames processed
  int32_t source;           // 0 test image, 1 camera, 2 SDS playback
  int32_t mode;             // rec_play_mode_t
  int32_t camera_status;    // camera_init(): 0 ok, else the failing step; -1 no camera support
  uint32_t camera_frames;   // frames the camera delivered
  uint32_t camera_errors;
  uint32_t camera_gain;     // the sensor gain the auto exposure set, 16.16
  int32_t detector_status;  // last ExecuTorch error, 0 ok
  uint32_t frame_us;        // last frame, input to presented
  uint32_t input_us;        // waiting for the camera input or the playback read
  uint32_t convert_us;      // camera thread: raw frame to model input
  uint32_t detect_us;       // detector_run: execute and decode
  uint32_t npu_us;          // the detector's NPU job alone
  uint32_t recognize_us;    // the crops, the embedder runs and the comparisons of the frame
  uint32_t embed_us;        // the embedder's NPU jobs alone
  uint32_t picture_us;      // the input into the frame buffer (vision thread)
  uint32_t display_us;      // display thread: boxes, text, heat maps and cache clean
  uint32_t panel_us;        // display thread: the shown frame into the SDS Panel stream
  uint32_t sds_us;          // SDS writes
  float fps;                // frames per second, averaged over one second
  float wb_gain[3];         // white balance gains R, G, B
  uint32_t known;           // faces of the last frame with a name
  int32_t enrolling;        // the person being enrolled, -1 none
  uint32_t enroll_left;     // embeddings it still takes
  faces_t result;           // the faces of the last frame
};

extern "C" {
volatile FaceStatus face_status;
// 1 enrol the largest face as a new person, 2 add embeddings of it to the
// selected person, 3 delete the selected person, 4 delete everybody. The
// vision thread takes the command between two frames and clears it.
volatile uint32_t face_command;
volatile int32_t face_selected;  // the selected gallery entry
// Every 8th pixel of the last model input (52 x 52 RGB888): small enough for
// a debugger to read in two requests and look at the picture on the host.
uint8_t face_thumbnail[52 * 52 * 3];
// The last face the embedder saw (RGB888, EMBEDDER_INPUT_SIZE square), and
// its embedding: what a debugger reads to check the alignment.
uint8_t face_crop[EMBEDDER_INPUT_SIZE * EMBEDDER_INPUT_SIZE * 3] __attribute__((section(APP_POOL_SECTION)));
float face_embedding[EMBEDDER_DIM];
}

namespace {

constexpr int kSize = DETECTOR_SIZE;
constexpr uint32_t kInputBytes = kSize * kSize * 3;
constexpr int kSlots = 2;

// The model inputs: two slots in SRAM1 that the camera thread fills in turn;
// without a camera (the test image, playback) slot 0 is the input.
alignas(32) uint8_t g_slot[kSlots][kInputBytes] __attribute__((section(".bss.sram1")));

#ifdef APP_HAS_DISPLAY
// Two frame buffers: the picture and the overlays go into the one the panel
// does not show, then the panel switches. With one buffer the picture copy
// wiped the overlays a few milliseconds before they were drawn again, and
// boxes and text flickered. The E8's CDC200 reads SRAM1, so the layer puts
// the second buffer there (APP_FRAMEBUFFER1_SECTION) and the NPU's scratch
// stays in SRAM0 with the first.
#ifndef APP_FRAMEBUFFER1_SECTION
#define APP_FRAMEBUFFER1_SECTION APP_FRAMEBUFFER_SECTION
#endif
constexpr uint32_t kFrameBytes = IMAGE_PANEL_W * IMAGE_PANEL_H * 3;
alignas(32) uint8_t g_framebuffer0[kFrameBytes] __attribute__((section(APP_FRAMEBUFFER_SECTION)));
alignas(32) uint8_t g_framebuffer1[kFrameBytes] __attribute__((section(APP_FRAMEBUFFER1_SECTION)));
uint8_t* const g_framebuffer[2] = {g_framebuffer0, g_framebuffer1};
#endif

// SRAM1 (the E8's 4 MB at 0x02400000) holds
// the camera frames, the input slots and the SDS panel buffer. Power and
// clock it through the Secure Enclave before any use; a store to an unpowered
// SRAM hangs the bus.
bool sram1_power_on() {
#if !FACE_SE_SERVICES
  return true;
#else
  uint32_t error = 0;
  // The request sets the whole memory power state: keep the MRAM (the code) on.
  if (SERVICES_power_memory_req(se_services_s_handle,
                                POWER_MEM_SRAM_0_ENABLE | POWER_MEM_SRAM_1_ENABLE | POWER_MEM_MRAM_ENABLE, &error) !=
          SERVICES_REQ_SUCCESS ||
      error != 0) {
    printf("SRAM1: power request failed (error %lu)\n", static_cast<unsigned long>(error));
    return false;
  }
  if (SERVICES_clocks_enable_clock(se_services_s_handle, CLKEN_SRAM1, true, &error) != SERVICES_REQ_SUCCESS || error != 0) {
    printf("SRAM1: clock request failed (error %lu)\n", static_cast<unsigned long>(error));
    return false;
  }
  return true;
#endif
}

inline uint32_t cycles() { return DWT->CYCCNT; }
inline uint32_t us(uint32_t c) { return static_cast<uint32_t>(static_cast<uint64_t>(c) * 1000000U / SystemCoreClock); }

enum Source { kTestImage = 0, kCamera = 1, kPlayback = 2 };

#ifdef APP_HAS_CAMERA
// The camera thread: every camera frame turned into a model input in the slot
// the vision thread is not reading. The vision thread takes the newest slot
// and holds it for the frame; the camera thread writes the other one, again
// and again, so the vision thread always finds the newest complete frame.
// A camera frame that arrives while a converted one still waits unread is
// skipped: the camera delivers about twice the frames the detector takes, and
// a conversion (7 ms) that nobody reads costs the detector CPU time. The
// thread takes the frames above the vision thread (the next snapshot starts
// in camera_frame()) but converts below it, so the one conversion per frame
// goes into the vision thread's waits for the NPU, not into the detector's CPU
// work (the attention cores and the copies between its NPU methods).
volatile int g_slot_newest = -1;   // the newest complete input, -1 when taken
volatile int g_slot_reading = -1;  // the vision thread's input
volatile bool g_camera_pause;      // playback: the slots belong to the vision thread
volatile bool g_camera_busy;       // the camera thread is writing a slot
osEventFlagsId_t g_slot_event;
uint64_t g_camera_stack[512] __attribute__((section(APP_POOL_SECTION)));
volatile uint32_t g_convert_cycles;

__NO_RETURN void camera_thread(void*) {
  for (;;) {
    // No snapshots during a playback: nobody reads them, and during playbacks
    // a snapshot wrote about 1 kB past the end of the last camera buffer,
    // into the SDS control thread's stack behind it (RTX then stopped in
    // osRtxErrorNotify, stack overflow, after 580 and 1420 frames).
    // camera_frame() starts the next snapshot when the playback is over.
    if (g_camera_pause) {
      osDelay(10);
      continue;
    }
    const void* frame = camera_frame(200);
    if (frame == nullptr || g_camera_pause || g_slot_newest >= 0) continue;
    osKernelLock();
    int slot = 0;
    while (slot == g_slot_reading) ++slot;
    if (g_slot_newest == slot) g_slot_newest = -1;  // being rewritten: not to be taken meanwhile
    g_camera_busy = true;
    osKernelUnlock();
    osThreadSetPriority(osThreadGetId(), osPriorityBelowNormal);
    const uint32_t t0 = DWT->CYCCNT;
    // The E8's ISP output, read right at the frame end and ahead of the ISP
    // writing the next frame into the same buffer (image.c), then the buffer
    // back to the ISP with its frame-end work (the auto exposure).
    image_planar_to_input(static_cast<const uint8_t*>(frame), CAMERA_WIDTH, CAMERA_HEIGHT, g_slot[slot], kSize,
                          CAMERA_QUARTER_TURNS);
    camera_release();
    g_convert_cycles = DWT->CYCCNT - t0;
    osThreadSetPriority(osThreadGetId(), osPriorityAboveNormal);
    osKernelLock();
    g_slot_newest = slot;
    g_camera_busy = false;
    osKernelUnlock();
    osEventFlagsSet(g_slot_event, 1U);
  }
}

// The newest camera input, waiting up to `timeout_ms`; nullptr on a timeout.
const uint8_t* camera_input(uint32_t timeout_ms) {
  for (;;) {
    osKernelLock();
    const int slot = g_slot_newest;
    if (slot >= 0) {
      g_slot_reading = slot;
      g_slot_newest = -1;
    }
    osKernelUnlock();
    if (slot >= 0) return g_slot[slot];
    if (osEventFlagsWait(g_slot_event, 1U, osFlagsWaitAny, timeout_ms) & osFlagsError) return nullptr;
  }
}

void camera_input_done() { g_slot_reading = -1; }

#ifdef APP_HAS_SDS
// Playback takes slot 0: the camera thread stops writing until it is over.
void camera_pause(bool pause) {
  g_camera_pause = pause;
  if (pause) {
    while (g_camera_busy) osDelay(1);
    g_slot_newest = -1;
  }
}
#endif
#endif

// ---------------------------------------------------------------------------
// Enrolling. The vision thread owns the gallery and this state.
// ---------------------------------------------------------------------------
struct Enrolment {
  int32_t person = -1;  // -1: not enrolling
  uint32_t track = 0;   // the id of the face's track
  uint32_t left = 0;    // embeddings still to take
  uint32_t taken = 0;
  uint32_t lost = 0;    // frames in a row without that face
};
Enrolment g_enrol;
char g_message[40];
uint32_t g_message_until;

void message(const char* text) {
  snprintf(g_message, sizeof(g_message), "%s", text);
  g_message_until = osKernelGetTickCount() + 3000U;
  printf("%s\n", text);
}

inline float short_side(const detection_t& d) { return fminf(d.x2 - d.x1, d.y2 - d.y1); }

// The largest face of the frame that can be embedded: its detection, -1 without one.
int largest_face(const detections_t& det, const int8_t* track_of) {
  int best = -1;
  float best_area = 0.0f;
  for (uint32_t k = 0; k < det.count; ++k) {
    const detection_t& d = det.det[k];
    const float area = (d.x2 - d.x1) * (d.y2 - d.y1);
    if (track_of[k] >= 0 && short_side(d) >= RECOGNIZER_MIN_FACE && area > best_area) {
      best = static_cast<int>(k);
      best_area = area;
    }
  }
  return best;
}

void select_next() {
  for (int i = 1; i <= RECOGNIZER_MAX_PEOPLE; ++i) {
    const int p = (face_selected + i) % RECOGNIZER_MAX_PEOPLE;
    if (face_gallery[p].samples != 0U) {
      face_selected = p;
      return;
    }
  }
}

void enrol_end() {
  char text[40];
  const int32_t person = g_enrol.person;
  if (g_enrol.taken == 0U) {
    snprintf(text, sizeof(text), "FACE LOST, NOTHING ENROLLED");
  } else {
    snprintf(text, sizeof(text), "%s: %lu SAMPLES", face_gallery[person].name,
             static_cast<unsigned long>(face_gallery[person].samples));
    face_selected = person;
  }
  tracker_forget(person);
  g_enrol = Enrolment{};
  message(text);
}

// A command of the joystick or the debugger, between two frames.
void command(uint32_t what, const detections_t& det, const int8_t* track_of) {
  char text[40];
  const int32_t selected = face_selected;
  const bool occupied = selected >= 0 && selected < RECOGNIZER_MAX_PEOPLE && face_gallery[selected].samples != 0U;
  switch (what) {
    case 1:
    case 2: {
      if (g_enrol.person >= 0) return;
      if (what == 2 && !occupied) return message("NOBODY SELECTED");
      const int k = largest_face(det, track_of);
      if (k < 0) return message("NO FACE TO ENROL");
      const int32_t person = what == 2 ? selected : recognizer_new_person();
      if (person < 0) return message("GALLERY FULL: DELETE SOMEBODY");
      g_enrol.person = person;
      g_enrol.track = tracker_tracks()[track_of[k]].id;
      g_enrol.left = FACE_ENROLL_SAMPLES;
      break;
    }
    case 3:
      if (!occupied || g_enrol.person >= 0) return;
      snprintf(text, sizeof(text), "%s DELETED", face_gallery[selected].name);
      recognizer_remove(selected);
      tracker_forget(selected);
      select_next();
      message(text);
      break;
    case 4:
      if (g_enrol.person >= 0) return;
      recognizer_remove(-1);
      tracker_forget(-1);
      message("EVERYBODY DELETED");
      break;
    default:
      break;
  }
}

// The recognition of one frame: the faces to embed, each aligned, embedded
// and compared; the enrolment takes its face's embedding. Returns the faces embedded.
uint32_t recognize(const uint8_t* input, const detections_t& det, const int8_t* track_of, uint32_t frame,
                   uint32_t* embed_us) {
  *embed_us = 0;
  const bool enrolling = g_enrol.person >= 0;
  if (!enrolling && recognizer_people() == 0U) return 0;

  // The faces worth embedding, the enrolment's first, then those longest without an embedding.
  const track_t* tracks = tracker_tracks();
  int order[DETECTOR_MAX_DETECTIONS];
  int n = 0;
  bool target_seen = false;
  // The enrolment's face before everything, then the faces still settling
  // (fewer than kSettled embeddings), the others by the age of their last one.
  constexpr uint32_t kSettled = 5;
  const auto age = [&](int k) {
    const track_t& t = tracks[track_of[k]];
    if (enrolling && t.id == g_enrol.track) return UINT32_MAX;
    return t.embedded < kSettled ? UINT32_MAX - 1U - t.embedded : frame - t.embedded_frame;
  };
  // A settled face is looked at again in turn, one per frame: its track
  // already knows who it is, and every embedding costs the frame 7 ms.
  uint32_t budget = enrolling ? FACE_EMBED_PER_FRAME : 1U;
  for (uint32_t k = 0; k < det.count; ++k) {
    if (track_of[k] < 0 || short_side(det.det[k]) < RECOGNIZER_MIN_FACE) continue;
    target_seen = target_seen || (enrolling && tracks[track_of[k]].id == g_enrol.track);
    if (tracks[track_of[k]].embedded < kSettled) budget = FACE_EMBED_PER_FRAME;
    int at = n++;
    order[at] = static_cast<int>(k);
    for (; at > 0 && age(order[at]) > age(order[at - 1]); --at) {
      const int swap = order[at];
      order[at] = order[at - 1];
      order[at - 1] = swap;
    }
  }
  if (enrolling) {
    g_enrol.lost = target_seen ? 0U : g_enrol.lost + 1U;
    if (g_enrol.lost > 30U) {
      enrol_end();
      return 0;
    }
  }

  uint32_t done = 0;
  float similarity[RECOGNIZER_MAX_PEOPLE];
  for (int i = 0; i < n && done < budget; ++i) {
    const int k = order[i];
    const int track = track_of[k];
    uint32_t npu = 0;
    recognizer_align(input, kSize, &det.det[k], face_crop);
    const int32_t err = embedder_run(face_crop, face_embedding, &npu);
    if (err != 0) {
      face_status.detector_status = err;
      printf("embedder: run failed (err=%ld)\n", static_cast<long>(err));
      break;
    }
    *embed_us += npu;
    ++done;
    recognizer_compare(face_embedding, similarity);
    tracker_identify(track, similarity, frame);
    if (g_enrol.person >= 0 && tracks[track].id == g_enrol.track) {
      recognizer_enroll(g_enrol.person, face_embedding);
      ++g_enrol.taken;
      if (--g_enrol.left == 0U) enrol_end();
    }
  }
  return done;
}

#ifdef APP_HAS_DISPLAY
// Around the picture (480 x 160 above, 480 x 160 below):
//   above: the gallery, a row per person with the name and, while the person
//          is in the picture, the similarity; the enrolment or the last message
//   below: the face score of every anchor as two heat maps (stride 8 and
//          16), the highest score, the timing and the input source
struct DisplayJob {
  uint8_t* fb;
  faces_t faces;
  detections_t det;
  char names[RECOGNIZER_MAX_PEOPLE][RECOGNIZER_NAME_SIZE];
  uint32_t samples[RECOGNIZER_MAX_PEOPLE];
  int32_t selected;
  int32_t enrolling;
  uint32_t enrol_track, enrol_left;
  char text[40];
  detector_scores_t scores;
  bool has_scores;
  Source source;
  int mode;
  uint32_t timeslot;
  float fps;
};

void draw_status(uint8_t* fb, const DisplayJob& job) {
  constexpr uint32_t kGrey = 0xC0C0C0U, kDim = 0x707070U, kGreen = 0x00FF00U, kRed = 0xFF3030U, kBlue = 0x40A0FFU,
                     kWhite = 0xFFFFFFU;
  image_fill(fb, 0, 0, IMAGE_PANEL_W, IMAGE_VIEW_TOP, 0x000000U);
  image_fill(fb, 0, IMAGE_VIEW_TOP + IMAGE_VIEW, IMAGE_PANEL_W, IMAGE_PANEL_H, 0x000000U);

  char line[64];
  image_text(fb, 12, 6, 2, "Face recognition  " FACE_NPU_NAME, kGrey);
  image_text(fb, 12, 26, 1, "YOLO26n face detector + MobileFaceNet embedder, both on the NPU", kDim);

  // The gallery: two columns of four. A person in the picture shows the
  // similarity of the best matching face, the others their samples.
  for (int p = 0; p < RECOGNIZER_MAX_PEOPLE; ++p) {
    const int x = 8 + (p / 4) * 236, y = 42 + (p % 4) * 20;
    const bool occupied = job.samples[p] != 0U;
    if (p == job.selected && occupied) image_text(fb, x, y, 2, ">", kWhite);
    if (!occupied) {
      image_fill(fb, x + 16, y + 6, x + 24, y + 8, kDim);
      continue;
    }
    float best = -1.0f;
    for (uint32_t i = 0; i < job.faces.count; ++i)
      if (job.faces.face[i].person == p && job.faces.face[i].similarity > best) best = job.faces.face[i].similarity;
    const uint32_t colour = image_person_colour(p);
    image_fill(fb, x + 14, y + 2, x + 26, y + 14, best >= 0.0f ? colour : kDim);
    if (best >= 0.0f) {
      snprintf(line, sizeof(line), "%-11.11s %.2f", job.names[p], static_cast<double>(best));
    } else {
      snprintf(line, sizeof(line), "%-11.11s", job.names[p]);
    }
    image_text(fb, x + 32, y, 2, line, best >= 0.0f ? colour : kDim);
  }

  if (job.enrolling >= 0) {
    snprintf(line, sizeof(line), "ENROLLING %.11s  %lu/%d", job.names[job.enrolling],
             static_cast<unsigned long>(FACE_ENROLL_SAMPLES - job.enrol_left), FACE_ENROLL_SAMPLES);
    image_text(fb, 12, 124, 2, line, kWhite);
  } else if (job.text[0] != 0) {
    image_text(fb, 12, 124, 2, job.text, kWhite);
  }
#ifdef APP_HAS_JOYSTICK
  image_text(fb, 12, 146, 1, joystick_help(), kDim);
#endif

  const int y = IMAGE_VIEW_TOP + IMAGE_VIEW + 8;
  if (job.has_scores) {
    // Two maps of 104 x 104 (the 52 x 52 cells of stride 8 at 2 pixels a cell).
    image_score_maps(fb, 12, y, &job.scores, DETECTOR_INPUT_SIZE, 2);
    image_text(fb, 12, y + 110, 1, "FACE SCORE PER ANCHOR  STRIDE 8, 16", kDim);
    snprintf(line, sizeof(line), "MAX %.2f", static_cast<double>(job.scores.max));
    image_text(fb, 360, y, 2, line, job.scores.max >= job.scores.threshold ? kWhite : kGrey);
    image_fill(fb, 12, y + 128, 26, y + 142, 0xFFFFFFU);
    snprintf(line, sizeof(line), "AT OR ABOVE THRESHOLD %.2f", static_cast<double>(job.scores.threshold));
    image_text(fb, 34, y + 128, 2, line, kDim);
  }
  snprintf(line, sizeof(line), "FACES %lu", static_cast<unsigned long>(job.faces.count));
  image_text(fb, 360, y + 22, 2, line, kGrey);
  snprintf(line, sizeof(line), "%.1f FPS", static_cast<double>(job.fps));
  image_text(fb, 360, y + 44, 2, line, kGrey);
  snprintf(line, sizeof(line), "DET %.1f", job.faces.npu_us / 1000.0);
  image_text(fb, 360, y + 66, 2, line, kGrey);
  snprintf(line, sizeof(line), "EMB %lux%.1f", static_cast<unsigned long>(job.faces.embedded),
           job.faces.embedded ? job.faces.embed_us / 1000.0 / job.faces.embedded : 0.0);
  image_text(fb, 360, y + 88, 2, line, kGrey);

  const char* what = job.source == kCamera ? "CAMERA" : job.source == kPlayback ? "SDS PLAY" : "TEST IMG";
  uint32_t colour = job.source == kPlayback ? kBlue : kGreen;
#ifdef APP_HAS_SDS
  if (job.mode == REC_PLAY_RECORD) {
    what = "REC";
    colour = kRed;
  }
#endif
  image_fill(fb, 360, y + 112, 376, y + 128, colour);
  image_text(fb, 382, y + 114, 2, what, colour);
}

// The display thread draws everything but the picture while the vision
// thread runs the NPU on the next frame: the picture goes into the back
// buffer in the vision thread, the rest here, from a copy of the frame's results.
constexpr int kAnchors = (kSize / 8) * (kSize / 8) + (kSize / 16) * (kSize / 16);
DisplayJob g_job;
float g_job_scores[kAnchors];
osSemaphoreId_t g_display_go;    // a job is ready
osSemaphoreId_t g_display_idle;  // the last job is on the panel: the other buffer is free
uint64_t g_display_stack[1024] __attribute__((section(APP_POOL_SECTION)));

__NO_RETURN void display_thread(void*) {
  for (;;) {
    osSemaphoreAcquire(g_display_go, osWaitForever);
    const uint32_t t0 = cycles();
    uint8_t* fb = g_job.fb;
    image_draw_faces(fb, &g_job.faces, g_job.names, kSize, g_job.enrolling >= 0 ? g_job.enrol_track : 0U);
    image_draw_landmarks(fb, &g_job.det, kSize, 0xFFFFFFU);
    draw_status(fb, g_job);
    SCB_CleanDCache_by_Addr(fb, static_cast<int32_t>(kFrameBytes));
    face_status.display_us = us(cycles() - t0);
    display_present(fb);
    // Presented takes effect at the panel's next refresh: until then the
    // other buffer is still on the panel and must not be drawn over.
    display_wait_shown(fb);
#ifdef APP_HAS_SDS
    // The frame as the panel shows it into the Panel stream (open only when
    // SDSIO-Server's flag 0 asked for it), before the vision thread may draw
    // into this buffer again: a slow link holds the loop back, no frame is lost.
    if (g_job.mode != REC_PLAY_IDLE) {
      const uint32_t t1 = cycles();
      rec_play_write_panel(fb, IMAGE_PANEL_H, IMAGE_PANEL_W * 3, g_job.timeslot);
      face_status.panel_us = us(cycles() - t1);
    }
#endif
    osSemaphoreRelease(g_display_idle);
  }
}
#endif

#ifdef APP_HAS_JOYSTICK
// ---------------------------------------------------------------------------
// The joystick: polled from its own thread, because a read of the low-power
// GPIO block takes milliseconds (17 ms for the five switches from the vision
// thread, which made the frame miss the panel's refresh and flicker). At the
// lowest priority the polls run while the vision thread waits for the NPU.
// The centre enrols the largest face as a new person, right adds samples to
// the selected person, up and down select, left held for a second deletes
// the selected person. The vision thread takes the command between two frames.
// ---------------------------------------------------------------------------
uint64_t g_joystick_stack[256] __attribute__((section(APP_POOL_SECTION)));

#ifdef APP_HAS_SDS
// SDSIO-Server's user flags that press the joystick (flag 0 is the Panel stream).
constexpr uint32_t kRemoteCentre = 1U << 1;     // key B: enrol the largest face as a new person
constexpr uint32_t kRemoteRight = 1U << 2;      // key C: add samples to the selected person
constexpr uint32_t kRemoteUp = 1U << 3;         // key D
constexpr uint32_t kRemoteDown = 1U << 4;       // key E
constexpr uint32_t kRemoteDelete = 1U << 5;     // key F: delete the selected person
constexpr uint32_t kRemoteDeleteAll = 1U << 6;  // key G: delete everybody
constexpr uint32_t kRemoteFlags = kRemoteCentre | kRemoteRight | kRemoteUp | kRemoteDown | kRemoteDelete | kRemoteDeleteAll;
#endif

__NO_RETURN void joystick_thread(void*) {
  constexpr uint32_t kPollMs = 40;
  uint32_t left_polls = 0;
  for (;;) {
    osDelay(kPollMs);
    uint32_t pressed = joystick_pressed();
    const uint32_t held = joystick_held();
#ifdef APP_HAS_SDS
    // The host's presses: SDSIO-Server's user flags 1 .. 6, one press each.
    const uint32_t remote = rec_play_take_flags(kRemoteFlags);
    if (remote & kRemoteCentre) pressed |= JOY_SELECT;
    if (remote & kRemoteRight) pressed |= JOY_RIGHT;
    if (remote & kRemoteUp) pressed |= JOY_UP;
    if (remote & kRemoteDown) pressed |= JOY_DOWN;
    if (remote & kRemoteDelete) face_command = 3;
    if (remote & kRemoteDeleteAll) face_command = 4;
#endif
    if (pressed & JOY_SELECT) face_command = 1;
    if (pressed & JOY_RIGHT) face_command = 2;
    if (pressed & (JOY_UP | JOY_DOWN)) {
      // The next enrolled person in that direction.
      const int step = (pressed & JOY_DOWN) ? 1 : RECOGNIZER_MAX_PEOPLE - 1;
      int p = face_selected;
      for (int i = 0; i < RECOGNIZER_MAX_PEOPLE; ++i) {
        p = (p + step) % RECOGNIZER_MAX_PEOPLE;
        if (face_gallery[p].samples != 0U) break;
      }
      face_selected = p;
    }
    left_polls = (held & JOY_LEFT) ? left_polls + 1 : 0;
    if (left_polls == 1000 / kPollMs) face_command = 3;
  }
}
#endif

}  // namespace

#ifndef FACE_CAMERA_AUTOSTART
#define FACE_CAMERA_AUTOSTART 1
#endif
extern "C" volatile int face_camera_enable = FACE_CAMERA_AUTOSTART;

extern "C" int app_main(void) {
  setvbuf(stdout, nullptr, _IONBF, 0);
  memset(const_cast<FaceStatus*>(&face_status), 0, sizeof(face_status));
  face_status.enrolling = -1;
  printf("Face recognition: YOLO26n and MobileFaceNet on the " FACE_NPU_NAME ", input %dx%d RGB888, faces %dx%d, core %lu MHz\n",
         kSize, kSize, EMBEDDER_INPUT_SIZE, EMBEDDER_INPUT_SIZE, static_cast<unsigned long>(SystemCoreClock / 1000000U));

  if (!sram1_power_on()) return 1;
  uint8_t* const g_input = g_slot[0];

  int32_t status = detector_init();
  if (status != 0) {
    face_status.detector_status = status;
    printf("detector: method load failed (err=%ld)\n", static_cast<long>(status));
    return 1;
  }
  recognizer_init();
  tracker_init(kSize);

#ifdef APP_HAS_JOYSTICK
  if (joystick_init() != 0) {
    printf("joystick: not available\n");
  } else {
    static const osThreadAttr_t attr = {.name = "joystick", .stack_mem = g_joystick_stack,
                                        .stack_size = sizeof(g_joystick_stack), .priority = osPriorityLow};
    osThreadNew(joystick_thread, nullptr, &attr);
  }
#endif

#ifdef APP_HAS_CAMERA
  // Debugging aid: with FACE_CAMERA_AUTOSTART 0 the camera stays off until
  // the debugger sets face_camera_enable before this point.
  const int32_t camera_status = face_camera_enable ? camera_init() : -2;
  const char* camera_kind = "OV5675 through the ISP, planar RGB888 at the model input size";
  printf("camera: %s (%ld)\n", camera_status == 0 ? camera_kind : "not available", static_cast<long>(camera_status));
#else
  const int32_t camera_status = -1;
#endif
  face_status.camera_status = camera_status;
  const bool camera_on = camera_status == 0;
#ifdef APP_HAS_CAMERA
  if (camera_on) {
    g_slot_event = osEventFlagsNew(nullptr);
    static const osThreadAttr_t attr = {.name = "camera", .stack_mem = g_camera_stack, .stack_size = sizeof(g_camera_stack),
                                        .priority = osPriorityAboveNormal};
    osThreadNew(camera_thread, nullptr, &attr);
  }
#endif

#ifdef APP_HAS_SDS
  rec_play_init(kInputBytes);
#endif

#ifdef APP_HAS_DISPLAY
  for (uint8_t* fb : g_framebuffer) {
    memset(fb, 0, kFrameBytes);
    SCB_CleanDCache_by_Addr(fb, static_cast<int32_t>(kFrameBytes));
  }
  bool display_on = display_init() == 0;
#ifdef FACE_LCD_MADCTL
  // The panel's memory access control (MADCTL, 0x36) turns or mirrors the
  // picture in the panel itself, before the video stream starts (the board
  // layer sets the value: bit 7 flips rows, bit 6 columns, on top of the 0x01
  // the pack's panel driver writes). Turning the frame buffer on the CPU
  // instead cost 60 ms a frame and starved the NPU.
  if (display_on) DSI_DCS_Short_Write(0x36, FACE_LCD_MADCTL);
#endif
  if (display_on) display_on = display_start(g_framebuffer[1]) == 0;
  if (!display_on) printf("display: not available\n");
  int back = 0;
  if (display_on) {
    g_display_go = osSemaphoreNew(1, 0, nullptr);
    g_display_idle = osSemaphoreNew(1, 1, nullptr);
    // Below the vision thread: when the NPU is done, the vision thread goes on at once.
    static const osThreadAttr_t attr = {.name = "display", .stack_mem = g_display_stack,
                                        .stack_size = sizeof(g_display_stack), .priority = osPriorityBelowNormal};
    osThreadNew(display_thread, nullptr, &attr);
  }
#endif

#ifdef FACE_HAS_TEST_IMAGE
  static_assert(TEST_IMAGE_SIZE == kSize, "model/face/make_test_image.py makes the test image at the detector's input size");
  if (!camera_on) memcpy(g_input, test_image, kInputBytes);
#else
  // No camera: a grey picture until an SDS playback brings its own. (The
  // board's image has no test image: the two networks leave no MRAM for it.)
  if (!camera_on) memset(g_input, 114, kInputBytes);
#endif

  uint32_t fps_frames = 0, fps_start = osKernelGetTickCount();
  float fps = 0.0f;
  detections_t det{};
  faces_t faces{};
  int8_t track_of[DETECTOR_MAX_DETECTIONS];
#if defined(APP_HAS_SDS) && defined(APP_HAS_CAMERA)
  int last_mode = 0;
#endif
  for (uint32_t frame = 0;; ++frame) {
    const uint32_t t_frame = cycles();
    int mode = 0;
#ifdef APP_HAS_SDS
    mode = rec_play_poll();
#ifdef APP_HAS_CAMERA
    if (camera_on && (mode == REC_PLAY_PLAYBACK) != (last_mode == REC_PLAY_PLAYBACK)) camera_pause(mode == REC_PLAY_PLAYBACK);
    last_mode = mode;
#endif
#endif
    uint32_t timeslot = osKernelGetTickCount();

    // 1. The input.
    Source source = camera_on ? kCamera : kTestImage;
    const uint8_t* input = g_input;
    uint32_t t0 = cycles();
#ifdef APP_HAS_SDS
    if (mode == REC_PLAY_PLAYBACK) {
      if (rec_play_read_input(g_input, kInputBytes, &timeslot) != 1) {
        // Ended: the streams close at the next poll, once the display thread
        // has put the last frame on the panel (and into the Panel stream).
#ifdef APP_HAS_DISPLAY
        if (display_on) {
          osSemaphoreAcquire(g_display_idle, osWaitForever);
          osSemaphoreRelease(g_display_idle);
        }
#endif
        continue;
      }
      source = kPlayback;
    }
#endif
#ifdef APP_HAS_CAMERA
    if (source == kCamera) {
      input = camera_input(200);  // the camera thread converted it already
      if (input == nullptr) {
        printf("camera: no frame for 200 ms (%lu frames, %lu errors)\n", static_cast<unsigned long>(camera_frame_count()),
               static_cast<unsigned long>(camera_error_count()));
        continue;
      }
    }
#endif
    const uint32_t t_input = cycles() - t0;

    // 2. Recording: the input.
    uint32_t t_sds = 0;
#ifdef APP_HAS_SDS
    if (mode == REC_PLAY_RECORD) {
      t0 = cycles();
      rec_play_write_input(input, kInputBytes, timeslot);
      t_sds += cycles() - t0;
    }
#endif

    // 3. The detector.
    t0 = cycles();
    status = detector_run(input, &det);
    const uint32_t t_detect = cycles() - t0;
    if (status != 0) {
      face_status.detector_status = status;
      printf("detector: run failed (err=%ld)\n", static_cast<long>(status));
      osDelay(1000);
      continue;
    }
    face_status.detector_status = 0;

    // 4. The tracks, then what the joystick or the debugger asked for.
    t0 = cycles();
    tracker_update(&det, track_of);
#ifdef FACE_FRAMES
    if (!camera_on && frame == 0) face_command = 1;  // the fixed run enrols the largest face of the first frame
#endif
    if (face_command != 0U) {
      const uint32_t what = face_command;
      face_command = 0;
      command(what, det, track_of);
    }

    // 5. The recognition.
    uint32_t embed_us = 0;
    const uint32_t embedded = recognize(input, det, track_of, frame, &embed_us);
    const uint32_t t_recognize = cycles() - t0;

    // The result of the frame: every face with its track's identity.
    const track_t* tracks = tracker_tracks();
    uint32_t known = 0;
    faces.frame = frame;
    faces.count = det.count;
    faces.npu_us = det.npu_us;
    faces.embed_us = embed_us;
    faces.embedded = embedded;
    faces.enrolled = recognizer_people();
    for (uint32_t k = 0; k < DETECTOR_MAX_DETECTIONS; ++k) {
      face_t& f = faces.face[k];
      if (k >= det.count) {
        f = face_t{};
        continue;
      }
      const detection_t& d = det.det[k];
      f.x1 = d.x1;
      f.y1 = d.y1;
      f.x2 = d.x2;
      f.y2 = d.y2;
      f.score = d.score;
      f.track = track_of[k] >= 0 ? tracks[track_of[k]].id : 0U;
      f.person = track_of[k] >= 0 ? tracks[track_of[k]].person : -1;
      f.similarity = track_of[k] >= 0 ? tracker_similarity(&tracks[track_of[k]]) : 0.0f;
      known += f.person >= 0;
    }

    // 6. The result, while recording or playing back.
#ifdef APP_HAS_SDS
    if (mode != REC_PLAY_IDLE) {
      t0 = cycles();
      faces_record_t record;
      for (uint32_t k = 0; k < DETECTOR_MAX_DETECTIONS; k++) {
        const bool used = k < faces.count;
        record.face[k].person = used ? faces.face[k].person : -1;
        record.face[k].score = used ? faces.face[k].score : 0.0f;
        record.face[k].similarity = used ? faces.face[k].similarity : 0.0f;
      }
      rec_play_write_output(&record, sizeof(record), timeslot);
      t_sds += cycles() - t0;
    }
#endif

    // 7. The panel: the picture here, the rest in the display thread while
    //    the NPU works on the next frame.
    t0 = cycles();
#ifdef APP_HAS_DISPLAY
    if (display_on) {
      osSemaphoreAcquire(g_display_idle, osWaitForever);  // the back buffer is off the panel
      uint8_t* fb = g_framebuffer[back];
      image_input_to_view(input, kSize, fb);
      g_job.fb = fb;
      g_job.faces = faces;
      g_job.det = det;
      for (int p = 0; p < RECOGNIZER_MAX_PEOPLE; ++p) {
        memcpy(g_job.names[p], face_gallery[p].name, RECOGNIZER_NAME_SIZE);
        g_job.names[p][RECOGNIZER_NAME_SIZE - 1] = 0;
        g_job.samples[p] = face_gallery[p].samples;
      }
      g_job.selected = face_selected;
      g_job.enrolling = g_enrol.person;
      g_job.enrol_track = g_enrol.track;
      g_job.enrol_left = g_enrol.left;
      if (static_cast<int32_t>(g_message_until - osKernelGetTickCount()) <= 0) g_message[0] = 0;
      memcpy(g_job.text, g_message, sizeof(g_job.text));
      g_job.has_scores = detector_last_scores(&g_job.scores) == 0 && g_job.scores.anchors <= kAnchors;
      if (g_job.has_scores) {
        memcpy(g_job_scores, g_job.scores.score, g_job.scores.anchors * sizeof(float));
        g_job.scores.score = g_job_scores;
      }
      g_job.source = source;
      g_job.mode = mode;
      g_job.timeslot = timeslot;
      g_job.fps = fps;
      osSemaphoreRelease(g_display_go);
      back ^= 1;
    }
#endif
    const uint32_t t_picture = cycles() - t0;

    // The status for the debugger, the console every 100 frames.
    ++fps_frames;
    const uint32_t now = osKernelGetTickCount();
    if (now - fps_start >= 1000U) {
      fps = fps_frames * 1000.0f / static_cast<float>(now - fps_start);
      fps_frames = 0;
      fps_start = now;
    }
    face_status.frames = frame + 1;
    face_status.source = source;
    face_status.mode = mode;
#ifdef APP_HAS_CAMERA
    face_status.camera_frames = camera_frame_count();
    face_status.camera_errors = camera_error_count();
    face_status.camera_gain = camera_gain();
    image_wb_gains(const_cast<float*>(face_status.wb_gain));
    face_status.convert_us = us(g_convert_cycles);
#endif
    face_status.frame_us = us(cycles() - t_frame);
    face_status.input_us = us(t_input);
    face_status.detect_us = us(t_detect);
    face_status.npu_us = det.npu_us;
    face_status.recognize_us = us(t_recognize);
    face_status.embed_us = embed_us;
    face_status.picture_us = us(t_picture);
    face_status.sds_us = us(t_sds);
    face_status.fps = fps;
    face_status.known = known;
    face_status.enrolling = g_enrol.person;
    face_status.enroll_left = g_enrol.left;
    memcpy(const_cast<faces_t*>(&face_status.result), &faces, sizeof(faces));
    for (int y = 0; y < 52; ++y)
      for (int x = 0; x < 52; ++x) memcpy(&face_thumbnail[(y * 52 + x) * 3], &input[((y * 8) * kSize + x * 8) * 3], 3);
#ifdef APP_HAS_CAMERA
    if (source == kCamera) camera_input_done();
#endif
#ifdef FACE_FRAMES
    // The fixed run on the test image, when no camera delivers: every
    // frame's faces on the console, then the result after FACE_FRAMES frames,
    // and exit() (semihosting SYS_EXIT) stops the model. The test image has
    // the enrolled person twice and somebody else.
    if (!camera_on) {
      printf("frame %lu: %lu face%s, %lu known, %lu embedded; detect %lu us (NPU %lu us), embed NPU %lu us\n",
             static_cast<unsigned long>(frame), static_cast<unsigned long>(faces.count), faces.count == 1 ? "" : "s",
             static_cast<unsigned long>(known), static_cast<unsigned long>(embedded),
             static_cast<unsigned long>(face_status.detect_us), static_cast<unsigned long>(det.npu_us),
             static_cast<unsigned long>(embed_us));
      for (uint32_t i = 0; i < faces.count; ++i) {
        const face_t& f = faces.face[i];
        printf("  %-11s similarity %.2f  score %.2f  x1 %.0f y1 %.0f x2 %.0f y2 %.0f\n",
               f.person >= 0 ? face_gallery[f.person].name : "?", static_cast<double>(f.similarity),
               static_cast<double>(f.score), static_cast<double>(f.x1), static_cast<double>(f.y1), static_cast<double>(f.x2),
               static_cast<double>(f.y2));
      }
      if (frame + 1 >= FACE_FRAMES) {
        const bool pass = known == 2 && faces.count >= 3;
        printf("Test_result: %s\n", pass ? "PASS" : "FAIL");
        exit(pass ? 0 : 1);
      }
    }
#endif
    if (frame % 100 == 0) {
      printf("frame %lu: %lu face%s, %lu known of %lu enrolled, %.1f fps; frame %lu us = input %lu + detect %lu (NPU %lu) + recognize %lu (%lu faces, NPU %lu) + picture %lu + SDS %lu; display %lu, convert %lu\n",
             static_cast<unsigned long>(frame), static_cast<unsigned long>(faces.count), faces.count == 1 ? "" : "s",
             static_cast<unsigned long>(known), static_cast<unsigned long>(faces.enrolled), static_cast<double>(fps),
             static_cast<unsigned long>(face_status.frame_us), static_cast<unsigned long>(face_status.input_us),
             static_cast<unsigned long>(face_status.detect_us), static_cast<unsigned long>(det.npu_us),
             static_cast<unsigned long>(face_status.recognize_us), static_cast<unsigned long>(embedded),
             static_cast<unsigned long>(embed_us), static_cast<unsigned long>(face_status.picture_us),
             static_cast<unsigned long>(face_status.sds_us), static_cast<unsigned long>(face_status.display_us),
             static_cast<unsigned long>(face_status.convert_us));
    }
  }
}
