/*
 * Copyright 2026 Arm Limited and/or its affiliates.
 * SPDX-License-Identifier: Apache-2.0
 *
 * The face detector and the face embedder: model/face/face.py, quantized by
 * model/face/quantize_face.py into FaceRecognition.pt2 and lowered by
 * create_ai_layer.py into ai_layer/ as the methods `detect` and `embed` of
 * one program, each one command stream on the Ethos-U85.
 *
 * Both methods take the picture as int8, q = pixel - 128 (RGB in [0, 1] at
 * 1/255 per step, zero point -128), and return float: the Ethos-U delegate
 * works in int8, the CPU dequantizes its outputs (the AI layer's
 * "Quantized dequantize" operator).
 *
 * `detect` returns, per anchor, the box distances, the face score and the
 * positions of five landmarks relative to the anchor. The CPU does what is
 * left of the YOLO26 head: the threshold, the distances and positions of the
 * survivors turned into boxes and points. The one-to-one head of YOLO26 is
 * NMS-free; an IoU check still drops the rare duplicate.
 *
 * `embed` returns the embedding of one face; the CPU scales it to length 1,
 * so that the dot product of two embeddings is their cosine.
 *
 * The application hands the camera's RGB888 bytes to the methods as they
 * are. The Ethos-U backend copies each input into the NPU scratch with
 * arm_ethos_io_memcpy(); the override below turns RGB888 into the int8 input
 * on the way (q = pixel - 128 = pixel ^ 0x80): no conversion pass.
 */

#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <new>
#include <utility>
#include <vector>

#include <arm_mve.h>

#include "RTE_Components.h"
#include CMSIS_device_header

#include <executorch/extension/data_loader/buffer_data_loader.h>
#include <executorch/runtime/core/evalue.h>
#include <executorch/runtime/core/exec_aten/exec_aten.h>
#include <executorch/runtime/core/memory_allocator.h>
#include <executorch/runtime/platform/runtime.h>

#include "FaceRecognition_pte.h"
#include "arm_embedded_module.hpp"
#include "detector.h"

using arm::embedded::EmbeddedModule;
using executorch::aten::DimOrderType;
using executorch::aten::ScalarType;
using executorch::aten::SizesType;
using executorch::aten::Tensor;
using executorch::aten::TensorImpl;
using executorch::extension::BufferDataLoader;
using executorch::runtime::EValue;
using executorch::runtime::MemoryAllocator;

namespace {

// Score threshold of a face (model/face/face.py SCORE_THRESHOLD;
// model/face/eval_faces.py measures the detector and the recognition with it).
constexpr float kScoreThreshold = 0.35f;
constexpr float kIouDuplicate = 0.70f;

// The program's methods and the sizes the application is built for. The
// program says its own in constant methods (quantize_face.py), which
// detector_init() checks.
constexpr const char* kDetect = "detect";
constexpr const char* kEmbed = "embed";
constexpr int kSize = DETECTOR_SIZE;
constexpr int kStrides[] = {8, 16};           // model/face/yolo26n-noattn-face.yaml has no stride 32 output
constexpr int kAnchors = (kSize / 8) * (kSize / 8) + (kSize / 16) * (kSize / 16);
constexpr size_t kInputNumel = static_cast<size_t>(kSize) * kSize * 3;
constexpr size_t kFaceNumel = static_cast<size_t>(EMBEDDER_INPUT_SIZE) * EMBEDDER_INPUT_SIZE * 3;
constexpr int32_t kInputShape[] = {1, kSize, kSize, 3};
constexpr int32_t kFaceShape[] = {1, EMBEDDER_INPUT_SIZE, EMBEDDER_INPUT_SIZE, 3};
static_assert(kInputNumel != kFaceNumel, "the input copy tells the two inputs apart by their size");

// Method pool: the runtime's structures and the planned buffers of both
// methods: the inputs (the detector's 507 kB, the face's 37 kB), the
// delegate's int8 outputs and their float copies (the detector's 50 kB and
// 198 kB). Temp pool: Vela's scratch, the larger of the two methods' (the
// detector's, 1223 kB). detector_method_pool_used shows what the method pool
// holds.
constexpr size_t kMethodPoolSize = 0x100000;
constexpr size_t kTempPoolSize = 0x140000;
alignas(16) uint8_t g_method_pool[kMethodPoolSize] __attribute__((section(APP_POOL_SECTION)));
#ifndef APP_TEMP_POOL_SECTION
#define APP_TEMP_POOL_SECTION APP_POOL_SECTION
#endif
alignas(16) uint8_t g_temp_pool[kTempPoolSize] __attribute__((section(APP_TEMP_POOL_SECTION)));

bool g_have_scores;
const float* g_scores;
uint32_t g_candidates;       // anchors of the last run above the threshold
float g_score_max;           // its highest score
uint32_t g_npu_begin, g_npu_cycles;

inline uint32_t cycles() { return DWT->CYCCNT; }
inline uint32_t us(uint32_t c) { return static_cast<uint32_t>(static_cast<uint64_t>(c) * 1000000U / SystemCoreClock); }

// The module and the input tensors live as long as the application.
alignas(EmbeddedModule) uint8_t g_module_storage[sizeof(EmbeddedModule)];
EmbeddedModule* g_module;
std::array<SizesType, 4> g_sizes;
std::array<DimOrderType, 4> g_dim_order;
alignas(TensorImpl) uint8_t g_input_storage[sizeof(TensorImpl)];
TensorImpl* g_input;
std::array<SizesType, 4> g_face_sizes;
alignas(TensorImpl) uint8_t g_face_storage[sizeof(TensorImpl)];
TensorImpl* g_face;

float iou(const detection_t& a, const detection_t& b) {
  const float w = fminf(a.x2, b.x2) - fmaxf(a.x1, b.x1);
  const float h = fminf(a.y2, b.y2) - fmaxf(a.y1, b.y1);
  if (w <= 0.0f || h <= 0.0f) return 0.0f;
  const float inter = w * h;
  return inter / ((a.x2 - a.x1) * (a.y2 - a.y1) + (b.x2 - b.x1) * (b.y2 - b.y1) - inter);
}

// The rest of the YOLO26 head: the anchors above the threshold, their
// distances to boxes, their landmark offsets to points. The outputs are
// anchor-major: box[a * 4 + side], score[a], kpt[a * 10 + 2 * landmark + axis].
uint32_t decode(const float* box, const float* score, const float* kpt, detection_t* out) {
  detection_t found[DETECTOR_MAX_DETECTIONS * 2];
  int n = 0;
  int base = 0;
  g_candidates = 0;
  g_score_max = 0.0f;
  for (int stride : kStrides) {
    const int cells = kSize / stride;
    for (int a = base; a < base + cells * cells; ++a) {
      const float best = score[a];
      if (best > g_score_max) g_score_max = best;
      if (best < kScoreThreshold) continue;
      ++g_candidates;
      const int cell = a - base;
      const float cx = static_cast<float>(cell % cells) + 0.5f;
      const float cy = static_cast<float>(cell / cells) + 0.5f;
      const float s = static_cast<float>(stride);
      detection_t d;
      const float* ltrb = box + a * 4;
      d.x1 = (cx - ltrb[0]) * s;
      d.y1 = (cy - ltrb[1]) * s;
      d.x2 = (cx + ltrb[2]) * s;
      d.y2 = (cy + ltrb[3]) * s;
      d.score = best;
      const float* xy = kpt + a * 2 * DETECTOR_LANDMARKS;
      for (int k = 0; k < DETECTOR_LANDMARKS; ++k) {
        d.point[k][0] = (cx + xy[2 * k]) * s;
        d.point[k][1] = (cy + xy[2 * k + 1]) * s;
      }
      if (n < DETECTOR_MAX_DETECTIONS * 2) {
        found[n++] = d;
      } else {  // full: replace the weakest
        int weakest = 0;
        for (int i = 1; i < n; ++i)
          if (found[i].score < found[weakest].score) weakest = i;
        if (d.score > found[weakest].score) found[weakest] = d;
      }
    }
    base += cells * cells;
  }

  // Strongest first, drop what overlaps a stronger box.
  for (int i = 1; i < n; ++i)
    for (int j = i; j > 0 && found[j].score > found[j - 1].score; --j) std::swap(found[j], found[j - 1]);
  uint32_t kept = 0;
  for (int i = 0; i < n && kept < DETECTOR_MAX_DETECTIONS; ++i) {
    bool duplicate = false;
    for (uint32_t k = 0; k < kept && !duplicate; ++k) duplicate = iou(found[i], out[k]) > kIouDuplicate;
    if (!duplicate) out[kept++] = found[i];
  }
  return kept;
}

// A constant method of the program: its one integer, or -1.
int64_t program_constant(EmbeddedModule& module, const char* name) {
  auto result = module.execute(name);
  if (!result.ok() || result->size() != 1 || !(*result)[0].isInt()) return -1;
  return (*result)[0].toInt();
}

// The method allocator, with its high-water mark for the debugger
// (detector_method_pool_used).
class TrackingAllocator : public MemoryAllocator {
 public:
  using MemoryAllocator::MemoryAllocator;
  void* allocate(size_t size, size_t alignment = kDefaultAlignment) override {
    void* p = MemoryAllocator::allocate(size, alignment);
    if (p != nullptr) used = static_cast<size_t>(static_cast<uint8_t*>(p) + size - base_address());
    return p;
  }
  size_t used = 0;
};
TrackingAllocator* g_method_allocator;

}  // namespace

extern "C" {
// For the debugger: the method pool's high-water mark.
volatile uint32_t detector_method_pool_used;
}

extern "C" const int DETECTOR_INPUT_SIZE = kSize;
extern "C" const int DETECTOR_ANCHORS = kAnchors;

// The Ethos-U backend's IO copy hook (strong override of the weak default).
// The inputs, the only copies of their sizes: RGB888 to int8 (x ^ 0x80), 16
// bytes per Helium load / store, tail by predicate. Everything else (the
// outputs, a few kB) is a memcpy.
extern "C" void arm_ethos_io_memcpy(void* dst, const void* src, size_t size) {
  if (size == kInputNumel || size == kFaceNumel) {
    const uint8_t* s = static_cast<const uint8_t*>(src);
    uint8_t* d = static_cast<uint8_t*>(dst);
    const uint8x16_t offset = vdupq_n_u8(0x80);
    for (int32_t left = static_cast<int32_t>(size); left > 0; left -= 16, s += 16, d += 16) {
      mve_pred16_t pred = vctp8q(static_cast<uint32_t>(left));
      vstrbq_p_u8(d, veorq_u8(vldrbq_z_u8(s, pred), offset), pred);
    }
    return;
  }
  memcpy(dst, src, size);
}

// The driver's hooks around the NPU job: command stream start to interrupt.
extern "C" void ethosu_inference_begin(struct ethosu_driver* drv, void* user_arg) {
  (void)drv;
  (void)user_arg;
  g_npu_begin = cycles();
}
extern "C" void ethosu_inference_end(struct ethosu_driver* drv, void* user_arg) {
  (void)drv;
  (void)user_arg;
  g_npu_cycles += cycles() - g_npu_begin;
}

extern "C" int32_t detector_init(void) {
  executorch::runtime::runtime_init();
  DCB->DEMCR |= DCB_DEMCR_TRCENA_Msk;
  DWT->CTRL |= DWT_CTRL_CYCCNTENA_Msk;

  auto method_allocator = std::make_unique<TrackingAllocator>(kMethodPoolSize, g_method_pool);
  g_method_allocator = method_allocator.get();
  g_module = new (g_module_storage)
      EmbeddedModule(FaceRecognition_pte, FaceRecognition_pte_size,
                     std::make_unique<BufferDataLoader>(FaceRecognition_pte, FaceRecognition_pte_size),
                     std::move(method_allocator), std::make_unique<MemoryAllocator>(kTempPoolSize, g_temp_pool));
  for (int i = 0; i < 4; ++i) {
    g_sizes[i] = kInputShape[i];
    g_face_sizes[i] = kFaceShape[i];
    g_dim_order[i] = static_cast<DimOrderType>(i);
  }
  g_input = new (g_input_storage) TensorImpl(ScalarType::Char, 4, g_sizes.data(), nullptr, g_dim_order.data());
  g_face = new (g_face_storage) TensorImpl(ScalarType::Char, 4, g_face_sizes.data(), nullptr, g_dim_order.data());
  int32_t err = static_cast<int32_t>(g_module->load_method(kDetect));
  if (err == 0) err = static_cast<int32_t>(g_module->load_method(kEmbed));
  detector_method_pool_used = g_method_allocator->used;
  if (err != 0) return err;
  // The program must be the one this application is built for.
  if (program_constant(*g_module, "DETECT_SIZE") != kSize || program_constant(*g_module, "DETECT_ANCHORS") != kAnchors ||
      program_constant(*g_module, "EMBED_SIZE") != EMBEDDER_INPUT_SIZE ||
      program_constant(*g_module, "EMBED_DIM") != EMBEDDER_DIM) {
    return -2;
  }
  detector_method_pool_used = g_method_allocator->used;
  return 0;
}

extern "C" int32_t detector_run(const uint8_t* rgb, detections_t* out) {
  g_input->set_data(const_cast<uint8_t*>(rgb));
  std::vector<EValue> inputs{EValue(Tensor(g_input))};

  g_npu_cycles = 0;
  const uint32_t t0 = cycles();
  auto result = g_module->execute(kDetect, inputs);
  if (!result.ok()) return static_cast<int32_t>(result.error());
  if (result->size() != 3) return -1;
  out->count = decode((*result)[0].toTensor().const_data_ptr<float>(), (*result)[1].toTensor().const_data_ptr<float>(),
                      (*result)[2].toTensor().const_data_ptr<float>(), out->det);
  g_scores = (*result)[1].toTensor().const_data_ptr<float>();
  g_have_scores = true;
  out->total_us = us(cycles() - t0);
  out->npu_us = us(g_npu_cycles);
  for (uint32_t i = out->count; i < DETECTOR_MAX_DETECTIONS; ++i) out->det[i] = detection_t{};
  return 0;
}

extern "C" int32_t detector_last_scores(detector_scores_t* out) {
  if (!g_have_scores) return -1;
  out->threshold = kScoreThreshold;
  out->candidates = g_candidates;
  out->max = g_score_max;
  out->anchors = static_cast<uint32_t>(kAnchors);
  out->score = g_scores;
  return 0;
}

extern "C" int32_t embedder_run(const uint8_t* face_rgb, float* embedding, uint32_t* npu_us) {
  g_face->set_data(const_cast<uint8_t*>(face_rgb));
  std::vector<EValue> inputs{EValue(Tensor(g_face))};

  g_npu_cycles = 0;
  auto result = g_module->execute(kEmbed, inputs);
  if (!result.ok()) return static_cast<int32_t>(result.error());
  if (result->size() != 1) return -1;
  if (npu_us != nullptr) *npu_us = us(g_npu_cycles);

  // Scale to length 1.
  const float* e = (*result)[0].toTensor().const_data_ptr<float>();
  float sum = 0.0f;
  for (int i = 0; i < EMBEDDER_DIM; ++i) {
    const float v = e[i];
    embedding[i] = v;
    sum += v * v;
  }
  const float inv = sum > 0.0f ? 1.0f / sqrtf(sum) : 0.0f;
  for (int i = 0; i < EMBEDDER_DIM; ++i) embedding[i] *= inv;
  return 0;
}
