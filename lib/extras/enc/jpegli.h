// Copyright (c) the JPEG XL Project Authors.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd

#ifndef JPEGLI_LIB_EXTRAS_ENC_JPEGLI_H_
#define JPEGLI_LIB_EXTRAS_ENC_JPEGLI_H_

// Encodes JPG pixels and metadata in memory using the libjpegli library.

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "lib/base/data_parallel.h"
#include "lib/base/status.h"

namespace jpegli {
namespace extras {

class PackedPixelFile;

struct JpegSettings {
  bool xyb = false;
  bool rgb = false;
  bool yuv = false;
  bool use_sharpyuv = false;
  size_t target_size = 0;
  float quality = 0.0f;
  float distance = 1.f;
  int adaptive_quantization_mode = 2;
  bool use_adaptive_quantization = true;
  bool visual_energy_correction = true;
  // -1: default based on aq_mode (enabled in mode 2, disabled in mode 0/1). 0: disabled, 1: enabled.
  int energy_based_rdoq = -1;
  bool wasserstein_quant = false;
  bool trellis_rdoq = false;
  bool spatial_refine = true;
  float trellis_lambda = -1.0f;
  // Adaptive quantization scale factor. If negative (default: -1.0f), auto.
  float aq_scale = -1.0f;
  bool use_std_quant_tables = false;
  int progressive_level = 2;
  bool optimize_coding = true;
  std::string chroma_subsampling;
  int libjpeg_quality = 0;
  std::string libjpeg_chroma_subsampling;
  // Parameters for selecting distance based on PSNR target.
  float psnr_target = 0.0f;
  float search_tolerance = 0.01;
  float min_distance = 0.1f;
  float max_distance = 25.0f;
  // If not empty, must contain concatenated APP marker segments. In this case,
  // these and only these APP marker segments will be written to the JPEG
  // output. In xyb mode app_data must not contain an ICC profile, in this
  // case an additional APP2 ICC profile for the XYB colorspace will be emitted.
  std::vector<uint8_t> app_data;
  // Factor in [0.0, 1.0] to align Cb quantization and dead-zoning with Cr,
  // preventing color shifting in fine yellow and warm details.
  float color_shift_correction = 1.0f;
  // Chroma AC step multiplier (< 0.0f = auto saturated-red protection,
  // 1.0f = neutral, < 1.0f = finer chroma AC steps).
  float chroma_ac_scale = -1.0f;
};

// Returns 0.85f when the 99th percentile of |Cr - 128| over every 4th row
// reaches 90 (saturated red/cyan/magenta content), and 1.0f otherwise.
float DetectSaturatedRedChromaScale(const PackedPixelFile& ppf);

// Auto-detects Cb-to-Cr quantization alignment factor in [0.0, 1.0] to prevent
// yellow/warm and vivid negative-Cb HF desaturation in both 4:4:4 and
// non-sharp_yuv subsampled modes. Values >= 0.95 snap to 1.0 so Cb and Cr share
// a single chroma DQT table.
float DetectColorShiftCorrection(const PackedPixelFile& ppf, bool is_444,
                                 bool use_sharpyuv);

Status EncodeJpeg(const PackedPixelFile& ppf, const JpegSettings& jpeg_settings,
                  ThreadPool* pool, std::vector<uint8_t>* compressed);

}  // namespace extras
}  // namespace jpegli

#endif  // JPEGLI_LIB_EXTRAS_ENC_JPEGLI_H_
