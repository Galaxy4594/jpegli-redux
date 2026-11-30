// Copyright (c) the JPEG XL Project Authors.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd

#include "lib/extras/enc/jpegli.h"

#include <setjmp.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <hwy/aligned_allocator.h>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include "lib/base/byte_order.h"
#include "lib/base/common.h"
#include "lib/base/data_parallel.h"
#include "lib/base/status.h"
#include "lib/base/types.h"
#include "lib/cms/cms.h"
#include "lib/cms/color_encoding_internal.h"
#include "lib/extras/codestream_header.h"
#include "lib/extras/enc/encode.h"
#include "lib/extras/packed_image.h"
#include "lib/extras/simd_util.h"
#include "lib/extras/xyb_transform.h"
#include "lib/jpegli/common.h"
#include "lib/jpegli/encode.h"
#include "lib/jpegli/encode_internal.h"
#include "lib/jpegli/scoped_thread_pool.h"
#include "lib/jpegli/types.h"

namespace jpegli {
namespace extras {

namespace {

void MyErrorExit(j_common_ptr cinfo) {
  jmp_buf* env = static_cast<jmp_buf*>(cinfo->client_data);
  (*cinfo->err->output_message)(cinfo);
  jpegli_destroy_compress(reinterpret_cast<j_compress_ptr>(cinfo));
  longjmp(*env, 1);
}

Status VerifyInput(const PackedPixelFile& ppf) {
  const JpegliBasicInfo& info = ppf.info;
  JPEGLI_RETURN_IF_ERROR(Encoder::VerifyBasicInfo(info));
  if (ppf.frames.size() != 1) {
    return JPEGLI_FAILURE("JPEG input must have exactly one frame.");
  }
  if (info.num_color_channels != 1 && info.num_color_channels != 3) {
    return JPEGLI_FAILURE("Invalid number of color channels %d",
                          info.num_color_channels);
  }
  const PackedImage& image = ppf.frames[0].color;
  JPEGLI_RETURN_IF_ERROR(Encoder::VerifyImageSize(image, info));
  if (image.xsize != info.xsize || image.ysize != info.ysize) {
    return JPEGLI_FAILURE("Frame size does not match image size.");
  }
  if (image.format.data_type == JPEGLI_TYPE_FLOAT16) {
    return JPEGLI_FAILURE("FLOAT16 input is not supported.");
  }
  JPEGLI_RETURN_IF_ERROR(
      Encoder::VerifyBitDepth(image.format.data_type, info.bits_per_sample,
                              info.exponent_bits_per_sample));
  if (image.format.data_type == JPEGLI_TYPE_UINT8 &&
      info.bits_per_sample != 8) {
    return JPEGLI_FAILURE("Only 8-bit unsigned char input is supported.");
  }
  if (image.format.data_type == JPEGLI_TYPE_UINT16 &&
      (info.bits_per_sample < 9 || info.bits_per_sample > 16)) {
    return JPEGLI_FAILURE("UINT16 input must have 9 to 16 bits per sample.");
  }
  return true;
}

Status GetColorEncoding(const PackedPixelFile& ppf,
                        ColorEncoding* color_encoding) {
  if (ppf.primary_color_representation == PackedPixelFile::kIccIsPrimary) {
    IccBytes icc = ppf.icc;
    JPEGLI_RETURN_IF_ERROR(
        color_encoding->SetICC(std::move(icc), JpegliGetDefaultCms()));
  } else {
    JPEGLI_RETURN_IF_ERROR(color_encoding->FromExternal(ppf.color_encoding));
  }
  if (color_encoding->ICC().empty()) {
    return JPEGLI_FAILURE("Invalid color encoding.");
  }
  return true;
}

bool HasICCProfile(const std::vector<uint8_t>& app_data) {
  size_t pos = 0;
  while (pos < app_data.size()) {
    if (pos + 16 > app_data.size()) return false;
    uint8_t marker = app_data[pos + 1];
    size_t marker_len = (app_data[pos + 2] << 8) + app_data[pos + 3] + 2;
    if (marker == 0xe2 && memcmp(&app_data[pos + 4], "ICC_PROFILE", 12) == 0) {
      return true;
    }
    pos += marker_len;
  }
  return false;
}

Status WriteAppData(j_compress_ptr cinfo,
                    const std::vector<uint8_t>& app_data) {
  size_t pos = 0;
  while (pos < app_data.size()) {
    if (pos + 4 > app_data.size()) {
      return JPEGLI_FAILURE("Incomplete APP header.");
    }
    uint8_t marker = app_data[pos + 1];
    size_t marker_len = (app_data[pos + 2] << 8) + app_data[pos + 3] + 2;
    if (app_data[pos] != 0xff || marker < 0xe0 || marker > 0xef) {
      return JPEGLI_FAILURE("Invalid APP marker %02x %02x", app_data[pos],
                            marker);
    }
    if (marker_len <= 4) {
      return JPEGLI_FAILURE("Invalid APP marker length.");
    }
    if (pos + marker_len > app_data.size()) {
      return JPEGLI_FAILURE("Incomplete APP data");
    }
    jpegli_write_marker(cinfo, marker, &app_data[pos + 4], marker_len - 4);
    pos += marker_len;
  }
  return true;
}

constexpr int kICCMarker = 0xe2;
constexpr unsigned char kICCSignature[12] = {
    0x49, 0x43, 0x43, 0x5F, 0x50, 0x52, 0x4F, 0x46, 0x49, 0x4C, 0x45, 0x00};
constexpr uint8_t kUnknownTf = 2;
constexpr unsigned char kCICPTagSignature[4] = {0x63, 0x69, 0x63, 0x70};
constexpr size_t kCICPTagSize = 12;

bool FindCICPTag(const uint8_t* icc_data, size_t len, bool is_first_chunk,
                 size_t* cicp_offset, size_t* cicp_length, uint8_t* cicp_tag,
                 size_t* cicp_pos) {
  if (is_first_chunk) {
    // Look up the offset of the CICP tag from the first chunk of ICC data.
    if (len < 132) {
      return false;
    }
    uint32_t tag_count = LoadBE32(&icc_data[128]);
    if (len < 132 + static_cast<uint64_t>(12) * tag_count) {
      return false;
    }
    for (uint32_t i = 0; i < tag_count; ++i) {
      if (memcmp(&icc_data[132 + 12 * i], kCICPTagSignature, 4) == 0) {
        *cicp_offset = LoadBE32(&icc_data[136 + 12 * i]);
        *cicp_length = LoadBE32(&icc_data[140 + 12 * i]);
      }
    }
    if (*cicp_length < kCICPTagSize) {
      return false;
    }
  }
  if (*cicp_offset < len) {
    size_t n_bytes = std::min(len - *cicp_offset, kCICPTagSize - *cicp_pos);
    memcpy(&cicp_tag[*cicp_pos], &icc_data[*cicp_offset], n_bytes);
    *cicp_pos += n_bytes;
    *cicp_offset = 0;
  } else {
    *cicp_offset -= len;
  }
  return true;
}

uint8_t LookupCICPTransferFunctionFromAppData(const uint8_t* app_data,
                                              size_t len) {
  size_t last_index = 0;
  size_t cicp_offset = 0;
  size_t cicp_length = 0;
  uint8_t cicp_tag[kCICPTagSize] = {};
  size_t cicp_pos = 0;
  size_t pos = 0;
  while (pos < len) {
    const uint8_t* marker = &app_data[pos];
    if (pos + 4 > len) {
      return kUnknownTf;
    }
    size_t marker_size = (marker[2] << 8) + marker[3] + 2;
    if (pos + marker_size > len) {
      return kUnknownTf;
    }
    if (marker_size < 18 || marker[0] != 0xff || marker[1] != kICCMarker ||
        memcmp(&marker[4], kICCSignature, 12) != 0) {
      pos += marker_size;
      continue;
    }
    uint8_t index = marker[16];
    uint8_t total = marker[17];
    const uint8_t* payload = marker + 18;
    const size_t payload_size = marker_size - 18;
    if (index != last_index + 1 || index > total) {
      return kUnknownTf;
    }
    if (!FindCICPTag(payload, payload_size, last_index == 0, &cicp_offset,
                     &cicp_length, &cicp_tag[0], &cicp_pos)) {
      return kUnknownTf;
    }
    if (cicp_pos == kCICPTagSize) {
      break;
    }
    ++last_index;
  }
  if (cicp_pos >= kCICPTagSize && memcmp(cicp_tag, kCICPTagSignature, 4) == 0) {
    return cicp_tag[9];
  }
  return kUnknownTf;
}

uint8_t LookupCICPTransferFunctionFromICCProfile(const uint8_t* icc_data,
                                                 size_t len) {
  size_t cicp_offset = 0;
  size_t cicp_length = 0;
  uint8_t cicp_tag[kCICPTagSize] = {};
  size_t cicp_pos = 0;
  if (!FindCICPTag(icc_data, len, true, &cicp_offset, &cicp_length,
                   &cicp_tag[0], &cicp_pos)) {
    return kUnknownTf;
  }
  if (cicp_pos >= kCICPTagSize && memcmp(cicp_tag, kCICPTagSignature, 4) == 0) {
    return cicp_tag[9];
  }
  return kUnknownTf;
}

void ToFloatRow(const uint8_t* row_in, JpegliPixelFormat format,
                uint32_t bits_per_sample, size_t xsize, size_t c_out,
                float* row_out) {
  bool is_little_endian =
      (format.endianness == JPEGLI_LITTLE_ENDIAN ||
       (format.endianness == JPEGLI_NATIVE_ENDIAN && IsLittleEndian()));
  static constexpr double kMul8 = 1.0 / 255.0;
  const uint32_t maxval16 =
      (bits_per_sample >= 1 && bits_per_sample <= 16)
          ? ((1u << bits_per_sample) - 1u)
          : 65535u;
  const double mul16 = 1.0 / static_cast<double>(maxval16);
  const size_t c_in = format.num_channels;
  if (format.data_type == JPEGLI_TYPE_UINT8) {
    for (size_t x = 0; x < xsize; ++x) {
      for (size_t c = 0; c < c_out; ++c) {
        const size_t ix = c_in * x + c;
        row_out[c_out * x + c] = row_in[ix] * kMul8;
      }
    }
  } else if (format.data_type == JPEGLI_TYPE_UINT16 && is_little_endian) {
    for (size_t x = 0; x < xsize; ++x) {
      for (size_t c = 0; c < c_out; ++c) {
        const size_t ix = c_in * x + c;
        uint32_t v = std::min<uint32_t>(LoadLE16(&row_in[2 * ix]), maxval16);
        row_out[c_out * x + c] = static_cast<float>(v * mul16);
      }
    }
  } else if (format.data_type == JPEGLI_TYPE_UINT16 && !is_little_endian) {
    for (size_t x = 0; x < xsize; ++x) {
      for (size_t c = 0; c < c_out; ++c) {
        const size_t ix = c_in * x + c;
        uint32_t v = std::min<uint32_t>(LoadBE16(&row_in[2 * ix]), maxval16);
        row_out[c_out * x + c] = static_cast<float>(v * mul16);
      }
    }
  } else if (format.data_type == JPEGLI_TYPE_FLOAT && is_little_endian) {
    for (size_t x = 0; x < xsize; ++x) {
      for (size_t c = 0; c < c_out; ++c) {
        const size_t ix = c_in * x + c;
        row_out[c_out * x + c] = LoadLEFloat(&row_in[4 * ix]);
      }
    }
  } else if (format.data_type == JPEGLI_TYPE_FLOAT && !is_little_endian) {
    for (size_t x = 0; x < xsize; ++x) {
      for (size_t c = 0; c < c_out; ++c) {
        const size_t ix = c_in * x + c;
        row_out[c_out * x + c] = LoadBEFloat(&row_in[4 * ix]);
      }
    }
  }
}

Status EncodeJpegToTargetSize(const PackedPixelFile& ppf,
                              const JpegSettings& jpeg_settings,
                              size_t target_size, ThreadPool* pool,
                              std::vector<uint8_t>* output) {
  output->clear();
  size_t best_error = std::numeric_limits<size_t>::max();
  float distance0 = -1.0f;
  float distance1 = -1.0f;
  float distance = 1.0f;
  for (int step = 0; step < 15; ++step) {
    JpegSettings settings = jpeg_settings;
    settings.libjpeg_quality = 0;
    settings.distance = distance;
    settings.target_size = 0;
    std::vector<uint8_t> compressed;
    JPEGLI_RETURN_IF_ERROR(EncodeJpeg(ppf, settings, pool, &compressed));
    size_t size = compressed.size();
    // prefer being under the target size to being over it
    size_t error = size < target_size
                       ? target_size - size
                       : static_cast<size_t>(1.2f * (size - target_size));
    if (error < best_error) {
      best_error = error;
      std::swap(*output, compressed);
    }
    float rel_error = size * 1.0f / target_size;
    if (std::abs(rel_error - 1.0f) < 0.002f) {
      break;
    }
    if (size < target_size) {
      distance1 = distance;
    } else {
      distance0 = distance;
    }
    if (distance1 == -1) {
      distance *= std::pow(rel_error, 1.5) * 1.05;
    } else if (distance0 == -1) {
      distance *= std::pow(rel_error, 1.5) * 0.95;
    } else {
      distance = 0.5 * (distance0 + distance1);
    }
  }
  return true;
}

}  // namespace

float DetectSaturatedRedChromaScale(const PackedPixelFile& ppf) {
  static constexpr int kSaturatedRedCr = 90;
  static constexpr int kSaturatedRedThresholdFixed =
      kSaturatedRedCr * 32768 - 16384;  // 2932736: ((|cr| + 16384) >> 15) >= 90
  static constexpr float kSaturatedRedChromaScale = 0.85f;
  uint64_t above_90 = 0;
  uint64_t total = 0;
  const unsigned hw_threads = std::thread::hardware_concurrency();
  for (const auto& frame : ppf.frames) {
    const PackedImage& img = frame.color;
    const size_t nc = img.format.num_channels;
    if (nc < 3) continue;
    const size_t num_rows = (img.ysize + 3) / 4;
    if (img.format.data_type == JPEGLI_TYPE_UINT8) {
      const uint8_t* base = reinterpret_cast<const uint8_t*>(img.pixels());
      const size_t nt =
          (num_rows * img.xsize >= 131072 && hw_threads > 1)
              ? std::min<size_t>(hw_threads, 8)
              : 1;
      if (nt == 1) {
        uint64_t sat = 0;
        for (size_t ri = 0; ri < num_rows; ++ri) {
          const uint8_t* p = base + (ri * 4) * img.stride;
          for (size_t x = 0; x < img.xsize; ++x, p += nc) {
            int cr = 16384 * static_cast<int>(p[0]) -
                     13720 * static_cast<int>(p[1]) -
                     2664 * static_cast<int>(p[2]);
            int acr = cr < 0 ? -cr : cr;
            sat += static_cast<uint64_t>(acr >= kSaturatedRedThresholdFixed);
          }
        }
        above_90 += sat;
      } else {
        std::vector<uint64_t> partial(nt, 0);
        ScopedThreadPool pool(nt);
        pool.Run([&](size_t tid, size_t nthreads) {
          const size_t r0 = (num_rows * tid) / nthreads;
          const size_t r1 = (num_rows * (tid + 1)) / nthreads;
          uint64_t sat = 0;
          for (size_t ri = r0; ri < r1; ++ri) {
            const uint8_t* p = base + (ri * 4) * img.stride;
            for (size_t x = 0; x < img.xsize; ++x, p += nc) {
              int cr = 16384 * static_cast<int>(p[0]) -
                       13720 * static_cast<int>(p[1]) -
                       2664 * static_cast<int>(p[2]);
              int acr = cr < 0 ? -cr : cr;
              sat += static_cast<uint64_t>(acr >= kSaturatedRedThresholdFixed);
            }
          }
          partial[tid] = sat;
        });
        for (uint64_t v : partial) above_90 += v;
      }
      total += num_rows * img.xsize;
    } else {
      for (size_t y = 0; y < img.ysize; y += 4) {
        for (size_t x = 0; x < img.xsize; ++x) {
          float r = img.GetPixelValue(y, x, 0);
          float g = img.GetPixelValue(y, x, 1);
          float b = img.GetPixelValue(y, x, 2);
          float cr = 255.0f * (0.5f * r - 0.418688f * g - 0.081312f * b);
          int mag = static_cast<int>(std::abs(cr) + 0.5f);
          if (mag >= kSaturatedRedCr) ++above_90;
          ++total;
        }
      }
    }
  }
  if (total == 0) return 1.0f;
  // Equivalent to smallest m with count(mag <= m) * 100 > total * 99 being >= 90:
  // count(mag <= 89) * 100 <= total * 99 <=> above_90 * 100 >= total.
  return (above_90 * 100 >= total) ? kSaturatedRedChromaScale : 1.0f;
}

float DetectColorShiftCorrection(const PackedPixelFile& ppf, bool is_444,
                                 bool use_sharpyuv) {
  auto is_yellow_pixel = [](float r, float g, float b) -> bool {
    float rg_min = std::min(r, g);
    return r > 0.25f && (rg_min - b) > 0.15f && std::abs(r - g) < 0.30f;
  };
  // Saturated yellow / warm-gold highlights that visibly desaturate to white
  // when thin 1-2px strands are quantized with Cb's coarser AC table (both in
  // 4:4:4 and after 4:2:0 box downsampling).
  auto is_sat_yellow_pixel = [](float r, float g, float b) -> bool {
    float rg_min = std::min(r, g);
    return r > 0.35f && (rg_min - b) > 0.22f && std::abs(r - g) < 0.35f;
  };
  auto rgb_to_cb = [](float r, float g, float b) -> float {
    return -0.168736f * r - 0.331264f * g + 0.5f * b;
  };
  auto rgb_to_cr = [](float r, float g, float b) -> float {
    return 0.5f * r - 0.418688f * g - 0.081312f * b;
  };

  // Global yellow pixel fraction (baseline rule for all modes).
  float yellow_pixels = 0.0f;
  float total_pixels = 0.0f;
  for (const auto& frame : ppf.frames) {
    const PackedImage& img = frame.color;
    if (img.format.num_channels < 3) continue;
    size_t stride_y = std::max<size_t>(1, img.ysize / 128);
    size_t stride_x = std::max<size_t>(1, img.xsize / 128);
    for (size_t y = 0; y < img.ysize; y += stride_y) {
      for (size_t x = 0; x < img.xsize; x += stride_x) {
        float r = img.GetPixelValue(y, x, 0);
        float g = img.GetPixelValue(y, x, 1);
        float b = img.GetPixelValue(y, x, 2);
        if (is_yellow_pixel(r, g, b)) {
          yellow_pixels += 1.0f;
        }
        total_pixels += 1.0f;
      }
    }
  }
  float global_csc = 0.0f;
  if (total_pixels > 0.0f) {
    float ratio = yellow_pixels / total_pixels;
    global_csc = std::max(0.0f, std::min(1.0f, (ratio - 0.01f) * 4.0f));
  }
  if (is_444) {
    // Cap flat/global yellow boost in 4:4:4 so large smooth yellow areas do
    // not over-allocate Cb blocks; thin HF yellow and vivid HF Cb below can
    // still raise protection up to 1.0.
    global_csc = std::min(global_csc, 0.45f);
  }
  if (use_sharpyuv && !is_444) {
    return (global_csc >= 0.95f) ? 1.0f : global_csc;
  }

  // Detect thin 1-2px saturated yellow strands/highlights and vivid
  // negative-Cb (yellow/green/cyan) HF edges where Cb's 1.5-3x coarser AC
  // quant matrix bleaches fine chroma detail to white/gray. Applies to both
  // 4:4:4 and non-sharp_yuv subsampled modes.
  uint64_t thin_yellow_cells = 0;
  uint64_t neg_cb_hf_cells = 0;
  uint64_t all_cb_hf_cells = 0;
  uint64_t total_cells = 0;
  std::vector<float> cb_cur;
  std::vector<float> cb_next;
  std::vector<float> cr_cur;
  std::vector<float> cr_next;
  std::vector<float> cb_min_cur;
  std::vector<float> spread_cur;
  std::vector<uint8_t> sat_y_cnt_cur;
  for (const auto& frame : ppf.frames) {
    const PackedImage& img = frame.color;
    if (img.format.num_channels < 3 || img.xsize < 2 || img.ysize < 2) continue;
    const size_t cw = img.xsize / 2;
    const size_t ch = img.ysize / 2;
    const size_t row_stride = std::max<size_t>(1, ch / 128);
    cb_cur.resize(cw);
    cb_next.resize(cw);
    cr_cur.resize(cw);
    cr_next.resize(cw);
    cb_min_cur.resize(cw);
    spread_cur.resize(cw);
    sat_y_cnt_cur.resize(cw);

    const bool is_u8 = (img.format.data_type == JPEGLI_TYPE_UINT8);
    const size_t nc = img.format.num_channels;
    if (is_u8) {
      // Pure fixed-point integer path (scale = 255 * 256 = 65280) to avoid
      // per-pixel float conversions on large 8-bit RGB images.
      const uint8_t* u8_base = reinterpret_cast<const uint8_t*>(img.pixels());
      const size_t step2 = 2 * nc;
      const size_t num_cell_rows = (ch + row_stride - 1) / row_stride;

      auto is_sat_y_u8 = [](int r, int g, int b) -> uint8_t {
        int rg_min = r < g ? r : g;
        int diff_rg = r - g;
        if (diff_rg < 0) diff_rg = -diff_rg;
        return (r >= 90 && (rg_min - b) >= 57 && diff_rg <= 89) ? 1 : 0;
      };
      auto scan_u8_row = [&](size_t cy, int32_t* cb_out, int32_t* cr_out,
                             int32_t* cb_min_out, int32_t* sp_out,
                             uint8_t* y_cnt_out) {
        const uint8_t* p0 = u8_base + (2 * cy) * img.stride;
        const uint8_t* p1 = p0 + img.stride;
        for (size_t cx = 0; cx < cw; ++cx, p0 += step2, p1 += step2) {
          int r00 = p0[0], g00 = p0[1], b00 = p0[2];
          int r01 = p0[nc], g01 = p0[nc + 1], b01 = p0[nc + 2];
          int r10 = p1[0], g10 = p1[1], b10 = p1[2];
          int r11 = p1[nc], g11 = p1[nc + 1], b11 = p1[nc + 2];
          int cb00 = -43 * r00 - 85 * g00 + 128 * b00;
          int cb01 = -43 * r01 - 85 * g01 + 128 * b01;
          int cb10 = -43 * r10 - 85 * g10 + 128 * b10;
          int cb11 = -43 * r11 - 85 * g11 + 128 * b11;
          cb_out[cx] = (cb00 + cb01 + cb10 + cb11) >> 2;
          int cr00 = 128 * r00 - 107 * g00 - 21 * b00;
          int cr01 = 128 * r01 - 107 * g01 - 21 * b01;
          int cr10 = 128 * r10 - 107 * g10 - 21 * b10;
          int cr11 = 128 * r11 - 107 * g11 - 21 * b11;
          cr_out[cx] = (cr00 + cr01 + cr10 + cr11) >> 2;
          if (cb_min_out || sp_out) {
            int mn = std::min(std::min(cb00, cb01), std::min(cb10, cb11));
            int mx = std::max(std::max(cb00, cb01), std::max(cb10, cb11));
            if (cb_min_out) cb_min_out[cx] = mn;
            if (sp_out) sp_out[cx] = mx - mn;
          }
          if (y_cnt_out) {
            y_cnt_out[cx] = is_sat_y_u8(r00, g00, b00) +
                            is_sat_y_u8(r01, g01, b01) +
                            is_sat_y_u8(r10, g10, b10) +
                            is_sat_y_u8(r11, g11, b11);
          }
        }
      };

      const unsigned hw_threads = std::thread::hardware_concurrency();
      const size_t nt =
          (num_cell_rows * cw >= 65536 && hw_threads > 1)
              ? std::min<size_t>(hw_threads, 8)
              : 1;
      struct PartialCsc {
        uint64_t thin = 0;
        uint64_t neg_hf = 0;
        uint64_t all_hf = 0;
        uint64_t cells = 0;
      };
      std::vector<PartialCsc> partials(nt);
      ScopedThreadPool pool(nt);
      pool.Run([&](size_t tid, size_t nthreads) {
        const size_t r0 = (num_cell_rows * tid) / nthreads;
        const size_t r1 = (num_cell_rows * (tid + 1)) / nthreads;
        if (r0 >= r1) return;
        std::vector<int32_t> cb_i_cur(cw);
        std::vector<int32_t> cb_i_next(cw);
        std::vector<int32_t> cr_i_cur(cw);
        std::vector<int32_t> cr_i_next(cw);
        std::vector<int32_t> cb_i_min(cw);
        std::vector<int32_t> sp_i_cur(cw);
        std::vector<uint8_t> y_cnt_local(cw);
        PartialCsc acc;
        for (size_t ri = r0; ri < r1; ++ri) {
          const size_t cy = ri * row_stride;
          scan_u8_row(cy, cb_i_cur.data(), cr_i_cur.data(), cb_i_min.data(),
                      sp_i_cur.data(), y_cnt_local.data());
          const bool has_next = (cy + 1 < ch);
          if (has_next) {
            scan_u8_row(cy + 1, cb_i_next.data(), cr_i_next.data(), nullptr,
                        nullptr, nullptr);
          }
          acc.cells += cw;
          for (size_t cx = 0; cx < cw; ++cx) {
            const uint8_t ycnt = y_cnt_local[cx];
            if (ycnt > 0 && (ycnt < 4 || sp_i_cur[cx] > 2611)) {
              ++acc.thin;
            }
            int32_t cb_hf = 0;
            int32_t cr_hf = 0;
            if (cx + 1 < cw) {
              int32_t dcb = cb_i_cur[cx + 1] - cb_i_cur[cx];
              int32_t dcr = cr_i_cur[cx + 1] - cr_i_cur[cx];
              cb_hf = dcb < 0 ? -dcb : dcb;
              cr_hf = dcr < 0 ? -dcr : dcr;
            }
            if (has_next) {
              int32_t dcb = cb_i_next[cx] - cb_i_cur[cx];
              int32_t dcr = cr_i_next[cx] - cr_i_cur[cx];
              if (dcb < 0) dcb = -dcb;
              if (dcr < 0) dcr = -dcr;
              if (dcb > cb_hf) cb_hf = dcb;
              if (dcr > cr_hf) cr_hf = dcr;
            }
            if (cb_hf > 3917) {
              ++acc.all_hf;
            }
            if (cb_hf > 6528 && cb_hf * 20 >= cr_hf * 17 &&
                cb_i_min[cx] < -11750) {
              ++acc.neg_hf;
            }
          }
        }
        partials[tid] = acc;
      });
      for (const auto& p : partials) {
        thin_yellow_cells += p.thin;
        neg_cb_hf_cells += p.neg_hf;
        all_cb_hf_cells += p.all_hf;
        total_cells += p.cells;
      }
      continue;
    }

    auto scan_cell_row = [&](size_t cy, float* cb_out, float* cr_out,
                             float* cb_min_out, float* sp_out,
                             uint8_t* y_cnt_out) {
      const size_t y0 = 2 * cy;
      const size_t y1 = y0 + 1;
      for (size_t cx = 0; cx < cw; ++cx) {
        const size_t x0 = 2 * cx;
        const size_t x1 = x0 + 1;
        float r00 = img.GetPixelValue(y0, x0, 0);
        float g00 = img.GetPixelValue(y0, x0, 1);
        float b00 = img.GetPixelValue(y0, x0, 2);
        float r01 = img.GetPixelValue(y0, x1, 0);
        float g01 = img.GetPixelValue(y0, x1, 1);
        float b01 = img.GetPixelValue(y0, x1, 2);
        float r10 = img.GetPixelValue(y1, x0, 0);
        float g10 = img.GetPixelValue(y1, x0, 1);
        float b10 = img.GetPixelValue(y1, x0, 2);
        float r11 = img.GetPixelValue(y1, x1, 0);
        float g11 = img.GetPixelValue(y1, x1, 1);
        float b11 = img.GetPixelValue(y1, x1, 2);
        float cb00 = rgb_to_cb(r00, g00, b00);
        float cb01 = rgb_to_cb(r01, g01, b01);
        float cb10 = rgb_to_cb(r10, g10, b10);
        float cb11 = rgb_to_cb(r11, g11, b11);
        cb_out[cx] = 0.25f * (cb00 + cb01 + cb10 + cb11);
        float cr00 = rgb_to_cr(r00, g00, b00);
        float cr01 = rgb_to_cr(r01, g01, b01);
        float cr10 = rgb_to_cr(r10, g10, b10);
        float cr11 = rgb_to_cr(r11, g11, b11);
        cr_out[cx] = 0.25f * (cr00 + cr01 + cr10 + cr11);
        if (cb_min_out || sp_out) {
          float mn = std::min(std::min(cb00, cb01), std::min(cb10, cb11));
          float mx = std::max(std::max(cb00, cb01), std::max(cb10, cb11));
          if (cb_min_out) cb_min_out[cx] = mn;
          if (sp_out) sp_out[cx] = mx - mn;
        }
        if (y_cnt_out) {
          uint8_t cnt = (is_sat_yellow_pixel(r00, g00, b00) ? 1 : 0) +
                        (is_sat_yellow_pixel(r01, g01, b01) ? 1 : 0) +
                        (is_sat_yellow_pixel(r10, g10, b10) ? 1 : 0) +
                        (is_sat_yellow_pixel(r11, g11, b11) ? 1 : 0);
          y_cnt_out[cx] = cnt;
        }
      }
    };

    for (size_t cy = 0; cy < ch; cy += row_stride) {
      scan_cell_row(cy, cb_cur.data(), cr_cur.data(), cb_min_cur.data(),
                    spread_cur.data(), sat_y_cnt_cur.data());
      const bool has_next = (cy + 1 < ch);
      if (has_next) {
        scan_cell_row(cy + 1, cb_next.data(), cr_next.data(), nullptr, nullptr,
                      nullptr);
      }
      for (size_t cx = 0; cx < cw; ++cx) {
        ++total_cells;
        const uint8_t ycnt = sat_y_cnt_cur[cx];
        if (ycnt > 0 && (ycnt < 4 || spread_cur[cx] > 0.04f)) {
          ++thin_yellow_cells;
        }
        float cb_hf = 0.0f;
        float cr_hf = 0.0f;
        if (cx + 1 < cw) {
          cb_hf = std::max(cb_hf, std::abs(cb_cur[cx + 1] - cb_cur[cx]));
          cr_hf = std::max(cr_hf, std::abs(cr_cur[cx + 1] - cr_cur[cx]));
        }
        if (has_next) {
          cb_hf = std::max(cb_hf, std::abs(cb_next[cx] - cb_cur[cx]));
          cr_hf = std::max(cr_hf, std::abs(cr_next[cx] - cr_cur[cx]));
        }
        if (cb_hf > 0.06f) {
          ++all_cb_hf_cells;
        }
        if (cb_hf > 0.10f && cb_hf >= 0.85f * cr_hf &&
            cb_min_cur[cx] < -0.18f) {
          ++neg_cb_hf_cells;
        }
      }
    }
  }

  float thin_y_csc = 0.0f;
  float neg_cb_csc = 0.0f;
  if (total_cells > 0) {
    const float inv_total = 1.0f / static_cast<float>(total_cells);
    const float thin_ratio =
        static_cast<float>(thin_yellow_cells) * inv_total;
    if (thin_ratio > 0.001f) {
      thin_y_csc =
          std::min(1.0f, std::sqrt((thin_ratio - 0.001f) / 0.018f));
    }
    const float neg_cb_ratio =
        static_cast<float>(neg_cb_hf_cells) * inv_total;
    const float all_cb_ratio =
        static_cast<float>(all_cb_hf_cells) * inv_total;
    if (neg_cb_ratio > 0.005f && all_cb_ratio < 0.50f) {
      neg_cb_csc = std::min(
          0.75f, 0.75f * std::sqrt((neg_cb_ratio - 0.005f) / 0.08f));
    }
  }
  float csc = std::max(global_csc, std::max(thin_y_csc, neg_cb_csc));
  if (csc >= 0.95f) {
    csc = 1.0f;
  }
  return csc;
}

Status EncodeJpeg(const PackedPixelFile& ppf, const JpegSettings& jpeg_settings,
                  ThreadPool* pool, std::vector<uint8_t>* compressed) {
  if (jpeg_settings.libjpeg_quality > 0) {
    auto encoder = Encoder::FromExtension(".jpg");
    encoder->SetOption("q", std::to_string(jpeg_settings.libjpeg_quality));
    if (!jpeg_settings.libjpeg_chroma_subsampling.empty()) {
      encoder->SetOption("chroma_subsampling",
                         jpeg_settings.libjpeg_chroma_subsampling);
    }
    EncodedImage encoded;
    JPEGLI_RETURN_IF_ERROR(encoder->Encode(ppf, &encoded, pool));
    size_t target_size = encoded.bitstreams[0].size();
    return EncodeJpegToTargetSize(ppf, jpeg_settings, target_size, pool,
                                  compressed);
  }
  if (jpeg_settings.target_size > 0) {
    return EncodeJpegToTargetSize(ppf, jpeg_settings, jpeg_settings.target_size,
                                  pool, compressed);
  }
  JPEGLI_RETURN_IF_ERROR(VerifyInput(ppf));

  ColorEncoding color_encoding;
  JPEGLI_RETURN_IF_ERROR(GetColorEncoding(ppf, &color_encoding));

  ColorSpaceTransform c_transform(*JpegliGetDefaultCms());
  ColorEncoding xyb_encoding;
  if (jpeg_settings.xyb) {
    if (HasICCProfile(jpeg_settings.app_data)) {
      return JPEGLI_FAILURE(
          "APP data ICC profile is not supported in XYB mode.");
    }
    const ColorEncoding& c_desired = ColorEncoding::LinearSRGB(false);
    JPEGLI_RETURN_IF_ERROR(
        c_transform.Init(color_encoding, c_desired, 255.0f, ppf.info.xsize, 1));
    xyb_encoding.SetColorSpace(jpegli::ColorSpace::kXYB);
    xyb_encoding.SetRenderingIntent(jpegli::RenderingIntent::kPerceptual);
    JPEGLI_RETURN_IF_ERROR(xyb_encoding.CreateICC());
  }
  const ColorEncoding& output_encoding =
      jpeg_settings.xyb ? xyb_encoding : color_encoding;

  // We need to declare all the non-trivial destructor local variables
  // before the call to setjmp().
  unsigned char* output_buffer = nullptr;
  unsigned long output_size = 0;  // NOLINT
  std::vector<uint8_t> row_bytes;
  std::vector<float> row_floats;
  const size_t max_vector_size = MaxVectorSize();
  size_t rowlen = RoundUpTo(ppf.info.xsize, max_vector_size);
  hwy::AlignedFreeUniquePtr<float[]> xyb_tmp =
      hwy::AllocateAligned<float>(6 * rowlen);
  hwy::AlignedFreeUniquePtr<float[]> premul_absorb =
      hwy::AllocateAligned<float>(max_vector_size * 12);
  ComputePremulAbsorb(255.0f, premul_absorb.get());

  jpeg_compress_struct cinfo;
  const auto try_catch_block = [&]() -> bool {
    jpeg_error_mgr jerr;
    jmp_buf env;
    cinfo.err = jpegli_std_error(&jerr);
    jerr.error_exit = &MyErrorExit;
    if (setjmp(env)) {
      return false;
    }
    cinfo.client_data = static_cast<void*>(&env);
    jpegli_create_compress(&cinfo);
    jpegli_mem_dest(&cinfo, &output_buffer, &output_size);
    const JpegliBasicInfo& info = ppf.info;
    cinfo.image_width = info.xsize;
    cinfo.image_height = info.ysize;
    cinfo.input_components = info.num_color_channels;
    cinfo.in_color_space =
        cinfo.input_components == 1 ? JCS_GRAYSCALE : JCS_RGB;
    if (jpeg_settings.xyb) {
      jpegli_set_xyb_mode(&cinfo);
      cinfo.input_components = 3;
      cinfo.in_color_space = JCS_RGB;
    } else if (jpeg_settings.use_std_quant_tables) {
      jpegli_use_standard_quant_tables(&cinfo);
    }
    uint8_t cicp_tf = kUnknownTf;
    if (!jpeg_settings.app_data.empty()) {
      cicp_tf = LookupCICPTransferFunctionFromAppData(
          jpeg_settings.app_data.data(), jpeg_settings.app_data.size());
    } else if (!output_encoding.IsSRGB()) {
      cicp_tf = LookupCICPTransferFunctionFromICCProfile(
          output_encoding.ICC().data(), output_encoding.ICC().size());
    }
    jpegli_set_cicp_transfer_function(&cinfo, cicp_tf);
    jpegli_set_defaults(&cinfo);
    if (jpeg_settings.rgb) {
      jpegli_set_colorspace(&cinfo, JCS_RGB);
    } else if (jpeg_settings.yuv) {
      cinfo.master->force_yuv = true;
    }
    // All factors need to be specified to subsample the blue channel
    // for XYB. H and V are swapped between YCbCr and XYB.
    if (!jpeg_settings.chroma_subsampling.empty()) {
      cinfo.master->chroma_subsampling_set_by_cli = true;
      if (jpeg_settings.chroma_subsampling == "444") {
        cinfo.comp_info[0].h_samp_factor = 1;
        cinfo.comp_info[0].v_samp_factor = 1;
      } else if (jpeg_settings.chroma_subsampling == "440") {
        cinfo.comp_info[0].h_samp_factor = 1;
        cinfo.comp_info[0].v_samp_factor = 2;
        if (jpeg_settings.xyb) {
          cinfo.comp_info[0].h_samp_factor = 2;
          cinfo.comp_info[0].v_samp_factor = 2;
          cinfo.comp_info[1].h_samp_factor = 2;
          cinfo.comp_info[1].v_samp_factor = 2;
          cinfo.comp_info[2].h_samp_factor = 2;
          cinfo.comp_info[2].v_samp_factor = 1;
        }
      } else if (jpeg_settings.chroma_subsampling == "422") {
        cinfo.comp_info[0].h_samp_factor = 2;
        cinfo.comp_info[0].v_samp_factor = 1;
        if (jpeg_settings.xyb) {
          cinfo.comp_info[0].h_samp_factor = 2;
          cinfo.comp_info[0].v_samp_factor = 2;
          cinfo.comp_info[1].h_samp_factor = 2;
          cinfo.comp_info[1].v_samp_factor = 2;
          cinfo.comp_info[2].h_samp_factor = 1;
          cinfo.comp_info[2].v_samp_factor = 2;
        }
      } else if (jpeg_settings.chroma_subsampling == "420") {
        cinfo.comp_info[0].h_samp_factor = 2;
        cinfo.comp_info[0].v_samp_factor = 2;
        if (jpeg_settings.xyb) {
          cinfo.comp_info[0].h_samp_factor = 2;
          cinfo.comp_info[0].v_samp_factor = 2;
          cinfo.comp_info[1].h_samp_factor = 2;
          cinfo.comp_info[1].v_samp_factor = 2;
          cinfo.comp_info[2].h_samp_factor = 1;
          cinfo.comp_info[2].v_samp_factor = 1;
        }
      } else {
        return false;
      }
    }
    if (!jpeg_settings.use_adaptive_quantization ||
        jpeg_settings.adaptive_quantization_mode == 0) {
      jpegli_set_adaptive_quantization_mode(&cinfo, 0);
    } else {
      jpegli_set_adaptive_quantization_mode(
          &cinfo, jpeg_settings.adaptive_quantization_mode);
    }
    jpegli_enable_visual_energy_correction(
        &cinfo, jpeg_settings.visual_energy_correction ? TRUE : FALSE);
    if (jpeg_settings.energy_based_rdoq != -1) {
      jpegli_enable_energy_based_rdoq(
          &cinfo, jpeg_settings.energy_based_rdoq ? TRUE : FALSE);
    }
    jpegli_enable_wasserstein_quant(
        &cinfo, jpeg_settings.wasserstein_quant ? TRUE : FALSE);
    jpegli_enable_trellis_rdoq(&cinfo,
                               jpeg_settings.trellis_rdoq ? TRUE : FALSE);
    jpegli_enable_spatial_refine(&cinfo,
                                 jpeg_settings.spatial_refine ? TRUE : FALSE);
    if (jpeg_settings.trellis_lambda >= 0.0f) {
      jpegli_set_trellis_lambda(&cinfo, jpeg_settings.trellis_lambda);
    }
    jpegli_set_adaptive_quantization_scale(&cinfo, jpeg_settings.aq_scale);
    if (jpeg_settings.use_sharpyuv) {
      jpegli_set_sharp_yuv(&cinfo, TRUE);
    }
    if (jpeg_settings.color_shift_correction >= 0.0f) {
      jpegli_set_color_shift_correction(&cinfo,
                                        jpeg_settings.color_shift_correction);
    }
    float chroma_ac_scale = jpeg_settings.chroma_ac_scale;
    if (chroma_ac_scale < 0.0f && !jpeg_settings.xyb &&
        !jpeg_settings.use_std_quant_tables) {
      chroma_ac_scale = DetectSaturatedRedChromaScale(ppf);
    }
    if (chroma_ac_scale > 0.0f && chroma_ac_scale != 1.0f) {
      jpegli_set_chroma_ac_scale(&cinfo, chroma_ac_scale);
    }
    if (jpeg_settings.psnr_target > 0.0) {
      jpegli_set_psnr(&cinfo, jpeg_settings.psnr_target,
                      jpeg_settings.search_tolerance,
                      jpeg_settings.min_distance, jpeg_settings.max_distance);
    } else if (jpeg_settings.quality > 0.0) {
      float distance = jpegli_quality_to_distance(jpeg_settings.quality);
      jpegli_set_distance(&cinfo, distance, TRUE);
    } else {
      jpegli_set_distance(&cinfo, jpeg_settings.distance, TRUE);
    }
    jpegli_set_progressive_level(&cinfo, jpeg_settings.progressive_level);
    cinfo.optimize_coding = TO_JPEGLI_BOOL(jpeg_settings.optimize_coding);
    if (!jpeg_settings.app_data.empty()) {
      // Make sure jpegli_start_compress() does not write any APP markers.
      cinfo.write_JFIF_header = JPEGLI_FALSE;
      cinfo.write_Adobe_marker = JPEGLI_FALSE;
    }
    const PackedImage& image = ppf.frames[0].color;
    const bool needs_float_conversion =
        !jpeg_settings.xyb &&
        image.format.data_type == JPEGLI_TYPE_UINT16 &&
        info.bits_per_sample != 16;
    if (jpeg_settings.xyb || needs_float_conversion) {
      jpegli_set_input_format(&cinfo, JPEGLI_TYPE_FLOAT, JPEGLI_NATIVE_ENDIAN);
    } else {
      jpegli_set_input_format(&cinfo, image.format.data_type,
                              image.format.endianness);
    }
    jpegli_start_compress(&cinfo, TRUE);
    if (!jpeg_settings.app_data.empty()) {
      JPEGLI_RETURN_IF_ERROR(WriteAppData(&cinfo, jpeg_settings.app_data));
    }
    if ((jpeg_settings.app_data.empty() && !output_encoding.IsSRGB()) ||
        jpeg_settings.xyb) {
      jpegli_write_icc_profile(&cinfo, output_encoding.ICC().data(),
                               output_encoding.ICC().size());
    }
    const uint8_t* pixels = reinterpret_cast<const uint8_t*>(image.pixels());
    if (jpeg_settings.xyb) {
      float* src_buf = c_transform.BufSrc(0);
      float* dst_buf = c_transform.BufDst(0);
      for (size_t y = 0; y < image.ysize; ++y) {
        // convert to float
        ToFloatRow(&pixels[y * image.stride], image.format,
                   info.bits_per_sample, image.xsize, info.num_color_channels,
                   src_buf);
        // convert to linear srgb
        if (!c_transform.Run(0, src_buf, dst_buf, image.xsize)) {
          return false;
        }
        // deinterleave channels
        float* row0 = &xyb_tmp[0];
        float* row1 = &xyb_tmp[rowlen];
        float* row2 = &xyb_tmp[2 * rowlen];
        for (size_t x = 0; x < image.xsize; ++x) {
          row0[x] = dst_buf[3 * x + 0];
          row1[x] = dst_buf[3 * x + 1];
          row2[x] = dst_buf[3 * x + 2];
        }
        // convert to xyb
        LinearRGBRowToXYB(row0, row1, row2, premul_absorb.get(), image.xsize);
        // scale xyb
        ScaleXYBRow(row0, row1, row2, image.xsize);
        // interleave channels
        float* row_out = &xyb_tmp[3 * rowlen];
        for (size_t x = 0; x < image.xsize; ++x) {
          row_out[3 * x + 0] = row0[x];
          row_out[3 * x + 1] = row1[x];
          row_out[3 * x + 2] = row2[x];
        }
        // feed to jpegli as native endian floats
        JSAMPROW row[] = {reinterpret_cast<uint8_t*>(row_out)};
        jpegli_write_scanlines(&cinfo, row, 1);
      }
    } else if (needs_float_conversion) {
      row_floats.resize(info.xsize * cinfo.num_components);
      for (size_t y = 0; y < info.ysize; ++y) {
        ToFloatRow(&pixels[y * image.stride], image.format,
                   info.bits_per_sample, info.xsize, cinfo.num_components,
                   row_floats.data());
        JSAMPROW row[] = {reinterpret_cast<uint8_t*>(row_floats.data())};
        jpegli_write_scanlines(&cinfo, row, 1);
      }
    } else {
      if (cinfo.num_components == static_cast<int>(image.format.num_channels)) {
        const size_t batch =
            static_cast<size_t>(DCTSIZE) * cinfo.max_v_samp_factor;
        JSAMPROW row_ptrs[DCTSIZE * MAX_SAMP_FACTOR];
        size_t y = 0;
        while (y < info.ysize) {
          size_t n = std::min(batch, info.ysize - y);
          for (size_t k = 0; k < n; ++k) {
            row_ptrs[k] = const_cast<JSAMPROW>(pixels + (y + k) * image.stride);
          }
          y += jpegli_write_scanlines(&cinfo, row_ptrs,
                                      static_cast<JDIMENSION>(n));
        }
      } else {
        row_bytes.resize(image.stride);
        for (size_t y = 0; y < info.ysize; ++y) {
          JPEGLI_RETURN_IF_ERROR(
              PackedImage::ValidateDataType(image.format.data_type));
          int bytes_per_channel =
              PackedImage::BitsPerChannel(image.format.data_type) / 8;
          int bytes_per_pixel = cinfo.num_components * bytes_per_channel;
          for (size_t x = 0; x < info.xsize; ++x) {
            memcpy(&row_bytes[x * bytes_per_pixel],
                   &pixels[y * image.stride + x * image.pixel_stride()],
                   bytes_per_pixel);
          }
          JSAMPROW row[] = {row_bytes.data()};
          jpegli_write_scanlines(&cinfo, row, 1);
        }
      }
    }
    jpegli_finish_compress(&cinfo);
    compressed->resize(output_size);
    std::copy_n(output_buffer, output_size, compressed->data());
    return true;
  };
  bool success = try_catch_block();
  jpegli_destroy_compress(&cinfo);
  if (output_buffer) free(output_buffer);
  return success;
}

}  // namespace extras
}  // namespace jpegli
