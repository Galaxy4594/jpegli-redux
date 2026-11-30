// Copyright (c) the JPEG XL Project Authors.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd

#include "lib/jpegli/sharp_yuv.h"

#include <algorithm>
#include <cstddef>
#include <cstring>

#include "lib/jpegli/common.h"
#include "lib/jpegli/encode_internal.h"
#include "lib/jpegli/scoped_thread_pool.h"

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "lib/jpegli/sharp_yuv.cc"
#include <hwy/foreach_target.h>
#include <hwy/highway.h>

HWY_BEFORE_NAMESPACE();
namespace jpegli {
namespace HWY_NAMESPACE {

using hwy::HWY_NAMESPACE::Abs;
using hwy::HWY_NAMESPACE::Add;
using hwy::HWY_NAMESPACE::IfThenElse;
using hwy::HWY_NAMESPACE::Le;
using hwy::HWY_NAMESPACE::LoadInterleaved2;
using hwy::HWY_NAMESPACE::LoadU;
using hwy::HWY_NAMESPACE::Max;
using hwy::HWY_NAMESPACE::Min;
using hwy::HWY_NAMESPACE::Mul;
using hwy::HWY_NAMESPACE::MulAdd;
using hwy::HWY_NAMESPACE::ReduceSum;
using hwy::HWY_NAMESPACE::Set;
using hwy::HWY_NAMESPACE::Sqrt;
using hwy::HWY_NAMESPACE::StoreInterleaved2;
using hwy::HWY_NAMESPACE::StoreU;
using hwy::HWY_NAMESPACE::Sub;
using hwy::HWY_NAMESPACE::Vec;
using hwy::HWY_NAMESPACE::Zero;

using D = HWY_CAPPED(float, 8);
constexpr D d;

// Fast FMA-only sRGB transfer approximations (zero vector divisions).
// Degree-5 Chebyshev fit on [0.04045, 1.0]: max linear error 2.7e-5.
template <class DF, class V>
HWY_INLINE V GammaToLinear_SIMD(DF df, V v) {
  auto n = Mul(Min(Max(v, Set(df, 0.0f)), Set(df, 255.0f)), Set(df, 1.0f / 255.0f));
  auto is_low = Le(n, Set(df, 0.04045f));
  auto low_val = Mul(n, Set(df, 1.0f / 12.92f));
  auto p = MulAdd(Set(df, 0.0562419f), n, Set(df, -0.2319375f));
  p = MulAdd(p, n, Set(df, 0.6027651f));
  p = MulAdd(p, n, Set(df, 0.5422980f));
  p = MulAdd(p, n, Set(df, 0.0296149f));
  auto high_val = MulAdd(p, n, Set(df, 0.0010332f));
  return IfThenElse(is_low, low_val, high_val);
}

// Degree-5 Chebyshev fit in t = v^(1/4) on [0.0031308, 1.0]: max error 0.002/255.
template <class DF, class V>
HWY_INLINE V LinearToGamma_SIMD(DF df, V v) {
  v = Min(Max(v, Set(df, 0.0f)), Set(df, 1.0f));
  auto is_low = Le(v, Set(df, 0.0031308f));
  auto low_val = Mul(v, Set(df, 12.92f * 255.0f));
  auto t = Sqrt(Sqrt(v));
  auto p = MulAdd(Set(df, -16.672062f), t, Set(df, 71.647619f));
  p = MulAdd(p, t, Set(df, -144.683873f));
  p = MulAdd(p, t, Set(df, 318.693893f));
  p = MulAdd(p, t, Set(df, 41.691351f));
  auto high_val = MulAdd(p, t, Set(df, -15.678251f));
  return IfThenElse(is_low, low_val, high_val);
}

template <class D, class V>
HWY_INLINE void YCbCrToRGB_SIMD(D df, V y, V cb, V cr, V* r, V* g, V* b) {
  const auto v128 = Set(df, 128.0f);
  cb = Sub(cb, v128);
  cr = Sub(cr, v128);
  const auto kCrR = Set(df, 1.402f);
  const auto kCbG = Set(df, -0.114f * 1.772f / 0.587f);
  const auto kCrG = Set(df, -0.299f * 1.402f / 0.587f);
  const auto kCbB = Set(df, 1.772f);
  *r = MulAdd(cr, kCrR, y);
  *g = MulAdd(cb, kCbG, MulAdd(cr, kCrG, y));
  *b = MulAdd(cb, kCbB, y);
}

template <class D, class V>
HWY_INLINE V TempLuma_SIMD(D df, V r, V g, V b) {
  const auto kR = Set(df, 0.299f);
  const auto kG = Set(df, 0.587f);
  const auto kB = Set(df, 0.114f);
  return MulAdd(kR, r, MulAdd(kG, g, Mul(kB, b)));
}

// Vectorized RGBToCbCr: computes Cb, Cr from gamma-space R, G, B vectors.
template <class D, class V>
HWY_INLINE void RGBToCbCr_SIMD(D df, V r, V g, V b, V* cb, V* cr) {
  const auto kR = Set(df, 0.299f);
  const auto kG = Set(df, 0.587f);
  const auto kB = Set(df, 0.114f);
  const auto kNormR = Set(df, 1.0f / (0.701f + 0.587f + 0.114f));
  const auto kNormB = Set(df, 1.0f / (0.299f + 0.587f + 0.886f));
  const auto v128 = Set(df, 128.0f);

  auto y_base = MulAdd(kR, r, MulAdd(kG, g, Mul(kB, b)));
  // cb = (b - y_base) * kNormB + 128
  *cb = MulAdd(Sub(b, y_base), kNormB, v128);
  // cr = (r - y_base) * kNormR + 128
  *cr = MulAdd(Sub(r, y_base), kNormR, v128);
}

// Box-averages a 2x2 block of linear-light RGB pixels and converts to
// gamma-space Cb and Cr chroma values.
HWY_INLINE void BoxDownsampleRow(const float* lin_r0, const float* lin_g0,
                                 const float* lin_b0, const float* lin_r1,
                                 const float* lin_g1, const float* lin_b1,
                                 size_t down_width, float* out_cb,
                                 float* out_cr) {
  const size_t N = hwy::HWY_NAMESPACE::Lanes(d);
  const auto quarter = Set(d, 0.25f);
  size_t x = 0;

  for (; x + N <= down_width; x += N) {
    Vec<D> r0e;
    Vec<D> r0o;
    Vec<D> g0e;
    Vec<D> g0o;
    Vec<D> b0e;
    Vec<D> b0o;
    Vec<D> r1e;
    Vec<D> r1o;
    Vec<D> g1e;
    Vec<D> g1o;
    Vec<D> b1e;
    Vec<D> b1o;
    LoadInterleaved2(d, lin_r0 + 2 * x, r0e, r0o);
    LoadInterleaved2(d, lin_g0 + 2 * x, g0e, g0o);
    LoadInterleaved2(d, lin_b0 + 2 * x, b0e, b0o);
    LoadInterleaved2(d, lin_r1 + 2 * x, r1e, r1o);
    LoadInterleaved2(d, lin_g1 + 2 * x, g1e, g1o);
    LoadInterleaved2(d, lin_b1 + 2 * x, b1e, b1o);

    auto sum_r = Add(Add(r0e, r0o), Add(r1e, r1o));
    auto sum_g = Add(Add(g0e, g0o), Add(g1e, g1o));
    auto sum_b = Add(Add(b0e, b0o), Add(b1e, b1o));

    auto avg_r = LinearToGamma_SIMD(d, Mul(sum_r, quarter));
    auto avg_g = LinearToGamma_SIMD(d, Mul(sum_g, quarter));
    auto avg_b = LinearToGamma_SIMD(d, Mul(sum_b, quarter));

    Vec<D> vcb;
    Vec<D> vcr;
    RGBToCbCr_SIMD(d, avg_r, avg_g, avg_b, &vcb, &vcr);

    StoreU(vcb, d, out_cb + x);
    StoreU(vcr, d, out_cr + x);
  }
}

// 2x tent-filter upsample of one downsampled chroma row into two
// full-resolution output rows (out0 = even output row, out1 = odd output row).
HWY_INLINE void TentUpsampleRow(const float* prev_row, const float* cur_row,
                                const float* next_row, size_t down_width,
                                float* out0, float* out1) {
  const size_t N = hwy::HWY_NAMESPACE::Lanes(d);
  const auto k9 = Set(d, 9.0f);
  const auto k3 = Set(d, 3.0f);
  const auto kInv16 = Set(d, 1.0f / 16.0f);
  size_t x = 0;

  for (; x + N <= down_width; x += N) {
    auto vc = LoadU(d, cur_row + x);
    auto vt = LoadU(d, prev_row + x);
    auto vb = LoadU(d, next_row + x);

    auto vl = LoadU(d, cur_row + x - 1);
    auto vtl = LoadU(d, prev_row + x - 1);
    auto vbl = LoadU(d, next_row + x - 1);

    auto vr = LoadU(d, cur_row + x + 1);
    auto vtr = LoadU(d, prev_row + x + 1);
    auto vbr = LoadU(d, next_row + x + 1);

    auto c9 = Mul(vc, k9);

    auto val_tl = Mul(MulAdd(k3, Add(vt, vl), Add(c9, vtl)), kInv16);
    auto val_tr = Mul(MulAdd(k3, Add(vt, vr), Add(c9, vtr)), kInv16);
    auto val_bl = Mul(MulAdd(k3, Add(vb, vl), Add(c9, vbl)), kInv16);
    auto val_br = Mul(MulAdd(k3, Add(vb, vr), Add(c9, vbr)), kInv16);

    StoreInterleaved2(val_tl, val_tr, d, out0 + 2 * x);
    StoreInterleaved2(val_bl, val_br, d, out1 + 2 * x);
  }
}

void ApplySharpYuvDownsampleImpl(j_compress_ptr cinfo) {
  jpeg_comp_master* m = cinfo->master;
  const size_t iMCU_height = DCTSIZE * cinfo->max_v_samp_factor;
  const size_t y0 = m->next_iMCU_row * iMCU_height;
  const size_t y1 = y0 + iMCU_height;
  const size_t xsize_padded = m->xsize_blocks * DCTSIZE;

  if (cinfo->num_components < 3) return;
  const int h_factor =
      cinfo->max_h_samp_factor / cinfo->comp_info[1].h_samp_factor;
  const int v_factor =
      cinfo->max_v_samp_factor / cinfo->comp_info[1].v_samp_factor;
  if (h_factor != 2 || v_factor != 2) {
    for (int c = 1; c < cinfo->num_components; ++c) {
      jpeg_component_info* comp = &cinfo->comp_info[c];
      const int hf = cinfo->max_h_samp_factor / comp->h_samp_factor;
      const int vf = cinfo->max_v_samp_factor / comp->v_samp_factor;
      if (hf == 1 && vf == 1) continue;
      const size_t y_out0 = y0 / vf;
      float* rows_in[MAX_SAMP_FACTOR];
      auto& input = *m->smooth_input[c];
      auto& output = *m->raw_data[c];
      for (size_t y_in = y0, y_out = y_out0; y_in < y1; y_in += vf, ++y_out) {
        for (int iy = 0; iy < vf; ++iy) {
          rows_in[iy] = input.Row(y_in + iy);
        }
        (*m->downsample_method[c])(rows_in, xsize_padded, output.Row(y_out));
      }
    }
    return;
  }

  const size_t down_width = xsize_padded / 2;
  const size_t down_height = iMCU_height / 2;
  const size_t actual_height =
      (y0 >= cinfo->image_height)
          ? 1
          : std::min(y1, static_cast<size_t>(cinfo->image_height)) - y0;
  const size_t actual_down_height = (actual_height + 1) / 2;
  const size_t high_size = xsize_padded * iMCU_height;

  // Aliases to workspace buffers in master struct.
  jpegli::RowBuffer<float>* ws = m->sharpyuv_workspace;
  auto* target_y_ws = &ws[0];
  auto* best_y_ws = &ws[1];
  auto* lin_r_ws = &ws[2];
  auto* lin_g_ws = &ws[3];
  auto* lin_b_ws = &ws[4];
  auto* up_cb_ws = &ws[5];
  auto* up_cr_ws = &ws[6];
  auto* target_cb_ws = &ws[7];
  auto* target_cr_ws = &ws[8];
  auto* best_cb_ws = &ws[9];
  auto* best_cr_ws = &ws[10];
  auto* err_cb_ws = &ws[11];
  auto* err_cr_ws = &ws[12];

  const size_t N = hwy::HWY_NAMESPACE::Lanes(d);

  const bool have_rgb_input = m->input_rgb[0].HasData();
  const bool has_top_halo = (y0 > 0);
  const bool has_bot_halo = (y1 < static_cast<size_t>(cinfo->image_height));

  // Populate 1-row chroma halo above (converged last chroma row of previous
  // iMCU) and below (box-downsampled first 2 rows of next iMCU, already
  // available because ProcessiMCURows delays by one iMCU row).
  if (has_top_halo) {
    const size_t y_prev_out = y0 / 2 - 1;
    memcpy(best_cb_ws->Row(0), m->raw_data[1]->Row(y_prev_out),
           down_width * sizeof(float));
    memcpy(best_cr_ws->Row(0), m->raw_data[2]->Row(y_prev_out),
           down_width * sizeof(float));
  }
  if (has_bot_halo) {
    for (size_t iy = 0; iy < 2; ++iy) {
      const size_t yy = y1 + iy;
      const float* row_y =
          have_rgb_input ? nullptr : m->input_buffer[0].Row(yy);
      const float* row_cb =
          have_rgb_input ? nullptr : m->input_buffer[1].Row(yy);
      const float* row_cr =
          have_rgb_input ? nullptr : m->input_buffer[2].Row(yy);
      const float* row_r = have_rgb_input ? m->input_rgb[0].Row(yy) : nullptr;
      const float* row_g = have_rgb_input ? m->input_rgb[1].Row(yy) : nullptr;
      const float* row_b = have_rgb_input ? m->input_rgb[2].Row(yy) : nullptr;
      float* lr_out = lin_r_ws->Row(iy);
      float* lg_out = lin_g_ws->Row(iy);
      float* lb_out = lin_b_ws->Row(iy);
      for (size_t x = 0; x + N <= xsize_padded; x += N) {
        Vec<D> r, g, b;
        if (have_rgb_input) {
          r = LoadU(d, row_r + x);
          g = LoadU(d, row_g + x);
          b = LoadU(d, row_b + x);
        } else {
          auto py = LoadU(d, row_y + x);
          auto pcb = LoadU(d, row_cb + x);
          auto pcr = LoadU(d, row_cr + x);
          YCbCrToRGB_SIMD(d, py, pcb, pcr, &r, &g, &b);
        }
        StoreU(GammaToLinear_SIMD(d, r), d, lr_out + x);
        StoreU(GammaToLinear_SIMD(d, g), d, lg_out + x);
        StoreU(GammaToLinear_SIMD(d, b), d, lb_out + x);
      }
    }
    BoxDownsampleRow(lin_r_ws->Row(0), lin_g_ws->Row(0), lin_b_ws->Row(0),
                     lin_r_ws->Row(1), lin_g_ws->Row(1), lin_b_ws->Row(1),
                     down_width, best_cb_ws->Row(actual_down_height + 1),
                     best_cr_ws->Row(actual_down_height + 1));
  }

  float sy_step = 1.0f;
  if (m->distance > 1.2f) {
    float t = std::min(1.0f, (m->distance - 1.2f) / 1.8f);
    sy_step = 1.0f - 0.50f * t;
  }
  const auto vstep = Set(d, sy_step);
  const auto vmin = Set(d, 0.0f);
  const auto vmax = Set(d, 255.0f);
  const float diff_y_threshold = 3.0f * high_size;
  const float iter0_threshold = 0.25f * high_size;

  ScopedThreadPool* pool_ptr =
      (xsize_padded >= 1024) ? GetOrCreateEncodeThreadPool(cinfo, 12) : nullptr;
  // Cap active sharp_yuv threads to 4 (2 chroma rows per thread when
  // down_height == 8) to avoid hyperthread contention on spin barriers.
  const size_t active_threads =
      (pool_ptr && pool_ptr->NumThreads() > 1 && down_height > 1)
          ? std::min<size_t>({pool_ptr->NumThreads(), down_height, 4})
          : 1;

  if (active_threads > 1) {
    // Parallel 1-dispatch path: all down_height chroma row pairs execute
    // concurrently across active_threads with sense-reversing spin barriers.
    // Each row pair y owns its own disjoint 2-row slice (y*2, y*2+1) of
    // lin_r/g/b_ws and up_cb/cr_ws to remain L2-resident per core.
    SpinBarrier barrier(active_threads);
    float row_diff_y[MAX_SAMP_FACTOR * DCTSIZE / 2] = {};
    float prev_diff_y_sum = 1e30f;
    bool stop_iter = false;

    pool_ptr->RunN(active_threads, [&](size_t tid, size_t /*nt*/) {
      size_t sense = 0;

      // Phase 1: Initial RGB->Linear->target_y and box-downsampled chroma.
      for (size_t y = tid; y < down_height; y += active_threads) {
        for (size_t iy = 0; iy < 2; ++iy) {
          const size_t yy = y * 2 + iy;
          const float* row_y = m->smooth_input[0]->Row(y0 + yy);
          const float* row_cb =
              have_rgb_input ? nullptr : m->smooth_input[1]->Row(y0 + yy);
          const float* row_cr =
              have_rgb_input ? nullptr : m->smooth_input[2]->Row(y0 + yy);
          const float* row_r =
              have_rgb_input ? m->input_rgb[0].Row(y0 + yy) : nullptr;
          const float* row_g =
              have_rgb_input ? m->input_rgb[1].Row(y0 + yy) : nullptr;
          const float* row_b =
              have_rgb_input ? m->input_rgb[2].Row(y0 + yy) : nullptr;
          float* ty_out = target_y_ws->Row(yy);
          float* by_out = best_y_ws->Row(yy);
          float* lr_out = lin_r_ws->Row(yy);
          float* lg_out = lin_g_ws->Row(yy);
          float* lb_out = lin_b_ws->Row(yy);

          for (size_t x = 0; x + N <= xsize_padded; x += N) {
            auto py = LoadU(d, row_y + x);
            decltype(py) r, g, b;
            if (have_rgb_input) {
              r = LoadU(d, row_r + x);
              g = LoadU(d, row_g + x);
              b = LoadU(d, row_b + x);
            } else {
              auto pcb = LoadU(d, row_cb + x);
              auto pcr = LoadU(d, row_cr + x);
              YCbCrToRGB_SIMD(d, py, pcb, pcr, &r, &g, &b);
            }
            auto lin_r = GammaToLinear_SIMD(d, r);
            auto lin_g = GammaToLinear_SIMD(d, g);
            auto lin_b = GammaToLinear_SIMD(d, b);
            auto lin_y = TempLuma_SIMD(d, lin_r, lin_g, lin_b);
            auto t_y = LinearToGamma_SIMD(d, lin_y);
            StoreU(t_y, d, ty_out + x);
            StoreU(py, d, by_out + x);
            StoreU(lin_r, d, lr_out + x);
            StoreU(lin_g, d, lg_out + x);
            StoreU(lin_b, d, lb_out + x);
          }
        }
        if (y < actual_down_height) {
          float* dcb = target_cb_ws->Row(y);
          float* dcr = target_cr_ws->Row(y);
          BoxDownsampleRow(lin_r_ws->Row(y * 2), lin_g_ws->Row(y * 2),
                           lin_b_ws->Row(y * 2), lin_r_ws->Row(y * 2 + 1),
                           lin_g_ws->Row(y * 2 + 1), lin_b_ws->Row(y * 2 + 1),
                           down_width, dcb, dcr);
          memcpy(best_cb_ws->Row(y + 1), dcb, down_width * sizeof(float));
          memcpy(best_cr_ws->Row(y + 1), dcr, down_width * sizeof(float));
          best_cb_ws->PadRow(y + 1, down_width, 1);
          best_cr_ws->PadRow(y + 1, down_width, 1);
          if (y == 0 && !has_top_halo) {
            memcpy(best_cb_ws->Row(0), best_cb_ws->Row(1),
                   down_width * sizeof(float));
            memcpy(best_cr_ws->Row(0), best_cr_ws->Row(1),
                   down_width * sizeof(float));
            best_cb_ws->PadRow(0, down_width, 1);
            best_cr_ws->PadRow(0, down_width, 1);
          }
          if (y + 1 == actual_down_height && !has_bot_halo) {
            memcpy(best_cb_ws->Row(actual_down_height + 1),
                   best_cb_ws->Row(actual_down_height),
                   down_width * sizeof(float));
            memcpy(best_cr_ws->Row(actual_down_height + 1),
                   best_cr_ws->Row(actual_down_height),
                   down_width * sizeof(float));
            best_cb_ws->PadRow(actual_down_height + 1, down_width, 1);
            best_cr_ws->PadRow(actual_down_height + 1, down_width, 1);
          }
        }
      }
      if (tid == 0) {
        if (has_top_halo) {
          best_cb_ws->PadRow(0, down_width, 1);
          best_cr_ws->PadRow(0, down_width, 1);
        }
        if (has_bot_halo) {
          best_cb_ws->PadRow(actual_down_height + 1, down_width, 1);
          best_cr_ws->PadRow(actual_down_height + 1, down_width, 1);
        }
      }
      barrier.ArriveAndWait(sense);

      // Phase 2: Iterative sharp_yuv refinement (up to 4 iterations).
      for (int iter = 0; iter < 4; ++iter) {
        for (size_t y = tid; y < actual_down_height; y += active_threads) {
          auto row_acc_y = Zero(d);
          TentUpsampleRow(best_cb_ws->Row(y), best_cb_ws->Row(y + 1),
                          best_cb_ws->Row(y + 2), down_width,
                          up_cb_ws->Row(y * 2), up_cb_ws->Row(y * 2 + 1));
          TentUpsampleRow(best_cr_ws->Row(y), best_cr_ws->Row(y + 1),
                          best_cr_ws->Row(y + 2), down_width,
                          up_cr_ws->Row(y * 2), up_cr_ws->Row(y * 2 + 1));

          for (int iy = 0; iy < 2; ++iy) {
            size_t yy = y * 2 + iy;
            float* row_best_y = best_y_ws->Row(yy);
            const float* row_up_cb = up_cb_ws->Row(yy);
            const float* row_up_cr = up_cr_ws->Row(yy);
            const float* row_target_y = target_y_ws->Row(yy);
            float* row_lin_r = lin_r_ws->Row(yy);
            float* row_lin_g = lin_g_ws->Row(yy);
            float* row_lin_b = lin_b_ws->Row(yy);

            for (size_t x = 0; x + N <= xsize_padded; x += N) {
              auto py = LoadU(d, row_best_y + x);
              auto ucb = LoadU(d, row_up_cb + x);
              auto ucr = LoadU(d, row_up_cr + x);
              Vec<D> r, g, b;
              YCbCrToRGB_SIMD(d, py, ucb, ucr, &r, &g, &b);
              auto lin_r = GammaToLinear_SIMD(d, r);
              auto lin_g = GammaToLinear_SIMD(d, g);
              auto lin_b = GammaToLinear_SIMD(d, b);
              auto lin_y = TempLuma_SIMD(d, lin_r, lin_g, lin_b);
              auto dec_y = LinearToGamma_SIMD(d, lin_y);
              auto ey = Sub(LoadU(d, row_target_y + x), dec_y);
              row_acc_y = Add(row_acc_y, Abs(ey));

              StoreU(Min(Max(Add(py, ey), vmin), vmax), d, row_best_y + x);
              StoreU(lin_r, d, row_lin_r + x);
              StoreU(lin_g, d, row_lin_g + x);
              StoreU(lin_b, d, row_lin_b + x);
            }
          }
          row_diff_y[y] = ReduceSum(d, row_acc_y);

          const float* row_best_cb = best_cb_ws->Row(y + 1);
          const float* row_best_cr = best_cr_ws->Row(y + 1);
          float* row_err_cb = err_cb_ws->Row(y);
          float* row_err_cr = err_cr_ws->Row(y);
          const float* row_tgt_cb = target_cb_ws->Row(y);
          const float* row_tgt_cr = target_cr_ws->Row(y);

          BoxDownsampleRow(lin_r_ws->Row(y * 2), lin_g_ws->Row(y * 2),
                           lin_b_ws->Row(y * 2), lin_r_ws->Row(y * 2 + 1),
                           lin_g_ws->Row(y * 2 + 1), lin_b_ws->Row(y * 2 + 1),
                           down_width, row_err_cb, row_err_cr);

          for (size_t x = 0; x + N <= down_width; x += N) {
            auto bcb = LoadU(d, row_best_cb + x);
            auto bcr = LoadU(d, row_best_cr + x);
            auto tcb = LoadU(d, row_tgt_cb + x);
            auto tcr = LoadU(d, row_tgt_cr + x);
            auto dcb = LoadU(d, row_err_cb + x);
            auto dcr = LoadU(d, row_err_cr + x);
            auto ncb = Min(Max(MulAdd(vstep, Sub(tcb, dcb), bcb), vmin), vmax);
            auto ncr = Min(Max(MulAdd(vstep, Sub(tcr, dcr), bcr), vmin), vmax);
            StoreU(ncb, d, row_err_cb + x);
            StoreU(ncr, d, row_err_cr + x);
          }
        }
        barrier.ArriveAndWait(sense);

        for (size_t y = tid; y < actual_down_height; y += active_threads) {
          memcpy(best_cb_ws->Row(y + 1), err_cb_ws->Row(y),
                 down_width * sizeof(float));
          memcpy(best_cr_ws->Row(y + 1), err_cr_ws->Row(y),
                 down_width * sizeof(float));
          best_cb_ws->PadRow(y + 1, down_width, 1);
          best_cr_ws->PadRow(y + 1, down_width, 1);
          if (y == 0 && !has_top_halo) {
            memcpy(best_cb_ws->Row(0), best_cb_ws->Row(1),
                   down_width * sizeof(float));
            memcpy(best_cr_ws->Row(0), best_cr_ws->Row(1),
                   down_width * sizeof(float));
            best_cb_ws->PadRow(0, down_width, 1);
            best_cr_ws->PadRow(0, down_width, 1);
          }
          if (y + 1 == actual_down_height && !has_bot_halo) {
            memcpy(best_cb_ws->Row(actual_down_height + 1),
                   best_cb_ws->Row(actual_down_height),
                   down_width * sizeof(float));
            memcpy(best_cr_ws->Row(actual_down_height + 1),
                   best_cr_ws->Row(actual_down_height),
                   down_width * sizeof(float));
            best_cb_ws->PadRow(actual_down_height + 1, down_width, 1);
            best_cr_ws->PadRow(actual_down_height + 1, down_width, 1);
          }
        }
        if (tid == 0) {
          float diff_y_sum = 0.0f;
          for (size_t y = 0; y < actual_down_height; ++y) {
            diff_y_sum += row_diff_y[y];
          }
          stop_iter =
              (iter == 0 && diff_y_sum < iter0_threshold) ||
              (iter > 0 &&
               (diff_y_sum < diff_y_threshold || diff_y_sum > prev_diff_y_sum));
          prev_diff_y_sum = diff_y_sum;
        }
        barrier.ArriveAndWait(sense);
        if (stop_iter) break;
      }

      // Phase 3: Write best_y and best_cb/cr to raw_data output buffers.
      const size_t y_out0 = y0 / 2;
      for (size_t y = tid; y < down_height; y += active_threads) {
        memcpy(m->raw_data[0]->Row(y0 + y * 2), best_y_ws->Row(y * 2),
               xsize_padded * sizeof(float));
        memcpy(m->raw_data[0]->Row(y0 + y * 2 + 1), best_y_ws->Row(y * 2 + 1),
               xsize_padded * sizeof(float));
        size_t copy_y = std::min(y, actual_down_height - 1);
        memcpy(m->raw_data[1]->Row(y_out0 + y), best_cb_ws->Row(copy_y + 1),
               down_width * sizeof(float));
        memcpy(m->raw_data[2]->Row(y_out0 + y), best_cr_ws->Row(copy_y + 1),
               down_width * sizeof(float));
      }
    });
    return;
  }

  // Single-threaded path: fused initial pass (2 rows at a time in L1/L2).
  for (size_t y = 0; y < down_height; ++y) {
    for (size_t iy = 0; iy < 2; ++iy) {
      const size_t yy = y * 2 + iy;
      const float* row_y = m->smooth_input[0]->Row(y0 + yy);
      const float* row_cb =
          have_rgb_input ? nullptr : m->smooth_input[1]->Row(y0 + yy);
      const float* row_cr =
          have_rgb_input ? nullptr : m->smooth_input[2]->Row(y0 + yy);
      const float* row_r =
          have_rgb_input ? m->input_rgb[0].Row(y0 + yy) : nullptr;
      const float* row_g =
          have_rgb_input ? m->input_rgb[1].Row(y0 + yy) : nullptr;
      const float* row_b =
          have_rgb_input ? m->input_rgb[2].Row(y0 + yy) : nullptr;
      float* ty_out = target_y_ws->Row(yy);
      float* by_out = best_y_ws->Row(yy);
      float* lr_out = lin_r_ws->Row(iy);
      float* lg_out = lin_g_ws->Row(iy);
      float* lb_out = lin_b_ws->Row(iy);

      for (size_t x = 0; x + N <= xsize_padded; x += N) {
        auto py = LoadU(d, row_y + x);
        decltype(py) r, g, b;
        if (have_rgb_input) {
          r = LoadU(d, row_r + x);
          g = LoadU(d, row_g + x);
          b = LoadU(d, row_b + x);
        } else {
          auto pcb = LoadU(d, row_cb + x);
          auto pcr = LoadU(d, row_cr + x);
          YCbCrToRGB_SIMD(d, py, pcb, pcr, &r, &g, &b);
        }
        auto lin_r = GammaToLinear_SIMD(d, r);
        auto lin_g = GammaToLinear_SIMD(d, g);
        auto lin_b = GammaToLinear_SIMD(d, b);
        auto lin_y = TempLuma_SIMD(d, lin_r, lin_g, lin_b);
        auto t_y = LinearToGamma_SIMD(d, lin_y);
        StoreU(t_y, d, ty_out + x);
        StoreU(py, d, by_out + x);
        StoreU(lin_r, d, lr_out + x);
        StoreU(lin_g, d, lg_out + x);
        StoreU(lin_b, d, lb_out + x);
      }
    }
    if (y < actual_down_height) {
      float* dcb = target_cb_ws->Row(y);
      float* dcr = target_cr_ws->Row(y);
      BoxDownsampleRow(lin_r_ws->Row(0), lin_g_ws->Row(0), lin_b_ws->Row(0),
                       lin_r_ws->Row(1), lin_g_ws->Row(1), lin_b_ws->Row(1),
                       down_width, dcb, dcr);
      memcpy(best_cb_ws->Row(y + 1), dcb, down_width * sizeof(float));
      memcpy(best_cr_ws->Row(y + 1), dcr, down_width * sizeof(float));
    }
  }

  float prev_diff_y_sum = 1e30f;

  for (int iter = 0; iter < 4; ++iter) {
    float diff_y_sum = 0.0f;
    auto acc_y = Zero(d);

    if (!has_top_halo) {
      memcpy(best_cb_ws->Row(0), best_cb_ws->Row(1), down_width * sizeof(float));
      memcpy(best_cr_ws->Row(0), best_cr_ws->Row(1), down_width * sizeof(float));
    }
    if (!has_bot_halo) {
      memcpy(best_cb_ws->Row(actual_down_height + 1),
             best_cb_ws->Row(actual_down_height), down_width * sizeof(float));
      memcpy(best_cr_ws->Row(actual_down_height + 1),
             best_cr_ws->Row(actual_down_height), down_width * sizeof(float));
    }

    // Padding for upsampling (all rows including top/bottom halo)
    for (size_t r = 0; r < actual_down_height + 2; ++r) {
      best_cb_ws->PadRow(r, down_width, 1);
      best_cr_ws->PadRow(r, down_width, 1);
    }

    // Fused 2-row-pair pass: keep up_cb/cr[0..1] and lin_r/g/b[0..1] L1/L2-hot.
    // Store updated chroma into err_cb/cr_ws[y] so best_cb/cr_ws[y+1] stays
    // unmodified for the next row's tent upsample.
    for (size_t y = 0; y < actual_down_height; ++y) {
      TentUpsampleRow(best_cb_ws->Row(y), best_cb_ws->Row(y + 1),
                      best_cb_ws->Row(y + 2), down_width, up_cb_ws->Row(0),
                      up_cb_ws->Row(1));
      TentUpsampleRow(best_cr_ws->Row(y), best_cr_ws->Row(y + 1),
                      best_cr_ws->Row(y + 2), down_width, up_cr_ws->Row(0),
                      up_cr_ws->Row(1));

      for (int iy = 0; iy < 2; ++iy) {
        size_t yy = y * 2 + iy;
        float* row_best_y = best_y_ws->Row(yy);
        const float* row_up_cb = up_cb_ws->Row(iy);
        const float* row_up_cr = up_cr_ws->Row(iy);
        const float* row_target_y = target_y_ws->Row(yy);
        float* row_lin_r = lin_r_ws->Row(iy);
        float* row_lin_g = lin_g_ws->Row(iy);
        float* row_lin_b = lin_b_ws->Row(iy);

        for (size_t x = 0; x + N <= xsize_padded; x += N) {
          auto py = LoadU(d, row_best_y + x);
          auto ucb = LoadU(d, row_up_cb + x);
          auto ucr = LoadU(d, row_up_cr + x);
          Vec<D> r, g, b;
          YCbCrToRGB_SIMD(d, py, ucb, ucr, &r, &g, &b);
          auto lin_r = GammaToLinear_SIMD(d, r);
          auto lin_g = GammaToLinear_SIMD(d, g);
          auto lin_b = GammaToLinear_SIMD(d, b);
          auto lin_y = TempLuma_SIMD(d, lin_r, lin_g, lin_b);
          auto dec_y = LinearToGamma_SIMD(d, lin_y);
          auto ey = Sub(LoadU(d, row_target_y + x), dec_y);
          acc_y = Add(acc_y, Abs(ey));

          StoreU(Min(Max(Add(py, ey), vmin), vmax), d, row_best_y + x);
          StoreU(lin_r, d, row_lin_r + x);
          StoreU(lin_g, d, row_lin_g + x);
          StoreU(lin_b, d, row_lin_b + x);
        }
      }

      const float* row_best_cb = best_cb_ws->Row(y + 1);
      const float* row_best_cr = best_cr_ws->Row(y + 1);
      float* row_err_cb = err_cb_ws->Row(y);
      float* row_err_cr = err_cr_ws->Row(y);
      const float* row_tgt_cb = target_cb_ws->Row(y);
      const float* row_tgt_cr = target_cr_ws->Row(y);

      BoxDownsampleRow(lin_r_ws->Row(0), lin_g_ws->Row(0), lin_b_ws->Row(0),
                       lin_r_ws->Row(1), lin_g_ws->Row(1), lin_b_ws->Row(1),
                       down_width, row_err_cb, row_err_cr);

      for (size_t x = 0; x + N <= down_width; x += N) {
        auto bcb = LoadU(d, row_best_cb + x);
        auto bcr = LoadU(d, row_best_cr + x);
        auto tcb = LoadU(d, row_tgt_cb + x);
        auto tcr = LoadU(d, row_tgt_cr + x);
        auto dcb = LoadU(d, row_err_cb + x);
        auto dcr = LoadU(d, row_err_cr + x);
        auto ncb = Min(Max(MulAdd(vstep, Sub(tcb, dcb), bcb), vmin), vmax);
        auto ncr = Min(Max(MulAdd(vstep, Sub(tcr, dcr), bcr), vmin), vmax);
        StoreU(ncb, d, row_err_cb + x);
        StoreU(ncr, d, row_err_cr + x);
      }
    }
    for (size_t y = 0; y < actual_down_height; ++y) {
      memcpy(best_cb_ws->Row(y + 1), err_cb_ws->Row(y),
             down_width * sizeof(float));
      memcpy(best_cr_ws->Row(y + 1), err_cr_ws->Row(y),
             down_width * sizeof(float));
    }
    diff_y_sum += ReduceSum(d, acc_y);

    if (iter == 0 && diff_y_sum < iter0_threshold) break;
    if (iter > 0 &&
        (diff_y_sum < diff_y_threshold || diff_y_sum > prev_diff_y_sum))
      break;
    prev_diff_y_sum = diff_y_sum;
  }

  // Write best_y and best_cb/cr to raw_data output buffers.
  for (size_t y = 0; y < iMCU_height; ++y) {
    float* row_out_y = m->raw_data[0]->Row(y0 + y);
    memcpy(row_out_y, best_y_ws->Row(y), xsize_padded * sizeof(float));
  }

  const size_t y_out0 = y0 / 2;
  for (size_t y_out = 0; y_out < down_height; ++y_out) {
    size_t copy_y = std::min(y_out, actual_down_height - 1);
    float* row_out_cb = m->raw_data[1]->Row(y_out0 + y_out);
    float* row_out_cr = m->raw_data[2]->Row(y_out0 + y_out);
    memcpy(row_out_cb, best_cb_ws->Row(copy_y + 1), down_width * sizeof(float));
    memcpy(row_out_cr, best_cr_ws->Row(copy_y + 1), down_width * sizeof(float));
  }
}

// NOLINTNEXTLINE(google-readability-namespace-comments)
}  // namespace HWY_NAMESPACE
}  // namespace jpegli
HWY_AFTER_NAMESPACE();

#if HWY_ONCE
namespace jpegli {

HWY_EXPORT(ApplySharpYuvDownsampleImpl);

void ApplySharpYuvDownsample(j_compress_ptr cinfo) {
  HWY_DYNAMIC_DISPATCH(ApplySharpYuvDownsampleImpl)(cinfo);
}

}  // namespace jpegli
#endif  // HWY_ONCE
