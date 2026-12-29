// Copyright (c) the JPEG XL Project Authors.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd

#include "lib/jpegli/encode_finish.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <thread>
#include <vector>
#if defined(_MSC_VER)
#include <intrin.h>
#endif

#include "lib/jpegli/common.h"
#include "lib/jpegli/encode_internal.h"
#include "lib/jpegli/huffman.h"
#include "lib/jpegli/memory_manager.h"
#include "lib/jpegli/quant.h"
#include "lib/jpegli/scoped_thread_pool.h"

#ifndef JPEGLI_ENCODE_FINISH_SHARED_
#define JPEGLI_ENCODE_FINISH_SHARED_
namespace jpegli {
namespace {

inline float Clamp(float val, float minval, float maxval) {
  return std::max(minval, std::min(maxval, val));
}

inline float Smoothstep(float edge0, float edge1, float x) {
  float t = Clamp((x - edge0) / (edge1 - edge0), 0.0f, 1.0f);
  return t * t * (3.0f - 2.0f * t);
}

inline int Ctz64(uint64_t x) {
#if defined(_MSC_VER) && !defined(__clang__) && (defined(_M_X64) || defined(_M_ARM64))
  unsigned long idx = 0;
  _BitScanForward64(&idx, x);
  return static_cast<int>(idx);
#elif defined(__GNUC__) || defined(__clang__)
  return __builtin_ctzll(x);
#else
  int n = 0;
  while ((x & 1ULL) == 0) {
    x >>= 1;
    ++n;
  }
  return n;
#endif
}

inline int Clz64(uint64_t x) {
#if defined(_MSC_VER) && !defined(__clang__) && (defined(_M_X64) || defined(_M_ARM64))
  unsigned long idx = 0;
  _BitScanReverse64(&idx, x);
  return 63 - static_cast<int>(idx);
#elif defined(__GNUC__) || defined(__clang__)
  return __builtin_clzll(x);
#else
  int n = 0;
  while ((x & (1ULL << 63)) == 0) {
    x <<= 1;
    ++n;
  }
  return n;
#endif
}

inline int SizeOfLevel(int level) {
  // JPEG magnitude category for |level| > 0, clamped to 1..15.
  uint32_t v = static_cast<uint32_t>(level);
#if defined(_MSC_VER) && !defined(__clang__)
  unsigned long idx = 0;
  _BitScanReverse(&idx, v);
  int s = static_cast<int>(idx) + 1;
#elif defined(__GNUC__) || defined(__clang__)
  int s = 32 - __builtin_clz(v);
#else
  int s = 0;
  while (v > 0) {
    v >>= 1;
    ++s;
  }
#endif
  return std::min(s, 15);
}

struct AcPrices {
  float symbol[256];
  // Precomputed L1-resident lookup for Nonzero(run, size) =
  // (run >> 4) * Zrl() + symbol[((run & 15) << 4) | size] + size.
  float nz_cost[64][16];

  void BuildFromFrequencies(const uint32_t freq[257]) {
    uint32_t smoothed[257];
    for (int s = 0; s < 256; ++s) {
      smoothed[s] = std::max<uint32_t>(freq[s], 1u);
    }
    smoothed[256] = 1u;  // Pseudo-symbol for all-1s code.
    uint8_t depth[257] = {};
    CreateHuffmanTree(smoothed, 257, 16, depth);
    for (int s = 0; s < 256; ++s) {
      symbol[s] = static_cast<float>(depth[s] > 0 ? depth[s] : 16);
    }
    const float zrl = symbol[0xF0];
    for (int run = 0; run < 64; ++run) {
      const float zrl_cost = static_cast<float>(run >> 4) * zrl;
      const int run_hi = (run & 15) << 4;
      nz_cost[run][0] = 0.0f;
      for (int size = 1; size < 16; ++size) {
        nz_cost[run][size] =
            zrl_cost + symbol[run_hi | size] + static_cast<float>(size);
      }
    }
  }

  inline float Eob() const { return symbol[0x00]; }
  inline float Zrl() const { return symbol[0xF0]; }

  inline float Nonzero(int run, int size) const { return nz_cost[run][size]; }
};

// Separable 8x8 IDCT basis matching TransformFromPixels in dct-inl.h.
alignas(32) static constexpr float kSpatialIdctBasis[8][8] = {
    {1.000000f,  1.000000f,  1.000000f,  1.000000f,  1.000000f,  1.000000f,  1.000000f,  1.000000f},
    {1.387039f,  1.175876f,  0.785695f,  0.275899f, -0.275899f, -0.785695f, -1.175876f, -1.387039f},
    {1.306563f,  0.541196f, -0.541196f, -1.306563f, -1.306563f, -0.541196f,  0.541196f,  1.306563f},
    {1.175876f, -0.275899f, -1.387039f, -0.785695f,  0.785695f,  1.387039f,  0.275899f, -1.175876f},
    {1.000000f, -1.000000f, -1.000000f,  1.000000f,  1.000000f, -1.000000f, -1.000000f,  1.000000f},
    {0.785695f, -1.387039f,  0.275899f,  1.175876f, -1.175876f, -0.275899f,  1.387039f, -0.785695f},
    {0.541196f, -1.306563f,  1.306563f, -0.541196f, -0.541196f,  1.306563f, -1.306563f,  0.541196f},
    {0.275899f, -0.785695f,  1.175876f, -1.387039f,  1.387039f, -1.175876f,  0.785695f, -0.275899f},
};

struct SpatialBasisTable {
  // basis[z][y*8 + x] for zigzag index z = 0..63, 32-byte aligned for AVX2.
  alignas(32) float basis[DCTSIZE2][DCTSIZE2];
  alignas(32) float basis_norm2[DCTSIZE2];
  alignas(32) float ac_mask[DCTSIZE2];
  alignas(32) float hf_mask[DCTSIZE2];
  alignas(32) float diag_mask[DCTSIZE2];

  SpatialBasisTable() {
    for (int z = 0; z < DCTSIZE2; ++z) {
      int k = kJPEGNaturalOrder[z];
      int v = k >> 3;
      int u = k & 7;
      float n2 = 0.0f;
      for (int y = 0; y < 8; ++y) {
        float bv = kSpatialIdctBasis[v][y];
        for (int x = 0; x < 8; ++x) {
          float val = bv * kSpatialIdctBasis[u][x];
          basis[z][y * 8 + x] = val;
          n2 += val * val;
        }
      }
      basis_norm2[z] = n2;
      ac_mask[z] = (z >= 1) ? 1.0f : 0.0f;
      hf_mask[z] = (z >= 6) ? 1.0f : 0.0f;
      diag_mask[z] = (z >= 1 && v >= 2 && u >= 2) ? 1.0f : 0.0f;
    }
  }
};

const SpatialBasisTable& GetSpatialBasis() {
  static const SpatialBasisTable kTable;
  return kTable;
}

// Precomputed Sobolev H^-1 / 2-Wasserstein radial transport weights
// in natural order: 1 / sqrt(1 + 0.10 * (u^2 + v^2)).
static constexpr float kTransportW[DCTSIZE2] = {
    1.0000000f, 0.9534626f, 0.8451543f, 0.7254763f, 0.6201737f, 0.5345225f, 0.4662524f, 0.4116935f,
    0.9534626f, 0.9128709f, 0.8164966f, 0.7071068f, 0.6085806f, 0.5270463f, 0.4612656f, 0.4082483f,
    0.8451543f, 0.8164966f, 0.7453560f, 0.6593805f, 0.5773503f, 0.5063697f, 0.4472136f, 0.3984095f,
    0.7254763f, 0.7071068f, 0.6593805f, 0.5976143f, 0.5345225f, 0.4767313f, 0.4264014f, 0.3834825f,
    0.6201737f, 0.6085806f, 0.5773503f, 0.5345225f, 0.4879500f, 0.4428074f, 0.4016097f, 0.3651484f,
    0.5345225f, 0.5270463f, 0.5063697f, 0.4767313f, 0.4428074f, 0.4082483f, 0.3752933f, 0.3450328f,
    0.4662524f, 0.4612656f, 0.4472136f, 0.4264014f, 0.4016097f, 0.3752933f, 0.3492151f, 0.3244428f,
    0.4116935f, 0.4082483f, 0.3984095f, 0.3834825f, 0.3651484f, 0.3450328f, 0.3244428f, 0.3042903f,
};

// Pixel-SSE weights of each 8x8 DCT position (natural order) under 4x4-tile
// perceptual DCT weighting (from jhm17 / hpvca: diag(B^T Q B)).
static constexpr float kTile4Weights[DCTSIZE2] = {
    1.8000f, 1.6531f, 1.0000f, 0.9153f, 0.4000f, 0.4897f, 0.2000f, 0.3419f,
    1.6531f, 1.5255f, 0.9606f, 0.8663f, 0.3642f, 0.4571f, 0.2000f, 0.3290f,
    1.0000f, 0.9606f, 0.8000f, 0.6565f, 0.2000f, 0.3107f, 0.2000f, 0.2723f,
    0.9153f, 0.8663f, 0.6565f, 0.5634f, 0.2202f, 0.3010f, 0.2000f, 0.2613f,
    0.4000f, 0.3642f, 0.2000f, 0.2202f, 0.2000f, 0.2090f, 0.2000f, 0.2065f,
    0.4897f, 0.4571f, 0.3107f, 0.3010f, 0.2090f, 0.2322f, 0.2000f, 0.2192f,
    0.2000f, 0.2000f, 0.2000f, 0.2000f, 0.2000f, 0.2000f, 0.2000f, 0.2000f,
    0.3419f, 0.3290f, 0.2723f, 0.2613f, 0.2065f, 0.2192f, 0.2000f, 0.2111f,
};

}  // namespace
}  // namespace jpegli
#endif  // JPEGLI_ENCODE_FINISH_SHARED_

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "lib/jpegli/encode_finish.cc"
#include <hwy/foreach_target.h>
#include <hwy/highway.h>

#include "lib/jpegli/dct-inl.h"

HWY_BEFORE_NAMESPACE();
namespace jpegli {
namespace HWY_NAMESPACE {

// These templates are not found via ADL.
using hwy::HWY_NAMESPACE::GetLane;

using D = HWY_FULL(float);
using DI = HWY_FULL(int32_t);
using DI16 = Rebind<int16_t, HWY_FULL(int32_t)>;

void ReQuantizeBlock(int16_t* block, const float* qmc, float aq_strength,
                     const float* zero_bias_offset,
                     const float* zero_bias_mul) {
  D d;
  DI di;
  DI16 di16;
  const auto aq_mul = Set(d, aq_strength);
  for (size_t k = 0; k < DCTSIZE2; k += Lanes(d)) {
    const auto in = Load(di16, block + k);
    const auto val = ConvertTo(d, PromoteTo(di, in));
    const auto q = Load(d, qmc + k);
    const auto qval = Mul(val, q);
    const auto zb_offset = Load(d, zero_bias_offset + k);
    const auto zb_mul = Load(d, zero_bias_mul + k);
    const auto threshold = Add(zb_offset, Mul(zb_mul, aq_mul));
    const auto nzero_mask = Ge(Abs(qval), threshold);
    const auto iqval = IfThenElseZero(nzero_mask, Round(qval));
    Store(DemoteTo(di16, ConvertTo(di, iqval)), di16, block + k);
  }
}

float BlockError(const int16_t* block, const float* qmc, const float* iqmc,
                 const float aq_strength, const float* zero_bias_offset,
                 const float* zero_bias_mul) {
  D d;
  DI di;
  DI16 di16;
  auto err = Zero(d);
  const auto scale = Set(d, 1.0 / 16);
  const auto aq_mul = Set(d, aq_strength);
  for (size_t k = 0; k < DCTSIZE2; k += Lanes(d)) {
    const auto in = Load(di16, block + k);
    const auto val = ConvertTo(d, PromoteTo(di, in));
    const auto q = Load(d, qmc + k);
    const auto qval = Mul(val, q);
    const auto zb_offset = Load(d, zero_bias_offset + k);
    const auto zb_mul = Load(d, zero_bias_mul + k);
    const auto threshold = Add(zb_offset, Mul(zb_mul, aq_mul));
    const auto nzero_mask = Ge(Abs(qval), threshold);
    const auto iqval = IfThenElseZero(nzero_mask, Round(qval));
    const auto invq = Load(d, iqmc + k);
    const auto rval = Mul(iqval, invq);
    const auto diff = Mul(Sub(val, rval), scale);
    err = Add(err, Mul(diff, diff));
  }
  return GetLane(SumOfLanes(d, err));
}

void ComputeInverseWeights(const float* qmc, float* iqmc) {
  for (int k = 0; k < 64; ++k) {
    iqmc[k] = 1.0f / qmc[k];
  }
}

float ComputePSNR(j_compress_ptr cinfo, int sampling) {
  jpeg_comp_master* m = cinfo->master;
  InitQuantizer(cinfo, QuantPass::SEARCH_SECOND_PASS);
  double error = 0.0;
  size_t num = 0;
  for (int c = 0; c < cinfo->num_components; ++c) {
    jpeg_component_info* comp = &cinfo->comp_info[c];
    const float* qmc = m->quant_mul[c];
    const size_t h_factor = m->h_factor[c];
    const size_t v_factor = m->v_factor[c];
    const float* zero_bias_offset = m->zero_bias_offset[c];
    const float* zero_bias_mul = m->zero_bias_mul[c];
    HWY_ALIGN float iqmc[64];
    ComputeInverseWeights(qmc, iqmc);
    for (JDIMENSION by = 0; by < comp->height_in_blocks; by += sampling) {
      JBLOCKARRAY blocks = GetBlockRow(cinfo, c, by);
      const float* qf = m->quant_field.Row(by * v_factor);
      for (JDIMENSION bx = 0; bx < comp->width_in_blocks; bx += sampling) {
        error += BlockError(&blocks[0][bx][0], qmc, iqmc, qf[bx * h_factor],
                            zero_bias_offset, zero_bias_mul);
        num += DCTSIZE2;
      }
    }
  }
  return 4.3429448f * log(num / (error / 255. / 255.));
}

void ReQuantizeCoeffs(j_compress_ptr cinfo) {
  jpeg_comp_master* m = cinfo->master;
  InitQuantizer(cinfo, QuantPass::SEARCH_SECOND_PASS);
  for (int c = 0; c < cinfo->num_components; ++c) {
    jpeg_component_info* comp = &cinfo->comp_info[c];
    const float* qmc = m->quant_mul[c];
    const size_t h_factor = m->h_factor[c];
    const size_t v_factor = m->v_factor[c];
    const float* zero_bias_offset = m->zero_bias_offset[c];
    const float* zero_bias_mul = m->zero_bias_mul[c];
    for (JDIMENSION by = 0; by < comp->height_in_blocks; ++by) {
      JBLOCKARRAY block = GetBlockRow(cinfo, c, by);
      const float* qf = m->quant_field.Row(by * v_factor);
      for (JDIMENSION bx = 0; bx < comp->width_in_blocks; ++bx) {
        ReQuantizeBlock(&block[0][bx][0], qmc, qf[bx * h_factor],
                        zero_bias_offset, zero_bias_mul);
      }
    }
  }
}


// Fast SIMD check whether all AC coefficients cblock[1..63] are zero.
HWY_INLINE bool AllAcZeroSIMD(const int16_t* cblock) {
  const HWY_CAPPED(int16_t, 16) d16;
  const size_t N = Lanes(d16);
  const auto zero = Zero(d16);
  uint64_t nz = 0;
  for (size_t k = 0; k < DCTSIZE2; k += N) {
    nz |= BitsFromMask(d16, Ne(LoadU(d16, cblock + k), zero)) << k;
  }
  return (nz & ~uint64_t{1}) == 0;
}

// Accumulate JPEG AC symbol frequencies for a plain-rounded block (zigzag).
void AccumulatePlainAcHistogram(const int16_t* JPEGLI_RESTRICT cblock,
                                const float* JPEGLI_RESTRICT qmc,
                                uint32_t freq[257]) {
  const HWY_CAPPED(float, 8) df;
  const Rebind<int32_t, decltype(df)> di32;
  const Rebind<int16_t, decltype(df)> di16;
  const size_t N = Lanes(df);
  const auto vhalf = Set(df, 0.5f);
  HWY_ALIGN int32_t levels[DCTSIZE2];
  uint64_t nz = 0;
  for (size_t z = 0; z < DCTSIZE2; z += N) {
    const auto x = Mul(ConvertTo(df, PromoteTo(di32, LoadU(di16, cblock + z))),
                       LoadU(df, qmc + z));
    const auto ax = Abs(x);
    const auto m = Ge(ax, vhalf);
    nz |= BitsFromMask(df, m) << z;
    Store(ConvertTo(di32, Add(ax, vhalf)), di32, levels + z);
  }
  nz &= ~uint64_t{1};
  if (nz == 0) {
    ++freq[0x00];
    return;
  }
  int prev = 0;
  int last = 0;
  while (nz != 0) {
    int z = Ctz64(nz);
    nz &= nz - 1;
    int run = z - prev - 1;
    while (run >= 16) {
      ++freq[0xF0];
      run -= 16;
    }
    ++freq[(run << 4) | SizeOfLevel(levels[z])];
    prev = z;
    last = z;
  }
  if (last < 63) {
    ++freq[0x00];
  }
}

// Sparse-bitmask Viterbi trellis RDOQ for one 8x8 block stored in zigzag order
// as Q4 unquantized DCT coefficients (cblock[z] * qmc[z] == ideal level).
void TrellisQuantizeBlock(int16_t* JPEGLI_RESTRICT cblock,
                          const float* JPEGLI_RESTRICT qmc,
                          const AcPrices& prices,
                          const float weights[DCTSIZE2], float lambda,
                          float dc_only_penalty) {
  // Plain-round DC (matches jhm17 and avoids DC banding/blocking).
  const int16_t dc = static_cast<int16_t>(
      std::lround(static_cast<float>(cblock[0]) * qmc[0]));

  const HWY_CAPPED(float, 8) df;
  const Rebind<int32_t, decltype(df)> di32;
  const Rebind<int16_t, decltype(df)> di16;
  const size_t N = Lanes(df);
  const auto vhalf = Set(df, 0.5f);

  HWY_ALIGN float ideal[DCTSIZE2];
  uint64_t nonzero = 0;
  for (size_t k = 0; k < DCTSIZE2; k += N) {
    const auto v = Mul(ConvertTo(df, PromoteTo(di32, LoadU(di16, cblock + k))),
                       LoadU(df, qmc + k));
    Store(v, df, ideal + k);
    nonzero |= BitsFromMask(df, Ge(Abs(v), vhalf)) << k;
  }
  nonzero &= ~uint64_t{1};

  if (nonzero == 0) {
    memset(cblock, 0, DCTSIZE2 * sizeof(int16_t));
    cblock[0] = dc;
    return;
  }

  // Compute weighted squared energies with SIMD and prefix-sum up to last_nz.
  HWY_ALIGN float wv2[DCTSIZE2];
  auto vtotal = Zero(df);
  for (size_t k = 0; k < DCTSIZE2; k += N) {
    const auto v = Load(df, ideal + k);
    const auto e = Mul(LoadU(df, weights + k), Mul(v, v));
    Store(e, df, wv2 + k);
    vtotal = Add(vtotal, e);
  }
  const float total_ac_energy = GetLane(SumOfLanes(df, vtotal)) - wv2[0];
  const int last_nz = 63 - Clz64(nonzero);
  float prefix[DCTSIZE2];
  prefix[0] = 0.0f;
  for (int k = 1; k <= last_nz; ++k) {
    prefix[k] = prefix[k - 1] + wv2[k];
  }

  struct State {
    uint8_t position;
    uint8_t from;
    int16_t level;
    float prefix;
    float cost;
  };
  State reachable[DCTSIZE2];
  reachable[0] = {0, 0, 0, 0.0f, 0.0f};
  int reachable_len = 1;

  uint64_t remaining = nonzero;
  while (remaining != 0) {
    int k = Ctz64(remaining);
    remaining &= remaining - 1;
    float x = ideal[k];
    float ax = std::fabs(x);
    int rounded = static_cast<int>(ax + 0.5f);
    int size = SizeOfLevel(rounded);
    float d = ax - static_cast<float>(rounded);
    float distortion = weights[k] * d * d;
    float zeros = prefix[k - 1];

    float best = std::numeric_limits<float>::infinity();
    int best_from = 0;
    int chosen = rounded;

    // Power-of-2 category boundary (2->1, 4->3, 8->7, ...):
    // Evaluate both rounded and rounded-1 in a single backwards pass with
    // monotonic prefix early-break.
    if (rounded >= 2 && (rounded & (rounded - 1)) == 0) {
      int lower = rounded - 1;
      int lower_size = size - 1;
      float dl = ax - static_cast<float>(lower);
      float lower_distortion = weights[k] * dl * dl;
      float lower_best = std::numeric_limits<float>::infinity();
      int lower_from = 0;

      for (int i = reachable_len - 1; i >= 0; --i) {
        const State& pred = reachable[i];
        float tail = zeros - pred.prefix;
        bool keep_rounded = (tail + distortion) < best;
        bool keep_lower = (tail + lower_distortion) < std::min(best, lower_best);
        if (!keep_rounded && !keep_lower) {
          break;
        }
        int run = k - static_cast<int>(pred.position) - 1;
        if (keep_rounded) {
          float cost = pred.cost + tail + distortion +
                       lambda * prices.Nonzero(run, size);
          if (cost < best) {
            best = cost;
            best_from = i;
          }
        }
        if (keep_lower) {
          float cost = pred.cost + tail + lower_distortion +
                       lambda * prices.Nonzero(run, lower_size);
          if (cost < lower_best) {
            lower_best = cost;
            lower_from = i;
          }
        }
      }
      if (lower_best < best) {
        best = lower_best;
        best_from = lower_from;
        chosen = lower;
      }
    } else {
      for (int i = reachable_len - 1; i >= 0; --i) {
        const State& pred = reachable[i];
        float tail = zeros - pred.prefix;
        if (tail + distortion >= best) {
          break;
        }
        int run = k - static_cast<int>(pred.position) - 1;
        float cost =
            pred.cost + tail + distortion + lambda * prices.Nonzero(run, size);
        if (cost < best) {
          best = cost;
          best_from = i;
        }
      }
    }

    int signed_level = (x < 0.0f) ? -chosen : chosen;
    signed_level = std::max(-32767, std::min(32767, signed_level));
    reachable[reachable_len++] = {
        static_cast<uint8_t>(k),
        static_cast<uint8_t>(best_from),
        static_cast<int16_t>(signed_level),
        prefix[k],
        best,
    };
  }

  // Close the block: trailing zeros + EOB symbol if last nonzero < 63.
  int end = 0;
  float end_cost = std::numeric_limits<float>::infinity();
  for (int i = 0; i < reachable_len; ++i) {
    const State& st = reachable[i];
    if (!std::isfinite(st.cost)) continue;
    float tail = total_ac_energy - st.prefix;
    float eob = (st.position < 63) ? (lambda * prices.Eob()) : 0.0f;
    float cost = st.cost + tail + eob;
    if (i == 0 && dc_only_penalty > 0.0f) {
      cost += dc_only_penalty * total_ac_energy;
    }
    if (cost < end_cost) {
      end_cost = cost;
      end = i;
    }
  }

  memset(cblock, 0, DCTSIZE2 * sizeof(int16_t));
  cblock[0] = dc;
  int idx = end;
  while (idx > 0) {
    const State& st = reachable[idx];
    cblock[st.position] = st.level;
    idx = st.from;
  }
}

// Register-resident SIMD separable 8x8 IDCT (zero intermediate stack buffer).
void SeparableIdctFromNatural(const float* JPEGLI_RESTRICT dct,
                              float* JPEGLI_RESTRICT pixels) {
  const HWY_CAPPED(float, 8) df;
  const size_t N = Lanes(df);
  for (size_t x0 = 0; x0 < 8; x0 += N) {
    const auto b0 = LoadU(df, kSpatialIdctBasis[0] + x0);
    const auto b1 = LoadU(df, kSpatialIdctBasis[1] + x0);
    const auto b2 = LoadU(df, kSpatialIdctBasis[2] + x0);
    const auto b3 = LoadU(df, kSpatialIdctBasis[3] + x0);
    const auto b4 = LoadU(df, kSpatialIdctBasis[4] + x0);
    const auto b5 = LoadU(df, kSpatialIdctBasis[5] + x0);
    const auto b6 = LoadU(df, kSpatialIdctBasis[6] + x0);
    const auto b7 = LoadU(df, kSpatialIdctBasis[7] + x0);
    Vec<decltype(df)> tmp[8];
    for (int v = 0; v < 8; ++v) {
      const float* row = dct + v * 8;
      auto acc = Mul(Set(df, row[0]), b0);
      acc = MulAdd(Set(df, row[1]), b1, acc);
      acc = MulAdd(Set(df, row[2]), b2, acc);
      acc = MulAdd(Set(df, row[3]), b3, acc);
      acc = MulAdd(Set(df, row[4]), b4, acc);
      acc = MulAdd(Set(df, row[5]), b5, acc);
      acc = MulAdd(Set(df, row[6]), b6, acc);
      acc = MulAdd(Set(df, row[7]), b7, acc);
      tmp[v] = acc;
    }
    for (int y = 0; y < 8; ++y) {
      auto acc = Mul(Set(df, kSpatialIdctBasis[0][y]), tmp[0]);
      acc = MulAdd(Set(df, kSpatialIdctBasis[1][y]), tmp[1], acc);
      acc = MulAdd(Set(df, kSpatialIdctBasis[2][y]), tmp[2], acc);
      acc = MulAdd(Set(df, kSpatialIdctBasis[3][y]), tmp[3], acc);
      acc = MulAdd(Set(df, kSpatialIdctBasis[4][y]), tmp[4], acc);
      acc = MulAdd(Set(df, kSpatialIdctBasis[5][y]), tmp[5], acc);
      acc = MulAdd(Set(df, kSpatialIdctBasis[6][y]), tmp[6], acc);
      acc = MulAdd(Set(df, kSpatialIdctBasis[7][y]), tmp[7], acc);
      StoreU(acc, df, pixels + y * 8 + x0);
    }
  }
}

// O(1) exact AC Huffman bit delta for changing cblock[z] from old_q to new_q,
// given the nearest nonzero neighbors prev_nz (< z, or 0) and next_nz (> z, or 64).
JPEGLI_INLINE float DeltaAcBits(int z, int old_q, int new_q, int prev_nz,
                                int next_nz, int next_size,
                                const AcPrices& prices) {
  auto seg_bits = [&](int qv) -> float {
    if (qv != 0) {
      float b = prices.Nonzero(z - prev_nz - 1, SizeOfLevel(std::abs(qv)));
      if (next_nz < 64) {
        b += prices.Nonzero(next_nz - z - 1, next_size);
      } else if (z < 63) {
        b += prices.Eob();
      }
      return b;
    } else {
      if (next_nz < 64) {
        return prices.Nonzero(next_nz - prev_nz - 1, next_size);
      } else if (prev_nz < 63) {
        return prices.Eob();
      }
      return 0.0f;
    }
  };
  return seg_bits(new_q) - seg_bits(old_q);
}

// Total AC Huffman bit cost of a quantized zigzag block under `prices`.
float ComputeAcBits(const int16_t* cblock, const AcPrices& prices) {
  int last = 0;
  for (int z = 63; z >= 1; --z) {
    if (cblock[z] != 0) {
      last = z;
      break;
    }
  }
  if (last == 0) return prices.Eob();
  float bits = 0.0f;
  int prev = 0;
  for (int z = 1; z <= last; ++z) {
    int v = cblock[z];
    if (v != 0) {
      bits += prices.Nonzero(z - prev - 1, SizeOfLevel(std::abs(v)));
      prev = z;
    }
  }
  if (last < 63) bits += prices.Eob();
  return bits;
}

// Fast O(64) contrast-masked + asymmetric-ringing whole-block candidate
// selector for mixed smooth-gradient + sharp-edge blocks (a fast local proxy
// for jhm17's SSIMULACRA2/CVVDP polish preference: gently softening/clipping a
// small high-contrast edge/corner rather than dumping Gibbs ringing across the
// adjacent smooth gradient).
HWY_NOINLINE void RefineGradientEdgeRinging(const int16_t* raw_cblock, int16_t* cblock,
                               const float* qmc, const UINT16* quantval,
                               const AcPrices& prices, const float* weights,
                               float trellis_lambda, float dc_only_penalty,
                               float dering_strength, bool is_luma) {
  // Reconstruct original pixels (1/128 precision) once.
  float raw_dct[DCTSIZE2];
  raw_dct[0] = 128.0f + static_cast<float>(raw_cblock[0]) * (1.0f / 128.0f);
  for (int z = 1; z < DCTSIZE2; ++z) {
    int k = kJPEGNaturalOrder[z];
    raw_dct[k] = static_cast<float>(raw_cblock[z]) * (1.0f / 128.0f);
  }
  HWY_ALIGN float orig[DCTSIZE2];
  SeparableIdctFromNatural(raw_dct, orig);
  if (is_luma) {
    for (int i = 0; i < DCTSIZE2; ++i) {
      orig[i] = Clamp(orig[i], 0.0f, 255.0f);
    }
  }

  // Per-pixel contrast-masking weight M[i] (CVVDP proxy) and 2nd-derivative
  // smoothness mask + original Laplacian magnitudes (SSIMULACRA2 ringing proxy).
  HWY_ALIGN float M[DCTSIZE2];
  HWY_ALIGN float abs_lh_orig[DCTSIZE2];
  HWY_ALIGN float abs_lv_orig[DCTSIZE2];
  HWY_ALIGN float loc_min[DCTSIZE2];
  HWY_ALIGN float loc_max[DCTSIZE2];
  uint8_t is_smooth[DCTSIZE2];
  const float c_mask = is_luma ? 24.0f : 18.0f;
  const float inv_c2 = 1.0f / (c_mask * c_mask);
  const float mask_blend = std::min(1.0f, dering_strength);
  const float lap_eps = is_luma ? 3.5f : 2.5f;
  float sum_m = 0.0f;
  int smooth_count = 0;
  for (int y = 0; y < 8; ++y) {
    int ym = (y > 0) ? (y - 1) : 0;
    int yp = (y < 7) ? (y + 1) : 7;
    for (int x = 0; x < 8; ++x) {
      int xm = (x > 0) ? (x - 1) : 0;
      int xp = (x < 7) ? (x + 1) : 7;
      int i = y * 8 + x;
      float v = orig[i];
      float g = std::max(
          std::max(std::abs(orig[y * 8 + xp] - v), std::abs(v - orig[y * 8 + xm])),
          std::max(std::abs(orig[yp * 8 + x] - v), std::abs(v - orig[ym * 8 + x])));
      float mi = std::max(0.50f, 1.0f / (1.0f + mask_blend * g * g * inv_c2));
      M[i] = mi;
      sum_m += mi;

      float lh = (x > 0 && x < 7)
                     ? std::abs(orig[y * 8 + x - 1] - 2.0f * v + orig[y * 8 + x + 1])
                     : 0.0f;
      float lv = (y > 0 && y < 7)
                     ? std::abs(orig[(y - 1) * 8 + x] - 2.0f * v + orig[(y + 1) * 8 + x])
                     : 0.0f;
      abs_lh_orig[i] = lh;
      abs_lv_orig[i] = lv;
      bool sm = (lh <= lap_eps && lv <= lap_eps);
      // On block borders one 2nd-difference axis is unavailable; also require
      // a low 1st-derivative gradient so a sharp corner pixel at x/y in {0,7}
      // is not misclassified as smooth or allowed to pollute local ranges.
      if (sm && (x == 0 || x == 7 || y == 0 || y == 7)) {
        const float border_g_eps = is_luma ? 10.0f : 7.0f;
        if (g > border_g_eps) sm = false;
      }
      is_smooth[i] = sm ? 1 : 0;
      if (sm) ++smooth_count;
    }
  }
  if (smooth_count < 42) return;

  // Per-pixel local smooth bounds [loc_min[i], loc_max[i]] over pixel i and its
  // 4-connected smooth neighbors. Unlike a single block-wide [min, max], this
  // stays tight on BOTH sides of a half-split diagonal edge so Gibbs darkening
  // and brightening halos on either side of the edge are detected accurately.
  for (int y = 0; y < 8; ++y) {
    for (int x = 0; x < 8; ++x) {
      int i = y * 8 + x;
      float mn = orig[i];
      float mx = orig[i];
      if (is_smooth[i]) {
        if (x > 0 && is_smooth[i - 1]) {
          mn = std::min(mn, orig[i - 1]);
          mx = std::max(mx, orig[i - 1]);
        }
        if (x < 7 && is_smooth[i + 1]) {
          mn = std::min(mn, orig[i + 1]);
          mx = std::max(mx, orig[i + 1]);
        }
        if (y > 0 && is_smooth[i - 8]) {
          mn = std::min(mn, orig[i - 8]);
          mx = std::max(mx, orig[i - 8]);
        }
        if (y < 7 && is_smooth[i + 8]) {
          mn = std::min(mn, orig[i + 8]);
          mx = std::max(mx, orig[i + 8]);
        }
      }
      loc_min[i] = mn;
      loc_max[i] = mx;
    }
  }

  // Distinguish a single clean edge/corner cutting into a smooth gradient
  // (monotone per row/col) from thin 1-3px text strokes or barcodes (which
  // jump up and back down inside the same 8px row/col). Never soften strokes.
  const float stroke_thr = is_luma ? 20.0f : 14.0f;
  int stroke_lines = 0;
  for (int y = 0; y < 8; ++y) {
    int last_sign = 0;
    for (int x = 0; x < 7; ++x) {
      float d = orig[y * 8 + x + 1] - orig[y * 8 + x];
      int s = (d > stroke_thr) ? 1 : ((d < -stroke_thr) ? -1 : 0);
      if (s != 0) {
        if (last_sign != 0 && s != last_sign) {
          ++stroke_lines;
          break;
        }
        last_sign = s;
      }
    }
  }
  for (int x = 0; x < 8; ++x) {
    int last_sign = 0;
    for (int y = 0; y < 7; ++y) {
      float d = orig[(y + 1) * 8 + x] - orig[y * 8 + x];
      int s = (d > stroke_thr) ? 1 : ((d < -stroke_thr) ? -1 : 0);
      if (s != 0) {
        if (last_sign != 0 && s != last_sign) {
          ++stroke_lines;
          break;
        }
        last_sign = s;
      }
    }
  }
  if (stroke_lines > 0) return;

  const float avg_m = sum_m * (1.0f / 64.0f);
  float avg_q2_w = 0.0f;
  for (int z = 1; z < DCTSIZE2; ++z) {
    int k = kJPEGNaturalOrder[z];
    float qk = static_cast<float>(quantval[k]);
    avg_q2_w += (qk * qk) / weights[z];
  }
  avg_q2_w *= (1.0f / 63.0f);
  const float lam_bits = trellis_lambda * avg_q2_w * avg_m;
  // Normalize for 2nd-difference norm (Laplacian^2 is ~6x pixel^2), plus
  // explicit Gibbs darkening/brightening halo penalty when smooth gradient
  // pixels undershoot or overshoot their local smooth neighborhood beyond a
  // perceptual JND margin.
  const float ring_w = dering_strength * 0.25f;
  const float halo_w = dering_strength * 1.0f;
  const float ring_margin = is_luma ? 1.5f : 1.0f;
  const float halo_margin = is_luma ? 1.5f : 1.0f;

  auto eval_rec = [&](const float* rec, float* out_ring,
                      float* out_halo) -> float {
    float d_masked = 0.0f;
    float d_ring = 0.0f;
    float d_halo = 0.0f;
    for (int y = 0; y < 8; ++y) {
      for (int x = 0; x < 8; ++x) {
        int i = y * 8 + x;
        float v = is_luma ? Clamp(rec[i], 0.0f, 255.0f) : rec[i];
        float e = v - orig[i];
        d_masked += M[i] * e * e;
        if (is_smooth[i]) {
          if (v < loc_min[i] - halo_margin) {
            float u = (loc_min[i] - halo_margin) - v;
            d_halo += u * u;
          } else if (v > loc_max[i] + halo_margin) {
            float u = v - (loc_max[i] + halo_margin);
            d_halo += u * u;
          }
          if (x > 0 && x < 7) {
            float vl = is_luma ? Clamp(rec[i - 1], 0.0f, 255.0f) : rec[i - 1];
            float vr = is_luma ? Clamp(rec[i + 1], 0.0f, 255.0f) : rec[i + 1];
            float lh = std::abs(vl - 2.0f * v + vr);
            float ex = lh - abs_lh_orig[i] - ring_margin;
            if (ex > 0.0f) d_ring += ex * ex;
          }
          if (y > 0 && y < 7) {
            float vt = is_luma ? Clamp(rec[i - 8], 0.0f, 255.0f) : rec[i - 8];
            float vb = is_luma ? Clamp(rec[i + 8], 0.0f, 255.0f) : rec[i + 8];
            float lv = std::abs(vt - 2.0f * v + vb);
            float ex = lv - abs_lv_orig[i] - ring_margin;
            if (ex > 0.0f) d_ring += ex * ex;
          }
        }
      }
    }
    if (out_ring) *out_ring = d_ring;
    if (out_halo) *out_halo = d_halo;
    return d_masked + ring_w * d_ring + halo_w * d_halo;
  };

  auto recon_block = [&](const int16_t* cand, float* rec) {
    float cur_dct[DCTSIZE2];
    cur_dct[0] =
        128.0f + static_cast<float>(cand[0]) * (static_cast<float>(quantval[0]) * 0.125f);
    for (int z = 1; z < DCTSIZE2; ++z) {
      int k = kJPEGNaturalOrder[z];
      cur_dct[k] =
          static_cast<float>(cand[z]) * (static_cast<float>(quantval[k]) * 0.125f);
    }
    SeparableIdctFromNatural(cur_dct, rec);
  };

  auto eval_candidate = [&](const int16_t* cand, float* out_ring,
                            float* out_halo) -> float {
    HWY_ALIGN float rec[DCTSIZE2];
    recon_block(cand, rec);
    return eval_rec(rec, out_ring, out_halo) +
           lam_bits * ComputeAcBits(cand, prices);
  };

  float base_ring = 0.0f;
  float base_halo = 0.0f;
  float best_cost = eval_candidate(cblock, &base_ring, &base_halo);
  // Early exit if current block already has negligible ringing and halo.
  if (base_ring <= 4.0f && base_halo <= 4.0f) return;

  int16_t best_cand[DCTSIZE2];
  memcpy(best_cand, cblock, DCTSIZE2 * sizeof(int16_t));

  // Build up to 9 whole-block smoother candidates (high-lambda trellis,
  // spectral low-pass truncations, and a monotone bilinear max(u,v)<=1
  // candidate that preserves (1,1) while removing (0,2)/(2,0) troughs).
  int16_t cands[9][DCTSIZE2];
  int num_cands = 0;

  auto add_unique = [&](const int16_t* cand) {
    if (memcmp(cand, cblock, DCTSIZE2 * sizeof(int16_t)) == 0) return;
    for (int i = 0; i < num_cands; ++i) {
      if (memcmp(cand, cands[i], DCTSIZE2 * sizeof(int16_t)) == 0) return;
    }
    if (num_cands < 9) {
      memcpy(cands[num_cands++], cand, DCTSIZE2 * sizeof(int16_t));
    }
  };

  // Candidates 1-2: Gentle high-lambda trellis proposals (1.5x, 2.5x).
  for (float mult : {1.5f, 2.5f}) {
    int16_t tmp[DCTSIZE2];
    memcpy(tmp, raw_cblock, DCTSIZE2 * sizeof(int16_t));
    TrellisQuantizeBlock(tmp, qmc, prices, weights, trellis_lambda * mult,
                         dc_only_penalty);
    add_unique(tmp);
  }
  // Candidates 4-8: Spectral low-pass truncations of cblock.
  const bool allow_linear_plane =
      (smooth_count >= 50 && quantval[2] >= 14 && base_halo > 4.0f);
  const int min_uv = allow_linear_plane ? 1 : ((smooth_count >= 42) ? 2 : 3);
  for (int max_uv = 5; max_uv >= min_uv; --max_uv) {
    int16_t tmp[DCTSIZE2];
    memcpy(tmp, cblock, DCTSIZE2 * sizeof(int16_t));
    for (int z = 1; z < DCTSIZE2; ++z) {
      int k = kJPEGNaturalOrder[z];
      int uv = (k >> 3) + (k & 7);
      if (uv > max_uv) tmp[z] = 0;
    }
    add_unique(tmp);
  }
  // Candidate 9: Pure bilinear surface max(u, v) <= 1 (DC, (0,1), (1,0), (1,1)).
  // Keeps corner saddle (1,1) monotone per row/col while zeroing (0,2)/(2,0)
  // quadratic darkening/brightening troughs on tiny-corner blocks.
  if (smooth_count >= 48 && quantval[2] >= 12 && base_halo > 4.0f) {
    int16_t tmp[DCTSIZE2];
    memcpy(tmp, cblock, DCTSIZE2 * sizeof(int16_t));
    for (int z = 1; z < DCTSIZE2; ++z) {
      int k = kJPEGNaturalOrder[z];
      if ((k >> 3) > 1 || (k & 7) > 1) tmp[z] = 0;
    }
    add_unique(tmp);
  }

  for (int i = 0; i < num_cands; ++i) {
    float cost = eval_candidate(cands[i], nullptr, nullptr);
    if (cost < best_cost - 1e-2f) {
      best_cost = cost;
      memcpy(best_cand, cands[i], DCTSIZE2 * sizeof(int16_t));
    }
  }

  // Fast 1-pass shrink-only coordinate descent over nonzero AC harmonics
  // (u+v >= 2, zigzag z = 63..3) using precomputed DCT basis functions.
  // Independently attenuates single offending ringing harmonics (e.g. (0,2),
  // (2,0), (2,2), (1,2)) on half-split diagonal blocks without nuking the
  // entire frequency band, while keeping DC, linear slopes (0,1)/(1,0), and
  // fine high-quality (Q90+) harmonics untouched.
  if (quantval[2] >= 8) {
    const SpatialBasisTable& tbl = GetSpatialBasis();
    HWY_ALIGN float cur_rec[DCTSIZE2];
    HWY_ALIGN float try_rec[DCTSIZE2];
    recon_block(best_cand, cur_rec);
    float cur_dist = eval_rec(cur_rec, nullptr, nullptr);
    for (int z = DCTSIZE2 - 1; z >= 3; --z) {
      int16_t old_q = best_cand[z];
      if (old_q == 0) continue;
      int16_t new_q = (old_q > 0) ? (old_q - 1) : (old_q + 1);
      int k = kJPEGNaturalOrder[z];
      float step = static_cast<float>(quantval[k]) * 0.125f;
      float delta = static_cast<float>(new_q - old_q) * step;
      const float* b = tbl.basis[z];
      for (int i = 0; i < DCTSIZE2; ++i) {
        try_rec[i] = cur_rec[i] + delta * b[i];
      }
      int prev_nz = 0;
      for (int p = z - 1; p >= 1; --p) {
        if (best_cand[p] != 0) {
          prev_nz = p;
          break;
        }
      }
      int next_nz = 64;
      int next_size = 0;
      for (int n = z + 1; n < DCTSIZE2; ++n) {
        if (best_cand[n] != 0) {
          next_nz = n;
          next_size = SizeOfLevel(std::abs(static_cast<int>(best_cand[n])));
          break;
        }
      }
      float nd = eval_rec(try_rec, nullptr, nullptr);
      float dbits =
          DeltaAcBits(z, old_q, new_q, prev_nz, next_nz, next_size, prices);
      if (nd + lam_bits * dbits < cur_dist - 1e-2f) {
        best_cand[z] = new_q;
        memcpy(cur_rec, try_rec, DCTSIZE2 * sizeof(float));
        cur_dist = nd;
      }
    }
  }
  memcpy(cblock, best_cand, DCTSIZE2 * sizeof(int16_t));
}

// Spatial-domain masked & clipped coordinate-descent R-D refinement for
// sharp text / graphic / clipped-boundary blocks.
// Minimizes: sum_{i=0..63} W[i] * (clip(rec[i]) - orig[i])^2 + lambda_z * bits
// where lambda_z = trellis_lambda * (Q[k]^2 / weights[z]) * avg_w matches
// Parseval's exact scaling at every frequency, and flat background pixels next
// to sharp text strokes receive elevated weight W_bg so mosquito noise, chroma
// speckles, and salt-and-pepper are suppressed cleanly without blurring text.
HWY_NOINLINE void RefineTextBlockSpatial(const int16_t* raw_cblock,
                                         int16_t* cblock,
                                         const UINT16* quantval,
                                         const AcPrices& prices,
                                         const float* weights,
                                         float trellis_lambda,
                                         float text_score, bool is_luma,
                                         bool has_clip) {
  const SpatialBasisTable& tbl = GetSpatialBasis();
  const HWY_CAPPED(float, 8) df;
  const size_t N = Lanes(df);

  // Reconstruct original pixels (1/128 accuracy) and current quantized recon.
  float raw_dct[DCTSIZE2];
  float cur_dct[DCTSIZE2];
  raw_dct[0] = 128.0f + static_cast<float>(raw_cblock[0]) * (1.0f / 128.0f);
  cur_dct[0] =
      128.0f + static_cast<float>(cblock[0]) * (static_cast<float>(quantval[0]) * 0.125f);
  for (int z = 1; z < DCTSIZE2; ++z) {
    int k = kJPEGNaturalOrder[z];
    raw_dct[k] = static_cast<float>(raw_cblock[z]) * (1.0f / 128.0f);
    cur_dct[k] =
        static_cast<float>(cblock[z]) * (static_cast<float>(quantval[k]) * 0.125f);
  }
  HWY_ALIGN float orig[DCTSIZE2];
  HWY_ALIGN float rec[DCTSIZE2];
  SeparableIdctFromNatural(raw_dct, orig);
  SeparableIdctFromNatural(cur_dct, rec);

  if (is_luma) {
    const auto v0 = Zero(df);
    const auto v255 = Set(df, 255.0f);
    for (size_t i = 0; i < DCTSIZE2; i += N) {
      Store(Clamp(Load(df, orig + i), v0, v255), df, orig + i);
    }
  }

  // Build per-pixel spatial masking weights: flat background pixels in text
  // blocks get elevated weight W_bg so ringing on clean backgrounds is penalized
  // much more heavily than minor stroke softening.
  HWY_ALIGN float W[DCTSIZE2];
  const float eps = is_luma ? 2.5f : 2.0f;
  const float w_bg_max = is_luma ? 2.5f : 3.5f;
  const float w_bg = 1.0f + text_score * (w_bg_max - 1.0f);
  float sum_w = 0.0f;
  for (int y = 0; y < 8; ++y) {
    for (int x = 0; x < 8; ++x) {
      int i = y * 8 + x;
      float v = orig[i];
      bool flat = true;
      if (x > 0 && std::abs(orig[i - 1] - v) > eps) flat = false;
      if (flat && x < 7 && std::abs(orig[i + 1] - v) > eps) flat = false;
      if (flat && y > 0 && std::abs(orig[i - 8] - v) > eps) flat = false;
      if (flat && y < 7 && std::abs(orig[i + 8] - v) > eps) flat = false;
      float wi = flat ? w_bg : 1.0f;
      W[i] = wi;
      sum_w += wi;
    }
  }
  const float avg_w = sum_w * (1.0f / 64.0f);
  const bool use_clip = is_luma && (has_clip || text_score > 0.0f);

  // SIMD clipped distortion evaluator (8 AVX2 FMA iterations instead of 64 scalar).
  const auto v0 = Zero(df);
  const auto v255 = Set(df, 255.0f);
  auto eval_dist_clip = [&](const float* b, float delta) -> float {
    const auto vd = Set(df, delta);
    auto acc = Zero(df);
    for (size_t i = 0; i < DCTSIZE2; i += N) {
      auto rv = MulAdd(vd, Load(df, b + i), Load(df, rec + i));
      rv = Clamp(rv, v0, v255);
      auto e = Sub(rv, Load(df, orig + i));
      acc = MulAdd(Load(df, W + i), Mul(e, e), acc);
    }
    return GetLane(SumOfLanes(df, acc));
  };

  // For unclipped blocks, maintain w_err[i] = W[i] * (rec[i] - orig[i]) and
  // evaluate exact quadratic D(delta) = cur_dist + delta * (2*A + delta*B) in O(1).
  HWY_ALIGN float w_err[DCTSIZE2];
  float cur_dist = 0.0f;
  if (use_clip) {
    cur_dist = eval_dist_clip(tbl.basis[0], 0.0f);
  } else {
    auto acc = Zero(df);
    for (size_t i = 0; i < DCTSIZE2; i += N) {
      auto e = Sub(Load(df, rec + i), Load(df, orig + i));
      auto we = Mul(Load(df, W + i), e);
      Store(we, df, w_err + i);
      acc = MulAdd(we, e, acc);
    }
    cur_dist = GetLane(SumOfLanes(df, acc));
  }

  // Precompute ideal unquantized levels in zigzag order to skip irrelevant HF.
  float ideal_abs[DCTSIZE2];
  for (int z = 0; z < DCTSIZE2; ++z) {
    int k = kJPEGNaturalOrder[z];
    ideal_abs[z] = std::abs(static_cast<float>(raw_cblock[z])) /
                   (16.0f * static_cast<float>(quantval[k]));
  }

  const int max_iters = (text_score > 0.25f) ? 2 : 1;
  for (int iter = 0; iter < max_iters; ++iter) {
    bool changed = false;
    for (int z = 0; z < DCTSIZE2; ++z) {
      int16_t old_q = cblock[z];
      if (z > 20 && old_q == 0 && ideal_abs[z] < 0.35f) continue;

      int k = kJPEGNaturalOrder[z];
      const float qk = static_cast<float>(quantval[k]);
      const float step = qk * 0.125f;
      // Exact Parseval-matched spatial lambda for coefficient z.
      const float lam_z = trellis_lambda * (qk * qk / weights[z]) * avg_w;
      const float* b = tbl.basis[z];

      // Locate nearest nonzero neighbors once for O(1) exact bit deltas.
      int prev_nz = 0;
      int next_nz = 64;
      int next_size = 0;
      if (z > 0) {
        for (int p = z - 1; p >= 1; --p) {
          if (cblock[p] != 0) {
            prev_nz = p;
            break;
          }
        }
        for (int n = z + 1; n < DCTSIZE2; ++n) {
          if (cblock[n] != 0) {
            next_nz = n;
            next_size = SizeOfLevel(std::abs(static_cast<int>(cblock[n])));
            break;
          }
        }
      }

      // Precompute quadratic coefficients once per z for unclipped blocks.
      float quad_A = 0.0f;
      float quad_B = 0.0f;
      if (!use_clip) {
        auto accA = Zero(df);
        auto accB = Zero(df);
        for (size_t i = 0; i < DCTSIZE2; i += N) {
          auto vb = Load(df, b + i);
          accA = MulAdd(Load(df, w_err + i), vb, accA);
          accB = MulAdd(Load(df, W + i), Mul(vb, vb), accB);
        }
        quad_A = GetLane(SumOfLanes(df, accA));
        quad_B = GetLane(SumOfLanes(df, accB));
      }

      int16_t best_q = old_q;
      float best_gain = 0.0f;
      float best_dist = cur_dist;

      auto try_val = [&](int32_t new_q_i32) {
        if (new_q_i32 == old_q) return;
        if (new_q_i32 < -1023 || new_q_i32 > 1023) return;
        int16_t new_q = static_cast<int16_t>(new_q_i32);
        float delta = static_cast<float>(new_q - old_q) * step;
        float nd = use_clip ? eval_dist_clip(b, delta)
                            : (cur_dist + delta * (2.0f * quad_A + delta * quad_B));
        float dbits =
            (z == 0) ? 0.0f
                     : DeltaAcBits(z, old_q, new_q, prev_nz, next_nz, next_size,
                                   prices);
        float gain = (cur_dist - nd) - lam_z * dbits;
        if (gain > best_gain + 1e-3f) {
          best_gain = gain;
          best_q = new_q;
          best_dist = nd;
        }
      };

      try_val(old_q - 1);
      try_val(old_q + 1);
      if (z == 0 && has_clip) {
        try_val(old_q - 2);
        try_val(old_q + 2);
        try_val(old_q - 4);
        try_val(old_q + 4);
      } else if (z > 0 && std::abs(old_q) >= 2) {
        try_val(0);
      }

      if (best_q != old_q) {
        float delta = static_cast<float>(best_q - old_q) * step;
        const auto vd = Set(df, delta);
        if (use_clip) {
          for (size_t i = 0; i < DCTSIZE2; i += N) {
            Store(MulAdd(vd, Load(df, b + i), Load(df, rec + i)), df, rec + i);
          }
        } else {
          for (size_t i = 0; i < DCTSIZE2; i += N) {
            auto vb = Load(df, b + i);
            auto dr = Mul(vd, vb);
            Store(Add(Load(df, rec + i), dr), df, rec + i);
            Store(MulAdd(Load(df, W + i), dr, Load(df, w_err + i)), df, w_err + i);
          }
        }
        cblock[z] = best_q;
        cur_dist = best_dist;
        changed = true;
      }
    }
    if (!changed) break;
  }
}

// Causal inter-block seam-continuity R-D refinement for smooth gradient blocks.
// Uses exact algebraic quadratic D(delta) = D_cur + delta*(2*A + delta*B)
// with SIMD dot products instead of scanning all 64 pixels per candidate.
HWY_NOINLINE void RefineGradientSeamBlock(
    const float* orig, float* rec, int16_t* cblock, const UINT16* quantval,
    const AcPrices& prices, const float* weights, float trellis_lambda,
    bool has_left, const float* left_rec, const float* left_orig, bool has_top,
    const float* top_rec, const float* top_orig, float seam_weight) {
  float wL[8] = {};
  float wT[8] = {};
  float targetL[8] = {};
  float targetT[8] = {};
  int active_seam = 0;
  static constexpr float kMaxSeamJump = 14.0f;
  if (has_left) {
    for (int y = 0; y < 8; ++y) {
      float diff = orig[y * 8] - left_orig[y];
      if (std::abs(diff) <= kMaxSeamJump) {
        wL[y] = seam_weight;
        targetL[y] = (0.75f * left_rec[y] + 0.25f * left_orig[y]) + diff;
        ++active_seam;
      }
    }
  }
  if (has_top) {
    for (int x = 0; x < 8; ++x) {
      float diff = orig[x] - top_orig[x];
      if (std::abs(diff) <= kMaxSeamJump) {
        wT[x] = seam_weight;
        targetT[x] = (0.75f * top_rec[x] + 0.25f * top_orig[x]) + diff;
        ++active_seam;
      }
    }
  }
  if (active_seam < 3) return;

  // Only refine blocks with a visible cross-seam discontinuity.
  float seam_err2 = 0.0f;
  if (has_left) {
    for (int y = 0; y < 8; ++y) {
      if (wL[y] > 0.0f) {
        float e = rec[y * 8] - targetL[y];
        seam_err2 += e * e;
      }
    }
  }
  if (has_top) {
    for (int x = 0; x < 8; ++x) {
      if (wT[x] > 0.0f) {
        float e = rec[x] - targetT[x];
        seam_err2 += e * e;
      }
    }
  }
  if (seam_err2 < 0.50f * static_cast<float>(active_seam)) return;

  const HWY_CAPPED(float, 8) df;
  const size_t N = Lanes(df);

  auto vorig_sum = Zero(df);
  HWY_ALIGN float err[DCTSIZE2];
  auto vdist = Zero(df);
  for (size_t i = 0; i < DCTSIZE2; i += N) {
    auto vo = Load(df, orig + i);
    auto ve = Sub(Load(df, rec + i), vo);
    vorig_sum = Add(vorig_sum, vo);
    Store(ve, df, err + i);
    vdist = MulAdd(ve, ve, vdist);
  }
  const float orig_mean = GetLane(SumOfLanes(df, vorig_sum)) * (1.0f / 64.0f);
  const float ideal_dc =
      (orig_mean - 128.0f) * (8.0f / static_cast<float>(quantval[0]));

  const SpatialBasisTable& tbl = GetSpatialBasis();
  const float avg_w =
      1.0f + (static_cast<float>(active_seam) * seam_weight) * (1.0f / 64.0f);

  float cur_dist = GetLane(SumOfLanes(df, vdist));
  if (has_left) {
    for (int y = 0; y < 8; ++y) {
      if (wL[y] > 0.0f) {
        float e = rec[y * 8] - targetL[y];
        cur_dist += wL[y] * e * e;
      }
    }
  }
  if (has_top) {
    for (int x = 0; x < 8; ++x) {
      if (wT[x] > 0.0f) {
        float e = rec[x] - targetT[x];
        cur_dist += wT[x] * e * e;
      }
    }
  }

  for (int iter = 0; iter < 2; ++iter) {
    bool changed = false;
    for (int z = 0; z < 6; ++z) {
      int16_t old_q = cblock[z];
      int k = kJPEGNaturalOrder[z];
      const float qk = static_cast<float>(quantval[k]);
      const float step = qk * 0.125f;
      const float lam_z = trellis_lambda * (qk * qk / weights[z]) * avg_w;
      const float* b = tbl.basis[z];

      int prev_nz = 0;
      int next_nz = 64;
      int next_size = 0;
      if (z > 0) {
        for (int p = z - 1; p >= 1; --p) {
          if (cblock[p] != 0) {
            prev_nz = p;
            break;
          }
        }
        for (int n = z + 1; n < DCTSIZE2; ++n) {
          if (cblock[n] != 0) {
            next_nz = n;
            next_size = SizeOfLevel(std::abs(static_cast<int>(cblock[n])));
            break;
          }
        }
      }

      // Compute quadratic A, B once for coefficient z.
      auto accA = Zero(df);
      for (size_t i = 0; i < DCTSIZE2; i += N) {
        accA = MulAdd(Load(df, err + i), Load(df, b + i), accA);
      }
      float quad_A = GetLane(SumOfLanes(df, accA));
      float quad_B = tbl.basis_norm2[z];
      if (has_left) {
        for (int y = 0; y < 8; ++y) {
          if (wL[y] > 0.0f) {
            float by = b[y * 8];
            quad_A += wL[y] * (rec[y * 8] - targetL[y]) * by;
            quad_B += wL[y] * by * by;
          }
        }
      }
      if (has_top) {
        for (int x = 0; x < 8; ++x) {
          if (wT[x] > 0.0f) {
            float bx = b[x];
            quad_A += wT[x] * (rec[x] - targetT[x]) * bx;
            quad_B += wT[x] * bx * bx;
          }
        }
      }

      int16_t best_q = old_q;
      float best_gain = 0.0f;
      float best_dist = cur_dist;

      for (int delta_q : {-1, 1}) {
        int32_t new_q_i32 = static_cast<int32_t>(old_q) + delta_q;
        if (new_q_i32 < -1023 || new_q_i32 > 1023) continue;
        // Bound DC adjustment near the half-step rounding boundary to guarantee
        // zero macro-scale drift across smooth gradients.
        if (z == 0 && std::abs(static_cast<float>(new_q_i32) - ideal_dc) > 0.82f) {
          continue;
        }
        int16_t new_q = static_cast<int16_t>(new_q_i32);
        float delta = static_cast<float>(delta_q) * step;
        float nd = cur_dist + delta * (2.0f * quad_A + delta * quad_B);
        float dbits =
            (z == 0) ? 0.0f
                     : DeltaAcBits(z, old_q, new_q, prev_nz, next_nz, next_size,
                                   prices);
        float gain = (cur_dist - nd) - lam_z * dbits;
        if (gain > best_gain + 1e-3f) {
          best_gain = gain;
          best_q = new_q;
          best_dist = nd;
        }
      }

      if (best_q != old_q) {
        float delta = static_cast<float>(best_q - old_q) * step;
        const auto vd = Set(df, delta);
        for (size_t i = 0; i < DCTSIZE2; i += N) {
          auto db = Mul(vd, Load(df, b + i));
          Store(Add(Load(df, rec + i), db), df, rec + i);
          Store(Add(Load(df, err + i), db), df, err + i);
        }
        cblock[z] = best_q;
        cur_dist = best_dist;
        changed = true;
      }
    }
    if (!changed) break;
  }
}

void TrellisQuantizeCoeffsImpl(j_compress_ptr cinfo) {
  jpeg_comp_master* m = cinfo->master;
  InitQuantizer(cinfo, QuantPass::SEARCH_SECOND_PASS);
  const SpatialBasisTable& basis_tbl = GetSpatialBasis();
  const HWY_CAPPED(float, 8) df;
  const Rebind<int32_t, decltype(df)> di32;
  const Rebind<int16_t, decltype(df)> di16;
  const size_t N = Lanes(df);

  size_t total_all_blocks = 0;
  for (int c = 0; c < cinfo->num_components; ++c) {
    total_all_blocks +=
        static_cast<size_t>(cinfo->comp_info[c].height_in_blocks) *
        cinfo->comp_info[c].width_in_blocks;
  }
  const bool use_mt = (total_all_blocks >= 4096);
  ScopedThreadPool* pool_ptr =
      use_mt ? GetOrCreateEncodeThreadPool(cinfo, 12) : nullptr;
  const size_t num_threads = pool_ptr ? pool_ptr->NumThreads() : 1;
  auto run_parallel = [&](auto&& fn) {
    if (pool_ptr && num_threads > 1) {
      pool_ptr->Run(std::forward<decltype(fn)>(fn));
    } else {
      fn(0, 1);
    }
  };

  // Pass 1: Build real AC Huffman bit prices per AC Huffman table slot from
  // plain-rounded coefficients (heap-allocated to keep stack frame small).
  std::vector<uint32_t> ac_freq_buf(NUM_HUFF_TBLS * 257, 0);
  bool table_used[NUM_HUFF_TBLS] = {};
  for (int c = 0; c < cinfo->num_components; ++c) {
    const int tbl = std::max(
        0, std::min(cinfo->comp_info[c].ac_tbl_no, NUM_HUFF_TBLS - 1));
    table_used[tbl] = true;
  }
  if (num_threads == 1) {
    for (int c = 0; c < cinfo->num_components; ++c) {
      const jpeg_component_info* comp = &cinfo->comp_info[c];
      const int tbl = std::max(0, std::min(comp->ac_tbl_no, NUM_HUFF_TBLS - 1));
      const float* qmc = m->quant_mul[c];
      uint32_t* freq = &ac_freq_buf[tbl * 257];
      for (JDIMENSION by = 0; by < comp->height_in_blocks; ++by) {
        JBLOCKARRAY blocks = GetBlockRow(cinfo, c, by);
        for (JDIMENSION bx = 0; bx < comp->width_in_blocks; ++bx) {
          AccumulatePlainAcHistogram(&blocks[0][bx][0], qmc, freq);
        }
      }
    }
  } else {
    std::vector<uint32_t> tl_freq(num_threads * NUM_HUFF_TBLS * 257, 0);
    run_parallel([&](size_t tid, size_t nt) {
      uint32_t* my_buf = &tl_freq[tid * NUM_HUFF_TBLS * 257];
      for (int c = 0; c < cinfo->num_components; ++c) {
        const jpeg_component_info* comp = &cinfo->comp_info[c];
        const int tbl =
            std::max(0, std::min(comp->ac_tbl_no, NUM_HUFF_TBLS - 1));
        const float* qmc = m->quant_mul[c];
        uint32_t* freq = &my_buf[tbl * 257];
        const JDIMENSION h = comp->height_in_blocks;
        const JDIMENSION y0 =
            static_cast<JDIMENSION>((static_cast<uint64_t>(h) * tid) / nt);
        const JDIMENSION y1 = static_cast<JDIMENSION>(
            (static_cast<uint64_t>(h) * (tid + 1)) / nt);
        for (JDIMENSION by = y0; by < y1; ++by) {
          JBLOCKARRAY blocks = GetBlockRow(cinfo, c, by);
          for (JDIMENSION bx = 0; bx < comp->width_in_blocks; ++bx) {
            AccumulatePlainAcHistogram(&blocks[0][bx][0], qmc, freq);
          }
        }
      }
    });
    for (size_t tid = 0; tid < num_threads; ++tid) {
      const uint32_t* src = &tl_freq[tid * NUM_HUFF_TBLS * 257];
      for (size_t i = 0; i < NUM_HUFF_TBLS * 257; ++i) {
        ac_freq_buf[i] += src[i];
      }
    }
  }

  std::vector<AcPrices> prices(NUM_HUFF_TBLS);
  for (int t = 0; t < NUM_HUFF_TBLS; ++t) {
    if (table_used[t]) {
      prices[t].BuildFromFrequencies(&ac_freq_buf[t * 257]);
    }
  }

  const bool is_ycbcr = (cinfo->jpeg_color_space == JCS_YCbCr);
  const bool is_yuv420 =
      is_ycbcr && cinfo->num_components >= 3 &&
      cinfo->comp_info[0].h_samp_factor == 2 &&
      cinfo->comp_info[0].v_samp_factor == 2 &&
      cinfo->comp_info[1].h_samp_factor == 1 &&
      cinfo->comp_info[1].v_samp_factor == 1 &&
      cinfo->comp_info[2].h_samp_factor == 1 &&
      cinfo->comp_info[2].v_samp_factor == 1;

  const float distance = (m->distance >= 0.0f) ? m->distance : 1.0f;
  const float lambda_hq = is_yuv420 ? 0.026f : 0.045f;
  const float auto_lambda =
      lambda_hq / (1.0f + 0.20f * std::max(0.0f, distance - 1.2f));
  const float base_lambda =
      (m->trellis_lambda >= 0.0f) ? m->trellis_lambda : auto_lambda;
  const float aq_hi_cap =
      Clamp(1.50f - 0.10f * std::max(0.0f, distance - 1.5f), 1.25f, 1.50f);
  static constexpr float kDistortionPower = 0.25f;

  // Co-located smoothed luma region maps captured during c == 0 so chroma
  // components (even when 4:2:0 downsampled) know whether they lie inside a
  // flat subtle-noise background or next to flat line-art interiors.
  size_t luma_w_blk = 0;
  size_t luma_h_blk = 0;
  std::vector<float> luma_noise_flat;
  std::vector<float> luma_nbr_flat;

  // Pass 2: Run sparse-bitmask Viterbi trellis per block.
  for (int c = 0; c < cinfo->num_components; ++c) {
    const jpeg_component_info* comp = &cinfo->comp_info[c];
    const int tbl = std::max(0, std::min(comp->ac_tbl_no, NUM_HUFF_TBLS - 1));
    const JQUANT_TBL* qtable = cinfo->quant_tbl_ptrs[comp->quant_tbl_no];
    const float* qmc = m->quant_mul[c];
    const size_t h_factor = m->h_factor[c];
    const size_t v_factor = m->v_factor[c];
    const bool is_luma = (c == 0);
    const bool is_subsampled_chroma =
        (is_ycbcr && c > 0 && (h_factor > 1 || v_factor > 1));

    float channel_weight = 1.0f;
    if (is_subsampled_chroma) {
      channel_weight = 3.0f;
      if (m->wasserstein_quant && c == 2) {
        channel_weight = 3.5f;
      }
    }

    float mean_step = 0.0f;
    for (int k = 1; k < DCTSIZE2; ++k) {
      mean_step += static_cast<float>(qtable->quantval[k]);
    }
    mean_step /= 63.0f;

    // Dual spectral weight profiles:
    //  - weights_photo: retains sharp HF texture/energy on busy photo blocks.
    //  - weights_smooth: steeper HF rolloff for flat/noise and line-art blocks,
    //    normalized on LF (z=1..5) to preserve smooth gradients and clean contours.
    HWY_ALIGN float weights_photo[DCTSIZE2];
    HWY_ALIGN float weights_smooth[DCTSIZE2];
    weights_photo[0] = channel_weight;
    weights_smooth[0] = channel_weight;
    const float tile_t_photo = (is_luma || is_subsampled_chroma) ? 0.35f : 0.0f;
    const float tile_t_smooth =
        (is_luma || is_subsampled_chroma) ? 0.85f : 0.55f;
    static constexpr float kHfDecay = 0.50f;
    float base_w[DCTSIZE2];
    float tile_w[DCTSIZE2];
    float sum_w = 0.0f;
    float sum_tile = 0.0f;
    for (int z = 1; z < DCTSIZE2; ++z) {
      int k = kJPEGNaturalOrder[z];
      float step_ratio = Clamp(
          static_cast<float>(qtable->quantval[k]) / std::max(1.0f, mean_step),
          0.45f, 2.20f);
      float w = channel_weight * std::pow(step_ratio, 2.0f * kDistortionPower);
      if (m->wasserstein_quant && is_luma) {
        w *= (0.90f + 0.25f * kTransportW[k]);
      } else if (m->wasserstein_quant && !is_luma) {
        w *= (0.85f + 0.30f * kTransportW[k]);
      }
      base_w[z] = w;
      weights_photo[z] = w;
      tile_w[z] = kTile4Weights[k] * step_ratio * step_ratio;
      sum_w += w;
      sum_tile += tile_w[z];
    }
    if (sum_tile > 0.0f) {
      const float scale = sum_w / sum_tile;
      for (int z = 1; z < DCTSIZE2; ++z) {
        const float tw = tile_w[z] * scale;
        if (tile_t_photo > 0.0f) {
          weights_photo[z] = std::pow(base_w[z], 1.0f - tile_t_photo) *
                             std::pow(tw, tile_t_photo);
        }
        int k = kJPEGNaturalOrder[z];
        int uv = (k >> 3) + (k & 7);
        float decay =
            1.0f / (1.0f + kHfDecay * static_cast<float>(std::max(0, uv - 2)));
        weights_smooth[z] =
            std::pow(base_w[z], 1.0f - tile_t_smooth) *
            std::pow(tw, tile_t_smooth) * decay;
      }
      float lf_photo = 0.0f;
      float lf_smooth = 0.0f;
      for (int z = 1; z <= 2; ++z) {
        lf_photo += weights_photo[z];
        lf_smooth += weights_smooth[z];
      }
      if (lf_smooth > 0.0f) {
        const float lf_norm = lf_photo / lf_smooth;
        for (int z = 1; z < DCTSIZE2; ++z) {
          weights_smooth[z] *= lf_norm;
        }
      }
    } else {
      memcpy(weights_smooth + 1, weights_photo + 1,
             (DCTSIZE2 - 1) * sizeof(float));
    }

    const bool use_aq = m->use_adaptive_quantization;
    const bool sharpyuv_luma = (m->use_sharpyuv && is_yuv420 && is_luma);

    // Pre-pass: SIMD continuous content classifier (textured / flat-noise /
    // smooth-gradient / edge) with 2D spatial smoothing and content-filtered
    // median normalization.
    struct BlockRegionFeat {
      float raw_mask;
      float flat_lowvar;
      float noise_flat;
      float smooth_grad;
    };
    const size_t w_blk_c = comp->width_in_blocks;
    const size_t h_blk_c = comp->height_in_blocks;
    const size_t num_blocks = h_blk_c * w_blk_c;
    std::vector<float> block_ac_energy;
    std::vector<float> block_hf_ratio;
    std::vector<float> block_maskability;
    std::vector<BlockRegionFeat> block_feat;
    std::vector<uint8_t> block_is_smooth(num_blocks, 0);
    float median_mask = 1.0f;
    if (use_aq && num_blocks > 0) {
      block_ac_energy.resize(num_blocks);
      block_hf_ratio.resize(num_blocks);
      block_maskability.resize(num_blocks);
      block_feat.resize(num_blocks);
      std::vector<float> content_masks;
      content_masks.reserve(num_blocks);
      static constexpr float kInvQ4Scale = 1.0f / 128.0f;

      run_parallel([&](size_t tid, size_t nt) {
        const auto v_inv_q4 = Set(df, kInvQ4Scale);
        const JDIMENSION y0 = static_cast<JDIMENSION>(
            (static_cast<uint64_t>(h_blk_c) * tid) / nt);
        const JDIMENSION y1 = static_cast<JDIMENSION>(
            (static_cast<uint64_t>(h_blk_c) * (tid + 1)) / nt);
        for (JDIMENSION by = y0; by < y1; ++by) {
          JBLOCKARRAY blocks = GetBlockRow(cinfo, c, by);
          const float* qf = m->quant_field.Row(by * v_factor);
          for (JDIMENSION bx = 0; bx < comp->width_in_blocks; ++bx) {
            const int16_t* cblock = &blocks[0][bx][0];
            auto v_ac = Zero(df);
            auto v_hf = Zero(df);
            auto v_diag = Zero(df);
            auto v_peak = Zero(df);
            for (size_t z = 0; z < DCTSIZE2; z += N) {
              const auto v =
                  Mul(ConvertTo(df, PromoteTo(di32, LoadU(di16, cblock + z))),
                      v_inv_q4);
              const auto e = Mul(v, v);
              const auto e_ac = Mul(e, Load(df, basis_tbl.ac_mask + z));
              v_ac = Add(v_ac, e_ac);
              v_hf = MulAdd(e, Load(df, basis_tbl.hf_mask + z), v_hf);
              v_diag = MulAdd(e, Load(df, basis_tbl.diag_mask + z), v_diag);
              v_peak = Max(v_peak, e_ac);
            }
            const float ac_energy = GetLane(SumOfLanes(df, v_ac));
            const float hf_energy = GetLane(SumOfLanes(df, v_hf));
            const float diag_energy = GetLane(SumOfLanes(df, v_diag));
            const float peak_energy = GetLane(MaxOfLanes(df, v_peak));

            const float inv_ac = 1.0f / (ac_energy + 1e-6f);
            const float hf_ratio = hf_energy * inv_ac;
            const float spread =
                1.0f - Clamp((peak_energy * inv_ac) * 3.0f, 0.0f, 1.0f);
            const float isotropy = Clamp((diag_energy * inv_ac) * 2.5f, 0.0f, 1.0f);
            const float maskability = spread * (0.4f + 0.6f * isotropy);
            const float raw_mask = qf[bx * h_factor] * maskability;

            const float raw_flat_lowvar =
                1.0f - Smoothstep(2.0f, 12.0f, ac_energy);
            const float raw_noise_flat =
                raw_flat_lowvar * Smoothstep(0.25f, 0.55f, hf_ratio) *
                Smoothstep(0.25f, 0.70f, ac_energy);
            const float raw_smooth_grad =
                (1.0f - Smoothstep(0.8f, 3.0f, hf_energy)) *
                (1.0f - Smoothstep(40.0f, 150.0f, ac_energy)) *
                (1.0f - raw_noise_flat) *
                (1.0f - Smoothstep(0.30f, 0.60f, hf_ratio));

            const size_t bidx = static_cast<size_t>(by) * w_blk_c + bx;
            block_ac_energy[bidx] = ac_energy;
            block_hf_ratio[bidx] = hf_ratio;
            block_maskability[bidx] = maskability;
            block_feat[bidx] = {raw_mask, raw_flat_lowvar, raw_noise_flat,
                                raw_smooth_grad};
            if (raw_smooth_grad > 0.45f && raw_noise_flat < 0.35f) {
              block_is_smooth[bidx] = 1;
            }
          }
        }
      });
      if (w_blk_c >= 2 && h_blk_c >= 2) {
        std::vector<BlockRegionFeat> smoothed(num_blocks);
        run_parallel([&](size_t tid, size_t nt) {
          const size_t y0 = (h_blk_c * tid) / nt;
          const size_t y1 = (h_blk_c * (tid + 1)) / nt;
          for (size_t by = y0; by < y1; ++by) {
            size_t y_up = (by > 0) ? (by - 1) : 0;
            size_t y_dn = (by + 1 < h_blk_c) ? (by + 1) : (h_blk_c - 1);
            const BlockRegionFeat* r_c = &block_feat[by * w_blk_c];
            const BlockRegionFeat* r_u = &block_feat[y_up * w_blk_c];
            const BlockRegionFeat* r_d = &block_feat[y_dn * w_blk_c];
            BlockRegionFeat* r_o = &smoothed[by * w_blk_c];
            for (size_t bx = 0; bx < w_blk_c; ++bx) {
              size_t x_l = (bx > 0) ? (bx - 1) : 0;
              size_t x_r = (bx + 1 < w_blk_c) ? (bx + 1) : (w_blk_c - 1);
              r_o[bx].raw_mask =
                  0.50f * r_c[bx].raw_mask +
                  0.125f * (r_c[x_l].raw_mask + r_c[x_r].raw_mask +
                            r_u[bx].raw_mask + r_d[bx].raw_mask);
              r_o[bx].flat_lowvar =
                  0.50f * r_c[bx].flat_lowvar +
                  0.125f * (r_c[x_l].flat_lowvar + r_c[x_r].flat_lowvar +
                            r_u[bx].flat_lowvar + r_d[bx].flat_lowvar);
              r_o[bx].noise_flat =
                  0.50f * r_c[bx].noise_flat +
                  0.125f * (r_c[x_l].noise_flat + r_c[x_r].noise_flat +
                            r_u[bx].noise_flat + r_d[bx].noise_flat);
              r_o[bx].smooth_grad =
                  0.50f * r_c[bx].smooth_grad +
                  0.125f * (r_c[x_l].smooth_grad + r_c[x_r].smooth_grad +
                            r_u[bx].smooth_grad + r_d[bx].smooth_grad);
            }
          }
        });
        block_feat.swap(smoothed);
      }
      if (is_luma) {
        luma_w_blk = w_blk_c;
        luma_h_blk = h_blk_c;
        luma_noise_flat.resize(num_blocks);
        luma_nbr_flat.resize(num_blocks);
        for (size_t bidx = 0; bidx < num_blocks; ++bidx) {
          luma_noise_flat[bidx] = block_feat[bidx].noise_flat;
          luma_nbr_flat[bidx] = block_feat[bidx].flat_lowvar;
        }
      }
      for (size_t bidx = 0; bidx < num_blocks; ++bidx) {
        const float ac_e = block_ac_energy[bidx];
        if (ac_e >= 6.0f || (ac_e >= 1.5f && block_hf_ratio[bidx] < 0.35f)) {
          content_masks.push_back(block_feat[bidx].raw_mask);
        }
      }
      if (content_masks.size() * 100 < num_blocks) {
        content_masks.clear();
        for (size_t bidx = 0; bidx < num_blocks; ++bidx) {
          if (block_ac_energy[bidx] >= 1.0f) {
            content_masks.push_back(block_feat[bidx].raw_mask);
          }
        }
      }
      if (!content_masks.empty()) {
        size_t mid = content_masks.size() / 2;
        std::nth_element(content_masks.begin(), content_masks.begin() + mid,
                         content_masks.end());
        median_mask = std::max(content_masks[mid], 0.10f);
      }
    }

    auto process_block = [&](JDIMENSION by, JDIMENSION bx, int16_t* cblock,
                             bool allow_seam, float prev_col_rec_right[8],
                             float prev_col_orig_right[8],
                             bool& prev_col_valid,
                             const float* prev_row_rec_bot_bx,
                             const float* prev_row_orig_bot_bx,
                             uint8_t prev_row_valid_bx,
                             float* cur_row_rec_bot_bx,
                             float* cur_row_orig_bot_bx,
                             uint8_t* cur_row_valid_bx) {
      const size_t bidx = static_cast<size_t>(by) * w_blk_c + bx;

      float text_score = 0.0f;
      bool has_clip = false;
      bool has_smooth_edge = false;
      if (m->text_block_map[c] != nullptr) {
        uint8_t flags = m->text_block_map[c][bidx];
        has_clip = ((flags & 0x80) != 0);
        has_smooth_edge = ((flags & 0x40) != 0);
        text_score = static_cast<float>(flags & 0x3F) * (1.0f / 63.0f);
      }
      if (!is_luma && m->text_block_map[0] != nullptr) {
        const jpeg_component_info* ycomp = &cinfo->comp_info[0];
        uint8_t max_yts = 0;
        for (size_t dy = 0; dy < v_factor; ++dy) {
          size_t yby =
              std::min<size_t>(by * v_factor + dy, ycomp->height_in_blocks - 1);
          for (size_t dx = 0; dx < h_factor; ++dx) {
            size_t ybx = std::min<size_t>(bx * h_factor + dx,
                                          ycomp->width_in_blocks - 1);
            uint8_t yflags =
                m->text_block_map[0][yby * ycomp->width_in_blocks + ybx];
            if ((yflags & 0x40) != 0) has_smooth_edge = true;
            uint8_t yts = yflags & 0x3F;
            if (yts > max_yts) max_yts = yts;
          }
        }
        text_score = std::max(text_score,
                              static_cast<float>(max_yts) * (1.0f / 63.0f));
      }

      float eff_noise_flat = 0.0f;
      float eff_nbr_flat = 0.0f;
      if (use_aq && !block_ac_energy.empty()) {
        eff_noise_flat = block_feat[bidx].noise_flat;
        eff_nbr_flat = block_feat[bidx].flat_lowvar;
        if (!is_luma && !luma_noise_flat.empty() && luma_w_blk > 0 &&
            luma_h_blk > 0) {
          float y_nf_sum = 0.0f;
          float y_nb_sum = 0.0f;
          int y_cnt = 0;
          for (size_t dy = 0; dy < v_factor; ++dy) {
            size_t yby = std::min<size_t>(by * v_factor + dy, luma_h_blk - 1);
            for (size_t dx = 0; dx < h_factor; ++dx) {
              size_t ybx = std::min<size_t>(bx * h_factor + dx, luma_w_blk - 1);
              size_t ybidx = yby * luma_w_blk + ybx;
              y_nf_sum += luma_noise_flat[ybidx];
              y_nb_sum += luma_nbr_flat[ybidx];
              ++y_cnt;
            }
          }
          const float inv_y = 1.0f / static_cast<float>(y_cnt);
          eff_noise_flat = std::max(eff_noise_flat, y_nf_sum * inv_y);
          eff_nbr_flat = std::max(eff_nbr_flat, y_nb_sum * inv_y);
        }
      }

      const bool is_smooth_grad =
          (!block_is_smooth.empty() && block_is_smooth[bidx] != 0 &&
           text_score <= 0.05f);
      const bool do_spatial_refine =
          m->spatial_refine && (text_score > 0.05f || (is_luma && has_clip));
      bool has_smooth_nbr = is_smooth_grad || (eff_nbr_flat > 0.35f);
      if (!has_smooth_nbr && !block_is_smooth.empty()) {
        if ((bx > 0 && block_is_smooth[bidx - 1]) ||
            (bx + 1 < w_blk_c && block_is_smooth[bidx + 1]) ||
            (by > 0 && block_is_smooth[bidx - w_blk_c]) ||
            (by + 1 < h_blk_c && block_is_smooth[bidx + w_blk_c])) {
          has_smooth_nbr = true;
        }
      }
      const bool do_dering_refine =
          m->spatial_refine && !do_spatial_refine && has_smooth_edge &&
          has_smooth_nbr;
      const bool do_seam_refine = allow_seam && m->spatial_refine && !is_luma &&
                                  !do_spatial_refine && !do_dering_refine &&
                                  is_smooth_grad;
      int16_t raw_cblock[DCTSIZE2];
      if (do_spatial_refine || do_dering_refine || do_seam_refine) {
        memcpy(raw_cblock, cblock, DCTSIZE2 * sizeof(int16_t));
      }

      float w_flat = 0.0f;
      float w_grad = 0.0f;
      float w_edge = 0.0f;
      float w_texture = 1.0f;
      float lambda_scale = 1.0f;
      if (use_aq && !block_ac_energy.empty()) {
        const float ac_e = block_ac_energy[bidx];
        const float hf_e = ac_e * block_hf_ratio[bidx];
        const BlockRegionFeat& feat = block_feat[bidx];

        w_flat = Clamp(
            eff_noise_flat * (1.0f - Smoothstep(4.0f, 18.0f, ac_e)),
            0.0f, 1.0f);
        w_grad = Clamp(
            feat.smooth_grad * (1.0f - w_flat) *
                (1.0f - Smoothstep(2.0f, 6.0f, hf_e)) *
                (1.0f - Smoothstep(0.25f, 0.50f, block_hf_ratio[bidx])),
            0.0f, 1.0f);
        w_edge =
            Smoothstep(6.0f, 20.0f, ac_e) *
            Smoothstep(0.40f, 0.70f, eff_nbr_flat) *
            Clamp((1.0f - block_maskability[bidx]) * 1.10f +
                      (has_smooth_edge ? 0.35f : 0.0f) + text_score * 0.50f,
                  0.0f, 1.0f);
        const float w_non_tex = w_flat + w_grad + w_edge;
        if (w_non_tex > 1.0f) {
          const float inv_w = 1.0f / w_non_tex;
          w_flat *= inv_w;
          w_grad *= inv_w;
          w_edge *= inv_w;
          w_texture = 0.0f;
        } else {
          w_texture = 1.0f - w_non_tex;
        }

        const float norm_mask = feat.raw_mask / median_mask;
        float ls_tex = Clamp(0.65f + 0.35f * norm_mask, 0.45f, aq_hi_cap);
        if (is_luma && has_clip) {
          ls_tex = std::min(ls_tex, 1.0f);
        }
        const float ls_grad = 0.45f;
        const float ls_flat =
            is_yuv420 ? (is_luma ? 1.75f : 2.60f) : (is_luma ? 1.35f : 1.70f);
        const float ls_edge = is_luma ? 1.00f : 1.05f;
        lambda_scale *=
            (w_texture * ls_tex + w_grad * ls_grad + w_flat * ls_flat +
             w_edge * ls_edge) /
            (w_texture + w_grad + w_flat + w_edge + 1e-6f);
      }
      if (sharpyuv_luma) {
        lambda_scale *= 0.88f;
      }
      if (is_luma) {
        float block_y =
            128.0f + static_cast<float>(cblock[0]) * (1.0f / 128.0f);
        if (block_y < 64.0f) {
          float shadow_t = Clamp((64.0f - block_y) / 64.0f, 0.0f, 1.0f);
          lambda_scale *= (1.0f - 0.45f * shadow_t);
        } else if (block_y > 128.0f && !has_clip) {
          float bright_mul = std::min(1.35f, std::pow(block_y / 128.0f, 0.35f));
          lambda_scale *= 1.0f + (1.0f - text_score) * (bright_mul - 1.0f);
        }
      }
      if (text_score > 0.0f) {
        float target_ls = is_luma ? 0.85f : 0.95f;
        if (lambda_scale > target_ls) {
          lambda_scale += text_score * (target_ls - lambda_scale);
        }
      }

      float dc_only_penalty = 0.0f;
      if (m->wasserstein_quant && is_luma && !block_ac_energy.empty() &&
          w_blk_c >= 2 && h_blk_c >= 2) {
        size_t y_up = (by > 0) ? (by - 1) : 0;
        size_t y_dn = (by + 1 < h_blk_c) ? (by + 1) : (h_blk_c - 1);
        size_t x_l = (bx > 0) ? (bx - 1) : 0;
        size_t x_r = (bx + 1 < w_blk_c) ? (bx + 1) : (w_blk_c - 1);
        float nbr_e = 0.25f * (block_ac_energy[by * w_blk_c + x_l] +
                               block_ac_energy[by * w_blk_c + x_r] +
                               block_ac_energy[y_up * w_blk_c + bx] +
                               block_ac_energy[y_dn * w_blk_c + bx]);
        if (nbr_e > 4.0f) {
          dc_only_penalty =
              0.5f * Clamp((nbr_e - 4.0f) / 20.0f, 0.0f, 1.0f) *
              (1.0f - w_flat);
        }
      }

      HWY_ALIGN float weights_blk[DCTSIZE2];
      const float smooth_spec_t =
          Clamp(w_flat + 0.20f * w_edge, 0.0f, 1.0f);
      const float* weights = weights_photo;
      if (smooth_spec_t > 1e-3f) {
        const auto v_t = Set(df, smooth_spec_t);
        for (size_t z = 0; z < DCTSIZE2; z += N) {
          const auto wp = Load(df, weights_photo + z);
          const auto ws = Load(df, weights_smooth + z);
          Store(MulAdd(v_t, Sub(ws, wp), wp), df, weights_blk + z);
        }
        weights = weights_blk;
      }

      TrellisQuantizeBlock(cblock, qmc, prices[tbl], weights,
                           base_lambda * lambda_scale, dc_only_penalty);

      if (do_spatial_refine) {
        RefineTextBlockSpatial(raw_cblock, cblock, qtable->quantval,
                               prices[tbl], weights,
                               base_lambda * lambda_scale, text_score, is_luma,
                               has_clip);
      }
      if (do_dering_refine) {
        const float auto_dering =
            Clamp(0.15f + 0.08f * std::max(0.0f, distance - 1.5f), 0.15f,
                  0.55f);
        RefineGradientEdgeRinging(raw_cblock, cblock, qmc, qtable->quantval,
                                  prices[tbl], weights,
                                  base_lambda * lambda_scale, dc_only_penalty,
                                  auto_dering, is_luma);
      }
      if (!allow_seam) {
        return;
      }
      if (do_spatial_refine || do_dering_refine) {
        prev_col_valid = false;
      } else if (do_seam_refine) {
        const float raw_dc =
            128.0f + static_cast<float>(raw_cblock[0]) * (1.0f / 128.0f);
        const float cur_dc =
            128.0f + static_cast<float>(cblock[0]) *
                         (static_cast<float>(qtable->quantval[0]) * 0.125f);
        const bool raw_dc_only =
            (!block_ac_energy.empty() && block_ac_energy[bidx] == 0.0f);
        const bool cur_dc_only = AllAcZeroSIMD(cblock);
        const bool has_left = (bx > 0 && prev_col_valid);
        const bool has_top = (by > 0 && prev_row_valid_bx != 0);

        bool skip_seam = false;
        if (raw_dc_only && cur_dc_only) {
          if (!has_left && !has_top) {
            skip_seam = true;
          } else {
            static constexpr float kMaxSeamJump = 14.0f;
            int active_seam = 0;
            float seam_err2 = 0.0f;
            if (has_left) {
              for (int y = 0; y < 8; ++y) {
                float diff = raw_dc - prev_col_orig_right[y];
                if (std::abs(diff) <= kMaxSeamJump) {
                  float tgt = (0.75f * prev_col_rec_right[y] +
                               0.25f * prev_col_orig_right[y]) +
                              diff;
                  float e = cur_dc - tgt;
                  seam_err2 += e * e;
                  ++active_seam;
                }
              }
            }
            if (has_top) {
              for (int x = 0; x < 8; ++x) {
                float diff = raw_dc - prev_row_orig_bot_bx[x];
                if (std::abs(diff) <= kMaxSeamJump) {
                  float tgt = (0.75f * prev_row_rec_bot_bx[x] +
                               0.25f * prev_row_orig_bot_bx[x]) +
                              diff;
                  float e = cur_dc - tgt;
                  seam_err2 += e * e;
                  ++active_seam;
                }
              }
            }
            if (active_seam < 3 ||
                seam_err2 < 0.50f * static_cast<float>(active_seam)) {
              skip_seam = true;
            }
          }
        }

        if (skip_seam) {
          const auto vrec = Set(df, cur_dc);
          const auto vorig = Set(df, raw_dc);
          for (size_t i = 0; i < 8; i += N) {
            StoreU(vrec, df, prev_col_rec_right + i);
            StoreU(vorig, df, prev_col_orig_right + i);
            StoreU(vrec, df, cur_row_rec_bot_bx + i);
            StoreU(vorig, df, cur_row_orig_bot_bx + i);
          }
        } else {
          HWY_ALIGN float orig_px[DCTSIZE2];
          HWY_ALIGN float rec_px[DCTSIZE2];
          if (raw_dc_only) {
            const auto vdc = Set(df, raw_dc);
            for (size_t i = 0; i < DCTSIZE2; i += N) {
              Store(vdc, df, orig_px + i);
            }
          } else {
            float raw_dct[DCTSIZE2];
            raw_dct[0] = raw_dc;
            for (int z = 1; z < DCTSIZE2; ++z) {
              raw_dct[kJPEGNaturalOrder[z]] =
                  static_cast<float>(raw_cblock[z]) * (1.0f / 128.0f);
            }
            SeparableIdctFromNatural(raw_dct, orig_px);
          }
          if (cur_dc_only) {
            const auto vdc = Set(df, cur_dc);
            for (size_t i = 0; i < DCTSIZE2; i += N) {
              Store(vdc, df, rec_px + i);
            }
          } else {
            float cur_dct[DCTSIZE2];
            cur_dct[0] = cur_dc;
            for (int z = 1; z < DCTSIZE2; ++z) {
              int k = kJPEGNaturalOrder[z];
              cur_dct[k] = static_cast<float>(cblock[z]) *
                           (static_cast<float>(qtable->quantval[k]) * 0.125f);
            }
            SeparableIdctFromNatural(cur_dct, rec_px);
          }

          if (has_left || has_top) {
            RefineGradientSeamBlock(
                orig_px, rec_px, cblock, qtable->quantval, prices[tbl], weights,
                base_lambda * lambda_scale, has_left, prev_col_rec_right,
                prev_col_orig_right, has_top, prev_row_rec_bot_bx,
                prev_row_orig_bot_bx,
                /*seam_weight=*/3.5f);
          }
          for (int y = 0; y < 8; ++y) {
            prev_col_rec_right[y] = rec_px[y * 8 + 7];
            prev_col_orig_right[y] = orig_px[y * 8 + 7];
          }
          for (int x = 0; x < 8; ++x) {
            cur_row_rec_bot_bx[x] = rec_px[7 * 8 + x];
            cur_row_orig_bot_bx[x] = orig_px[7 * 8 + x];
          }
        }
        prev_col_valid = true;
        *cur_row_valid_bx = 1;
      } else {
        prev_col_valid = false;
      }
    };

    const bool needs_causal_seam = (m->spatial_refine && !is_luma);
    if (!needs_causal_seam) {
      // Embarrassingly parallel across rows with dynamic chunking for load
      // balancing across sparse/dense regions (bit-identical).
      std::atomic<JDIMENSION> next_row(0);
      run_parallel([&](size_t /*tid*/, size_t /*nt*/) {
        static constexpr JDIMENSION kChunk = 8;
        float dummy_col_r[8] = {};
        float dummy_col_o[8] = {};
        bool dummy_valid = false;
        for (;;) {
          JDIMENSION y0 = next_row.fetch_add(kChunk, std::memory_order_relaxed);
          if (y0 >= comp->height_in_blocks) break;
          JDIMENSION y1 = std::min<JDIMENSION>(y0 + kChunk,
                                               comp->height_in_blocks);
          for (JDIMENSION by = y0; by < y1; ++by) {
            JBLOCKARRAY blocks = GetBlockRow(cinfo, c, by);
            for (JDIMENSION bx = 0; bx < comp->width_in_blocks; ++bx) {
              process_block(by, bx, &blocks[0][bx][0], /*allow_seam=*/false,
                            dummy_col_r, dummy_col_o, dummy_valid, nullptr,
                            nullptr, 0, nullptr, nullptr, nullptr);
            }
          }
        }
      });
    } else if (num_threads == 1 || h_blk_c < 8 || w_blk_c < 64) {
      // Sequential 1-row causal seam scan.
      std::vector<float> prev_row_rec_bot(w_blk_c * 8, 0.0f);
      std::vector<float> prev_row_orig_bot(w_blk_c * 8, 0.0f);
      std::vector<uint8_t> prev_row_valid(w_blk_c, 0);
      std::vector<float> cur_row_rec_bot(w_blk_c * 8, 0.0f);
      std::vector<float> cur_row_orig_bot(w_blk_c * 8, 0.0f);
      std::vector<uint8_t> cur_row_valid(w_blk_c, 0);
      for (JDIMENSION by = 0; by < comp->height_in_blocks; ++by) {
        JBLOCKARRAY blocks = GetBlockRow(cinfo, c, by);
        float prev_col_rec_right[8] = {};
        float prev_col_orig_right[8] = {};
        bool prev_col_valid = false;
        std::fill(cur_row_valid.begin(), cur_row_valid.end(), 0);
        for (JDIMENSION bx = 0; bx < comp->width_in_blocks; ++bx) {
          process_block(by, bx, &blocks[0][bx][0], /*allow_seam=*/true,
                        prev_col_rec_right, prev_col_orig_right, prev_col_valid,
                        &prev_row_rec_bot[bx * 8], &prev_row_orig_bot[bx * 8],
                        prev_row_valid[bx], &cur_row_rec_bot[bx * 8],
                        &cur_row_orig_bot[bx * 8], &cur_row_valid[bx]);
        }
        prev_row_rec_bot.swap(cur_row_rec_bot);
        prev_row_orig_bot.swap(cur_row_orig_bot);
        prev_row_valid.swap(cur_row_valid);
      }
    } else {
      // Bit-identical 2D tiled wavefront for causal left+top seam refinement.
      static constexpr size_t kStripW = 32;
      const size_t bands = std::min<size_t>(num_threads, h_blk_c / 4);
      const size_t num_strips = (w_blk_c + kStripW - 1) / kStripW;
      std::vector<float> inter_rec_bot((bands - 1) * w_blk_c * 8, 0.0f);
      std::vector<float> inter_orig_bot((bands - 1) * w_blk_c * 8, 0.0f);
      std::vector<uint8_t> inter_valid((bands - 1) * w_blk_c, 0);
      std::unique_ptr<std::atomic<size_t>[]> band_strip_done(
          new std::atomic<size_t>[bands]);
      for (size_t b = 0; b < bands; ++b) {
        band_strip_done[b].store(0, std::memory_order_relaxed);
      }

      run_parallel([&](size_t tid, size_t /*nt*/) {
        if (tid >= bands) return;
        const size_t b = tid;
        const JDIMENSION y0 =
            static_cast<JDIMENSION>((static_cast<uint64_t>(h_blk_c) * b) /
                                    bands);
        const JDIMENSION y1 = static_cast<JDIMENSION>(
            (static_cast<uint64_t>(h_blk_c) * (b + 1)) / bands);
        const size_t band_h = y1 - y0;

        std::vector<float> strip_right_rec(band_h * 8, 0.0f);
        std::vector<float> strip_right_orig(band_h * 8, 0.0f);
        std::vector<uint8_t> strip_right_valid(band_h, 0);
        std::vector<float> prev_row_rec(kStripW * 8, 0.0f);
        std::vector<float> prev_row_orig(kStripW * 8, 0.0f);
        std::vector<uint8_t> prev_row_valid(kStripW, 0);
        std::vector<float> cur_row_rec(kStripW * 8, 0.0f);
        std::vector<float> cur_row_orig(kStripW * 8, 0.0f);
        std::vector<uint8_t> cur_row_valid(kStripW, 0);

        for (size_t s = 0; s < num_strips; ++s) {
          const JDIMENSION x0 = static_cast<JDIMENSION>(s * kStripW);
          const JDIMENSION x1 = static_cast<JDIMENSION>(
              std::min<size_t>(x0 + kStripW, w_blk_c));
          const size_t sw = x1 - x0;

          if (b > 0) {
            int spins = 0;
            while (band_strip_done[b - 1].load(std::memory_order_acquire) <=
                   s) {
              if (++spins > 64) {
                std::this_thread::yield();
                spins = 0;
              }
            }
            const size_t base = (b - 1) * w_blk_c + x0;
            memcpy(prev_row_rec.data(), &inter_rec_bot[base * 8],
                   sw * 8 * sizeof(float));
            memcpy(prev_row_orig.data(), &inter_orig_bot[base * 8],
                   sw * 8 * sizeof(float));
            memcpy(prev_row_valid.data(), &inter_valid[base],
                   sw * sizeof(uint8_t));
          } else {
            memset(prev_row_valid.data(), 0, sw * sizeof(uint8_t));
          }

          for (JDIMENSION by = y0; by < y1; ++by) {
            const size_t ry = by - y0;
            float prev_col_rec_right[8] = {};
            float prev_col_orig_right[8] = {};
            bool prev_col_valid = (s > 0 && strip_right_valid[ry] != 0);
            if (prev_col_valid) {
              memcpy(prev_col_rec_right, &strip_right_rec[ry * 8],
                     8 * sizeof(float));
              memcpy(prev_col_orig_right, &strip_right_orig[ry * 8],
                     8 * sizeof(float));
            }
            memset(cur_row_valid.data(), 0, sw * sizeof(uint8_t));
            JBLOCKARRAY blocks = GetBlockRow(cinfo, c, by);
            for (JDIMENSION bx = x0; bx < x1; ++bx) {
              const size_t sx = bx - x0;
              process_block(by, bx, &blocks[0][bx][0], /*allow_seam=*/true,
                            prev_col_rec_right, prev_col_orig_right,
                            prev_col_valid, &prev_row_rec[sx * 8],
                            &prev_row_orig[sx * 8], prev_row_valid[sx],
                            &cur_row_rec[sx * 8], &cur_row_orig[sx * 8],
                            &cur_row_valid[sx]);
            }
            prev_row_rec.swap(cur_row_rec);
            prev_row_orig.swap(cur_row_orig);
            prev_row_valid.swap(cur_row_valid);
            strip_right_valid[ry] = prev_col_valid ? 1 : 0;
            if (prev_col_valid) {
              memcpy(&strip_right_rec[ry * 8], prev_col_rec_right,
                     8 * sizeof(float));
              memcpy(&strip_right_orig[ry * 8], prev_col_orig_right,
                     8 * sizeof(float));
            }
          }

          if (b + 1 < bands) {
            const size_t base = b * w_blk_c + x0;
            memcpy(&inter_rec_bot[base * 8], prev_row_rec.data(),
                   sw * 8 * sizeof(float));
            memcpy(&inter_orig_bot[base * 8], prev_row_orig.data(),
                   sw * 8 * sizeof(float));
            memcpy(&inter_valid[base], prev_row_valid.data(),
                   sw * sizeof(uint8_t));
            band_strip_done[b].store(s + 1, std::memory_order_release);
          }
        }
      });
    }
  }
}

// NOLINTNEXTLINE(google-readability-namespace-comments)
}  // namespace HWY_NAMESPACE
}  // namespace jpegli
HWY_AFTER_NAMESPACE();

#if HWY_ONCE
namespace jpegli {
namespace {
HWY_EXPORT(ComputePSNR);
HWY_EXPORT(ReQuantizeCoeffs);
HWY_EXPORT(TrellisQuantizeCoeffsImpl);

void ReQuantizeCoeffs(j_compress_ptr cinfo) {
  HWY_DYNAMIC_DISPATCH(ReQuantizeCoeffs)(cinfo);
}

float ComputePSNR(j_compress_ptr cinfo, int sampling) {
  return HWY_DYNAMIC_DISPATCH(ComputePSNR)(cinfo, sampling);
}

void UpdateDistance(j_compress_ptr cinfo, float distance) {
  cinfo->master->distance = distance;
  float distances[NUM_QUANT_TBLS] = {distance, distance, distance};
  SetQuantMatrices(cinfo, distances, /*add_two_chroma_tables=*/true);
}


#define PSNR_SEARCH_DBG 0

float FindDistanceForPSNR(j_compress_ptr cinfo) {
  constexpr int kMaxIters = 20;
  const float psnr_target = cinfo->master->psnr_target;
  const float tolerance = cinfo->master->psnr_tolerance;
  const float min_dist = cinfo->master->min_distance;
  const float max_dist = cinfo->master->max_distance;
  float d = Clamp(1.0f, min_dist, max_dist);
  for (int sampling : {4, 1}) {
    float best_diff = std::numeric_limits<float>::max();
    float best_distance = 0.0f;
    float best_psnr = 0.0;
    float dmin = min_dist;
    float dmax = max_dist;
    bool found_lower_bound = false;
    bool found_upper_bound = false;
    for (int i = 0; i < kMaxIters; ++i) {
      UpdateDistance(cinfo, d);
      float psnr = ComputePSNR(cinfo, sampling);
      if (psnr > psnr_target) {
        dmin = d;
        found_lower_bound = true;
      } else {
        dmax = d;
        found_upper_bound = true;
      }
#if (PSNR_SEARCH_DBG > 1)
      printf("sampling %d iter %2d d %7.4f psnr %.2f", sampling, i, d, psnr);
      if (found_upper_bound && found_lower_bound) {
        printf("    d-interval: [ %7.4f .. %7.4f ]", dmin, dmax);
      }
      printf("\n");
#endif
      float diff = std::abs(psnr - psnr_target);
      if (diff < best_diff) {
        best_diff = diff;
        best_distance = d;
        best_psnr = psnr;
      }
      if (diff < tolerance * psnr_target || dmin == dmax) {
        break;
      }
      if (!found_lower_bound || !found_upper_bound) {
        d *= std::exp(0.15f * (psnr - psnr_target));
      } else {
        d = 0.5f * (dmin + dmax);
      }
      d = Clamp(d, min_dist, max_dist);
    }
    d = best_distance;
    if (sampling == 1 && PSNR_SEARCH_DBG) {
      printf("Final PSNR %.2f at distance %.4f\n", best_psnr, d);
    } else {
      (void)best_psnr;
    }
  }
  return d;
}

}  // namespace

void QuantizetoPSNR(j_compress_ptr cinfo) {
  float distance = FindDistanceForPSNR(cinfo);
  UpdateDistance(cinfo, distance);
  ReQuantizeCoeffs(cinfo);
}

void TrellisQuantizeCoeffs(j_compress_ptr cinfo) {
  HWY_DYNAMIC_DISPATCH(TrellisQuantizeCoeffsImpl)(cinfo);
}

}  // namespace jpegli
#endif  // HWY_ONCE
