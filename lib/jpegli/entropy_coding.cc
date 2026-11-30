// Copyright (c) the JPEG XL Project Authors.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd

#include "lib/jpegli/entropy_coding.h"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <thread>
#include <vector>

#include "lib/base/bits.h"
#include "lib/base/status.h"
#include "lib/base/types.h"
#include "lib/jpegli/common.h"
#include "lib/jpegli/common_internal.h"
#include "lib/jpegli/encode_internal.h"
#include "lib/jpegli/error.h"
#include "lib/jpegli/huffman.h"
#include "lib/jpegli/memory_manager.h"
#include "lib/jpegli/scoped_thread_pool.h"

#ifndef JPEGLI_ENTROPY_OPT_SHARED_
#define JPEGLI_ENTROPY_OPT_SHARED_
namespace jpegli {
namespace {

struct CandidateScan {
  uint8_t ss;
  uint8_t se;
  uint8_t ah;
  uint8_t al;
  bool operator==(const CandidateScan& o) const {
    return ss == o.ss && se == o.se && ah == o.ah && al == o.al;
  }
};

struct PreparedACBlock {
  uint64_t nonzero[4];  // AC bitmask (bit 0 clear) for al = 0..3
  uint8_t sizes[32];    // 4-bit packed bit-lengths (2 positions per byte)
  inline uint8_t size_at(int k) const {
    return (sizes[k >> 1] >> ((k & 1) << 2)) & 0xF;
  }
  inline void set_size(int k, uint8_t sz) {
    sizes[k >> 1] |= static_cast<uint8_t>((sz & 0xF) << ((k & 1) << 2));
  }
};

inline uint64_t FinalizeACScanCostShared(uint32_t freq[257], uint64_t raw_bits,
                                         uint64_t restarts, size_t stride) {
  freq[256] = 1;  // Sentinel for all-1s code
  uint8_t depth[257] = {};
  uint32_t sym_count = 0;
  for (int s = 0; s < 256; ++s) {
    if (freq[s] > 0) ++sym_count;
  }
  if (sym_count == 0) {
    freq[0] = 1;
    sym_count = 1;
  }
  CreateHuffmanTree(freq, 257, kJpegHuffmanMaxBitLength, depth);

  uint64_t huff_bits = 0;
  for (int s = 0; s < 256; ++s) {
    if (freq[s] > 0) {
      huff_bits += static_cast<uint64_t>(freq[s]) * depth[s];
    }
  }
  uint64_t payload_bits = (huff_bits + raw_bits + restarts * 23) * stride + 7;
  uint64_t header_bits = (10 + 2 + 2 + 1 + 16 + sym_count) * 8;
  return payload_bits + header_bits;
}

}  // namespace
}  // namespace jpegli
#endif  // JPEGLI_ENTROPY_OPT_SHARED_

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "lib/jpegli/entropy_coding.cc"
#include <hwy/foreach_target.h>
#include <hwy/highway.h>

#include "lib/jpegli/entropy_coding-inl.h"

HWY_BEFORE_NAMESPACE();
namespace jpegli {
namespace HWY_NAMESPACE {

void ComputeTokensSequential(const coeff_t* block, int last_dc, int dc_ctx,
                             int ac_ctx, Token** tokens_ptr) {
  ComputeTokensForBlock<coeff_t, true>(block, last_dc, dc_ctx, ac_ctx,
                                       tokens_ptr);
}

HWY_INLINE int TrailingZeros64SIMD(uint64_t v) {
#if defined(_MSC_VER) && !defined(__clang__)
  unsigned long idx;
#if defined(_M_X64) || defined(_M_ARM64)
  _BitScanForward64(&idx, v);
  return static_cast<int>(idx);
#else
  const uint32_t lo = static_cast<uint32_t>(v);
  if (lo != 0) {
    _BitScanForward(&idx, lo);
    return static_cast<int>(idx);
  }
  _BitScanForward(&idx, static_cast<uint32_t>(v >> 32));
  return 32 + static_cast<int>(idx);
#endif
#else
  return __builtin_ctzll(v);
#endif
}

HWY_INLINE int LeadingZeros64SIMD(uint64_t v) {
#if defined(_MSC_VER) && !defined(__clang__)
  unsigned long idx;
#if defined(_M_X64) || defined(_M_ARM64)
  _BitScanReverse64(&idx, v);
  return 63 - static_cast<int>(idx);
#else
  const uint32_t hi = static_cast<uint32_t>(v >> 32);
  if (hi != 0) {
    _BitScanReverse(&idx, hi);
    return 31 - static_cast<int>(idx);
  }
  _BitScanReverse(&idx, static_cast<uint32_t>(v));
  return 63 - static_cast<int>(idx);
#endif
#else
  return __builtin_clzll(v);
#endif
}

HWY_INLINE int PopCount64SIMD(uint64_t v) {
#if defined(_MSC_VER) && !defined(__clang__)
#if defined(_M_X64) && defined(__AVX__)
  return static_cast<int>(__popcnt64(v));
#elif defined(_M_IX86) && defined(__AVX__)
  return static_cast<int>(__popcnt(static_cast<uint32_t>(v)) +
                          __popcnt(static_cast<uint32_t>(v >> 32)));
#else
  v -= (v >> 1) & 0x5555555555555555ULL;
  v = ((v >> 2) & 0x3333333333333333ULL) + (v & 0x3333333333333333ULL);
  v = ((v >> 4) + v) & 0x0F0F0F0F0F0F0F0FULL;
  return static_cast<int>((v * 0x0101010101010101ULL) >> 56);
#endif
#else
  return __builtin_popcountll(v);
#endif
}

HWY_INLINE void ComputeACMasksSIMD(const coeff_t* block, int al,
                                   uint64_t* nz_any_out, uint64_t* nz_cur_out) {
  const HWY_CAPPED(int16_t, 16) d16;
  const size_t N = Lanes(d16);
  const auto zero = Zero(d16);
  const auto thresh = Set(d16, static_cast<int16_t>(1 << al));
  uint64_t nz_any = 0;
  uint64_t nz_cur = 0;
  for (size_t k = 0; k < DCTSIZE2; k += N) {
    const auto v = LoadU(d16, block + k);
    nz_any |= BitsFromMask(d16, Ne(v, zero)) << k;
    if (al > 0) {
      nz_cur |= BitsFromMask(d16, Ge(Abs(v), thresh)) << k;
    }
  }
  *nz_any_out = nz_any;
  *nz_cur_out = (al > 0) ? nz_cur : nz_any;
}

void ComputeACMultiMasksSIMD(const coeff_t* block, uint64_t nz_out[4]) {
  const HWY_CAPPED(int16_t, 16) d16;
  const size_t N = Lanes(d16);
  const auto v1 = Set(d16, 1);
  const auto v2 = Set(d16, 2);
  const auto v4 = Set(d16, 4);
  const auto v8 = Set(d16, 8);
  uint64_t nz0 = 0, nz1 = 0, nz2 = 0, nz3 = 0;
  for (size_t k = 0; k < DCTSIZE2; k += N) {
    const auto a = Abs(LoadU(d16, block + k));
    nz0 |= BitsFromMask(d16, Ge(a, v1)) << k;
    nz1 |= BitsFromMask(d16, Ge(a, v2)) << k;
    nz2 |= BitsFromMask(d16, Ge(a, v4)) << k;
    nz3 |= BitsFromMask(d16, Ge(a, v8)) << k;
  }
  nz_out[0] = nz0 & ~uint64_t{1};
  nz_out[1] = nz1 & ~uint64_t{1};
  nz_out[2] = nz2 & ~uint64_t{1};
  nz_out[3] = nz3 & ~uint64_t{1};
}

void PrepareACSampleSIMD(j_compress_ptr cinfo, int comp_idx, size_t stride,
                         JDIMENSION y0, JDIMENSION y1, PreparedACBlock* out) {
  jpeg_comp_master* m = cinfo->master;
  const jpeg_component_info* comp = &cinfo->comp_info[comp_idx];
  const size_t w_blk = comp->width_in_blocks;
  for (JDIMENSION by = y0; by < y1; ++by) {
    JBLOCKARRAY blocks = (*cinfo->mem->access_virt_barray)(
        reinterpret_cast<j_common_ptr>(cinfo), m->coeff_buffers[comp_idx], by,
        1, FALSE);
    size_t idx = static_cast<size_t>(by) * w_blk;
    const size_t rem = idx % stride;
    JDIMENSION bx = (rem == 0) ? 0 : static_cast<JDIMENSION>(stride - rem);
    idx += bx;
    for (; bx < comp->width_in_blocks;
         bx += static_cast<JDIMENSION>(stride), idx += stride) {
      const coeff_t* blk = &blocks[0][bx][0];
      PreparedACBlock pb = {};
      ComputeACMultiMasksSIMD(blk, pb.nonzero);
      uint64_t nz = pb.nonzero[0];
      while (nz != 0) {
        int k = TrailingZeros64SIMD(nz);
        nz &= nz - 1;
        int v = blk[k];
        uint32_t a = static_cast<uint32_t>(v < 0 ? -v : v);
        pb.set_size(k, static_cast<uint8_t>(
                           jpegli::FloorLog2Nonzero<uint32_t>(a) + 1));
      }
      out[idx / stride] = pb;
    }
  }
}

uint64_t CostACScanSIMD(const std::vector<PreparedACBlock>& blocks,
                        const CandidateScan& scan, size_t restart_interval,
                        size_t stride) {
  uint32_t freq[257] = {};
  uint64_t raw_bits = 0;
  uint64_t restarts = 0;
  uint32_t eobrun = 0;
  size_t pending_ref = 0;

  const auto emit_eobrun = [&]() {
    if (eobrun > 0) {
      int nbits = jpegli::FloorLog2Nonzero<uint32_t>(eobrun);
      freq[nbits << 4] += 1;
      raw_bits += static_cast<uint64_t>(nbits) + pending_ref;
      eobrun = 0;
      pending_ref = 0;
    }
  };

  const uint64_t band =
      (~uint64_t{0} << scan.ss) & (~uint64_t{0} >> (63 - scan.se));
  const bool is_refine = (scan.ah > 0);
  const size_t nblocks = blocks.size();

  for (size_t b = 0; b < nblocks; ++b) {
    if (restart_interval > 0 && b > 0 && (b % restart_interval) == 0) {
      emit_eobrun();
      ++restarts;
    }
    const PreparedACBlock& blk = blocks[b];
    uint64_t nz = blk.nonzero[scan.al] & band;
    int next = scan.ss;
    if (!is_refine) {
      uint32_t zrl = 0;
      uint64_t rbits = 0;
      while (nz != 0) {
        int k = TrailingZeros64SIMD(nz);
        nz &= nz - 1;
        int run = k - next;
        emit_eobrun();
        zrl += static_cast<uint32_t>(run >> 4);
        int size = blk.size_at(k) - scan.al;
        freq[((run & 15) << 4) + size] += 1;
        rbits += static_cast<uint64_t>(size);
        next = k + 1;
      }
      freq[0xF0] += zrl;
      raw_bits += rbits;
      if (next <= scan.se) {
        ++eobrun;
        if (eobrun == 0x7FFF) emit_eobrun();
      }
    } else {
      uint64_t newer = nz & ~blk.nonzero[scan.al + 1];
      uint64_t older = nz & ~newer;
      uint64_t waiting = older;
      if (newer != 0) {
        emit_eobrun();
        int eob = 63 - LeadingZeros64SIMD(newer);
        uint64_t sent = older & (~uint64_t{0} >> (63 - eob));
        waiting &= ~sent;
        raw_bits +=
            static_cast<uint64_t>(PopCount64SIMD(newer) + PopCount64SIMD(sent));
        uint32_t zrl = 0;
        uint64_t rest = newer;
        while (rest != 0) {
          int k = TrailingZeros64SIMD(rest);
          rest &= rest - 1;
          uint64_t between = (~uint64_t{0} << next) & ~(~uint64_t{0} << k);
          int zeros = k - next - PopCount64SIMD(older & between);
          zrl += static_cast<uint32_t>(zeros >> 4);
          freq[((zeros & 15) << 4) + 1] += 1;
          next = k + 1;
        }
        freq[0xF0] += zrl;
      }
      if ((newer & (uint64_t{1} << scan.se)) == 0) {
        ++eobrun;
        pending_ref += static_cast<size_t>(PopCount64SIMD(waiting));
        if (eobrun == 0x7FFF || pending_ref > 65000) emit_eobrun();
      }
    }
  }
  emit_eobrun();
  return FinalizeACScanCostShared(freq, raw_bits, restarts, stride);
}

void CountEobRuns64SIMD(const std::vector<uint64_t>& masks,
                        const CandidateScan& scan, size_t interval,
                        uint32_t runs[15]) {
  memset(runs, 0, 15 * sizeof(uint32_t));
  const uint64_t band =
      (~uint64_t{0} << scan.ss) & (~uint64_t{0} >> (63 - scan.se));
  const int se = scan.se;
  const uint64_t se_bit = uint64_t{1} << se;
  const size_t n = masks.size();
  const HWY_CAPPED(uint64_t, 4) d64;
  const size_t N64 = Lanes(d64);
  const auto vband = Set(d64, band);
  const auto vse = Set(d64, se_bit);
  const auto vzero = Zero(d64);

  for (size_t r_start = 0; r_start < n; r_start += interval) {
    const size_t r_end = std::min(r_start + interval, n);
    uint32_t eobrun = 0;
    for (size_t w_start = r_start; w_start < r_end; w_start += 64) {
      const size_t w_len = std::min<size_t>(64, r_end - w_start);
      uint64_t nonzero = 0;
      uint64_t eob = 0;
      size_t i = 0;
      for (; i + N64 <= w_len; i += N64) {
        const auto m = LoadU(d64, masks.data() + w_start + i);
        nonzero |= BitsFromMask(d64, Ne(And(m, vband), vzero)) << i;
        eob |= BitsFromMask(d64, Eq(And(m, vse), vzero)) << i;
      }
      for (; i < w_len; ++i) {
        const uint64_t m = masks[w_start + i];
        nonzero |= static_cast<uint64_t>((m & band) != 0) << i;
        eob |= ((~m >> se) & uint64_t{1}) << i;
      }
      if (nonzero == 0) {
        eobrun += static_cast<uint32_t>(w_len);
        if (eobrun >= 0x7FFF) {
          ++runs[14];
          eobrun -= 0x7FFF;
        }
        continue;
      }
      const uint32_t first = static_cast<uint32_t>(TrailingZeros64SIMD(nonzero));
      eobrun += first;
      if (eobrun >= 0x7FFF) {
        ++runs[14];
        eobrun -= 0x7FFF;
      }
      if (eobrun > 0) {
        ++runs[jpegli::FloorLog2Nonzero<uint32_t>(eobrun)];
      }
      runs[0] += static_cast<uint32_t>(
          PopCount64SIMD(nonzero & (nonzero << 1) & (eob << 1)));
      uint64_t gaps = nonzero & ~(nonzero << 1) & ~(uint64_t{1} << first);
      while (gaps != 0) {
        const uint32_t gi = static_cast<uint32_t>(TrailingZeros64SIMD(gaps));
        gaps &= gaps - 1;
        const uint32_t prev = static_cast<uint32_t>(
            63 - LeadingZeros64SIMD(nonzero & ((uint64_t{1} << gi) - 1)));
        const uint32_t run =
            gi - prev - 1 + static_cast<uint32_t>((eob >> prev) & 1);
        ++runs[jpegli::FloorLog2Nonzero<uint32_t>(run)];
      }
      const uint32_t last =
          static_cast<uint32_t>(63 - LeadingZeros64SIMD(nonzero));
      eobrun = static_cast<uint32_t>(w_len) - 1 - last +
               static_cast<uint32_t>((eob >> last) & 1);
    }
    if (eobrun > 0) {
      ++runs[jpegli::FloorLog2Nonzero<uint32_t>(eobrun)];
    }
  }
}

void CostFirstACScansSinglePassSIMD(const std::vector<PreparedACBlock>& blocks,
                                    const std::vector<CandidateScan>& scans,
                                    size_t restart_interval, size_t stride,
                                    std::vector<uint64_t>* out_costs) {
  out_costs->resize(scans.size());
  if (scans.empty()) return;
  const uint8_t al = scans[0].al;

  std::vector<int> cuts = {1, 64};
  std::vector<int> starts;
  cuts.reserve(scans.size() * 2 + 2);
  starts.reserve(scans.size());
  for (const auto& sc : scans) {
    cuts.push_back(sc.ss);
    cuts.push_back(sc.se + 1);
    starts.push_back(sc.ss);
  }
  std::sort(cuts.begin(), cuts.end());
  cuts.erase(std::unique(cuts.begin(), cuts.end()), cuts.end());
  std::sort(starts.begin(), starts.end());
  starts.erase(std::unique(starts.begin(), starts.end()), starts.end());

  const size_t segments = cuts.size() - 1;
  size_t segment_of[64] = {};
  for (size_t seg = 0; seg < segments; ++seg) {
    for (int k = cuts[seg]; k < cuts[seg + 1]; ++k) {
      segment_of[k] = seg;
    }
  }

  std::vector<uint32_t> pairs(segments * segments * 256, 0);
  static constexpr size_t kSizes = 16;
  static constexpr size_t kFirstSlots = 65 * kSizes;
  std::vector<uint32_t> firsts(starts.size() * kFirstSlots, 0);

  const size_t nblocks = blocks.size();
  std::vector<uint64_t> masks(nblocks);
  for (size_t b = 0; b < nblocks; ++b) {
    const PreparedACBlock& blk = blocks[b];
    const uint64_t nonzero = blk.nonzero[al] & ~uint64_t{1};
    masks[b] = nonzero;

    for (size_t si = 0; si < starts.size(); ++si) {
      const uint64_t from = nonzero & (~uint64_t{0} << starts[si]);
      const size_t k = from ? static_cast<size_t>(TrailingZeros64SIMD(from)) : 64;
      const size_t sz =
          from ? static_cast<size_t>(blk.size_at(static_cast<int>(k)) - al) : 0;
      firsts[si * kFirstSlots + k * kSizes + sz] += 1;
    }

    uint64_t rest = nonzero;
    if (rest != 0) {
      int prev = TrailingZeros64SIMD(rest);
      size_t row = segment_of[prev] * segments;
      rest &= rest - 1;
      while (rest != 0) {
        const int k = TrailingZeros64SIMD(rest);
        rest &= rest - 1;
        const int run = k - prev - 1;
        const size_t cls = row + segment_of[k];
        const int sz = blk.size_at(k) - al;
        const uint8_t sym = static_cast<uint8_t>(((run & 15) << 4) + sz);
        if (run > 15) {
          pairs[cls * 256 + 0xF0] += static_cast<uint32_t>(run >> 4);
        }
        pairs[cls * 256 + sym] += 1;
        prev = k;
        row = segment_of[k] * segments;
      }
    }
  }

  const size_t interval =
      restart_interval > 0 ? restart_interval : std::max<size_t>(nblocks, 1);
  const uint64_t restarts =
      nblocks > 0 ? static_cast<uint64_t>(DivCeil(nblocks, interval) - 1) : 0;

  for (size_t idx = 0; idx < scans.size(); ++idx) {
    const CandidateScan& sc = scans[idx];
    uint32_t freq[257] = {};
    uint64_t raw_bits = 0;

    const size_t start_idx = static_cast<size_t>(
        std::lower_bound(starts.begin(), starts.end(), static_cast<int>(sc.ss)) -
        starts.begin());
    const uint32_t* first = &firsts[start_idx * kFirstSlots];
    for (int k = sc.ss; k <= sc.se; ++k) {
      const int run = k - sc.ss;
      const uint32_t* row = &first[static_cast<size_t>(k) * kSizes];
      for (size_t sz = 1; sz < kSizes; ++sz) {
        const uint32_t count = row[sz];
        if (count > 0) {
          const uint8_t sym = static_cast<uint8_t>(((run & 15) << 4) + sz);
          freq[sym] += count;
          if (run > 15) {
            freq[0xF0] += static_cast<uint32_t>(run >> 4) * count;
          }
          raw_bits += static_cast<uint64_t>(sz) * count;
        }
      }
    }

    uint32_t runs[15];
    CountEobRuns64SIMD(masks, sc, interval, runs);
    for (int nbits = 0; nbits < 15; ++nbits) {
      if (runs[nbits] > 0) {
        freq[nbits << 4] += runs[nbits];
        raw_bits += static_cast<uint64_t>(nbits) * runs[nbits];
      }
    }

    const size_t first_seg = segment_of[sc.ss];
    const size_t last_seg = segment_of[sc.se];
    for (size_t earlier = first_seg; earlier <= last_seg; ++earlier) {
      for (size_t later = earlier; later <= last_seg; ++later) {
        const uint32_t* p = &pairs[(earlier * segments + later) * 256];
        for (int s = 0; s < 256; ++s) {
          const uint32_t count = p[s];
          if (count > 0) {
            freq[s] += count;
            raw_bits +=
                static_cast<uint64_t>(count) * static_cast<uint64_t>(s & 15);
          }
        }
      }
    }

    (*out_costs)[idx] =
        FinalizeACScanCostShared(freq, raw_bits, restarts, stride);
  }
}

void TokenizeACProgressiveScanToVecSIMD(j_compress_ptr cinfo, int scan_index,
                                        int context, ScanTokenInfo* sti,
                                        std::vector<Token>* out_tokens,
                                        std::vector<size_t>* out_restarts) {
  jpeg_comp_master* m = cinfo->master;
  const jpeg_scan_info* scan_info = &cinfo->scan_info[scan_index];
  const int comp_idx = scan_info->component_index[0];
  const jpeg_component_info* comp = &cinfo->comp_info[comp_idx];
  const int Al = scan_info->Al;
  const int Ss = scan_info->Ss;
  const int Se = scan_info->Se;
  const uint64_t band = (~uint64_t{0} << Ss) & (~uint64_t{0} >> (63 - Se));
  const size_t restart_interval = sti->restart_interval;
  int restarts_to_go = restart_interval;
  size_t num_blocks =
      static_cast<size_t>(comp->height_in_blocks) * comp->width_in_blocks;
  size_t num_restarts =
      restart_interval > 0 ? DivCeil(num_blocks, restart_interval) : 1;
  out_restarts->resize(num_restarts);
  out_tokens->clear();
  out_tokens->reserve(std::max<size_t>(256, num_blocks));
  size_t restart_idx = 0;
  int eob_run = 0;
  size_t total_nz = 0;
  size_t total_future_nz = 0;
  const auto emit_eob_run = [&]() {
    int nbits = jpegli::FloorLog2Nonzero<uint32_t>(eob_run);
    int symbol = nbits << 4u;
    out_tokens->emplace_back(context, symbol, eob_run & ((1 << nbits) - 1));
    eob_run = 0;
  };
  for (JDIMENSION by = 0; by < comp->height_in_blocks; ++by) {
    JBLOCKARRAY blocks = (*cinfo->mem->access_virt_barray)(
        reinterpret_cast<j_common_ptr>(cinfo), m->coeff_buffers[comp_idx], by,
        1, FALSE);
    for (JDIMENSION bx = 0; bx < comp->width_in_blocks; ++bx) {
      if (restart_interval > 0 && restarts_to_go == 0) {
        if (eob_run > 0) emit_eob_run();
        (*out_restarts)[restart_idx++] = out_tokens->size();
        restarts_to_go = restart_interval;
      }
      const coeff_t* block = &blocks[0][bx][0];
      uint64_t nz_any = 0, nz_cur = 0;
      ComputeACMasksSIMD(block, Al, &nz_any, &nz_cur);
      uint64_t nz = nz_cur & band;
      int num_future_nzeros =
          (Al > 0) ? PopCount64SIMD((nz_any & ~nz_cur) & band) : 0;
      int num_nzeros = 0;
      int next_k = Ss;
      while (nz != 0) {
        int k = TrailingZeros64SIMD(nz);
        nz &= nz - 1;
        int r = k - next_k;
        int32_t temp = block[k];
        int32_t temp2;
        if (temp < 0) {
          temp = -temp;
          temp >>= Al;
          temp2 = ~temp;
        } else {
          temp >>= Al;
          temp2 = temp;
        }
        if (eob_run > 0) emit_eob_run();
        while (r > 15) {
          out_tokens->emplace_back(context, 0xf0, 0);
          r -= 16;
        }
        int nbits = jpegli::FloorLog2Nonzero<uint32_t>(temp) + 1;
        int symbol = (r << 4u) + nbits;
        out_tokens->emplace_back(context, symbol, temp2 & ((1 << nbits) - 1));
        ++num_nzeros;
        next_k = k + 1;
      }
      if (next_k <= Se) {
        ++eob_run;
        if (eob_run == 0x7FFF) emit_eob_run();
      }
      total_nz += num_nzeros;
      total_future_nz += num_future_nzeros;
      --restarts_to_go;
    }
  }
  if (eob_run > 0) {
    emit_eob_run();
  }
  sti->num_nonzeros = total_nz;
  sti->num_future_nonzeros = total_future_nz;
  (*out_restarts)[restart_idx++] = out_tokens->size();
}

void TokenizeACRefinementScanPreallocSIMD(j_compress_ptr cinfo, int scan_index,
                                          ScanTokenInfo* sti) {
  jpeg_comp_master* m = cinfo->master;
  const jpeg_scan_info* scan_info = &cinfo->scan_info[scan_index];
  const int comp_idx = scan_info->component_index[0];
  const jpeg_component_info* comp = &cinfo->comp_info[comp_idx];
  const int Al = scan_info->Al;
  const int Ss = scan_info->Ss;
  const int Se = scan_info->Se;
  const uint64_t band = (~uint64_t{0} << Ss) & (~uint64_t{0} >> (63 - Se));
  const size_t restart_interval = sti->restart_interval;
  int restarts_to_go = restart_interval;
  RefToken token;
  int eob_run = 0;
  int eob_refbits = 0;
  RefToken* next_token = sti->tokens;
  RefToken* next_eob_token = next_token;
  uint8_t* next_ref_bit = sti->refbits;
  uint16_t* next_eobrun = sti->eobruns;
  size_t restart_idx = 0;
  size_t total_nz = 0;
  for (JDIMENSION by = 0; by < comp->height_in_blocks; ++by) {
    JBLOCKARRAY blocks = (*cinfo->mem->access_virt_barray)(
        reinterpret_cast<j_common_ptr>(cinfo), m->coeff_buffers[comp_idx], by,
        1, FALSE);
    for (JDIMENSION bx = 0; bx < comp->width_in_blocks; ++bx) {
      if (restart_interval > 0 && restarts_to_go == 0) {
        sti->restarts[restart_idx++] = next_token - sti->tokens;
        restarts_to_go = restart_interval;
        next_eob_token = next_token;
        eob_run = eob_refbits = 0;
      }
      const coeff_t* block = &blocks[0][bx][0];
      uint64_t nz_any = 0, nz_cur = 0;
      ComputeACMasksSIMD(block, Al, &nz_any, &nz_cur);
      uint64_t nz = nz_cur & band;
      int num_eob_refinement_bits = 0;
      int num_refinement_bits = 0;
      int num_nzeros = 0;
      int r = 0;
      int next_k = Ss;
      while (nz != 0) {
        int k = TrailingZeros64SIMD(nz);
        nz &= nz - 1;
        r += k - next_k;
        next_k = k + 1;
        int absval = block[k];
        const int mask = absval >> (8 * sizeof(int) - 1);
        absval += mask;
        absval ^= mask;
        absval >>= Al;
        while (r > 15) {
          token.symbol = 0xf0;
          token.refbits = num_refinement_bits;
          *next_token++ = token;
          r -= 16;
          num_eob_refinement_bits += num_refinement_bits;
          num_refinement_bits = 0;
        }
        if (absval > 1) {
          *next_ref_bit++ = absval & 1u;
          ++num_refinement_bits;
          continue;
        }
        int symbol = (r << 4u) + 1 + ((mask + 1) << 1);
        token.symbol = symbol;
        token.refbits = num_refinement_bits;
        *next_token++ = token;
        ++num_nzeros;
        num_refinement_bits = 0;
        num_eob_refinement_bits = 0;
        r = 0;
        next_eob_token = next_token;
        eob_run = eob_refbits = 0;
      }
      r += (Se + 1) - next_k;
      if (r > 0 || num_eob_refinement_bits + num_refinement_bits > 0) {
        ++eob_run;
        eob_refbits += num_eob_refinement_bits + num_refinement_bits;
        if (eob_refbits > 255) {
          ++next_eob_token;
          eob_refbits = num_eob_refinement_bits + num_refinement_bits;
          eob_run = 1;
        }
        next_token = next_eob_token;
        next_token->refbits = eob_refbits;
        if (eob_run == 1) {
          next_token->symbol = 0;
        } else if (eob_run == 2) {
          next_token->symbol = 16;
          *next_eobrun++ = 0;
        } else if ((eob_run & (eob_run - 1)) == 0) {
          next_token->symbol += 16;
          next_eobrun[-1] = 0;
        } else {
          ++next_eobrun[-1];
        }
        ++next_token;
        if (eob_run == 0x7fff) {
          next_eob_token = next_token;
          eob_run = eob_refbits = 0;
        }
      }
      total_nz += num_nzeros;
      --restarts_to_go;
    }
  }
  sti->num_nonzeros = total_nz;
  sti->num_tokens = next_token - sti->tokens;
  sti->restarts[restart_idx++] = sti->num_tokens;
}
void TokenizeACProgressiveScanSIMD(j_compress_ptr cinfo, int scan_index,
                                   int context, ScanTokenInfo* sti) {
  jpeg_comp_master* m = cinfo->master;
  const jpeg_scan_info* scan_info = &cinfo->scan_info[scan_index];
  const int comp_idx = scan_info->component_index[0];
  const jpeg_component_info* comp = &cinfo->comp_info[comp_idx];
  const int Al = scan_info->Al;
  const int Ss = scan_info->Ss;
  const int Se = scan_info->Se;
  const uint64_t band = (~uint64_t{0} << Ss) & (~uint64_t{0} >> (63 - Se));
  const size_t restart_interval = sti->restart_interval;
  int restarts_to_go = restart_interval;
  size_t num_blocks =
      static_cast<size_t>(comp->height_in_blocks) * comp->width_in_blocks;
  size_t num_restarts =
      restart_interval > 0 ? DivCeil(num_blocks, restart_interval) : 1;
  size_t restart_idx = 0;
  int eob_run = 0;
  TokenArray* ta = &m->token_arrays[m->cur_token_array];
  sti->token_offset = m->total_num_tokens + ta->num_tokens;
  sti->restarts = Allocate<size_t>(cinfo, num_restarts, JPOOL_IMAGE);
  const auto emit_eob_run = [&]() {
    int nbits = jpegli::FloorLog2Nonzero<uint32_t>(eob_run);
    int symbol = nbits << 4u;
    *m->next_token++ = Token(context, symbol, eob_run & ((1 << nbits) - 1));
    eob_run = 0;
  };
  for (JDIMENSION by = 0; by < comp->height_in_blocks; ++by) {
    JBLOCKARRAY blocks = (*cinfo->mem->access_virt_barray)(
        reinterpret_cast<j_common_ptr>(cinfo), m->coeff_buffers[comp_idx], by,
        1, FALSE);
    int max_tokens_per_row = 1 + comp->width_in_blocks * (Se - Ss + 1);
    if (ta->num_tokens + max_tokens_per_row > m->num_tokens) {
      if (ta->tokens) {
        m->total_num_tokens += ta->num_tokens;
        ++m->cur_token_array;
        ta = &m->token_arrays[m->cur_token_array];
      }
      size_t scan_tokens = m->total_num_tokens - sti->token_offset;
      m->num_tokens =
          EstimateNumTokens(cinfo, by, comp->height_in_blocks,
                            scan_tokens, max_tokens_per_row);
      ta->tokens = Allocate<Token>(cinfo, m->num_tokens, JPOOL_IMAGE);
      m->next_token = ta->tokens;
    }
    for (JDIMENSION bx = 0; bx < comp->width_in_blocks; ++bx) {
      if (restart_interval > 0 && restarts_to_go == 0) {
        if (eob_run > 0) emit_eob_run();
        ta->num_tokens = m->next_token - ta->tokens;
        sti->restarts[restart_idx++] = m->total_num_tokens + ta->num_tokens;
        restarts_to_go = restart_interval;
      }
      const coeff_t* block = &blocks[0][bx][0];
      uint64_t nz_any = 0, nz_cur = 0;
      ComputeACMasksSIMD(block, Al, &nz_any, &nz_cur);
      uint64_t nz = nz_cur & band;
      int num_future_nzeros =
          (Al > 0) ? PopCount64SIMD((nz_any & ~nz_cur) & band) : 0;
      int num_nzeros = 0;
      int next_k = Ss;
      while (nz != 0) {
        int k = TrailingZeros64SIMD(nz);
        nz &= nz - 1;
        int r = k - next_k;
        int32_t temp = block[k];
        int32_t temp2;
        if (temp < 0) {
          temp = -temp;
          temp >>= Al;
          temp2 = ~temp;
        } else {
          temp >>= Al;
          temp2 = temp;
        }
        if (eob_run > 0) emit_eob_run();
        while (r > 15) {
          *m->next_token++ = Token(context, 0xf0, 0);
          r -= 16;
        }
        int nbits = jpegli::FloorLog2Nonzero<uint32_t>(temp) + 1;
        int symbol = (r << 4u) + nbits;
        *m->next_token++ = Token(context, symbol, temp2 & ((1 << nbits) - 1));
        ++num_nzeros;
        next_k = k + 1;
      }
      if (next_k <= Se) {
        ++eob_run;
        if (eob_run == 0x7FFF) emit_eob_run();
      }
      sti->num_nonzeros += num_nzeros;
      sti->num_future_nonzeros += num_future_nzeros;
      --restarts_to_go;
    }
    ta->num_tokens = m->next_token - ta->tokens;
  }
  if (eob_run > 0) {
    emit_eob_run();
    ++ta->num_tokens;
  }
  sti->num_tokens = m->total_num_tokens + ta->num_tokens - sti->token_offset;
  sti->restarts[restart_idx++] = m->total_num_tokens + ta->num_tokens;
}

void TokenizeACRefinementScanSIMD(j_compress_ptr cinfo, int scan_index,
                                  ScanTokenInfo* sti) {
  jpeg_comp_master* m = cinfo->master;
  const jpeg_scan_info* scan_info = &cinfo->scan_info[scan_index];
  const int comp_idx = scan_info->component_index[0];
  const jpeg_component_info* comp = &cinfo->comp_info[comp_idx];
  const int Al = scan_info->Al;
  const int Ss = scan_info->Ss;
  const int Se = scan_info->Se;
  const uint64_t band = (~uint64_t{0} << Ss) & (~uint64_t{0} >> (63 - Se));
  const size_t restart_interval = sti->restart_interval;
  int restarts_to_go = restart_interval;
  RefToken token;
  int eob_run = 0;
  int eob_refbits = 0;
  size_t num_blocks =
      static_cast<size_t>(comp->height_in_blocks) * comp->width_in_blocks;
  size_t num_restarts =
      restart_interval > 0 ? DivCeil(num_blocks, restart_interval) : 1;
  sti->tokens = m->next_refinement_token;
  sti->refbits = m->next_refinement_bit;
  sti->eobruns = Allocate<uint16_t>(cinfo, num_blocks / 2, JPOOL_IMAGE);
  sti->restarts = Allocate<size_t>(cinfo, num_restarts, JPOOL_IMAGE);
  RefToken* next_token = sti->tokens;
  RefToken* next_eob_token = next_token;
  uint8_t* next_ref_bit = sti->refbits;
  uint16_t* next_eobrun = sti->eobruns;
  size_t restart_idx = 0;
  for (JDIMENSION by = 0; by < comp->height_in_blocks; ++by) {
    JBLOCKARRAY blocks = (*cinfo->mem->access_virt_barray)(
        reinterpret_cast<j_common_ptr>(cinfo), m->coeff_buffers[comp_idx], by,
        1, FALSE);
    for (JDIMENSION bx = 0; bx < comp->width_in_blocks; ++bx) {
      if (restart_interval > 0 && restarts_to_go == 0) {
        sti->restarts[restart_idx++] = next_token - sti->tokens;
        restarts_to_go = restart_interval;
        next_eob_token = next_token;
        eob_run = eob_refbits = 0;
      }
      const coeff_t* block = &blocks[0][bx][0];
      uint64_t nz_any = 0, nz_cur = 0;
      ComputeACMasksSIMD(block, Al, &nz_any, &nz_cur);
      uint64_t nz = nz_cur & band;
      int num_eob_refinement_bits = 0;
      int num_refinement_bits = 0;
      int num_nzeros = 0;
      int r = 0;
      int next_k = Ss;
      while (nz != 0) {
        int k = TrailingZeros64SIMD(nz);
        nz &= nz - 1;
        r += k - next_k;
        next_k = k + 1;
        int absval = block[k];
        const int mask = absval >> (8 * sizeof(int) - 1);
        absval += mask;
        absval ^= mask;
        absval >>= Al;
        while (r > 15) {
          token.symbol = 0xf0;
          token.refbits = num_refinement_bits;
          *next_token++ = token;
          r -= 16;
          num_eob_refinement_bits += num_refinement_bits;
          num_refinement_bits = 0;
        }
        if (absval > 1) {
          *next_ref_bit++ = absval & 1u;
          ++num_refinement_bits;
          continue;
        }
        int symbol = (r << 4u) + 1 + ((mask + 1) << 1);
        token.symbol = symbol;
        token.refbits = num_refinement_bits;
        *next_token++ = token;
        ++num_nzeros;
        num_refinement_bits = 0;
        num_eob_refinement_bits = 0;
        r = 0;
        next_eob_token = next_token;
        eob_run = eob_refbits = 0;
      }
      r += (Se + 1) - next_k;
      if (r > 0 || num_eob_refinement_bits + num_refinement_bits > 0) {
        ++eob_run;
        eob_refbits += num_eob_refinement_bits + num_refinement_bits;
        if (eob_refbits > 255) {
          ++next_eob_token;
          eob_refbits = num_eob_refinement_bits + num_refinement_bits;
          eob_run = 1;
        }
        next_token = next_eob_token;
        next_token->refbits = eob_refbits;
        if (eob_run == 1) {
          next_token->symbol = 0;
        } else if (eob_run == 2) {
          next_token->symbol = 16;
          *next_eobrun++ = 0;
        } else if ((eob_run & (eob_run - 1)) == 0) {
          next_token->symbol += 16;
          next_eobrun[-1] = 0;
        } else {
          ++next_eobrun[-1];
        }
        ++next_token;
        if (eob_run == 0x7fff) {
          next_eob_token = next_token;
          eob_run = eob_refbits = 0;
        }
      }
      sti->num_nonzeros += num_nzeros;
      --restarts_to_go;
    }
  }
  sti->num_tokens = next_token - sti->tokens;
  sti->restarts[restart_idx++] = sti->num_tokens;
  m->next_refinement_token = next_token;
  m->next_refinement_bit = next_ref_bit;
}

// NOLINTNEXTLINE(google-readability-namespace-comments)
}  // namespace HWY_NAMESPACE
}  // namespace jpegli
HWY_AFTER_NAMESPACE();

#if HWY_ONCE
namespace jpegli {

size_t MaxNumTokensPerMCURow(j_compress_ptr cinfo) {
  int MCUs_per_row = DivCeil(cinfo->image_width, 8 * cinfo->max_h_samp_factor);
  size_t blocks_per_mcu = 0;
  for (int c = 0; c < cinfo->num_components; ++c) {
    jpeg_component_info* comp = &cinfo->comp_info[c];
    blocks_per_mcu +=
        static_cast<size_t>(comp->h_samp_factor) * comp->v_samp_factor;
  }
  return kDCTBlockSize * blocks_per_mcu * MCUs_per_row;
}

size_t EstimateNumTokens(j_compress_ptr cinfo, size_t mcu_y, size_t ysize_mcus,
                         size_t num_tokens, size_t max_per_row) {
  size_t estimate;
  if (mcu_y == 0) {
    estimate = 4 * max_per_row;
  } else {
    estimate = static_cast<size_t>(
        (4ULL * static_cast<uint64_t>(ysize_mcus) * num_tokens) /
        (3ULL * mcu_y));
  }
  size_t mcus_left = ysize_mcus - mcu_y;
  return std::min(
      mcus_left * max_per_row,
      std::max(max_per_row,
               estimate > num_tokens ? estimate - num_tokens : max_per_row));
}

namespace {
HWY_EXPORT(ComputeTokensSequential);
HWY_EXPORT(TokenizeACProgressiveScanSIMD);
HWY_EXPORT(TokenizeACProgressiveScanToVecSIMD);
HWY_EXPORT(TokenizeACRefinementScanSIMD);
HWY_EXPORT(TokenizeACRefinementScanPreallocSIMD);
HWY_EXPORT(PrepareACSampleSIMD);
HWY_EXPORT(CostACScanSIMD);
HWY_EXPORT(CostFirstACScansSinglePassSIMD);

void TokenizeProgressiveDC(const coeff_t* coeffs, int context, int Al,
                           coeff_t* last_dc_coeff, Token** next_token) {
  int32_t temp2;
  int32_t temp;
  temp2 = coeffs[0] >> Al;
  temp = temp2 - *last_dc_coeff;
  *last_dc_coeff = static_cast<coeff_t>(temp2);
  temp2 = temp;
  if (temp < 0) {
    temp = -temp;
    temp2--;
  }
  int nbits = (temp == 0) ? 0 : (jpegli::FloorLog2Nonzero<uint32_t>(temp) + 1);
  int bits = temp2 & ((1 << nbits) - 1);
  *(*next_token)++ = Token(context, nbits, bits);
}

void TokenizeACProgressiveScan(j_compress_ptr cinfo, int scan_index,
                               int context, ScanTokenInfo* sti) {
  HWY_DYNAMIC_DISPATCH(TokenizeACProgressiveScanSIMD)(cinfo, scan_index,
                                                      context, sti);
}

void TokenizeACRefinementScan(j_compress_ptr cinfo, int scan_index,
                              ScanTokenInfo* sti) {
  HWY_DYNAMIC_DISPATCH(TokenizeACRefinementScanSIMD)(cinfo, scan_index, sti);
}
void TokenizeScan(j_compress_ptr cinfo, size_t scan_index, int ac_ctx_offset,
                  ScanTokenInfo* sti) {
  const jpeg_scan_info* scan_info = &cinfo->scan_info[scan_index];
  if (scan_info->Ss > 0) {
    if (scan_info->Ah == 0) {
      HWY_DYNAMIC_DISPATCH(TokenizeACProgressiveScanSIMD)
      (cinfo, scan_index, ac_ctx_offset, sti);
    } else {
      HWY_DYNAMIC_DISPATCH(TokenizeACRefinementScanSIMD)
      (cinfo, scan_index, sti);
    }
    return;
  }

  jpeg_comp_master* m = cinfo->master;
  size_t restart_interval = sti->restart_interval;
  int restarts_to_go = restart_interval;
  coeff_t last_dc_coeff[MAX_COMPS_IN_SCAN] = {0};

  // "Non-interleaved" means color data comes in separate scans, in other words
  // each scan can contain only one color component.
  const bool is_interleaved = (scan_info->comps_in_scan > 1);
  const bool is_progressive = FROM_JPEGLI_BOOL(cinfo->progressive_mode);
  const int Ah = scan_info->Ah;
  const int Al = scan_info->Al;
  HWY_ALIGN constexpr coeff_t kSinkBlock[DCTSIZE2] = {0};

  size_t restart_idx = 0;
  TokenArray* ta = &m->token_arrays[m->cur_token_array];
  sti->token_offset = Ah > 0 ? 0 : m->total_num_tokens + ta->num_tokens;

  if (Ah > 0) {
    sti->refbits = Allocate<uint8_t>(cinfo, sti->num_blocks, JPOOL_IMAGE);
  } else if (cinfo->progressive_mode) {
    if (ta->num_tokens + sti->num_blocks > m->num_tokens) {
      if (ta->tokens) {
        m->total_num_tokens += ta->num_tokens;
        ++m->cur_token_array;
        ta = &m->token_arrays[m->cur_token_array];
      }
      m->num_tokens = sti->num_blocks;
      ta->tokens = Allocate<Token>(cinfo, m->num_tokens, JPOOL_IMAGE);
      m->next_token = ta->tokens;
    }
  }

  JBLOCKARRAY blocks[MAX_COMPS_IN_SCAN];
  size_t block_idx = 0;
  for (size_t mcu_y = 0; mcu_y < sti->MCU_rows_in_scan; ++mcu_y) {
    for (int i = 0; i < scan_info->comps_in_scan; ++i) {
      int comp_idx = scan_info->component_index[i];
      jpeg_component_info* comp = &cinfo->comp_info[comp_idx];
      int n_blocks_y = is_interleaved ? comp->v_samp_factor : 1;
      int by0 = mcu_y * n_blocks_y;
      int block_rows_left = comp->height_in_blocks - by0;
      int max_block_rows = std::min(n_blocks_y, block_rows_left);
      blocks[i] = (*cinfo->mem->access_virt_barray)(
          reinterpret_cast<j_common_ptr>(cinfo), m->coeff_buffers[comp_idx],
          by0, max_block_rows, FALSE);
    }
    if (!cinfo->progressive_mode) {
      int max_tokens_per_mcu_row = MaxNumTokensPerMCURow(cinfo);
      if (ta->num_tokens + max_tokens_per_mcu_row > m->num_tokens) {
        if (ta->tokens) {
          m->total_num_tokens += ta->num_tokens;
          ++m->cur_token_array;
          ta = &m->token_arrays[m->cur_token_array];
        }
        size_t scan_tokens = m->total_num_tokens - sti->token_offset;
        m->num_tokens =
            EstimateNumTokens(cinfo, mcu_y, sti->MCU_rows_in_scan,
                              scan_tokens, max_tokens_per_mcu_row);
        ta->tokens = Allocate<Token>(cinfo, m->num_tokens, JPOOL_IMAGE);
        m->next_token = ta->tokens;
      }
    }
    for (size_t mcu_x = 0; mcu_x < sti->MCUs_per_row; ++mcu_x) {
      // Possibly emit a restart marker.
      if (restart_interval > 0 && restarts_to_go == 0) {
        restarts_to_go = restart_interval;
        memset(last_dc_coeff, 0, sizeof(last_dc_coeff));
        ta->num_tokens = m->next_token - ta->tokens;
        sti->restarts[restart_idx++] =
            Ah > 0 ? block_idx : m->total_num_tokens + ta->num_tokens;
      }
      // Encode one MCU
      for (int i = 0; i < scan_info->comps_in_scan; ++i) {
        int comp_idx = scan_info->component_index[i];
        jpeg_component_info* comp = &cinfo->comp_info[comp_idx];
        int n_blocks_y = is_interleaved ? comp->v_samp_factor : 1;
        int n_blocks_x = is_interleaved ? comp->h_samp_factor : 1;
        for (int iy = 0; iy < n_blocks_y; ++iy) {
          for (int ix = 0; ix < n_blocks_x; ++ix) {
            size_t block_y = mcu_y * n_blocks_y + iy;
            size_t block_x = mcu_x * n_blocks_x + ix;
            const coeff_t* block;
            if (block_x >= comp->width_in_blocks ||
                block_y >= comp->height_in_blocks) {
              block = kSinkBlock;
            } else {
              block = &blocks[i][iy][block_x][0];
            }
            if (!is_progressive) {
              HWY_DYNAMIC_DISPATCH(ComputeTokensSequential)
              (block, last_dc_coeff[i], comp_idx, ac_ctx_offset + i,
               &m->next_token);
              last_dc_coeff[i] = block[0];
            } else {
              if (Ah == 0) {
                TokenizeProgressiveDC(block, comp_idx, Al, last_dc_coeff + i,
                                      &m->next_token);
              } else {
                sti->refbits[block_idx] = (block[0] >> Al) & 1;
              }
            }
            ++block_idx;
          }
        }
      }
      --restarts_to_go;
    }
    ta->num_tokens = m->next_token - ta->tokens;
  }
  JPEGLI_DASSERT(block_idx == sti->num_blocks);
  sti->num_tokens =
      Ah > 0 ? sti->num_blocks
             : m->total_num_tokens + ta->num_tokens - sti->token_offset;
  sti->restarts[restart_idx++] =
      Ah > 0 ? sti->num_blocks : m->total_num_tokens + ta->num_tokens;
  if (Ah == 0 && cinfo->progressive_mode) {
    JPEGLI_DASSERT(sti->num_blocks == sti->num_tokens);
  }
}

}  // namespace

void TokenizeProgressiveDCScanToBuf(j_compress_ptr cinfo, size_t scan_index,
                                    ScanTokenInfo* sti, Token* out_tokens,
                                    std::vector<size_t>* out_restarts) {
  jpeg_comp_master* m = cinfo->master;
  const jpeg_scan_info* scan_info = &cinfo->scan_info[scan_index];
  size_t restart_interval = sti->restart_interval;
  int restarts_to_go = restart_interval;
  coeff_t last_dc_coeff[MAX_COMPS_IN_SCAN] = {0};
  const bool is_interleaved = (scan_info->comps_in_scan > 1);
  const int Ah = scan_info->Ah;
  const int Al = scan_info->Al;
  HWY_ALIGN constexpr coeff_t kSinkBlock[DCTSIZE2] = {0};
  size_t num_restarts =
      restart_interval > 0
          ? DivCeil(sti->MCU_rows_in_scan * sti->MCUs_per_row, restart_interval)
          : 1;
  out_restarts->resize(num_restarts);
  size_t restart_idx = 0;
  Token* next_token = out_tokens;
  size_t block_idx = 0;
  for (size_t mcu_y = 0; mcu_y < sti->MCU_rows_in_scan; ++mcu_y) {
    JBLOCKARRAY blocks[MAX_COMPS_IN_SCAN];
    for (int i = 0; i < scan_info->comps_in_scan; ++i) {
      int comp_idx = scan_info->component_index[i];
      jpeg_component_info* comp = &cinfo->comp_info[comp_idx];
      int n_blocks_y = is_interleaved ? comp->v_samp_factor : 1;
      int by0 = mcu_y * n_blocks_y;
      int block_rows_left = comp->height_in_blocks - by0;
      int max_block_rows = std::min(n_blocks_y, block_rows_left);
      blocks[i] = (*cinfo->mem->access_virt_barray)(
          reinterpret_cast<j_common_ptr>(cinfo), m->coeff_buffers[comp_idx],
          by0, max_block_rows, FALSE);
    }
    for (size_t mcu_x = 0; mcu_x < sti->MCUs_per_row; ++mcu_x) {
      if (restart_interval > 0 && restarts_to_go == 0) {
        (*out_restarts)[restart_idx++] =
            Ah > 0 ? block_idx : static_cast<size_t>(next_token - out_tokens);
        memset(last_dc_coeff, 0, sizeof(last_dc_coeff));
        restarts_to_go = restart_interval;
      }
      for (int i = 0; i < scan_info->comps_in_scan; ++i) {
        int comp_idx = scan_info->component_index[i];
        jpeg_component_info* comp = &cinfo->comp_info[comp_idx];
        int n_blocks_y = is_interleaved ? comp->v_samp_factor : 1;
        int n_blocks_x = is_interleaved ? comp->h_samp_factor : 1;
        for (int iy = 0; iy < n_blocks_y; ++iy) {
          for (int ix = 0; ix < n_blocks_x; ++ix) {
            size_t block_y = mcu_y * n_blocks_y + iy;
            size_t block_x = mcu_x * n_blocks_x + ix;
            const coeff_t* block =
                (block_x >= comp->width_in_blocks ||
                 block_y >= comp->height_in_blocks)
                    ? kSinkBlock
                    : &blocks[i][iy][block_x][0];
            if (Ah == 0) {
              TokenizeProgressiveDC(block, comp_idx, Al, last_dc_coeff + i,
                                    &next_token);
            } else {
              sti->refbits[block_idx] = (block[0] >> Al) & 1;
            }
            ++block_idx;
          }
        }
      }
      --restarts_to_go;
    }
  }
  (*out_restarts)[restart_idx++] =
      Ah > 0 ? sti->num_blocks : static_cast<size_t>(next_token - out_tokens);
}

void TokenizeJpeg(j_compress_ptr cinfo) {
  jpeg_comp_master* m = cinfo->master;
  size_t total_all_blocks = 0;
  for (int c = 0; c < cinfo->num_components; ++c) {
    total_all_blocks +=
        static_cast<size_t>(cinfo->comp_info[c].height_in_blocks) *
        cinfo->comp_info[c].width_in_blocks;
  }
  if (cinfo->progressive_mode && cinfo->num_scans > 1 &&
      total_all_blocks >= 4096) {
    ScopedThreadPool* pool_ptr = GetOrCreateEncodeThreadPool(cinfo, 12);
    if (pool_ptr && pool_ptr->NumThreads() > 1) {
      const int nscans = cinfo->num_scans;
      // Wave 1: All Ah == 0 scans (DC and first-AC) + DC refinement scans in
      // parallel. Pre-allocate DC outputs on main thread; first-AC scans write
      // to independent std::vector<Token> buffers.
      std::vector<int> wave1_scans;
      std::vector<int> wave2_scans;
      wave1_scans.reserve(nscans);
      wave2_scans.reserve(nscans);
      std::vector<Token*> dc_bufs(nscans, nullptr);
      std::vector<std::vector<Token>> ac_vecs(nscans);
      std::vector<std::vector<size_t>> scan_restarts(nscans);

      for (int i = 0; i < nscans; ++i) {
        const jpeg_scan_info* si = &cinfo->scan_info[i];
        ScanTokenInfo* sti = &m->scan_token_info[i];
        if (si->Ss == 0) {
          if (si->Ah > 0) {
            sti->refbits = Allocate<uint8_t>(cinfo, sti->num_blocks, JPOOL_IMAGE);
          } else {
            dc_bufs[i] = Allocate<Token>(cinfo, sti->num_blocks, JPOOL_IMAGE);
          }
          wave1_scans.push_back(i);
        } else if (si->Ah == 0) {
          wave1_scans.push_back(i);
        } else {
          wave2_scans.push_back(i);
        }
      }
      // Sort wave1 so largest scans (luma AC/DC) start first.
      std::stable_sort(
          wave1_scans.begin(), wave1_scans.end(), [&](int a, int b) {
            return m->scan_token_info[a].num_blocks >
                   m->scan_token_info[b].num_blocks;
          });
      std::atomic<size_t> next_w1(0);
      pool_ptr->RunN(
          std::min<size_t>(pool_ptr->NumThreads(), wave1_scans.size()),
          [&](size_t /*tid*/, size_t /*nt*/) {
            for (;;) {
              size_t k = next_w1.fetch_add(1, std::memory_order_relaxed);
              if (k >= wave1_scans.size()) break;
              int i = wave1_scans[k];
              const jpeg_scan_info* si = &cinfo->scan_info[i];
              ScanTokenInfo* sti = &m->scan_token_info[i];
              if (si->Ss == 0) {
                TokenizeProgressiveDCScanToBuf(cinfo, i, sti, dc_bufs[i],
                                               &scan_restarts[i]);
              } else {
                HWY_DYNAMIC_DISPATCH(TokenizeACProgressiveScanToVecSIMD)(
                    cinfo, i, m->ac_ctx_offset[i], sti, &ac_vecs[i],
                    &scan_restarts[i]);
              }
            }
          });

      // Commit Wave 1 token arrays and restarts on main thread in scan order,
      // and accumulate exact per-component nonzero bounds for Wave 2.
      size_t comp_nz_bound[kMaxComponents] = {};
      size_t ta_idx = 0;
      m->total_num_tokens = 0;
      for (int i = 0; i < nscans; ++i) {
        const jpeg_scan_info* si = &cinfo->scan_info[i];
        ScanTokenInfo* sti = &m->scan_token_info[i];
        if (si->Ss == 0) {
          if (si->Ah > 0) {
            sti->token_offset = 0;
            sti->num_tokens = sti->num_blocks;
            sti->restarts = Allocate<size_t>(
                cinfo, scan_restarts[i].size(), JPOOL_IMAGE);
            memcpy(sti->restarts, scan_restarts[i].data(),
                   scan_restarts[i].size() * sizeof(size_t));
          } else {
            sti->token_offset = m->total_num_tokens;
            sti->num_tokens = sti->num_blocks;
            m->token_arrays[ta_idx].tokens = dc_bufs[i];
            m->token_arrays[ta_idx].num_tokens = sti->num_blocks;
            sti->restarts = Allocate<size_t>(
                cinfo, scan_restarts[i].size(), JPOOL_IMAGE);
            for (size_t r = 0; r < scan_restarts[i].size(); ++r) {
              sti->restarts[r] = sti->token_offset + scan_restarts[i][r];
            }
            m->total_num_tokens += sti->num_blocks;
            ++ta_idx;
          }
        } else if (si->Ah == 0) {
          int comp_idx = si->component_index[0];
          comp_nz_bound[comp_idx] += sti->num_nonzeros + sti->num_future_nonzeros;
          const size_t ntok = ac_vecs[i].size();
          sti->token_offset = m->total_num_tokens;
          sti->num_tokens = ntok;
          if (ntok > 0) {
            Token* dst = Allocate<Token>(cinfo, ntok, JPOOL_IMAGE);
            memcpy(dst, ac_vecs[i].data(), ntok * sizeof(Token));
            m->token_arrays[ta_idx].tokens = dst;
            m->token_arrays[ta_idx].num_tokens = ntok;
            ++ta_idx;
          }
          std::vector<Token>().swap(ac_vecs[i]);
          sti->restarts = Allocate<size_t>(
              cinfo, scan_restarts[i].size(), JPOOL_IMAGE);
          for (size_t r = 0; r < scan_restarts[i].size(); ++r) {
            sti->restarts[r] = sti->token_offset + scan_restarts[i][r];
          }
          m->total_num_tokens += ntok;
        }
      }
      m->cur_token_array = (ta_idx > 0) ? (ta_idx - 1) : 0;

      // Wave 2: Pre-allocate exact upper bounds on main thread and run all AC
      // refinement scans in parallel.
      if (!wave2_scans.empty()) {
        for (int i : wave2_scans) {
          const jpeg_scan_info* si = &cinfo->scan_info[i];
          ScanTokenInfo* sti = &m->scan_token_info[i];
          int comp_idx = si->component_index[0];
          const jpeg_component_info* comp = &cinfo->comp_info[comp_idx];
          size_t num_blocks = static_cast<size_t>(comp->height_in_blocks) *
                              comp->width_in_blocks;
          size_t num_restarts =
              sti->restart_interval > 0
                  ? DivCeil(num_blocks, sti->restart_interval)
                  : 1;
          size_t nz_cap = std::max<size_t>(1, comp_nz_bound[comp_idx]);
          size_t tok_cap =
              nz_cap + (1 + (si->Se - si->Ss) / 16) * num_blocks;
          sti->tokens = Allocate<RefToken>(cinfo, tok_cap, JPOOL_IMAGE);
          sti->refbits = Allocate<uint8_t>(cinfo, nz_cap, JPOOL_IMAGE);
          sti->eobruns = Allocate<uint16_t>(
              cinfo, std::max<size_t>(1, num_blocks / 2), JPOOL_IMAGE);
          sti->restarts = Allocate<size_t>(cinfo, num_restarts, JPOOL_IMAGE);
        }
        std::stable_sort(
            wave2_scans.begin(), wave2_scans.end(), [&](int a, int b) {
              return m->scan_token_info[a].num_blocks >
                     m->scan_token_info[b].num_blocks;
            });
        std::atomic<size_t> next_w2(0);
        pool_ptr->RunN(
            std::min<size_t>(pool_ptr->NumThreads(), wave2_scans.size()),
            [&](size_t /*tid*/, size_t /*nt*/) {
              for (;;) {
                size_t k = next_w2.fetch_add(1, std::memory_order_relaxed);
                if (k >= wave2_scans.size()) break;
                int i = wave2_scans[k];
                HWY_DYNAMIC_DISPATCH(TokenizeACRefinementScanPreallocSIMD)(
                    cinfo, i, &m->scan_token_info[i]);
              }
            });
      }
      return;
    }
  }

  std::vector<int> processed(cinfo->num_scans);
  size_t max_refinement_tokens = 0;
  size_t num_refinement_bits = 0;
  int num_refinement_scans[kMaxComponents][DCTSIZE2] = {};
  int max_num_refinement_scans = 0;
  for (int i = 0; i < cinfo->num_scans; ++i) {
    const jpeg_scan_info* si = &cinfo->scan_info[i];
    ScanTokenInfo* sti = &m->scan_token_info[i];
    if (si->Ss > 0 && si->Ah == 0 && si->Al > 0) {
      int offset = m->ac_ctx_offset[i];
      int comp_idx = si->component_index[0];
      TokenizeScan(cinfo, i, offset, sti);
      processed[i] = 1;
      max_refinement_tokens += sti->num_future_nonzeros;
      for (int k = si->Ss; k <= si->Se; ++k) {
        num_refinement_scans[comp_idx][k] = si->Al;
      }
      max_num_refinement_scans = std::max(max_num_refinement_scans, si->Al);
      num_refinement_bits += sti->num_nonzeros;
    }
    if (si->Ss > 0 && si->Ah > 0) {
      int comp_idx = si->component_index[0];
      const jpeg_component_info* comp = &cinfo->comp_info[comp_idx];
      size_t num_blocks =
          static_cast<size_t>(comp->width_in_blocks) * comp->height_in_blocks;
      max_refinement_tokens += (1 + (si->Se - si->Ss) / 16) * num_blocks;
    }
  }
  if (max_refinement_tokens > 0) {
    m->next_refinement_token =
        Allocate<RefToken>(cinfo, max_refinement_tokens, JPOOL_IMAGE);
  }
  for (int j = 0; j < max_num_refinement_scans; ++j) {
    uint8_t* refinement_bits =
        Allocate<uint8_t>(cinfo, num_refinement_bits, JPOOL_IMAGE);
    m->next_refinement_bit = refinement_bits;
    size_t new_refinement_bits = 0;
    for (int i = 0; i < cinfo->num_scans; ++i) {
      const jpeg_scan_info* si = &cinfo->scan_info[i];
      int comp_idx = si->component_index[0];
      ScanTokenInfo* sti = &m->scan_token_info[i];
      if (si->Ss > 0 && si->Ah > 0 &&
          si->Ah == num_refinement_scans[comp_idx][si->Ss] - j) {
        int offset = m->ac_ctx_offset[i];
        TokenizeScan(cinfo, i, offset, sti);
        processed[i] = 1;
        new_refinement_bits += sti->num_nonzeros;
      }
    }
    JPEGLI_DASSERT(m->next_refinement_bit <=
                   refinement_bits + num_refinement_bits);
    num_refinement_bits += new_refinement_bits;
  }
  for (int i = 0; i < cinfo->num_scans; ++i) {
    if (processed[i]) {
      continue;
    }
    int offset = m->ac_ctx_offset[i];
    TokenizeScan(cinfo, i, offset, &m->scan_token_info[i]);
    processed[i] = 1;
  }
}

namespace {

struct Histogram {
  int count[kJpegHuffmanAlphabetSize];
  Histogram() { memset(count, 0, sizeof(count)); }
};

void BuildHistograms(j_compress_ptr cinfo, Histogram* histograms) {
  jpeg_comp_master* m = cinfo->master;
  size_t num_token_arrays = m->cur_token_array + 1;
  for (size_t i = 0; i < num_token_arrays; ++i) {
    Token* tokens = m->token_arrays[i].tokens;
    size_t num_tokens = m->token_arrays[i].num_tokens;
    for (size_t j = 0; j < num_tokens; ++j) {
      Token t = tokens[j];
      ++histograms[t.context].count[t.symbol];
    }
  }
  for (int i = 0; i < cinfo->num_scans; ++i) {
    const jpeg_scan_info& si = cinfo->scan_info[i];
    const ScanTokenInfo& sti = m->scan_token_info[i];
    if (si.Ss > 0 && si.Ah > 0) {
      int context = m->ac_ctx_offset[i];
      int* ac_histo = &histograms[context].count[0];
      for (size_t j = 0; j < sti.num_tokens; ++j) {
        ++ac_histo[sti.tokens[j].symbol & 253];
      }
    }
  }
}

struct JpegClusteredHistograms {
  std::vector<Histogram> histograms;
  std::vector<uint32_t> histogram_indexes;
  std::vector<uint32_t> slot_ids;
};

float HistogramCost(const Histogram& histo) {
  std::vector<uint32_t> counts(kJpegHuffmanAlphabetSize + 1);
  std::vector<uint8_t> depths(kJpegHuffmanAlphabetSize + 1);
  for (size_t i = 0; i < kJpegHuffmanAlphabetSize; ++i) {
    counts[i] = histo.count[i];
  }
  counts[kJpegHuffmanAlphabetSize] = 1;
  CreateHuffmanTree(counts.data(), counts.size(), kJpegHuffmanMaxBitLength,
                    depths.data());
  size_t header_bits = (1 + kJpegHuffmanMaxBitLength) * 8;
  size_t data_bits = 0;
  for (size_t i = 0; i < kJpegHuffmanAlphabetSize; ++i) {
    if (depths[i] > 0) {
      header_bits += 8;
      data_bits += static_cast<size_t>(counts[i]) * depths[i];
    }
  }
  return header_bits + data_bits;
}

void AddHistograms(const Histogram& a, const Histogram& b, Histogram* c) {
  for (size_t i = 0; i < kJpegHuffmanAlphabetSize; ++i) {
    c->count[i] = a.count[i] + b.count[i];
  }
}

bool IsEmptyHistogram(const Histogram& histo) {
  for (int count : histo.count) {
    if (count) return false;
  }
  return true;
}

void ClusterJpegHistograms(j_compress_ptr cinfo, const Histogram* histograms,
                           size_t num, JpegClusteredHistograms* clusters) {
  clusters->histogram_indexes.resize(num);
  std::vector<uint32_t> slot_histograms;
  std::vector<float> slot_costs;
  // Since not all jpeg decoders support the extended sequential mode, i.e. the
  // 0xff 0xc1 SOF marker, we will limit the number of clusters to 2 in
  // sequential mode, unless the quantization tables already require the
  // extended sequential mode.
  const bool force_baseline =
      !cinfo->progressive_mode && cinfo->master->force_baseline;

  for (size_t i = 0; i < num; ++i) {
    const Histogram& cur = histograms[i];
    if (IsEmptyHistogram(cur)) {
      continue;
    }
    size_t best_slot = slot_histograms.size();
    float best_cost = force_baseline && best_slot > 1
                          ? std::numeric_limits<float>::max()
                          : HistogramCost(cur);
    for (size_t j = 0; j < slot_histograms.size(); ++j) {
      size_t prev_idx = slot_histograms[j];
      const Histogram& prev = clusters->histograms[prev_idx];
      Histogram combined;
      AddHistograms(prev, cur, &combined);
      float combined_cost = HistogramCost(combined);
      float cost = combined_cost - slot_costs[j];
      if (cost < best_cost) {
        best_cost = cost;
        best_slot = j;
      }
    }
    if (best_slot == slot_histograms.size()) {
      // Create new histogram.
      size_t histogram_index = clusters->histograms.size();
      clusters->histograms.push_back(cur);
      clusters->histogram_indexes[i] = histogram_index;
      if (best_slot < 4) {
        // We have a free slot, so we put the new histogram there.
        slot_histograms.push_back(histogram_index);
        slot_costs.push_back(best_cost);
      } else {
        // TODO(szabadka) Find the best histogram to replace.
        best_slot = (clusters->slot_ids.back() + 1) % 4;
      }
      slot_histograms[best_slot] = histogram_index;
      slot_costs[best_slot] = best_cost;
      clusters->slot_ids.push_back(best_slot);
    } else {
      // Merge this histogram with a previous one.
      size_t histogram_index = slot_histograms[best_slot];
      const Histogram& prev = clusters->histograms[histogram_index];
      AddHistograms(prev, cur, &clusters->histograms[histogram_index]);
      clusters->histogram_indexes[i] = histogram_index;
      JPEGLI_CHECK(clusters->slot_ids[histogram_index] == best_slot);
      slot_costs[best_slot] += best_cost;
    }
  }
}

void CopyHuffmanTable(j_compress_ptr cinfo, int index, bool is_dc,
                      int* inv_slot_map, uint8_t* slot_id_map,
                      JHUFF_TBL* huffman_tables, size_t* num_huffman_tables) {
  const char* type = is_dc ? "DC" : "AC";
  if (index < 0 || index >= NUM_HUFF_TBLS) {
    JPEGLI_ERROR("Invalid %s Huffman table index %d", type, index);
  }
  // Check if we have already copied this Huffman table.
  int slot_idx = index + (is_dc ? 0 : NUM_HUFF_TBLS);
  if (inv_slot_map[slot_idx] != -1) {
    return;
  }
  inv_slot_map[slot_idx] = *num_huffman_tables;
  // Look up and validate Huffman table.
  JHUFF_TBL* table =
      is_dc ? cinfo->dc_huff_tbl_ptrs[index] : cinfo->ac_huff_tbl_ptrs[index];
  if (table == nullptr) {
    JPEGLI_ERROR("Missing %s Huffman table %d", type, index);
  }
  ValidateHuffmanTable(reinterpret_cast<j_common_ptr>(cinfo), table, is_dc);
  // Copy Huffman table to the end of the list and save slot id.
  slot_id_map[*num_huffman_tables] = index + (is_dc ? 0 : 0x10);
  memcpy(&huffman_tables[*num_huffman_tables], table, sizeof(JHUFF_TBL));
  ++(*num_huffman_tables);
}

void BuildJpegHuffmanTable(const Histogram& histo, JHUFF_TBL* table) {
  std::vector<uint32_t> counts(kJpegHuffmanAlphabetSize + 1);
  std::vector<uint8_t> depths(kJpegHuffmanAlphabetSize + 1);
  for (size_t j = 0; j < kJpegHuffmanAlphabetSize; ++j) {
    counts[j] = histo.count[j];
  }
  counts[kJpegHuffmanAlphabetSize] = 1;
  CreateHuffmanTree(counts.data(), counts.size(), kJpegHuffmanMaxBitLength,
                    depths.data());
  memset(table, 0, sizeof(JHUFF_TBL));
  for (size_t i = 0; i < kJpegHuffmanAlphabetSize; ++i) {
    if (depths[i] > 0) {
      ++table->bits[depths[i]];
    }
  }
  int offset[kJpegHuffmanMaxBitLength + 1] = {0};
  for (size_t i = 1; i <= kJpegHuffmanMaxBitLength; ++i) {
    offset[i] = offset[i - 1] + table->bits[i - 1];
  }
  for (size_t i = 0; i < kJpegHuffmanAlphabetSize; ++i) {
    if (depths[i] > 0) {
      table->huffval[offset[depths[i]]++] = i;
    }
  }
}

}  // namespace

void CopyHuffmanTables(j_compress_ptr cinfo) {
  jpeg_comp_master* m = cinfo->master;
  size_t max_huff_tables = 2 * cinfo->num_components;
  // Copy Huffman tables and save slot ids.
  m->huffman_tables = Allocate<JHUFF_TBL>(cinfo, max_huff_tables, JPOOL_IMAGE);
  m->slot_id_map = Allocate<uint8_t>(cinfo, max_huff_tables, JPOOL_IMAGE);
  m->num_huffman_tables = 0;
  int inv_slot_map[8] = {-1, -1, -1, -1, -1, -1, -1, -1};
  for (int c = 0; c < cinfo->num_components; ++c) {
    jpeg_component_info* comp = &cinfo->comp_info[c];
    CopyHuffmanTable(cinfo, comp->dc_tbl_no, /*is_dc=*/true, &inv_slot_map[0],
                     m->slot_id_map, m->huffman_tables, &m->num_huffman_tables);
    CopyHuffmanTable(cinfo, comp->ac_tbl_no, /*is_dc=*/false, &inv_slot_map[0],
                     m->slot_id_map, m->huffman_tables, &m->num_huffman_tables);
  }
  // Compute context map.
  size_t num_contexts = 4;
  for (int i = 0; i < cinfo->num_scans; ++i) {
    const jpeg_scan_info* si = &cinfo->scan_info[i];
    if (si->Se > 0) {
      num_contexts += si->comps_in_scan;
    }
  }
  num_contexts = std::max<size_t>(8, num_contexts);
  m->context_map = Allocate<uint8_t>(cinfo, num_contexts, JPOOL_IMAGE);
  memset(m->context_map, 0, num_contexts);
  for (int c = 0; c < cinfo->num_components; ++c) {
    m->context_map[c] = inv_slot_map[cinfo->comp_info[c].dc_tbl_no];
  }
  size_t ac_ctx = 4;
  for (int i = 0; i < cinfo->num_scans; ++i) {
    const jpeg_scan_info* si = &cinfo->scan_info[i];
    if (si->Se > 0) {
      for (int j = 0; j < si->comps_in_scan; ++j) {
        int c = si->component_index[j];
        if (c < 0 || c >= cinfo->num_components) {
          JPEGLI_ERROR("Invalid component index %d in scan", c);
        }
        jpeg_component_info* comp = &cinfo->comp_info[c];
        m->context_map[ac_ctx++] = inv_slot_map[comp->ac_tbl_no + 4];
      }
    }
  }
}

void OptimizeHuffmanCodes(j_compress_ptr cinfo) {
  jpeg_comp_master* m = cinfo->master;
  // Build DC and AC histograms.
  std::vector<Histogram> histograms(m->num_contexts);
  BuildHistograms(cinfo, histograms.data());

  // Cluster DC histograms.
  JpegClusteredHistograms dc_clusters;
  ClusterJpegHistograms(cinfo, histograms.data(), cinfo->num_components,
                        &dc_clusters);

  // Cluster AC histograms.
  JpegClusteredHistograms ac_clusters;
  ClusterJpegHistograms(cinfo, histograms.data() + 4, m->num_contexts - 4,
                        &ac_clusters);

  // Create Huffman tables and slot ids clusters.
  size_t num_dc_huff = dc_clusters.histograms.size();
  m->num_huffman_tables = num_dc_huff + ac_clusters.histograms.size();
  m->huffman_tables =
      Allocate<JHUFF_TBL>(cinfo, m->num_huffman_tables, JPOOL_IMAGE);
  m->slot_id_map = Allocate<uint8_t>(cinfo, m->num_huffman_tables, JPOOL_IMAGE);
  for (size_t i = 0; i < m->num_huffman_tables; ++i) {
    JHUFF_TBL huff_table = {};
    if (i < dc_clusters.histograms.size()) {
      m->slot_id_map[i] = i;
      BuildJpegHuffmanTable(dc_clusters.histograms[i], &huff_table);
    } else {
      m->slot_id_map[i] = 16 + ac_clusters.slot_ids[i - num_dc_huff];
      BuildJpegHuffmanTable(ac_clusters.histograms[i - num_dc_huff],
                            &huff_table);
    }
    memcpy(&m->huffman_tables[i], &huff_table, sizeof(huff_table));
  }

  // Create context map from clustered histogram indexes.
  m->context_map = Allocate<uint8_t>(cinfo, m->num_contexts, JPOOL_IMAGE);
  memset(m->context_map, 0, m->num_contexts);
  for (size_t i = 0; i < m->num_contexts; ++i) {
    if (i < static_cast<size_t>(cinfo->num_components)) {
      m->context_map[i] = dc_clusters.histogram_indexes[i];
    } else if (i >= 4) {
      m->context_map[i] = num_dc_huff + ac_clusters.histogram_indexes[i - 4];
    }
  }
}

namespace {

constexpr uint8_t kNumExtraBits[256] = {
    0,  1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,  //
    1,  1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,  //
    2,  1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,  //
    3,  1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,  //
    4,  1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,  //
    5,  1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,  //
    6,  1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,  //
    7,  1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,  //
    8,  1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,  //
    9,  1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,  //
    10, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,  //
    11, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,  //
    12, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,  //
    13, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,  //
    14, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,  //
    0,  1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,  //
};

void BuildHuffmanCodeTable(const JHUFF_TBL& table, HuffmanCodeTable* code) {
  int huff_code[kJpegHuffmanAlphabetSize];
  // +1 for a sentinel element.
  uint32_t huff_size[kJpegHuffmanAlphabetSize + 1];
  int p = 0;
  for (size_t l = 1; l <= kJpegHuffmanMaxBitLength; ++l) {
    int i = table.bits[l];
    while (i--) huff_size[p++] = l;
  }

  // Reuse sentinel element.
  int last_p = p;
  huff_size[last_p] = 0;

  int next_code = 0;
  uint32_t si = huff_size[0];
  p = 0;
  while (huff_size[p]) {
    while ((huff_size[p]) == si) {
      huff_code[p++] = next_code;
      next_code++;
    }
    next_code <<= 1;
    si++;
  }
  for (p = 0; p < last_p; p++) {
    int i = table.huffval[p];
    int nbits = kNumExtraBits[i];
    code->depth[i] = huff_size[p] + nbits;
    code->code[i] = huff_code[p] << nbits;
  }
}

}  // namespace

void InitEntropyCoder(j_compress_ptr cinfo) {
  jpeg_comp_master* m = cinfo->master;
  m->coding_tables =
      Allocate<HuffmanCodeTable>(cinfo, m->num_huffman_tables, JPOOL_IMAGE);
  for (size_t i = 0; i < m->num_huffman_tables; ++i) {
    HuffmanCodeTable* code = &m->coding_tables[i];
    memset(code, 0, sizeof(HuffmanCodeTable));
    BuildHuffmanCodeTable(m->huffman_tables[i], code);
  }
}

namespace {

std::vector<std::vector<CandidateScan>> BuildCandidateACScripts(bool is_luma) {
  std::vector<std::vector<CandidateScan>> scripts;
  auto add_partition = [&](const std::vector<std::pair<uint8_t, uint8_t>>& bands,
                           uint8_t depth) {
    std::vector<CandidateScan> s;
    for (const auto& b : bands) {
      s.push_back({b.first, b.second, 0, depth});
    }
    for (int al = depth; al > 0; --al) {
      s.push_back({1, 63, static_cast<uint8_t>(al), static_cast<uint8_t>(al - 1)});
    }
    scripts.push_back(std::move(s));
  };

  if (is_luma) {
    const std::vector<std::vector<std::pair<uint8_t, uint8_t>>> parts = {
        {{1, 63}},
        {{1, 5}, {6, 63}},
        {{1, 2}, {3, 63}},
        {{1, 2}, {3, 9}, {10, 63}},
        {{1, 8}, {9, 63}},
        {{1, 5}, {6, 17}, {18, 63}},
        {{1, 3}, {4, 12}, {13, 63}},
    };
    for (uint8_t depth : {0, 1, 2}) {
      for (const auto& p : parts) add_partition(p, depth);
    }
    // Include jpegli's native -p 2 hybrid scripts so -p 3 is always <= -p 2.
    scripts.push_back({{1, 2, 0, 0}, {3, 63, 0, 2}, {3, 63, 2, 1}, {3, 63, 1, 0}});
    scripts.push_back({{1, 2, 0, 0}, {3, 63, 0, 1}, {3, 63, 1, 0}});
    scripts.push_back({{1, 5, 0, 0}, {6, 63, 0, 1}, {6, 63, 1, 0}});
    scripts.push_back({{1, 5, 0, 0}, {6, 63, 0, 2}, {6, 63, 2, 1}, {6, 63, 1, 0}});
  } else {
    const std::vector<std::vector<std::pair<uint8_t, uint8_t>>> parts = {
        {{1, 63}},
        {{1, 5}, {6, 63}},
        {{1, 2}, {3, 63}},
    };
    for (uint8_t depth : {0, 1}) {
      for (const auto& p : parts) add_partition(p, depth);
    }
    scripts.push_back({{1, 2, 0, 0}, {3, 63, 0, 2}, {3, 63, 2, 1}, {3, 63, 1, 0}});
    scripts.push_back({{1, 2, 0, 0}, {3, 63, 0, 1}, {3, 63, 1, 0}});
    scripts.push_back({{1, 5, 0, 0}, {6, 63, 0, 1}, {6, 63, 1, 0}});
  }
  return scripts;
}

}  // namespace

void OptimizeProgressiveScanScript(j_compress_ptr cinfo) {
  jpeg_comp_master* m = cinfo->master;
  static constexpr size_t kRaceStride = 2;

  std::vector<jpeg_scan_info> new_scans;
  // DC scan(s): interleave for 4:4:4 (max_h == 1 && max_v == 1), separate otherwise.
  const bool interleave_dc =
      (cinfo->max_h_samp_factor == 1 && cinfo->max_v_samp_factor == 1);
  const int dc_comps = interleave_dc ? MAX_COMPS_IN_SCAN : 1;
  for (int c = 0; c < cinfo->num_components; c += dc_comps) {
    jpeg_scan_info si = {};
    si.Ss = 0;
    si.Se = 0;
    si.Ah = 0;
    si.Al = 0;
    si.comps_in_scan = std::min(dc_comps, cinfo->num_components - c);
    for (int j = 0; j < si.comps_in_scan; ++j) {
      si.component_index[j] = c + j;
    }
    new_scans.push_back(si);
  }

  const int ncomp = cinfo->num_components;
  struct CompOptState {
    size_t stride = 1;
    size_t sampled_restart = 0;
    std::vector<PreparedACBlock> sample;
    std::vector<std::vector<CandidateScan>> candidates;
    std::vector<CandidateScan> first_groups[4];
    std::vector<uint64_t> first_group_costs[4];
    std::vector<CandidateScan> ref_scans;
    std::vector<uint64_t> ref_costs;
  };
  std::vector<CompOptState> comps(ncomp);
  size_t total_all_blocks = 0;
  for (int c = 0; c < ncomp; ++c) {
    const jpeg_component_info* comp = &cinfo->comp_info[c];
    const size_t total_blocks =
        static_cast<size_t>(comp->height_in_blocks) * comp->width_in_blocks;
    total_all_blocks += total_blocks;
    auto& st = comps[c];
    st.stride = total_blocks > 256 ? kRaceStride : 1;
    st.sample.resize(DivCeil(total_blocks, st.stride));

    size_t restart_interval = 0;
    if (cinfo->restart_in_rows <= 0) {
      restart_interval = cinfo->restart_interval;
    } else {
      restart_interval = std::min<size_t>(
          static_cast<size_t>(comp->width_in_blocks) * cinfo->restart_in_rows,
          65535u);
    }
    st.sampled_restart =
        restart_interval > 0 ? DivCeil(restart_interval, st.stride) : 0;
    st.candidates = BuildCandidateACScripts(c == 0);
    for (const auto& script : st.candidates) {
      for (const auto& sc : script) {
        if (sc.ah == 0 && sc.al < 4) {
          auto& grp = st.first_groups[sc.al];
          if (std::find(grp.begin(), grp.end(), sc) == grp.end()) {
            grp.push_back(sc);
          }
        } else {
          if (std::find(st.ref_scans.begin(), st.ref_scans.end(), sc) ==
              st.ref_scans.end()) {
            st.ref_scans.push_back(sc);
          }
        }
      }
    }
    st.ref_costs.assign(st.ref_scans.size(), 0);
  }

  ScopedThreadPool* pool_ptr = (total_all_blocks >= 4096)
                                   ? GetOrCreateEncodeThreadPool(cinfo, 12)
                                   : nullptr;
  auto run_parallel = [&](auto&& fn) {
    if (pool_ptr && pool_ptr->NumThreads() > 1) {
      pool_ptr->Run(std::forward<decltype(fn)>(fn));
    } else {
      fn(0, 1);
    }
  };

  // Phase 1: Prepare AC bitmasks/bit-lengths in parallel across rows.
  run_parallel([&](size_t tid, size_t nt) {
    for (int c = 0; c < ncomp; ++c) {
      const jpeg_component_info* comp = &cinfo->comp_info[c];
      const JDIMENSION h = comp->height_in_blocks;
      const JDIMENSION y0 =
          static_cast<JDIMENSION>((static_cast<uint64_t>(h) * tid) / nt);
      const JDIMENSION y1 =
          static_cast<JDIMENSION>((static_cast<uint64_t>(h) * (tid + 1)) / nt);
      if (y0 < y1) {
        HWY_DYNAMIC_DISPATCH(PrepareACSampleSIMD)(
            cinfo, c, comps[c].stride, y0, y1, comps[c].sample.data());
      }
    }
  });

  // Phase 2: Cost all unique first-AC groups and refinement scans in parallel
  // (luma tasks queued first so heavy work starts immediately).
  struct CostTask {
    int c;
    int al;  // >= 0 for first_groups[al], -1 for ref_scans[idx]
    size_t ref_idx;
  };
  std::vector<CostTask> tasks;
  tasks.reserve(32);
  for (int c = 0; c < ncomp; ++c) {
    for (int al = 0; al < 4; ++al) {
      if (!comps[c].first_groups[al].empty()) {
        tasks.push_back({c, al, 0});
      }
    }
    for (size_t r = 0; r < comps[c].ref_scans.size(); ++r) {
      tasks.push_back({c, -1, r});
    }
  }
  std::atomic<size_t> next_task(0);
  run_parallel([&](size_t /*tid*/, size_t /*nt*/) {
    for (;;) {
      size_t idx = next_task.fetch_add(1, std::memory_order_relaxed);
      if (idx >= tasks.size()) break;
      const CostTask& t = tasks[idx];
      auto& st = comps[t.c];
      if (t.al >= 0) {
        HWY_DYNAMIC_DISPATCH(CostFirstACScansSinglePassSIMD)(
            st.sample, st.first_groups[t.al], st.sampled_restart, st.stride,
            &st.first_group_costs[t.al]);
      } else {
        st.ref_costs[t.ref_idx] = HWY_DYNAMIC_DISPATCH(CostACScanSIMD)(
            st.sample, st.ref_scans[t.ref_idx], st.sampled_restart, st.stride);
      }
    }
  });

  // Phase 3: Deterministic script selection using the precomputed scan costs.
  for (int c = 0; c < ncomp; ++c) {
    const auto& st = comps[c];
    std::vector<std::pair<CandidateScan, uint64_t>> cache;
    cache.reserve(64);
    for (int al = 0; al < 4; ++al) {
      for (size_t i = 0; i < st.first_groups[al].size(); ++i) {
        cache.emplace_back(st.first_groups[al][i], st.first_group_costs[al][i]);
      }
    }
    for (size_t r = 0; r < st.ref_scans.size(); ++r) {
      cache.emplace_back(st.ref_scans[r], st.ref_costs[r]);
    }
    const auto get_cost = [&](const CandidateScan& sc) -> uint64_t {
      for (const auto& entry : cache) {
        if (entry.first == sc) return entry.second;
      }
      return 0;
    };

    uint64_t best_cost = std::numeric_limits<uint64_t>::max();
    size_t best_idx = 0;
    for (size_t i = 0; i < st.candidates.size(); ++i) {
      uint64_t total = 0;
      for (const auto& sc : st.candidates[i]) {
        total += get_cost(sc);
      }
      if (total < best_cost) {
        best_cost = total;
        best_idx = i;
      }
    }

    for (const auto& sc : st.candidates[best_idx]) {
      jpeg_scan_info si = {};
      si.comps_in_scan = 1;
      si.component_index[0] = c;
      si.Ss = sc.ss;
      si.Se = sc.se;
      si.Ah = sc.ah;
      si.Al = sc.al;
      new_scans.push_back(si);
    }
  }

  // Keep script_space in JPOOL_PERMANENT (matching SetDefaultScanScript) so
  // reusing cinfo across encodes cannot leave cinfo->scan_info pointing to
  // freed JPOOL_IMAGE memory; reuse existing capacity to avoid permanent growth.
  const int num_new_scans = static_cast<int>(new_scans.size());
  if (cinfo->script_space == nullptr ||
      num_new_scans > cinfo->script_space_size) {
    cinfo->script_space_size = num_new_scans;
    cinfo->script_space =
        Allocate<jpeg_scan_info>(cinfo, cinfo->script_space_size);
  }
  memcpy(cinfo->script_space, new_scans.data(),
         new_scans.size() * sizeof(jpeg_scan_info));
  cinfo->scan_info = cinfo->script_space;
  cinfo->num_scans = num_new_scans;

  // Reallocate token_arrays for the chosen scan count so small images cannot
  // overflow the initial allocation made for the default scan script.
  const int ysize_blocks = DivCeil(cinfo->image_height, DCTSIZE);
  const int num_token_arrays = cinfo->num_scans * ysize_blocks;
  m->token_arrays =
      Allocate<TokenArray>(cinfo, num_token_arrays, JPOOL_IMAGE);
  memset(m->token_arrays, 0, num_token_arrays * sizeof(TokenArray));
  m->cur_token_array = 0;
  m->num_tokens = 0;
  m->total_num_tokens = 0;

  // Rebuild scan_token_info, ac_ctx_offset, and num_contexts for the chosen script.
  m->scan_token_info =
      Allocate<ScanTokenInfo>(cinfo, cinfo->num_scans, JPOOL_IMAGE);
  memset(m->scan_token_info, 0, cinfo->num_scans * sizeof(ScanTokenInfo));
  m->ac_ctx_offset = Allocate<uint8_t>(cinfo, cinfo->num_scans, JPOOL_IMAGE);
  size_t num_ac_contexts = 0;
  for (int i = 0; i < cinfo->num_scans; ++i) {
    const jpeg_scan_info* scan_info = &cinfo->scan_info[i];
    m->ac_ctx_offset[i] = 4 + num_ac_contexts;
    if (scan_info->Se > 0) {
      num_ac_contexts += scan_info->comps_in_scan;
    }
    ScanTokenInfo* sti = &m->scan_token_info[i];
    if (scan_info->comps_in_scan == 1) {
      int comp_idx = scan_info->component_index[0];
      jpeg_component_info* comp = &cinfo->comp_info[comp_idx];
      sti->MCUs_per_row = comp->width_in_blocks;
      sti->MCU_rows_in_scan = comp->height_in_blocks;
      sti->blocks_in_MCU = 1;
    } else {
      sti->MCUs_per_row =
          DivCeil(cinfo->image_width, DCTSIZE * cinfo->max_h_samp_factor);
      sti->MCU_rows_in_scan =
          DivCeil(cinfo->image_height, DCTSIZE * cinfo->max_v_samp_factor);
      sti->blocks_in_MCU = 0;
      for (int j = 0; j < scan_info->comps_in_scan; ++j) {
        int comp_idx = scan_info->component_index[j];
        jpeg_component_info* comp = &cinfo->comp_info[comp_idx];
        sti->blocks_in_MCU +=
            static_cast<size_t>(comp->h_samp_factor) * comp->v_samp_factor;
      }
    }
    size_t num_MCUs = sti->MCU_rows_in_scan * sti->MCUs_per_row;
    sti->num_blocks = num_MCUs * sti->blocks_in_MCU;
    if (cinfo->restart_in_rows <= 0) {
      sti->restart_interval = cinfo->restart_interval;
    } else {
      sti->restart_interval =
          std::min<size_t>(sti->MCUs_per_row * cinfo->restart_in_rows, 65535u);
    }
    sti->num_restarts = sti->restart_interval > 0
                            ? DivCeil(num_MCUs, sti->restart_interval)
                            : 1;
    sti->restarts = Allocate<size_t>(cinfo, sti->num_restarts, JPOOL_IMAGE);
  }
  m->num_contexts = 4 + num_ac_contexts;
}

}  // namespace jpegli
#endif  // HWY_ONCE
