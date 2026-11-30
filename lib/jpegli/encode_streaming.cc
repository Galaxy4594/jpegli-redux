// Copyright (c) the JPEG XL Project Authors.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd

#include "lib/jpegli/encode_streaming.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#include "lib/base/compiler_specific.h"
#include "lib/jpegli/bit_writer.h"
#include "lib/jpegli/bitstream.h"
#include "lib/jpegli/common.h"
#include "lib/jpegli/common_internal.h"
#include "lib/jpegli/encode_internal.h"
#include "lib/jpegli/entropy_coding.h"
#include "lib/jpegli/memory_manager.h"
#include "lib/jpegli/scoped_thread_pool.h"

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "lib/jpegli/encode_streaming.cc"
#include <hwy/foreach_target.h>
#include <hwy/highway.h>

#include "lib/jpegli/dct-inl.h"
#include "lib/jpegli/entropy_coding-inl.h"

HWY_BEFORE_NAMESPACE();
namespace jpegli {
namespace HWY_NAMESPACE {

static const int kStreamingModeCoefficients = 0;
static const int kStreamingModeTokens = 1;
static const int kStreamingModeBits = 2;

namespace {
void ZigZagShuffle(int32_t* JPEGLI_RESTRICT block) {
  // TODO(szabadka) SIMDify this.
  int32_t tmp[DCTSIZE2];
  tmp[0] = block[0];
  tmp[1] = block[1];
  tmp[2] = block[8];
  tmp[3] = block[16];
  tmp[4] = block[9];
  tmp[5] = block[2];
  tmp[6] = block[3];
  tmp[7] = block[10];
  tmp[8] = block[17];
  tmp[9] = block[24];
  tmp[10] = block[32];
  tmp[11] = block[25];
  tmp[12] = block[18];
  tmp[13] = block[11];
  tmp[14] = block[4];
  tmp[15] = block[5];
  tmp[16] = block[12];
  tmp[17] = block[19];
  tmp[18] = block[26];
  tmp[19] = block[33];
  tmp[20] = block[40];
  tmp[21] = block[48];
  tmp[22] = block[41];
  tmp[23] = block[34];
  tmp[24] = block[27];
  tmp[25] = block[20];
  tmp[26] = block[13];
  tmp[27] = block[6];
  tmp[28] = block[7];
  tmp[29] = block[14];
  tmp[30] = block[21];
  tmp[31] = block[28];
  tmp[32] = block[35];
  tmp[33] = block[42];
  tmp[34] = block[49];
  tmp[35] = block[56];
  tmp[36] = block[57];
  tmp[37] = block[50];
  tmp[38] = block[43];
  tmp[39] = block[36];
  tmp[40] = block[29];
  tmp[41] = block[22];
  tmp[42] = block[15];
  tmp[43] = block[23];
  tmp[44] = block[30];
  tmp[45] = block[37];
  tmp[46] = block[44];
  tmp[47] = block[51];
  tmp[48] = block[58];
  tmp[49] = block[59];
  tmp[50] = block[52];
  tmp[51] = block[45];
  tmp[52] = block[38];
  tmp[53] = block[31];
  tmp[54] = block[39];
  tmp[55] = block[46];
  tmp[56] = block[53];
  tmp[57] = block[60];
  tmp[58] = block[61];
  tmp[59] = block[54];
  tmp[60] = block[47];
  tmp[61] = block[55];
  tmp[62] = block[62];
  tmp[63] = block[63];
  memcpy(block, tmp, DCTSIZE2 * sizeof(tmp[0]));
}
}  // namespace

template <int kMode>
void ProcessiMCURow(j_compress_ptr cinfo) {
  jpeg_comp_master* m = cinfo->master;
  JpegBitWriter* bw = &m->bw;
  int xsize_mcus = DivCeil(cinfo->image_width, 8 * cinfo->max_h_samp_factor);
  int ysize_mcus = DivCeil(cinfo->image_height, 8 * cinfo->max_v_samp_factor);
  size_t mcu_y = m->next_iMCU_row;
  int32_t* block = m->block_tmp;
  int32_t* symbols = m->block_tmp + DCTSIZE2;
  int32_t* nonzero_idx = m->block_tmp + 3 * DCTSIZE2;
  coeff_t* JPEGLI_RESTRICT last_dc_coeff = m->last_dc_coeff;
  const bool pass1_raw = (m->psnr_target > 0 || m->trellis_rdoq);
  bool adaptive_quant = m->use_adaptive_quantization && !pass1_raw;
  JBLOCKARRAY blocks[kMaxComponents];
  if (kMode == kStreamingModeCoefficients) {
    for (int c = 0; c < cinfo->num_components; ++c) {
      jpeg_component_info* comp = &cinfo->comp_info[c];
      int by0 = mcu_y * comp->v_samp_factor;
      int block_rows_left = comp->height_in_blocks - by0;
      int max_block_rows = std::min(comp->v_samp_factor, block_rows_left);
      blocks[c] = (*cinfo->mem->access_virt_barray)(
          reinterpret_cast<j_common_ptr>(cinfo), m->coeff_buffers[c], by0,
          max_block_rows, true);
    }
  }
  if (kMode == kStreamingModeTokens) {
    TokenArray* ta = &m->token_arrays[m->cur_token_array];
    int max_tokens_per_mcu_row = MaxNumTokensPerMCURow(cinfo);
    if (ta->num_tokens + max_tokens_per_mcu_row > m->num_tokens) {
      if (ta->tokens) {
        m->total_num_tokens += ta->num_tokens;
        ++m->cur_token_array;
        ta = &m->token_arrays[m->cur_token_array];
      }
      m->num_tokens =
          EstimateNumTokens(cinfo, mcu_y, ysize_mcus, m->total_num_tokens,
                            max_tokens_per_mcu_row);
      ta->tokens = Allocate<Token>(cinfo, m->num_tokens, JPOOL_IMAGE);
      m->next_token = ta->tokens;
    }
  }
  const float* imcu_start[kMaxComponents];
  for (int c = 0; c < cinfo->num_components; ++c) {
    jpeg_component_info* comp = &cinfo->comp_info[c];
    imcu_start[c] = m->raw_data[c]->Row(mcu_y * comp->v_samp_factor * DCTSIZE);
  }
  const float* qf = nullptr;
  if (adaptive_quant) {
    qf = m->quant_field.Row(0);
  }
  HuffmanCodeTable* dc_code = nullptr;
  HuffmanCodeTable* ac_code = nullptr;
  HWY_ALIGN float clip_qmc_buf[DCTSIZE2];
  const float* luma_clip_qmc = nullptr;
  if (pass1_raw && m->trellis_rdoq && m->wasserstein_quant &&
      cinfo->num_components > 0) {
    const jpeg_component_info* ycomp = &cinfo->comp_info[0];
    if (cinfo->quant_tbl_ptrs[ycomp->quant_tbl_no] != nullptr) {
      const JQUANT_TBL* qt = cinfo->quant_tbl_ptrs[ycomp->quant_tbl_no];
      for (int k = 0; k < DCTSIZE2; ++k) {
        clip_qmc_buf[k] = 8.0f / static_cast<float>(qt->quantval[k]);
      }
      luma_clip_qmc = clip_qmc_buf;
    }
  }
  const size_t qf_stride = m->quant_field.stride();
  if (kMode == kStreamingModeCoefficients && xsize_mcus >= 64) {
    ScopedThreadPool* pool_ptr = GetOrCreateEncodeThreadPool(cinfo, 12);
    const size_t active_threads =
        (pool_ptr && pool_ptr->NumThreads() > 1)
            ? std::min<size_t>(pool_ptr->NumThreads(), 6)
            : 1;
    if (active_threads > 1) {
      struct DcCandidate {
        float dc;
        float thr;
      };
      size_t blocks_per_mcu = 0;
      for (int c = 0; c < cinfo->num_components; ++c) {
        blocks_per_mcu += static_cast<size_t>(cinfo->comp_info[c].v_samp_factor) *
                          cinfo->comp_info[c].h_samp_factor;
      }
      thread_local std::vector<DcCandidate> dc_cands_storage;
      dc_cands_storage.resize(static_cast<size_t>(xsize_mcus) * blocks_per_mcu);
      DcCandidate* const dc_cands = dc_cands_storage.data();
      pool_ptr->RunN(active_threads, [&](size_t tid, size_t nt) {
        const int x0 = static_cast<int>((static_cast<uint64_t>(xsize_mcus) * tid) / nt);
        const int x1 = static_cast<int>((static_cast<uint64_t>(xsize_mcus) * (tid + 1)) / nt);
        HWY_ALIGN float local_dct_buf[2 * DCTSIZE2];
        HWY_ALIGN int32_t local_block[DCTSIZE2];
        HWY_ALIGN JCOEF t[DCTSIZE2];
        const HWY_CAPPED(int32_t, 8) d32;
        const Rebind<int16_t, decltype(d32)> d16;
        const size_t N32 = Lanes(d32);
        const auto vmin = Set(d32, -32767);
        const auto vmax = Set(d32, 32767);
        for (int mcu_x = x0; mcu_x < x1; ++mcu_x) {
          size_t slot = static_cast<size_t>(mcu_x) * blocks_per_mcu;
          for (int c = 0; c < cinfo->num_components; ++c) {
            const jpeg_component_info* comp = &cinfo->comp_info[c];
            const float* JPEGLI_RESTRICT qmc = m->quant_mul[c];
            const float* clip_qmc = (c == 0) ? luma_clip_qmc : nullptr;
            const size_t stride = m->raw_data[c]->stride();
            const int h_factor = m->h_factor[c];
            const float* zero_bias_offset = m->zero_bias_offset[c];
            const float* zero_bias_mul = m->zero_bias_mul[c];
            float aq_strength = 0.0f;
            for (int iy = 0; iy < comp->v_samp_factor; ++iy) {
              for (int ix = 0; ix < comp->h_samp_factor; ++ix, ++slot) {
                size_t by = mcu_y * comp->v_samp_factor + iy;
                size_t bx = mcu_x * comp->h_samp_factor + ix;
                if (bx >= comp->width_in_blocks ||
                    by >= comp->height_in_blocks) {
                  continue;
                }
                if (adaptive_quant) {
                  aq_strength = qf[iy * qf_stride + bx * h_factor];
                }
                const float* pixels =
                    imcu_start[c] + (iy * stride + bx) * DCTSIZE;
                if (pass1_raw && m->text_block_map[c] != nullptr) {
                  m->text_block_map[c][by * comp->width_in_blocks + bx] =
                      ComputeTextBlockFlags(pixels, stride, c == 0);
                }
                float dc = 0.0f;
                float dc_thr = 0.0f;
                ComputeCoefficientBlockNoDC(
                    pixels, stride, qmc, aq_strength, zero_bias_offset,
                    zero_bias_mul, pass1_raw ? false : m->energy_based_rdoq,
                    pass1_raw ? false : m->wasserstein_quant, local_dct_buf,
                    local_block, &dc, &dc_thr, clip_qmc);
                dc_cands[slot] = {dc, dc_thr};
                local_block[0] = 0;
                JCOEF* JPEGLI_RESTRICT cblock = &blocks[c][iy][bx][0];
                for (size_t k = 0; k < DCTSIZE2; k += N32) {
                  auto v = Clamp(LoadU(d32, local_block + k), vmin, vmax);
                  Store(DemoteTo(d16, v), d16, t + k);
                }
                cblock[1] = t[1];   cblock[2] = t[8];   cblock[3] = t[16];
                cblock[4] = t[9];   cblock[5] = t[2];   cblock[6] = t[3];   cblock[7] = t[10];
                cblock[8] = t[17];  cblock[9] = t[24];  cblock[10] = t[32]; cblock[11] = t[25];
                cblock[12] = t[18]; cblock[13] = t[11]; cblock[14] = t[4];  cblock[15] = t[5];
                cblock[16] = t[12]; cblock[17] = t[19]; cblock[18] = t[26]; cblock[19] = t[33];
                cblock[20] = t[40]; cblock[21] = t[48]; cblock[22] = t[41]; cblock[23] = t[34];
                cblock[24] = t[27]; cblock[25] = t[20]; cblock[26] = t[13]; cblock[27] = t[6];
                cblock[28] = t[7];  cblock[29] = t[14]; cblock[30] = t[21]; cblock[31] = t[28];
                cblock[32] = t[35]; cblock[33] = t[42]; cblock[34] = t[49]; cblock[35] = t[56];
                cblock[36] = t[57]; cblock[37] = t[50]; cblock[38] = t[43]; cblock[39] = t[36];
                cblock[40] = t[29]; cblock[41] = t[22]; cblock[42] = t[15]; cblock[43] = t[23];
                cblock[44] = t[30]; cblock[45] = t[37]; cblock[46] = t[44]; cblock[47] = t[51];
                cblock[48] = t[58]; cblock[49] = t[59]; cblock[50] = t[52]; cblock[51] = t[45];
                cblock[52] = t[38]; cblock[53] = t[31]; cblock[54] = t[39]; cblock[55] = t[46];
                cblock[56] = t[53]; cblock[57] = t[60]; cblock[58] = t[61]; cblock[59] = t[54];
                cblock[60] = t[47]; cblock[61] = t[55]; cblock[62] = t[62]; cblock[63] = t[63];
              }
            }
          }
        }
      });
      // Resolve sequential DC zero-bias in exact MCU order (bit-identical).
      size_t slot = 0;
      for (int mcu_x = 0; mcu_x < xsize_mcus; ++mcu_x) {
        for (int c = 0; c < cinfo->num_components; ++c) {
          const jpeg_component_info* comp = &cinfo->comp_info[c];
          coeff_t ldc = last_dc_coeff[c];
          for (int iy = 0; iy < comp->v_samp_factor; ++iy) {
            for (int ix = 0; ix < comp->h_samp_factor; ++ix, ++slot) {
              size_t by = mcu_y * comp->v_samp_factor + iy;
              size_t bx = mcu_x * comp->h_samp_factor + ix;
              if (bx >= comp->width_in_blocks || by >= comp->height_in_blocks) {
                continue;
              }
              const DcCandidate& cand = dc_cands[slot];
              int32_t dc_q = (std::abs(cand.dc - ldc) < cand.thr)
                                 ? static_cast<int32_t>(ldc)
                                 : static_cast<int32_t>(std::round(cand.dc));
              blocks[c][iy][bx][0] = static_cast<JCOEF>(
                  std::max<int32_t>(-32767, std::min<int32_t>(32767, dc_q)));
              ldc = static_cast<coeff_t>(dc_q);
            }
          }
          last_dc_coeff[c] = ldc;
        }
      }
      return;
    }
  }
  for (int mcu_x = 0; mcu_x < xsize_mcus; ++mcu_x) {
    for (int c = 0; c < cinfo->num_components; ++c) {
      jpeg_component_info* comp = &cinfo->comp_info[c];
      if (kMode == kStreamingModeBits) {
        dc_code = &m->coding_tables[m->context_map[c]];
        ac_code = &m->coding_tables[m->context_map[c + 4]];
      }
      float* JPEGLI_RESTRICT qmc = m->quant_mul[c];
      const float* clip_qmc = (c == 0) ? luma_clip_qmc : nullptr;
      const size_t stride = m->raw_data[c]->stride();
      const int h_factor = m->h_factor[c];
      const float* zero_bias_offset = m->zero_bias_offset[c];
      const float* zero_bias_mul = m->zero_bias_mul[c];
      float aq_strength = 0.0f;
      for (int iy = 0; iy < comp->v_samp_factor; ++iy) {
        for (int ix = 0; ix < comp->h_samp_factor; ++ix) {
          size_t by = mcu_y * comp->v_samp_factor + iy;
          size_t bx = mcu_x * comp->h_samp_factor + ix;
          if (bx >= comp->width_in_blocks || by >= comp->height_in_blocks) {
            if (kMode == kStreamingModeTokens) {
              *m->next_token++ = Token(c, 0, 0);
              *m->next_token++ = Token(c + 4, 0, 0);
            } else if (kMode == kStreamingModeBits) {
              WriteBits(bw, dc_code->depth[0], dc_code->code[0]);
              WriteBits(bw, ac_code->depth[0], ac_code->code[0]);
            }
            continue;
          }
          if (adaptive_quant) {
            aq_strength = qf[iy * qf_stride + bx * h_factor];
          }
          const float* pixels = imcu_start[c] + (iy * stride + bx) * DCTSIZE;
          if (pass1_raw && m->text_block_map[c] != nullptr) {
            m->text_block_map[c][by * comp->width_in_blocks + bx] =
                ComputeTextBlockFlags(pixels, stride, c == 0);
          }
          ComputeCoefficientBlock(pixels, stride, qmc, last_dc_coeff[c],
                                  aq_strength, zero_bias_offset, zero_bias_mul,
                                  pass1_raw ? false : m->energy_based_rdoq,
                                  pass1_raw ? false : m->wasserstein_quant,
                                  m->dct_buffer, block, clip_qmc);
          if (kMode == kStreamingModeCoefficients) {
            JCOEF* JPEGLI_RESTRICT cblock = &blocks[c][iy][bx][0];
            HWY_ALIGN JCOEF t[DCTSIZE2];
            const HWY_CAPPED(int32_t, 8) d32;
            const Rebind<int16_t, decltype(d32)> d16;
            const size_t N32 = Lanes(d32);
            const auto vmin = Set(d32, -32767);
            const auto vmax = Set(d32, 32767);
            for (size_t k = 0; k < DCTSIZE2; k += N32) {
              auto v = Clamp(LoadU(d32, block + k), vmin, vmax);
              Store(DemoteTo(d16, v), d16, t + k);
            }
            cblock[0] = t[0];   cblock[1] = t[1];   cblock[2] = t[8];   cblock[3] = t[16];
            cblock[4] = t[9];   cblock[5] = t[2];   cblock[6] = t[3];   cblock[7] = t[10];
            cblock[8] = t[17];  cblock[9] = t[24];  cblock[10] = t[32]; cblock[11] = t[25];
            cblock[12] = t[18]; cblock[13] = t[11]; cblock[14] = t[4];  cblock[15] = t[5];
            cblock[16] = t[12]; cblock[17] = t[19]; cblock[18] = t[26]; cblock[19] = t[33];
            cblock[20] = t[40]; cblock[21] = t[48]; cblock[22] = t[41]; cblock[23] = t[34];
            cblock[24] = t[27]; cblock[25] = t[20]; cblock[26] = t[13]; cblock[27] = t[6];
            cblock[28] = t[7];  cblock[29] = t[14]; cblock[30] = t[21]; cblock[31] = t[28];
            cblock[32] = t[35]; cblock[33] = t[42]; cblock[34] = t[49]; cblock[35] = t[56];
            cblock[36] = t[57]; cblock[37] = t[50]; cblock[38] = t[43]; cblock[39] = t[36];
            cblock[40] = t[29]; cblock[41] = t[22]; cblock[42] = t[15]; cblock[43] = t[23];
            cblock[44] = t[30]; cblock[45] = t[37]; cblock[46] = t[44]; cblock[47] = t[51];
            cblock[48] = t[58]; cblock[49] = t[59]; cblock[50] = t[52]; cblock[51] = t[45];
            cblock[52] = t[38]; cblock[53] = t[31]; cblock[54] = t[39]; cblock[55] = t[46];
            cblock[56] = t[53]; cblock[57] = t[60]; cblock[58] = t[61]; cblock[59] = t[54];
            cblock[60] = t[47]; cblock[61] = t[55]; cblock[62] = t[62]; cblock[63] = t[63];
          } else {
            const HWY_CAPPED(int32_t, 8) d32;
            const size_t N32 = Lanes(d32);
            const auto vmin = Set(d32, -32767);
            const auto vmax = Set(d32, 32767);
            for (size_t k = 0; k < DCTSIZE2; k += N32) {
              StoreU(Clamp(LoadU(d32, block + k), vmin, vmax), d32, block + k);
            }
          }
          int32_t dc = std::max<int32_t>(-32767, std::min<int32_t>(32767, block[0]));
          block[0] = dc - last_dc_coeff[c];
          last_dc_coeff[c] = static_cast<JCOEF>(dc);
          if (kMode == kStreamingModeTokens) {
            ComputeTokensForBlock<int32_t, false>(block, 0, c, c + 4,
                                                  &m->next_token);
          } else if (kMode == kStreamingModeBits) {
            ZigZagShuffle(block);
            const int num_nonzeros = CompactBlock(block, nonzero_idx);
            const bool emit_eob = nonzero_idx[num_nonzeros - 1] < 1008;
            ComputeSymbols(num_nonzeros, nonzero_idx, block, symbols);
            WriteBlock(symbols, block, num_nonzeros, emit_eob, dc_code, ac_code,
                       bw);
          }
        }
      }
    }
  }
  if (kMode == kStreamingModeTokens) {
    TokenArray* ta = &m->token_arrays[m->cur_token_array];
    ta->num_tokens = m->next_token - ta->tokens;
    ScanTokenInfo* sti = &m->scan_token_info[0];
    sti->num_tokens = m->total_num_tokens + ta->num_tokens;
    sti->restarts[0] = sti->num_tokens;
  }
}

void ComputeCoefficientsForiMCURow(j_compress_ptr cinfo) {
  ProcessiMCURow<kStreamingModeCoefficients>(cinfo);
}

void ComputeTokensForiMCURow(j_compress_ptr cinfo) {
  ProcessiMCURow<kStreamingModeTokens>(cinfo);
}

void WriteiMCURow(j_compress_ptr cinfo) {
  ProcessiMCURow<kStreamingModeBits>(cinfo);
}

// NOLINTNEXTLINE(google-readability-namespace-comments)
}  // namespace HWY_NAMESPACE
}  // namespace jpegli
HWY_AFTER_NAMESPACE();

#if HWY_ONCE
namespace jpegli {
HWY_EXPORT(ComputeCoefficientsForiMCURow);
HWY_EXPORT(ComputeTokensForiMCURow);
HWY_EXPORT(WriteiMCURow);

void ComputeCoefficientsForiMCURow(j_compress_ptr cinfo) {
  HWY_DYNAMIC_DISPATCH(ComputeCoefficientsForiMCURow)(cinfo);
}

void ComputeTokensForiMCURow(j_compress_ptr cinfo) {
  HWY_DYNAMIC_DISPATCH(ComputeTokensForiMCURow)(cinfo);
}

void WriteiMCURow(j_compress_ptr cinfo) {
  HWY_DYNAMIC_DISPATCH(WriteiMCURow)(cinfo);
}

}  // namespace jpegli
#endif  // HWY_ONCE
