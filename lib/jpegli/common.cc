// Copyright (c) the JPEG XL Project Authors.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file or at
// https://developers.google.com/open-source/licenses/bsd

#include "lib/jpegli/common.h"

#include <cstring>

#include "lib/jpegli/common_internal.h"
#include "lib/jpegli/decode_internal.h"
#include "lib/jpegli/encode_internal.h"
#include "lib/jpegli/memory_manager.h"
#include "lib/jpegli/scoped_thread_pool.h"
#include "lib/jpegli/types.h"

namespace jpegli {

ScopedThreadPool* GetOrCreateEncodeThreadPool(j_compress_ptr cinfo,
                                              size_t max_threads) {
  jpeg_comp_master* m = cinfo->master;
  if (m->thread_pool != nullptr) {
    return m->thread_pool;
  }
  const unsigned hw = std::thread::hardware_concurrency();
  const size_t nt =
      (hw > 1) ? std::min<size_t>(hw, std::max<size_t>(1, max_threads)) : 1;
  m->thread_pool = new ScopedThreadPool(nt);
  return m->thread_pool;
}

void DestroyEncodeThreadPool(jpeg_comp_master* m) {
  if (m != nullptr && m->thread_pool != nullptr) {
    delete m->thread_pool;
    m->thread_pool = nullptr;
  }
}

}  // namespace jpegli

void jpegli_abort(j_common_ptr cinfo) {
  if (cinfo->mem == nullptr) return;
  if (!cinfo->is_decompressor) {
    jpegli::DestroyEncodeThreadPool(
        reinterpret_cast<j_compress_ptr>(cinfo)->master);
  }
  for (int pool_id = 0; pool_id < JPOOL_NUMPOOLS; ++pool_id) {
    if (pool_id == JPOOL_PERMANENT) continue;
    (*cinfo->mem->free_pool)(cinfo, pool_id);
  }
  if (cinfo->is_decompressor) {
    cinfo->global_state = jpegli::kDecStart;
  } else {
    cinfo->global_state = jpegli::kEncStart;
  }
}

void jpegli_destroy(j_common_ptr cinfo) {
  if (cinfo->mem == nullptr) return;
  if (!cinfo->is_decompressor) {
    jpegli::DestroyEncodeThreadPool(
        reinterpret_cast<j_compress_ptr>(cinfo)->master);
  }
  (*cinfo->mem->self_destruct)(cinfo);
  if (cinfo->is_decompressor) {
    cinfo->global_state = jpegli::kDecNull;
    jpeg_decomp_master* master =
        reinterpret_cast<j_decompress_ptr>(cinfo)->master;
    delete master;
  } else {
    cinfo->global_state = jpegli::kEncNull;
  }
}

JQUANT_TBL* jpegli_alloc_quant_table(j_common_ptr cinfo) {
  JQUANT_TBL* table = jpegli::Allocate<JQUANT_TBL>(cinfo, 1);
  memset(table, 0, sizeof(*table));
  table->sent_table = FALSE;
  return table;
}

JHUFF_TBL* jpegli_alloc_huff_table(j_common_ptr cinfo) {
  JHUFF_TBL* table = jpegli::Allocate<JHUFF_TBL>(cinfo, 1);
  memset(table, 0, sizeof(*table));
  table->sent_table = FALSE;
  return table;
}

int jpegli_bytes_per_sample(JpegliDataType data_type) {
  switch (data_type) {
    case JPEGLI_TYPE_UINT8:
      return 1;
    case JPEGLI_TYPE_UINT16:
    case JPEGLI_TYPE_FLOAT16:
      return 2;
    case JPEGLI_TYPE_FLOAT:
      return 4;
    default:
      return 0;
  }
}
