// Shared transposed 2x8x8 b16 ldmatrix helper (separate from pinned qmm_frag.cuh).
#pragma once

#include <stdint.h>
#include "cp_async.cuh"

namespace qmm_frag {

__device__ __forceinline__ void ldmatrix2t(uint32_t (&r)[2], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
                 : "=r"(r[0]), "=r"(r[1]) : "r"(tf_common::smem(p)));
}

} // namespace qmm_frag
