#pragma once

// ModelOpt NVFP4's words: e2m1 codes eight to a word, one E4M3 group scale a 16 inputs, one global scale.

#include <hip/hip_bfloat16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstdint>

#include "quant/mlx.hpp"
#include "tiles/plan.hpp"

namespace tf {
namespace rocm {


// e2m1's sixteen levels as BF16 bits, so a nibble's level is one load and no conversion.
__device__ constexpr unsigned short kE2m1Bf16[16] = {
    0x0000, 0x3F00, 0x3F80, 0x3FC0, 0x4000, 0x4040, 0x4080, 0x40C0,
    0x8000, 0xBF00, 0xBF80, 0xBFC0, 0xC000, 0xC040, 0xC080, 0xC0C0,
};
struct Nvfp4 {
    const void* x;          // (m, k) row major, bf16
    const uint32_t* words;  // (n, k / 8) row major: 4-bit codes, 8 to a word
    GroupTable scale;       // (n, k / 16), E4M3's values as BF16
    float* out;             // (m, n)
    int m, n, k, group;
    float global = 1.0f;  // the checkpoint's second scale, applied to the widened group scale
};

// Routed ModelOpt NVFP4 experts: stacked codes/scales and per-expert global scale(s), dispatched over hip.moe items.
struct Nvfp4Routed {
    const void* x;          // (rows, k) row major, bf16
    const uint32_t* words;  // (experts, n, k / 8) row major: 4-bit codes, 8 to a word
    GroupTable scale;       // (experts, n, k / 16), E4M3's values as BF16
    const float* globals;   // (experts) or (experts * 2) fp32 per-expert global scale(s)
    float* out;             // (pairs, n) fp32
    const int* items;       // (count, 3): (expert_id, first_member, item_rows)
    const int* members;     // (pairs): pair index for each slot in an item
    int x_div;              // slots per token (x row = pair / x_div)
    int m;                  // dispatch selector (1 = col1, >1 = block); block loops all nrows in 64-row strips
    int n;                  // output cols per expert
    int k;                  // input cols per expert
    int group;              // 16
    int split_globals;      // 0: globals[e], 1: col < n/2 ? globals[2*e] : globals[2*e + 1]
    int experts;            // number of local experts in words/scale/globals
};
static_assert(sizeof(Nvfp4Routed) == 96, "Nvfp4Routed ABI size mismatch");


}  // namespace rocm
}  // namespace tf
