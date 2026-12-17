#pragma once
// Qwen-Image-2.1 causal prefix attention (D=128, 8 warps, GQA=1, 8 staging slots).
#include "prefill_attention.cuh"

extern "C" __global__ void __launch_bounds__(256, 1)
tf_qi_pattn_causal_128(const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ kc,
                       const __nv_bfloat16* __restrict__ vc, __nv_bfloat16* __restrict__ out, int p0, int W, int H,
                       int HK, int G, float scale, const int* __restrict__ PT, long long PS) {
    using namespace tf_prefill_attention;
    constexpr int D = 128, WARPS = 8, HPC = 1, NS = 8;
    constexpr bool causal = true;
    constexpr int skip = 0;
    constexpr bool P256 = false, HPAGED = false, F8 = false, HM = false;
    constexpr bool IDS = false;
    constexpr int PN = 0;
    constexpr int CAP = 0, PTOK = 1;
    const float *ks = nullptr, *vs = nullptr;
    const int HO = H;
    auto first_row = [] { return blockIdx.x * 16 * (WARPS / HPC); };
#include "prefill_attention_rows.cuh"
}
