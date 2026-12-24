// N-block-major exact FP16 trellis prepack for EXL3 mul24 (gfx1201).

#pragma once

// Decodes 1..4 stored mul24 trellises into N-block-major [N/128, K/16, 8, 32] f16x8 B fragments.
template <int K2>
__device__ __forceinline__ void m24_prepack_f16_nb_group_body(const Exl3F16PrepackGroupArgs a) {
#if TF_DEVICE_WMMA_GFX12
    constexpr int TW = 4 * K2;
    __shared__ __attribute__((aligned(16))) uint32_t ws[8][TW];
    const int k16 = static_cast<int>(blockIdx.x);
    int nb = static_cast<int>(blockIdx.y);
    if (k16 >= a.n_k16) return;
    int sel = -1;
#pragma unroll
    for (int m = 0; m < kW8MaxGroup; ++m) {
        if (m < a.count) {
            if (sel < 0 && nb < a.n_nb[m]) sel = m;
            else if (sel < 0) nb -= a.n_nb[m];
        }
    }
    if (sel < 0) return;
    const uint32_t* t_ptr = (sel == 0) ? a.t[0] : (sel == 1) ? a.t[1] : (sel == 2) ? a.t[2] : a.t[3];
    uint32_t* b_ptr = (sel == 0) ? a.b[0] : (sel == 1) ? a.b[1] : (sel == 2) ? a.b[2] : a.b[3];
    const long long sk = (sel == 0) ? a.stride_k[0] : (sel == 1) ? a.stride_k[1]
                       : (sel == 2) ? a.stride_k[2] : a.stride_k[3];
    const int wave = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const long long snb = (sk == 8 * TW) ? static_cast<long long>(a.n_k16) * sk : static_cast<long long>(8 * TW);
    if (lane < K2) {
        const uint32_t* src = t_ptr + static_cast<long long>(k16) * sk +
                              static_cast<long long>(nb) * snb + wave * TW + lane * 4;
        *reinterpret_cast<u32x4*>(ws[wave] + lane * 4) =
            __builtin_nontemporal_load(gl(reinterpret_cast<const u32x4*>(src)));
    }
    __builtin_amdgcn_wave_barrier();
    const f16x8 b = decode_mul24_f16<K2>(ws[wave], lane);
    const long long dst_off = ((static_cast<long long>(nb) * a.n_k16 + k16) * 8 + wave) * 32 + lane;
    reinterpret_cast<u32x4*>(b_ptr)[dst_off] = __builtin_bit_cast(u32x4, b);
#else
    (void)a;
    __builtin_trap();
#endif
}
