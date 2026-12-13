#pragma once

// Shared gfx12 WMMA helpers and workspace layouts for chunked WY gated delta prefill.

#include <hip/hip_runtime.h>
#include <cstdint>
#include <cstring>

#include "common/arch.hpp"
#include "common/vec.hpp"

namespace tf {
namespace rocm {

using f16x8 = _Float16 __attribute__((ext_vector_type(8)));
using f32x8 = float __attribute__((ext_vector_type(8)));

inline constexpr int kWyBt = 64;
inline constexpr int kWyD = 128;
inline constexpr int kWyLwStride = 2 * kWyBt * kWyD + kWyBt * kWyBt;
inline constexpr float kWyLog2E = 1.4426950408889634074f;
inline constexpr float kWyHadScale = 0.08838834764831845f;  // 1 / sqrt(128), matches exl3.hip kHadScale

struct WyConvArgs {
    const void* qkv;
    const float* cw;
    const float* cst;
    float* nst;
    const float* qw;
    const float* kw_w;
    float qk_eps;
    const void* a_in;
    const void* b_in;
    const float* a_log;
    const float* dt_bias;
    uint16_t* q_sub;
    uint16_t* k_sub;
    uint16_t* vb_sub;
    float* g2_sub;
    float* b_sub;
    float* bg_sub;
    int kind;
    int sub_off;
    int sub_len;
    int total_len;
    int key_heads;
    int value_heads;
};

struct WyRecArgs {
    const uint16_t* q_sub;
    const uint16_t* kt_sub;
    const uint16_t* lw_buf;
    const float* g2_sub;
    float* state;
    const float* norm_w;
    const void* z;
    void* out;
    const uint16_t* suh;  // optional EXL3 out_proj suh (fp16 [Hv, 128]); non-null for tf_gdn_wy_rec_rot
    float norm_eps;
    int kind;
    int sigmoid_gate;
    int sub_len;
    int key_heads;
    int value_heads;
};

__device__ __forceinline__ float wy_bf16_to_f(uint16_t h) {
    uint32_t u = static_cast<uint32_t>(h) << 16;
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

__device__ __forceinline__ uint16_t wy_f_to_bf16(float f) {
    uint32_t u;
    memcpy(&u, &f, sizeof(u));
    if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

__device__ __forceinline__ float wy_f16_to_f(uint16_t h) {
    return static_cast<float>(__builtin_bit_cast(_Float16, h));
}

__device__ __forceinline__ uint16_t wy_f_to_f16(float f) {
    return __builtin_bit_cast(uint16_t, static_cast<_Float16>(f));
}

__device__ __forceinline__ float wy_load1(const void* p, int kind, size_t idx) {
    const uint16_t bits = static_cast<const uint16_t*>(p)[idx];
    return (kind == 2) ? wy_bf16_to_f(bits) : wy_f16_to_f(bits);
}

__device__ __forceinline__ float wy_round_act(float f, int kind) {
    return (kind == 2) ? wy_bf16_to_f(wy_f_to_bf16(f)) : wy_f16_to_f(wy_f_to_f16(f));
}

__device__ __forceinline__ float wy_sig2(float x) {
    return __builtin_amdgcn_rcpf(1.0f + exp2f(-x * kWyLog2E));
}

__device__ __forceinline__ float wy_silu2(float x) {
    return x * __builtin_amdgcn_rcpf(1.0f + exp2f(-x * kWyLog2E));
}

__device__ __forceinline__ u32x4 wy_pack8_h(f32x8 v) {
    f16x8 h;
#pragma unroll
    for (int i = 0; i < 8; ++i) h[i] = static_cast<_Float16>(v[i]);
    return __builtin_bit_cast(u32x4, h);
}

__device__ __forceinline__ u32x4 wy_pack8_h_clamp(f32x8 v) {
    f16x8 h;
#pragma unroll
    for (int i = 0; i < 8; ++i) h[i] = static_cast<_Float16>(fminf(fmaxf(v[i], -65504.f), 65504.f));
    return __builtin_bit_cast(u32x4, h);
}

__device__ __forceinline__ f32x8 wy_unpack8_h(u32x4 u) {
    f16x8 h = __builtin_bit_cast(f16x8, u);
    f32x8 v;
#pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = static_cast<float>(h[i]);
    return v;
}

__device__ __forceinline__ f32x8 wy_unpack8_act(u32x4 u, int kind) {
    if (kind == 1) return wy_unpack8_h(u);
    f32x8 v;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        v[2 * i] = wy_bf16_to_f(u[i] & 0xFFFFu);
        v[2 * i + 1] = wy_bf16_to_f(u[i] >> 16);
    }
    return v;
}

__device__ __forceinline__ u32x4 wy_pack8_act(f32x8 v, int kind) {
    if (kind == 1) return wy_pack8_h(v);
    u32x4 r;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        r[i] = static_cast<uint32_t>(wy_f_to_bf16(v[2 * i])) |
               (static_cast<uint32_t>(wy_f_to_bf16(v[2 * i + 1])) << 16);
    }
    return r;
}

__device__ __forceinline__ f32x8 wy_wmma_h(u32x4 a, u32x4 b, f32x8 c) {
#if TF_DEVICE_WMMA_GFX12
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(
        __builtin_bit_cast(f16x8, a), __builtin_bit_cast(f16x8, b), c);
#else
    (void)a;
    (void)b;
    __builtin_trap();
    return c;
#endif
}

__device__ __forceinline__ void wy_lds_barrier() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}

template <int COLS>
__device__ __forceinline__ int wy_swz8(int r, int c8) {
    if constexpr (COLS == 128) return r * 16 + (c8 ^ (r & 7));
    else if constexpr (COLS == 64) return r * 8 + (c8 ^ (r & 7));
    else if constexpr (COLS == 32) return r * 4 + (c8 ^ ((r >> 1) & 3));
    else return r * (COLS / 8) + c8;
}

template <int COLS>
__device__ __forceinline__ void wy_lds_st8(uint16_t* base, int r, int c8, u32x4 v) {
    reinterpret_cast<u32x4*>(base)[wy_swz8<COLS>(r, c8)] = v;
}

template <int COLS>
__device__ __forceinline__ u32x4 wy_lds_ld8(const uint16_t* base, int r, int c8) {
    return reinterpret_cast<const u32x4*>(base)[wy_swz8<COLS>(r, c8)];
}

__device__ __forceinline__ u32x4 wy_transpose8x8_16(u32x4 in, int lane) {
    const int r = lane & 7;
    uint32_t u0 = in[0], u1 = in[1], u2 = in[2], u3 = in[3];
    {
        const uint32_t s0 = (r < 4) ? u2 : u0, s1 = (r < 4) ? u3 : u1;
        const uint32_t r0 = __shfl_xor(s0, 4, 32), r1 = __shfl_xor(s1, 4, 32);
        if (r < 4) { u2 = r0; u3 = r1; } else { u0 = r0; u1 = r1; }
    }
    {
        const bool lo = (r & 2) == 0;
        const uint32_t s0 = lo ? u1 : u0, s1 = lo ? u3 : u2;
        const uint32_t r0 = __shfl_xor(s0, 2, 32), r1 = __shfl_xor(s1, 2, 32);
        if (lo) { u1 = r0; u3 = r1; } else { u0 = r0; u2 = r1; }
    }
    const bool even = (r & 1) == 0;
    auto pp = [&](uint32_t self) -> uint32_t {
        const uint32_t peer = __shfl_xor(self, 1, 32);
        return even ? ((self & 0xFFFFu) | ((peer & 0xFFFFu) << 16))
                    : ((peer >> 16) | (self & 0xFFFF0000u));
    };
    return u32x4{pp(u0), pp(u1), pp(u2), pp(u3)};
}

// Register-only exact 16x16 unit lower-triangular inversion (I + L)^(-1) via 15-step __shfl.
__device__ __forceinline__ f32x8 wy_invert16x16_reg(f32x8 lv, int l16, int half) {
    f32x8 tv = f32x8{};
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        if (l16 == half * 8 + e) tv[e] = 1.0f;
    }
#pragma unroll
    for (int m = 0; m < 15; ++m) {
        const float l_raw = (m < 8) ? lv[m] : lv[m - 8];
        const float l_peer = __shfl_xor(l_raw, 16, 32);
        const float lm = ((m < 8) == (half == 0)) ? l_raw : l_peer;
        const float fac = (l16 > m) ? lm : 0.0f;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const float tm = __shfl(tv[e], m, 16);
            tv[e] -= fac * tm;
        }
    }
    return tv;
}

// 128-point Walsh-Hadamard transform (8 values/lane x 16 lanes) + 1/sqrt(128) -> fp16, matching exl3.hip tf_exl3_rot_in.
__device__ __forceinline__ u32x4 wy_fwht128_8(f32x8 v, int l16) {
    const float a0 = v[0] + v[1], b0 = v[0] - v[1], c0 = v[2] + v[3], d0 = v[2] - v[3];
    const float a1 = v[4] + v[5], b1 = v[4] - v[5], c1 = v[6] + v[7], d1 = v[6] - v[7];
    const float lo0 = a0 + c0, lo1 = b0 + d0, lo2 = a0 - c0, lo3 = b0 - d0;
    const float hi0 = a1 + c1, hi1 = b1 + d1, hi2 = a1 - c1, hi3 = b1 - d1;
    v = f32x8{lo0 + hi0, lo1 + hi1, lo2 + hi2, lo3 + hi3, lo0 - hi0, lo1 - hi1, lo2 - hi2, lo3 - hi3};
#pragma unroll
    for (int s = 1; s < 16; s <<= 1) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float o = __shfl_xor(v[j], s, 16);
            v[j] = (l16 & s) ? (o - v[j]) : (v[j] + o);
        }
    }
    f16x8 oh;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        float sc = v[j] * kWyHadScale;
        asm volatile("" : "+v"(sc));
        oh[j] = static_cast<_Float16>(sc);
    }
    return __builtin_bit_cast(u32x4, oh);
}

}  // namespace rocm
}  // namespace tf
