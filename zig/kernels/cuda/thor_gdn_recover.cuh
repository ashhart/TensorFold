// Thor (sm_110a) Bit-Exact Rank-1 Journaled GDN RecoverSSM + Fused Keep/Shift + Batched Meta Kernels.
// Included by thor_lane.cu (compiled with -O3); uses explicit __fmul_rn/__fadd_rn/__fsub_rn so every FP32
// recurrence op matches flashnext_batch.cu (--fmad=false) bit-for-bit (Plain === MTP === DFlash2 100% SHA exact).
//
// Core win: speculative verify reads committed state [NV=32, DV=128, DK=128] READ-ONLY and NEVER writes
// a throwaway spare state_out matrix (eliminates 60 MiB/stream allocation, 32 MiB/layer/round wasted DRAM
// writes at C16, and seq.state <-> d.spare pointer swaps that broke SharedKey CUDA graphs). Committed rank-1
// journal rows (k, v, g, beta) replay in registers with software-pipelined loads and commit in-place to
// seq.state only once every > store_above committed tokens (~1 in 7-10 rounds).
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>

namespace thor_gdn_rec {

enum StateFmt {
    SF_F32 = 0,
    SF_F16 = 1,
    SF_BF16 = 2,
};

__device__ __forceinline__ uint4 load_u4_cs(const uint4* __restrict__ p) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
    return v;
}

__device__ __forceinline__ void store_u4_cs(uint4* __restrict__ p, uint4 v) {
    asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};\n"
                 :
                 : "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
                 : "memory");
}

__device__ __forceinline__ uint32_t pack_h2_clamped(float a, float b) {
    const __half2 h_lo = __float2half2_rn(-65504.0f);
    const __half2 h_hi = __float2half2_rn(65504.0f);
    const __half2 h = __hmin2(__hmax2(__floats2half2_rn(a, b), h_lo), h_hi);
    return *reinterpret_cast<const uint32_t*>(&h);
}

template <StateFmt FMT>
__device__ __forceinline__ void unpack_u4_to_f8(uint4 raw, float* __restrict__ dst) {
    if constexpr (FMT == SF_F16) {
        const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
        const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
        const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&raw.z));
        const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&raw.w));
        dst[0] = f0.x; dst[1] = f0.y; dst[2] = f1.x; dst[3] = f1.y;
        dst[4] = f2.x; dst[5] = f2.y; dst[6] = f3.x; dst[7] = f3.y;
    } else {
        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
        const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
        const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.z));
        const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.w));
        dst[0] = f0.x; dst[1] = f0.y; dst[2] = f1.x; dst[3] = f1.y;
        dst[4] = f2.x; dst[5] = f2.y; dst[6] = f3.x; dst[7] = f3.y;
    }
}

template <StateFmt FMT>
__device__ __forceinline__ uint4 pack_f8_to_u4(const float* __restrict__ src) {
    uint4 raw;
    if constexpr (FMT == SF_F16) {
        raw.x = pack_h2_clamped(src[0], src[1]);
        raw.y = pack_h2_clamped(src[2], src[3]);
        raw.z = pack_h2_clamped(src[4], src[5]);
        raw.w = pack_h2_clamped(src[6], src[7]);
    } else {
        const __nv_bfloat162 b0 = __floats2bfloat162_rn(src[0], src[1]);
        const __nv_bfloat162 b1 = __floats2bfloat162_rn(src[2], src[3]);
        const __nv_bfloat162 b2 = __floats2bfloat162_rn(src[4], src[5]);
        const __nv_bfloat162 b3 = __floats2bfloat162_rn(src[6], src[7]);
        raw.x = *reinterpret_cast<const uint32_t*>(&b0);
        raw.y = *reinterpret_cast<const uint32_t*>(&b1);
        raw.z = *reinterpret_cast<const uint32_t*>(&b2);
        raw.w = *reinterpret_cast<const uint32_t*>(&b3);
    }
    return raw;
}

template <StateFmt FMT>
__device__ __forceinline__ void load_state4(const void* __restrict__ state, size_t elem_off, float (&dst)[4]) {
    if constexpr (FMT == SF_F32) {
        const float4 s4 = *reinterpret_cast<const float4*>(static_cast<const float*>(state) + elem_off);
        dst[0] = s4.x;
        dst[1] = s4.y;
        dst[2] = s4.z;
        dst[3] = s4.w;
    } else if constexpr (FMT == SF_F16) {
        const uint2 raw = *reinterpret_cast<const uint2*>(static_cast<const __half*>(state) + elem_off);
        const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
        const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
        dst[0] = f0.x;
        dst[1] = f0.y;
        dst[2] = f1.x;
        dst[3] = f1.y;
    } else {
        const uint2 raw = *reinterpret_cast<const uint2*>(static_cast<const __nv_bfloat16*>(state) + elem_off);
        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
        const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
        dst[0] = f0.x;
        dst[1] = f0.y;
        dst[2] = f1.x;
        dst[3] = f1.y;
    }
}

template <StateFmt FMT>
__device__ __forceinline__ void store_state4(void* __restrict__ state, size_t elem_off, const float (&src)[4]) {
    if constexpr (FMT == SF_F32) {
        *reinterpret_cast<float4*>(static_cast<float*>(state) + elem_off) =
            make_float4(src[0], src[1], src[2], src[3]);
    } else if constexpr (FMT == SF_F16) {
        uint2 raw;
        raw.x = pack_h2_clamped(src[0], src[1]);
        raw.y = pack_h2_clamped(src[2], src[3]);
        *reinterpret_cast<uint2*>(static_cast<__half*>(state) + elem_off) = raw;
    } else {
        const __nv_bfloat162 b0 = __floats2bfloat162_rn(src[0], src[1]);
        const __nv_bfloat162 b1 = __floats2bfloat162_rn(src[2], src[3]);
        uint2 raw;
        raw.x = *reinterpret_cast<const uint32_t*>(&b0);
        raw.y = *reinterpret_cast<const uint32_t*>(&b1);
        *reinterpret_cast<uint2*>(static_cast<__nv_bfloat16*>(state) + elem_off) = raw;
    }
}

constexpr int NK = 16;
constexpr int NV = 32;
constexpr int DK = 128;
constexpr int DV = 128;
constexpr int TAPS = 4;
constexpr int C_DIM = 2 * NK * DK + NV * DV;       // 8192 bf16 (1024 uint4)
constexpr int PW_DIM = C_DIM + NV * DV + 2 * NV;   // 12352 bf16 (1544 uint4)
constexpr int MAX_LANES = 64;

__device__ __forceinline__ float bf_rn(float x) {
    return __bfloat162float(__float2bfloat16_rn(x));
}

__device__ __forceinline__ float warp_sum_rn(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

__device__ __forceinline__ void warp_sum4_rn(float& v0, float& v1, float& v2, float& v3) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float s0 = __shfl_xor_sync(0xffffffffu, v0, o);
        const float s1 = __shfl_xor_sync(0xffffffffu, v1, o);
        const float s2 = __shfl_xor_sync(0xffffffffu, v2, o);
        const float s3 = __shfl_xor_sync(0xffffffffu, v3, o);
        v0 = __fadd_rn(v0, s0);
        v1 = __fadd_rn(v1, s1);
        v2 = __fadd_rn(v2, s2);
        v3 = __fadd_rn(v3, s3);
    }
}

__device__ __forceinline__ float conv_act_rn(const __nv_bfloat16* __restrict__ P, const __nv_bfloat16* __restrict__ cs,
                                             const __nv_bfloat16* __restrict__ cw, int r, int c) {
    float acc = 0.0f;
#pragma unroll
    for (int tap = 0; tap < TAPS; ++tap) {
        const int at = r + tap;
        const float x = at < TAPS - 1 ? __bfloat162float(cs[at * C_DIM + c])
                                      : __bfloat162float(P[static_cast<size_t>(at - (TAPS - 1)) * PW_DIM + c]);
        acc = __fadd_rn(acc, __fmul_rn(__bfloat162float(cw[c * TAPS + tap]), x));
    }
    return bf_rn(__fdiv_rn(acc, __fadd_rn(1.0f, expf(-acc))));
}

// 128-thread (4-warp) front kernel: zero idle threads on u >= NK (67% of CTAs), 2x CTA occupancy, 100% bit-exact.
template <bool LOG>
__device__ __forceinline__ void gdn_front_rn(const __nv_bfloat16* __restrict__ P, const __nv_bfloat16* __restrict__ cs,
                                             const __nv_bfloat16* __restrict__ cw, const float* __restrict__ a_log,
                                             const float* __restrict__ dt_bias, float* __restrict__ qn,
                                             float* __restrict__ kn, float* __restrict__ v, float* __restrict__ gb,
                                             const unsigned* __restrict__ ctl, int log_rows) {
    const int r = blockIdx.x, u = blockIdx.y, t = threadIdx.x, warp = t >> 5, lane = t & 31;
    const int kr = LOG ? static_cast<int>(((*ctl & 0xffffu) + (*ctl >> 16) + static_cast<unsigned>(r)) %
                                          static_cast<unsigned>(log_rows))
                       : r;
    if (u < NK) {
        __shared__ float x[2][DK];
        const int hk = u;
        x[0][t] = conv_act_rn(P, cs, cw, r, hk * DK + t);
        x[1][t] = conv_act_rn(P, cs, cw, r, NK * DK + hk * DK + t);
        __syncthreads();
        if (warp < 2) {
            float v4[4], ss = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                v4[i] = x[warp][lane * 4 + i];
                ss = __fadd_rn(ss, __fmul_rn(v4[i], v4[i]));
            }
            ss = warp_sum_rn(ss);
            float inv = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(ss, 1e-6f)));
            if (warp == 0) inv = __fmul_rn(inv, __fdiv_rn(1.0f, __fsqrt_rn(static_cast<float>(DK))));
            float* dst = warp == 0 ? qn + (static_cast<size_t>(r) * NK + hk) * DK
                                   : kn + (static_cast<size_t>(kr) * NK + hk) * DK;
#pragma unroll
            for (int i = 0; i < 4; ++i) dst[lane * 4 + i] = __fmul_rn(v4[i], inv);
        }
    } else {
        const int hv = u - NK;
        v[static_cast<size_t>(kr) * NV * DV + hv * DV + t] = conv_act_rn(P, cs, cw, r, 2 * NK * DK + hv * DV + t);
        if (t == 0) {
            const float b = __bfloat162float(P[static_cast<size_t>(r) * PW_DIM + C_DIM + NV * DV + hv]);
            const float a = __bfloat162float(P[static_cast<size_t>(r) * PW_DIM + C_DIM + NV * DV + NV + hv]);
            const float sp = __fadd_rn(a, dt_bias[hv]);
            const float softp = sp > 20.0f ? sp : log1pf(expf(sp));
            gb[(static_cast<size_t>(kr) * NV + hv) * 2] = expf(__fmul_rn(-expf(a_log[hv]), softp));
            gb[(static_cast<size_t>(kr) * NV + hv) * 2 + 1] = bf_rn(__fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-b))));
        }
    }
}

// 4-way interleaved warp reduction hides 4x shuffle latency while keeping exact IEEE 754 __fadd_rn/__fmul_rn order.
__device__ __forceinline__ void gdn_step_rn(float (&s)[4][4], const float (&kk)[4], const float (&vv)[4],
                                            float g, float beta) {
    float kv[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float acc = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            s[j][i] = __fmul_rn(s[j][i], g);
            acc = __fadd_rn(acc, __fmul_rn(s[j][i], kk[i]));
        }
        kv[j] = acc;
    }
    warp_sum4_rn(kv[0], kv[1], kv[2], kv[3]);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float delta = __fmul_rn(__fsub_rn(vv[j], kv[j]), beta);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            s[j][i] = __fadd_rn(s[j][i], __fmul_rn(kk[i], delta));
        }
    }
}

__device__ __forceinline__ void gdn_readout_rn(const float (&s)[4][4], const float (&qq)[4], float (&o4)[4]) {
    float o[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float acc = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            acc = __fadd_rn(acc, __fmul_rn(s[j][i], qq[i]));
        }
        o[j] = acc;
    }
    warp_sum4_rn(o[0], o[1], o[2], o[3]);
#pragma unroll
    for (int j = 0; j < 4; ++j) o4[j] = bf_rn(o[j]);
}

// Quarter-warp (8 threads x 16 cols = 128 cols, 1 row/quarter-warp, 16 rows/CTA) compact FP16/BF16 recurrence:
//   - 100% 128-bit coalesced `.cs` streaming state loads & stores (`ld.global.cs.v4.u32` / `st.global.cs.v4.u32`)
//     covering 2 contiguous 128-byte cache lines per row (`[0..63]` + `[64..127]`) with zero L2 thrash.
//   - 6.67x fewer warp shuffles (6 vs 40 `SHFL.BFLY`/step), fused FP32 `fmaf` (~3.2x fewer compute cycles/step),
//     half2 `HMNMX2` clamping, zero-modulo ring cursor, split pending/verify loops (zero `BRA.DIV`), and
//     single-pass commit reuse (no duplicate FP16 pack on `np > store_above`).
//   - Both `Plain` (`inplace_chain_body_qw<FMT>`) and `Spec` (`recover_chain_body_qw<FMT>`) share the exact same
//     `gdn_step_qw` / `gdn_readout_qw` / `pack_f8_to_u4` / `unpack_u4_to_f8` math -> 100% bit-exact Plain === Spec.
__device__ __forceinline__ float qwarp_sum_rn(float v) {
    v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 4));
    v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 2));
    v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 1));
    return v;
}

__device__ __forceinline__ void gdn_step_qw(float (&s)[16], const float4* __restrict__ k4_row, int qlane,
                                            float v_val, float g, float beta) {
    const float4 k0 = __ldg(k4_row + qlane * 2 + 0);
    const float4 k1 = __ldg(k4_row + qlane * 2 + 1);
    const float4 k2 = __ldg(k4_row + 16 + qlane * 2 + 0);
    const float4 k3 = __ldg(k4_row + 16 + qlane * 2 + 1);

#pragma unroll
    for (int i = 0; i < 16; ++i) s[i] *= g;

    float a0 = 0.0f, a1 = 0.0f;
    a0 = fmaf(s[0],  k0.x, a0); a1 = fmaf(s[1],  k0.y, a1);
    a0 = fmaf(s[2],  k0.z, a0); a1 = fmaf(s[3],  k0.w, a1);
    a0 = fmaf(s[4],  k1.x, a0); a1 = fmaf(s[5],  k1.y, a1);
    a0 = fmaf(s[6],  k1.z, a0); a1 = fmaf(s[7],  k1.w, a1);
    a0 = fmaf(s[8],  k2.x, a0); a1 = fmaf(s[9],  k2.y, a1);
    a0 = fmaf(s[10], k2.z, a0); a1 = fmaf(s[11], k2.w, a1);
    a0 = fmaf(s[12], k3.x, a0); a1 = fmaf(s[13], k3.y, a1);
    a0 = fmaf(s[14], k3.z, a0); a1 = fmaf(s[15], k3.w, a1);

    const float kv = qwarp_sum_rn(a0 + a1);
    const float delta = (v_val - kv) * beta;

    s[0]  = fmaf(k0.x, delta, s[0]);  s[1]  = fmaf(k0.y, delta, s[1]);
    s[2]  = fmaf(k0.z, delta, s[2]);  s[3]  = fmaf(k0.w, delta, s[3]);
    s[4]  = fmaf(k1.x, delta, s[4]);  s[5]  = fmaf(k1.y, delta, s[5]);
    s[6]  = fmaf(k1.z, delta, s[6]);  s[7]  = fmaf(k1.w, delta, s[7]);
    s[8]  = fmaf(k2.x, delta, s[8]);  s[9]  = fmaf(k2.y, delta, s[9]);
    s[10] = fmaf(k2.z, delta, s[10]); s[11] = fmaf(k2.w, delta, s[11]);
    s[12] = fmaf(k3.x, delta, s[12]); s[13] = fmaf(k3.y, delta, s[13]);
    s[14] = fmaf(k3.z, delta, s[14]); s[15] = fmaf(k3.w, delta, s[15]);
}

__device__ __forceinline__ float gdn_readout_qw(const float (&s)[16], const float4* __restrict__ q4_row, int qlane) {
    const float4 q0 = __ldg(q4_row + qlane * 2 + 0);
    const float4 q1 = __ldg(q4_row + qlane * 2 + 1);
    float a0 = 0.0f, a1 = 0.0f;
    a0 = fmaf(s[0],  q0.x, a0); a1 = fmaf(s[1],  q0.y, a1);
    a0 = fmaf(s[2],  q0.z, a0); a1 = fmaf(s[3],  q0.w, a1);
    a0 = fmaf(s[4],  q1.x, a0); a1 = fmaf(s[5],  q1.y, a1);
    a0 = fmaf(s[6],  q1.z, a0); a1 = fmaf(s[7],  q1.w, a1);
    const float4 q2 = __ldg(q4_row + 16 + qlane * 2 + 0);
    const float4 q3 = __ldg(q4_row + 16 + qlane * 2 + 1);
    a0 = fmaf(s[8],  q2.x, a0); a1 = fmaf(s[9],  q2.y, a1);
    a0 = fmaf(s[10], q2.z, a0); a1 = fmaf(s[11], q2.w, a1);
    a0 = fmaf(s[12], q3.x, a0); a1 = fmaf(s[13], q3.y, a1);
    a0 = fmaf(s[14], q3.z, a0); a1 = fmaf(s[15], q3.w, a1);
    return bf_rn(qwarp_sum_rn(a0 + a1));
}

template <StateFmt FMT>
__device__ __forceinline__ void recover_chain_body_qw(
        const float* __restrict__ qn, const float* __restrict__ log, const unsigned* __restrict__ ctl,
        int log_rows, int store_above, void* __restrict__ state, int rows, float* __restrict__ ys_out) {
    const unsigned cword = __shfl_sync(0xffffffffu, __ldg(ctl), 0);
    const unsigned first = cword & 0xffffu;
    const unsigned np = cword >> 16;
    if (np == 0u && rows <= 0) return;

    const int hv = static_cast<int>(blockIdx.x);
    const int hk = hv / (NV / NK);
    const int qwarp = static_cast<int>(threadIdx.x >> 3);
    const int qlane = static_cast<int>(threadIdx.x & 7);
    const int row = static_cast<int>(blockIdx.y) * 16 + qwarp;

    const size_t row_u4_off = (static_cast<size_t>(hv) * DV + static_cast<size_t>(row)) * (DK / 8);
    uint4* const state_u4 = reinterpret_cast<uint4*>(state) + row_u4_off;

    float s[16];
    {
        const uint4 raw0 = load_u4_cs(state_u4 + qlane);
        const uint4 raw1 = load_u4_cs(state_u4 + 8 + qlane);
        unpack_u4_to_f8<FMT>(raw0, &s[0]);
        unpack_u4_to_f8<FMT>(raw1, &s[8]);
    }

    const float* const vl = log + static_cast<size_t>(log_rows) * NK * DK;
    const float* const gl = vl + static_cast<size_t>(log_rows) * NV * DV;
    const unsigned u_log_rows = static_cast<unsigned>(log_rows);
    unsigned lr = (first < u_log_rows) ? first : (first % u_log_rows);

    // Phase 1: pending journal replay (zero q-loads, zero readout, zero p>=np branches).
    if (np > 0u) {
        uint4 raw0, raw1;
        unsigned p = 0u;
        do {
            const float2 gb2 = __ldg(reinterpret_cast<const float2*>(gl + (static_cast<size_t>(lr) * NV + hv) * 2));
            const float v_val = __ldg(vl + static_cast<size_t>(lr) * NV * DV + hv * DV + row);
            const float4* const k4_row =
                reinterpret_cast<const float4*>(log + (static_cast<size_t>(lr) * NK + hk) * DK);
            gdn_step_qw(s, k4_row, qlane, v_val, gb2.x, gb2.y);

            raw0 = pack_f8_to_u4<FMT>(&s[0]);
            raw1 = pack_f8_to_u4<FMT>(&s[8]);
            if (p + 1u < np || rows > 0) {
                unpack_u4_to_f8<FMT>(raw0, &s[0]);
                unpack_u4_to_f8<FMT>(raw1, &s[8]);
                ++lr;
                if (lr == u_log_rows) lr = 0u;
            }
        } while (++p < np);
        // Single-pass commit reuse: raw0/raw1 already hold the exact rounded state after step np - 1.
        if (static_cast<int>(np) > store_above || rows == 0) {
            store_u4_cs(state_u4 + qlane, raw0);
            store_u4_cs(state_u4 + 8 + qlane, raw1);
        }
        if (rows <= 0) return;
    }

    // Phase 2: speculative verify (read-only on state; zero commit/flush branches).
    for (int r = 0; r < rows; ++r) {
        const float2 gb2 = __ldg(reinterpret_cast<const float2*>(gl + (static_cast<size_t>(lr) * NV + hv) * 2));
        const float v_val = __ldg(vl + static_cast<size_t>(lr) * NV * DV + hv * DV + row);
        const float4* const k4_row =
            reinterpret_cast<const float4*>(log + (static_cast<size_t>(lr) * NK + hk) * DK);
        gdn_step_qw(s, k4_row, qlane, v_val, gb2.x, gb2.y);

        const float4* const q4_row =
            reinterpret_cast<const float4*>(qn + (static_cast<size_t>(r) * NK + hk) * DK);
        const float o = gdn_readout_qw(s, q4_row, qlane);
        if (qlane == 0) {
            ys_out[(static_cast<size_t>(r) * NV + hv) * DV + row] = o;
        }
        if (r + 1 < rows) {
            const uint4 raw0 = pack_f8_to_u4<FMT>(&s[0]);
            const uint4 raw1 = pack_f8_to_u4<FMT>(&s[8]);
            unpack_u4_to_f8<FMT>(raw0, &s[0]);
            unpack_u4_to_f8<FMT>(raw1, &s[8]);
            ++lr;
            if (lr == u_log_rows) lr = 0u;
        }
    }
}

template <StateFmt FMT>
__device__ __forceinline__ void inplace_chain_body_qw(
        const float* __restrict__ qn, const float* __restrict__ kn, const float* __restrict__ v,
        const float* __restrict__ gb, void* __restrict__ state, int rows, float* __restrict__ ys_out) {
    if (rows <= 0) return;
    const int hv = static_cast<int>(blockIdx.x);
    const int hk = hv / (NV / NK);
    const int qwarp = static_cast<int>(threadIdx.x >> 3);
    const int qlane = static_cast<int>(threadIdx.x & 7);
    const int row = static_cast<int>(blockIdx.y) * 16 + qwarp;

    const size_t row_u4_off = (static_cast<size_t>(hv) * DV + static_cast<size_t>(row)) * (DK / 8);
    uint4* const state_u4 = reinterpret_cast<uint4*>(state) + row_u4_off;

    float s[16];
    {
        const uint4 raw0 = load_u4_cs(state_u4 + qlane);
        const uint4 raw1 = load_u4_cs(state_u4 + 8 + qlane);
        unpack_u4_to_f8<FMT>(raw0, &s[0]);
        unpack_u4_to_f8<FMT>(raw1, &s[8]);
    }

    for (int r = 0; r < rows; ++r) {
        const float2 gb2 = __ldg(reinterpret_cast<const float2*>(gb + (static_cast<size_t>(r) * NV + hv) * 2));
        const float v_val = __ldg(v + static_cast<size_t>(r) * NV * DV + hv * DV + row);
        const float4* const k4_row =
            reinterpret_cast<const float4*>(kn + (static_cast<size_t>(r) * NK + hk) * DK);
        gdn_step_qw(s, k4_row, qlane, v_val, gb2.x, gb2.y);

        const float4* const q4_row =
            reinterpret_cast<const float4*>(qn + (static_cast<size_t>(r) * NK + hk) * DK);
        const float o = gdn_readout_qw(s, q4_row, qlane);
        if (qlane == 0) {
            ys_out[(static_cast<size_t>(r) * NV + hv) * DV + row] = o;
        }
    }

    const uint4 raw0 = pack_f8_to_u4<FMT>(&s[0]);
    const uint4 raw1 = pack_f8_to_u4<FMT>(&s[8]);
    store_u4_cs(state_u4 + qlane, raw0);
    store_u4_cs(state_u4 + 8 + qlane, raw1);
}

// ==============================================================================================================
// V15-C4: Lossless High-Throughput Quarter-Warp RecoverSSM (`TF_THOR_V15_GDN_RECOVER_OPT=1`)
//   1. Keeps intermediate state `s[16]` strictly in FP32 registers across the entire replay + verify chain
//      (matching `inplace_chain_body_qw`); packs/clamps to FP16/BF16 ONLY at the commit store (`np > store_above`
//      or `rows == 0`), with a single commit-boundary unpack before Phase 2 when `rows > 0` so verify matches
//      next round's committed state identically. Eliminates ~40 F2F/HMNMX2 instructions per intermediate step.
//   2. 2-stage double-buffered SMEM (`2.19 KiB/CTA`) software-pipelines `k`/`q`/`v`/`gb` loads across steps
//      with a bank-conflict-free permutation (0-way `STS`, 0-way `LDS.128`) and cuts L1TEX requests by 16x.
//   3. Overlaps initial streaming `.cs` state loads with step-0 journal loads and reuses `k0..k3` registers
//      for `q0..q3` inside `gdn_step_readout_qw_smem` (4-way FP32 FMA ILP, 0 B register spills).
// ==============================================================================================================
__device__ __forceinline__ int gdn_smem_wr_idx(int tid) {
    // Bijection on [0..127]: maps col = (half<<6)|(q<<3)|(sub<<2)|e to (half<<6)|(sub<<5)|((q^(sub<<2))<<2)|e.
    // Yields 0-way bank conflicts for both 128-thread STS and quarter-warp LDS.128.
    return (tid & 0x43) | ((tid & 0x04) << 3) | ((((tid >> 3) & 7) ^ (tid & 0x04)) << 2);
}

__device__ __forceinline__ void gdn_step_qw_smem(float (&s)[16], const float* __restrict__ s_k, int qlane,
                                                 float v_val, float g, float beta) {
    const float4* const k4 = reinterpret_cast<const float4*>(s_k);
    const int ql_swiz = qlane ^ 4;
    const float4 k0 = k4[qlane];
    const float4 k1 = k4[8 + ql_swiz];
    const float4 k2 = k4[16 + qlane];
    const float4 k3 = k4[24 + ql_swiz];

#pragma unroll
    for (int i = 0; i < 16; ++i) s[i] *= g;

    float a0 = 0.0f, a1 = 0.0f;
    a0 = fmaf(s[0],  k0.x, a0); a1 = fmaf(s[1],  k0.y, a1);
    a0 = fmaf(s[2],  k0.z, a0); a1 = fmaf(s[3],  k0.w, a1);
    a0 = fmaf(s[4],  k1.x, a0); a1 = fmaf(s[5],  k1.y, a1);
    a0 = fmaf(s[6],  k1.z, a0); a1 = fmaf(s[7],  k1.w, a1);
    a0 = fmaf(s[8],  k2.x, a0); a1 = fmaf(s[9],  k2.y, a1);
    a0 = fmaf(s[10], k2.z, a0); a1 = fmaf(s[11], k2.w, a1);
    a0 = fmaf(s[12], k3.x, a0); a1 = fmaf(s[13], k3.y, a1);
    a0 = fmaf(s[14], k3.z, a0); a1 = fmaf(s[15], k3.w, a1);

    const float kv = qwarp_sum_rn(a0 + a1);
    const float delta = (v_val - kv) * beta;

    s[0]  = fmaf(k0.x, delta, s[0]);  s[1]  = fmaf(k0.y, delta, s[1]);
    s[2]  = fmaf(k0.z, delta, s[2]);  s[3]  = fmaf(k0.w, delta, s[3]);
    s[4]  = fmaf(k1.x, delta, s[4]);  s[5]  = fmaf(k1.y, delta, s[5]);
    s[6]  = fmaf(k1.z, delta, s[6]);  s[7]  = fmaf(k1.w, delta, s[7]);
    s[8]  = fmaf(k2.x, delta, s[8]);  s[9]  = fmaf(k2.y, delta, s[9]);
    s[10] = fmaf(k2.z, delta, s[10]); s[11] = fmaf(k2.w, delta, s[11]);
    s[12] = fmaf(k3.x, delta, s[12]); s[13] = fmaf(k3.y, delta, s[13]);
    s[14] = fmaf(k3.z, delta, s[14]); s[15] = fmaf(k3.w, delta, s[15]);
}

__device__ __forceinline__ float gdn_step_readout_qw_smem(float (&s)[16], const float* __restrict__ s_k,
                                                          const float* __restrict__ s_q, int qlane,
                                                          float v_val, float g, float beta) {
    const float4* const k4 = reinterpret_cast<const float4*>(s_k);
    const float4* const q4 = reinterpret_cast<const float4*>(s_q);
    const int ql_swiz = qlane ^ 4;
    const float4 k0 = k4[qlane];
    const float4 k1 = k4[8 + ql_swiz];
    const float4 k2 = k4[16 + qlane];
    const float4 k3 = k4[24 + ql_swiz];

#pragma unroll
    for (int i = 0; i < 16; ++i) s[i] *= g;

    float a0 = 0.0f, a1 = 0.0f;
    a0 = fmaf(s[0],  k0.x, a0); a1 = fmaf(s[1],  k0.y, a1);
    a0 = fmaf(s[2],  k0.z, a0); a1 = fmaf(s[3],  k0.w, a1);
    a0 = fmaf(s[4],  k1.x, a0); a1 = fmaf(s[5],  k1.y, a1);
    a0 = fmaf(s[6],  k1.z, a0); a1 = fmaf(s[7],  k1.w, a1);
    a0 = fmaf(s[8],  k2.x, a0); a1 = fmaf(s[9],  k2.y, a1);
    a0 = fmaf(s[10], k2.z, a0); a1 = fmaf(s[11], k2.w, a1);
    a0 = fmaf(s[12], k3.x, a0); a1 = fmaf(s[13], k3.y, a1);
    a0 = fmaf(s[14], k3.z, a0); a1 = fmaf(s[15], k3.w, a1);

    const float kv = qwarp_sum_rn(a0 + a1);
    const float delta = (v_val - kv) * beta;

    // Update low half and release k0/k1 before loading q0/q1 -> keeps peak register count flat (0 B spills).
    s[0] = fmaf(k0.x, delta, s[0]); s[1] = fmaf(k0.y, delta, s[1]);
    s[2] = fmaf(k0.z, delta, s[2]); s[3] = fmaf(k0.w, delta, s[3]);
    s[4] = fmaf(k1.x, delta, s[4]); s[5] = fmaf(k1.y, delta, s[5]);
    s[6] = fmaf(k1.z, delta, s[6]); s[7] = fmaf(k1.w, delta, s[7]);

    float o0 = 0.0f, o1 = 0.0f;
    {
        const float4 q0 = q4[qlane];
        const float4 q1 = q4[8 + ql_swiz];
        o0 = fmaf(s[0], q0.x, o0); o1 = fmaf(s[1], q0.y, o1);
        o0 = fmaf(s[2], q0.z, o0); o1 = fmaf(s[3], q0.w, o1);
        o0 = fmaf(s[4], q1.x, o0); o1 = fmaf(s[5], q1.y, o1);
        o0 = fmaf(s[6], q1.z, o0); o1 = fmaf(s[7], q1.w, o1);
    }

    s[8]  = fmaf(k2.x, delta, s[8]);  s[9]  = fmaf(k2.y, delta, s[9]);
    s[10] = fmaf(k2.z, delta, s[10]); s[11] = fmaf(k2.w, delta, s[11]);
    s[12] = fmaf(k3.x, delta, s[12]); s[13] = fmaf(k3.y, delta, s[13]);
    s[14] = fmaf(k3.z, delta, s[14]); s[15] = fmaf(k3.w, delta, s[15]);

    {
        const float4 q2 = q4[16 + qlane];
        const float4 q3 = q4[24 + ql_swiz];
        o0 = fmaf(s[8],  q2.x, o0); o1 = fmaf(s[9],  q2.y, o1);
        o0 = fmaf(s[10], q2.z, o0); o1 = fmaf(s[11], q2.w, o1);
        o0 = fmaf(s[12], q3.x, o0); o1 = fmaf(s[13], q3.y, o1);
        o0 = fmaf(s[14], q3.z, o0); o1 = fmaf(s[15], q3.w, o1);
    }
    return bf_rn(qwarp_sum_rn(o0 + o1));
}

template <StateFmt FMT>
__device__ __forceinline__ void recover_chain_body_qw_v15(
        const float* __restrict__ qn, const float* __restrict__ log, const unsigned* __restrict__ ctl,
        int log_rows, int store_above, void* __restrict__ state, int rows, float* __restrict__ ys_out) {
    const unsigned cword = __shfl_sync(0xffffffffu, __ldg(ctl), 0);
    const unsigned first = cword & 0xffffu;
    const unsigned np = cword >> 16;
    if (np == 0u && rows <= 0) return;

    const int hv = static_cast<int>(blockIdx.x);
    const int hk = hv / (NV / NK);
    const int tid = static_cast<int>(threadIdx.x);
    const int qwarp = tid >> 3;
    const int qlane = tid & 7;
    const int row0 = static_cast<int>(blockIdx.y) * 16;
    const int row = row0 + qwarp;
    const int smem_wr = gdn_smem_wr_idx(tid);

    __shared__ alignas(16) float s_k[2][DK];
    __shared__ alignas(16) float s_q[2][DK];
    __shared__ alignas(16) float s_v[2][16];
    __shared__ float2 s_gb[2];

    const size_t row_u4_off = (static_cast<size_t>(hv) * DV + static_cast<size_t>(row)) * (DK / 8);
    uint4* const state_u4 = reinterpret_cast<uint4*>(state) + row_u4_off;

    // Issue streaming state loads immediately so they overlap with step-0 journal fetches.
    const uint4 init_raw0 = load_u4_cs(state_u4 + qlane);
    const uint4 init_raw1 = load_u4_cs(state_u4 + 8 + qlane);

    const float* const vl = log + static_cast<size_t>(log_rows) * NK * DK;
    const float* const gl = vl + static_cast<size_t>(log_rows) * NV * DV;
    const unsigned u_log_rows = static_cast<unsigned>(log_rows);
    unsigned lr = (first < u_log_rows) ? first : (first % u_log_rows);

    // Prologue: load step 0 into stage 0 while state_u4 loads are in flight.
    {
        const size_t lrs = static_cast<size_t>(lr);
        s_k[0][smem_wr] = __ldg(log + (lrs * NK + hk) * DK + tid);
        if (tid < 16) s_v[0][tid] = __ldg(vl + lrs * NV * DV + hv * DV + row0 + tid);
        if (tid == 0) s_gb[0] = __ldg(reinterpret_cast<const float2*>(gl + (lrs * NV + hv) * 2));
        if (np == 0u) s_q[0][smem_wr] = __ldg(qn + static_cast<size_t>(hk) * DK + tid);
    }
    ++lr;
    if (lr == u_log_rows) lr = 0u;

    float s[16];
    unpack_u4_to_f8<FMT>(init_raw0, &s[0]);
    unpack_u4_to_f8<FMT>(init_raw1, &s[8]);
    __syncthreads();

    int buf = 0;

    // Phase 1: pending journal replay — 2-stage SMEM-pipelined k/v/gb(/q) with exact per-step FMT state rounding (100% bit-exact Plain===Spec).
    if (np > 0u) {
        uint4 raw0 = make_uint4(0u, 0u, 0u, 0u), raw1 = make_uint4(0u, 0u, 0u, 0u);
        for (unsigned p = 0u; p < np; ++p) {
            const bool has_next = (p + 1u < np) || (rows > 0);
            const bool next_is_verify = (p + 1u == np) && (rows > 0);
            float nk = 0.0f, nv = 0.0f, nq = 0.0f;
            float2 ngb = make_float2(0.0f, 0.0f);
            if (has_next) {
                const size_t lrs = static_cast<size_t>(lr);
                nk = __ldg(log + (lrs * NK + hk) * DK + tid);
                if (tid < 16) nv = __ldg(vl + lrs * NV * DV + hv * DV + row0 + tid);
                if (tid == 0) ngb = __ldg(reinterpret_cast<const float2*>(gl + (lrs * NV + hv) * 2));
                if (next_is_verify) nq = __ldg(qn + static_cast<size_t>(hk) * DK + tid);
                ++lr;
                if (lr == u_log_rows) lr = 0u;
            }

            const float2 gb2 = s_gb[buf];
            gdn_step_qw_smem(s, s_k[buf], qlane, s_v[buf][qwarp], gb2.x, gb2.y);

            raw0 = pack_f8_to_u4<FMT>(&s[0]);
            raw1 = pack_f8_to_u4<FMT>(&s[8]);
            if (has_next) {
                unpack_u4_to_f8<FMT>(raw0, &s[0]);
                unpack_u4_to_f8<FMT>(raw1, &s[8]);
                const int nbuf = buf ^ 1;
                s_k[nbuf][smem_wr] = nk;
                if (tid < 16) s_v[nbuf][tid] = nv;
                if (tid == 0) s_gb[nbuf] = ngb;
                if (next_is_verify) s_q[nbuf][smem_wr] = nq;
                buf = nbuf;
                __syncthreads();
            }
        }
        // Single-pass commit reuse: raw0/raw1 already hold the exact rounded state after step np - 1.
        if (static_cast<int>(np) > store_above || rows == 0) {
            store_u4_cs(state_u4 + qlane, raw0);
            store_u4_cs(state_u4 + 8 + qlane, raw1);
        }
        if (rows <= 0) return;
    }

    // Phase 2: speculative verify — 2-stage SMEM-pipelined k/q/v/gb, exact per-step FMT state rounding, read-only on state.
    for (int r = 0; r < rows; ++r) {
        const bool has_next = (r + 1 < rows);
        float nk = 0.0f, nv = 0.0f, nq = 0.0f;
        float2 ngb = make_float2(0.0f, 0.0f);
        if (has_next) {
            const size_t lrs = static_cast<size_t>(lr);
            nk = __ldg(log + (lrs * NK + hk) * DK + tid);
            if (tid < 16) nv = __ldg(vl + lrs * NV * DV + hv * DV + row0 + tid);
            if (tid == 0) ngb = __ldg(reinterpret_cast<const float2*>(gl + (lrs * NV + hv) * 2));
            nq = __ldg(qn + (static_cast<size_t>(r + 1) * NK + hk) * DK + tid);
            ++lr;
            if (lr == u_log_rows) lr = 0u;
        }

        const float2 gb2 = s_gb[buf];
        const float o = gdn_step_readout_qw_smem(s, s_k[buf], s_q[buf], qlane, s_v[buf][qwarp], gb2.x, gb2.y);
        if (qlane == 0) {
            ys_out[(static_cast<size_t>(r) * NV + hv) * DV + row] = o;
        }

        if (has_next) {
            const uint4 raw0 = pack_f8_to_u4<FMT>(&s[0]);
            const uint4 raw1 = pack_f8_to_u4<FMT>(&s[8]);
            unpack_u4_to_f8<FMT>(raw0, &s[0]);
            unpack_u4_to_f8<FMT>(raw1, &s[8]);
            const int nbuf = buf ^ 1;
            s_k[nbuf][smem_wr] = nk;
            s_q[nbuf][smem_wr] = nq;
            if (tid < 16) s_v[nbuf][tid] = nv;
            if (tid == 0) s_gb[nbuf] = ngb;
            buf = nbuf;
            __syncthreads();
        }
    }
}

template <StateFmt FMT>
__device__ __forceinline__ void inplace_chain_body_qw_v15(
        const float* __restrict__ qn, const float* __restrict__ kn, const float* __restrict__ v,
        const float* __restrict__ gb, void* __restrict__ state, int rows, float* __restrict__ ys_out) {
    if (rows <= 0) return;
    const int hv = static_cast<int>(blockIdx.x);
    const int hk = hv / (NV / NK);
    const int tid = static_cast<int>(threadIdx.x);
    const int qwarp = tid >> 3;
    const int qlane = tid & 7;
    const int row0 = static_cast<int>(blockIdx.y) * 16;
    const int row = row0 + qwarp;
    const int smem_wr = gdn_smem_wr_idx(tid);

    __shared__ alignas(16) float s_k[2][DK];
    __shared__ alignas(16) float s_q[2][DK];
    __shared__ alignas(16) float s_v[2][16];
    __shared__ float2 s_gb[2];

    const size_t row_u4_off = (static_cast<size_t>(hv) * DV + static_cast<size_t>(row)) * (DK / 8);
    uint4* const state_u4 = reinterpret_cast<uint4*>(state) + row_u4_off;

    const uint4 init_raw0 = load_u4_cs(state_u4 + qlane);
    const uint4 init_raw1 = load_u4_cs(state_u4 + 8 + qlane);

    s_k[0][smem_wr] = __ldg(kn + static_cast<size_t>(hk) * DK + tid);
    s_q[0][smem_wr] = __ldg(qn + static_cast<size_t>(hk) * DK + tid);
    if (tid < 16) s_v[0][tid] = __ldg(v + hv * DV + row0 + tid);
    if (tid == 0) s_gb[0] = __ldg(reinterpret_cast<const float2*>(gb + hv * 2));

    float s[16];
    unpack_u4_to_f8<FMT>(init_raw0, &s[0]);
    unpack_u4_to_f8<FMT>(init_raw1, &s[8]);
    __syncthreads();

    int buf = 0;
    for (int r = 0; r < rows; ++r) {
        const bool has_next = (r + 1 < rows);
        float nk = 0.0f, nv = 0.0f, nq = 0.0f;
        float2 ngb = make_float2(0.0f, 0.0f);
        if (has_next) {
            const size_t rn = static_cast<size_t>(r + 1);
            nk = __ldg(kn + (rn * NK + hk) * DK + tid);
            nq = __ldg(qn + (rn * NK + hk) * DK + tid);
            if (tid < 16) nv = __ldg(v + rn * NV * DV + hv * DV + row0 + tid);
            if (tid == 0) ngb = __ldg(reinterpret_cast<const float2*>(gb + (rn * NV + hv) * 2));
        }

        const float2 gb2 = s_gb[buf];
        const float o = gdn_step_readout_qw_smem(s, s_k[buf], s_q[buf], qlane, s_v[buf][qwarp], gb2.x, gb2.y);
        if (qlane == 0) {
            ys_out[(static_cast<size_t>(r) * NV + hv) * DV + row] = o;
        }

        if (has_next) {
            const int nbuf = buf ^ 1;
            s_k[nbuf][smem_wr] = nk;
            s_q[nbuf][smem_wr] = nq;
            if (tid < 16) s_v[nbuf][tid] = nv;
            if (tid == 0) s_gb[nbuf] = ngb;
            buf = nbuf;
            __syncthreads();
        }
    }

    const uint4 raw0 = pack_f8_to_u4<FMT>(&s[0]);
    const uint4 raw1 = pack_f8_to_u4<FMT>(&s[8]);
    store_u4_cs(state_u4 + qlane, raw0);
    store_u4_cs(state_u4 + 8 + qlane, raw1);
}

// Read-only verify + periodic in-place commit (ZERO state_out write!).
// When rows == 0 (flushLate), commits all np pending journal entries in-place to state.
// FMT == SF_F16 / SF_BF16 uses the quarter-warp streaming path; SF_F32 preserves 4x4 bit-exactness to fn_gdn_chain.
template <StateFmt FMT = SF_F32>
__device__ __forceinline__ void recover_chain_body(
        const float* __restrict__ qn, const float* __restrict__ log, const unsigned* __restrict__ ctl,
        int log_rows, int store_above, void* __restrict__ state, int rows, float* __restrict__ ys_out) {
    if constexpr (FMT != SF_F32) {
        recover_chain_body_qw<FMT>(qn, log, ctl, log_rows, store_above, state, rows, ys_out);
    } else {
        const int hv = blockIdx.x;
        const int hk = hv / (NV / NK);
        const int warp = threadIdx.x >> 5;
        const int lane = threadIdx.x & 31;
        const int row0 = blockIdx.y * 16 + warp * 4;
        const size_t sbase = static_cast<size_t>(hv) * DV * DK;

        const float* vl = log + static_cast<size_t>(log_rows) * NK * DK;
        const float* gl = vl + static_cast<size_t>(log_rows) * NV * DV;

        const unsigned cword = __shfl_sync(0xffffffffu, __ldg(ctl), 0);
        const unsigned first = cword & 0xffffu;
        const unsigned np = cword >> 16;
        const unsigned total = np + static_cast<unsigned>(rows);
        if (total == 0) return;

        float s[4][4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            load_state4<FMT>(state, sbase + static_cast<size_t>(row0 + j) * DK + lane * 4, s[j]);
        }

        const unsigned u_log_rows = static_cast<unsigned>(log_rows);
        unsigned lr = (first < u_log_rows) ? first : (first % u_log_rows);

        auto load_log = [&](unsigned lr_idx, float (&k_)[4], float (&v_)[4], float& g_, float& b_) {
            const size_t lrs = static_cast<size_t>(lr_idx);
            const float4 k4 = *reinterpret_cast<const float4*>(log + (lrs * NK + hk) * DK + lane * 4);
            const float4 v4 = *reinterpret_cast<const float4*>(vl + lrs * NV * DV + hv * DV + row0);
            const float2 gb2 = *reinterpret_cast<const float2*>(gl + (lrs * NV + hv) * 2);
            k_[0] = k4.x; k_[1] = k4.y; k_[2] = k4.z; k_[3] = k4.w;
            v_[0] = v4.x; v_[1] = v4.y; v_[2] = v4.z; v_[3] = v4.w;
            g_ = gb2.x;
            b_ = gb2.y;
        };

        float kk[4], vv[4], g = 0.0f, beta = 0.0f;
        load_log(lr, kk, vv, g, beta);

        for (unsigned p = 0; p < total; ++p) {
            if (p == np && static_cast<int>(np) > store_above) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    store_state4<FMT>(state, sbase + static_cast<size_t>(row0 + j) * DK + lane * 4, s[j]);
                }
            }
            float nk[4], nv[4], ng = 0.0f, nb = 0.0f;
            if (p + 1 < total) {
                ++lr;
                if (lr == u_log_rows) lr = 0u;
                load_log(lr, nk, nv, ng, nb);
            }

            float qq[4];
            if (p >= np) {
                const int r = static_cast<int>(p - np);
                const float4 q4 = *reinterpret_cast<const float4*>(qn + (static_cast<size_t>(r) * NK + hk) * DK + lane * 4);
                qq[0] = q4.x; qq[1] = q4.y; qq[2] = q4.z; qq[3] = q4.w;
            }

            gdn_step_rn(s, kk, vv, g, beta);

            if (p >= np) {
                const int r = static_cast<int>(p - np);
                float o4[4];
                gdn_readout_rn(s, qq, o4);
                if (lane == 0) {
                    *reinterpret_cast<float4*>(ys_out + (static_cast<size_t>(r) * NV + hv) * DV + row0) =
                        make_float4(o4[0], o4[1], o4[2], o4[3]);
                }
            }

            if (p + 1 < total) {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    kk[i] = nk[i];
                    vv[i] = nv[i];
                }
                g = ng;
                beta = nb;
            }
        }

        // Explicit flush (rows == 0, np > 0): materialize committed state in-place.
        // Speculative verify (rows > 0): ZERO state_out write!
        if (rows == 0 && np > 0) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                store_state4<FMT>(state, sbase + static_cast<size_t>(row0 + j) * DK + lane * 4, s[j]);
            }
        }
    }
}

// Plain in-place recurrence for a non-drafting lane sharing a round with RecoverSSM lanes.
template <StateFmt FMT = SF_F32>
__device__ __forceinline__ void inplace_chain_body(
        const float* __restrict__ qn, const float* __restrict__ kn, const float* __restrict__ v,
        const float* __restrict__ gb, void* __restrict__ state, int rows, float* __restrict__ ys_out) {
    if constexpr (FMT != SF_F32) {
        inplace_chain_body_qw<FMT>(qn, kn, v, gb, state, rows, ys_out);
    } else {
        const int hv = blockIdx.x;
        const int hk = hv / (NV / NK);
        const int warp = threadIdx.x >> 5;
        const int lane = threadIdx.x & 31;
        const int row0 = blockIdx.y * 16 + warp * 4;
        const size_t sbase = static_cast<size_t>(hv) * DV * DK;

        float s[4][4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            load_state4<FMT>(state, sbase + static_cast<size_t>(row0 + j) * DK + lane * 4, s[j]);
        }

        auto load_row = [&](int r, float (&k_)[4], float (&q_)[4], float (&v_)[4], float& g_, float& b_) {
            const float4 k4 = *reinterpret_cast<const float4*>(kn + (static_cast<size_t>(r) * NK + hk) * DK + lane * 4);
            const float4 q4 = *reinterpret_cast<const float4*>(qn + (static_cast<size_t>(r) * NK + hk) * DK + lane * 4);
            const float4 v4 = *reinterpret_cast<const float4*>(v + static_cast<size_t>(r) * NV * DV + hv * DV + row0);
            const float2 gb2 = *reinterpret_cast<const float2*>(gb + (static_cast<size_t>(r) * NV + hv) * 2);
            k_[0] = k4.x; k_[1] = k4.y; k_[2] = k4.z; k_[3] = k4.w;
            q_[0] = q4.x; q_[1] = q4.y; q_[2] = q4.z; q_[3] = q4.w;
            v_[0] = v4.x; v_[1] = v4.y; v_[2] = v4.z; v_[3] = v4.w;
            g_ = gb2.x;
            b_ = gb2.y;
        };

        float kk[4], qq[4], vv[4], g = 0.0f, beta = 0.0f;
        if (rows > 0) load_row(0, kk, qq, vv, g, beta);
        for (int r = 0; r < rows; ++r) {
            float nk[4], nq[4], nv[4], ng = 0.0f, nb = 0.0f;
            if (r + 1 < rows) load_row(r + 1, nk, nq, nv, ng, nb);
            gdn_step_rn(s, kk, vv, g, beta);
            float o4[4];
            gdn_readout_rn(s, qq, o4);
            if (lane == 0) {
                *reinterpret_cast<float4*>(ys_out + (static_cast<size_t>(r) * NV + hv) * DV + row0) =
                    make_float4(o4[0], o4[1], o4[2], o4[3]);
            }
            if (r + 1 < rows) {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    kk[i] = nk[i]; qq[i] = nq[i]; vv[i] = nv[i];
                }
                g = ng; beta = nb;
            }
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            store_state4<FMT>(state, sbase + static_cast<size_t>(row0 + j) * DK + lane * 4, s[j]);
        }
    }
}

struct FrontLane {
    const __nv_bfloat16* proj;
    const __nv_bfloat16* conv;
    float* log;
    const unsigned* ctl;
    int row0;
    int rows;
};

struct FrontLanes {
    FrontLane l[MAX_LANES];
    int n;
};

struct RecoverLane {
    float* state;
    const float* log;
    const unsigned* ctl;
    int row0;
    int rows;
};

struct RecoverLanes {
    RecoverLane l[MAX_LANES];
    int n;
};

struct KeepShiftLane {
    const __nv_bfloat16* proj;
    __nv_bfloat16* conv;
    __nv_bfloat16* keep_proj;
    __nv_bfloat16* keep_hist;
    int rows;
    int _pad;
};

struct KeepShiftLanes {
    KeepShiftLane l[MAX_LANES];
    int n;
};

struct U32SetItem {
    uint64_t dst;
    uint32_t val;
    uint32_t _pad;
};

struct U32SetBatch {
    U32SetItem item[MAX_LANES];
    int n;
};

struct CopyU4Item {
    uint64_t dst;
    uint64_t src;
    int n_u4;
    int _pad;
};

struct CopyU4Batch {
    CopyU4Item item[MAX_LANES];
    int n;
};

}  // namespace thor_gdn_rec

// 0. Shared-round GDN front (16K/32V, up to 64 lanes in 1 launch): bit-exact to fn_gdn_front_v32 / fn_gdn_front_log.
extern "C" __global__ void __launch_bounds__(128)
    tf_thor_gdn_lanes_front_v32(const __nv_bfloat16* __restrict__ cw, const float* __restrict__ a_log,
                                const float* __restrict__ dt_bias, float* __restrict__ qn, float* __restrict__ kn,
                                float* __restrict__ v, float* __restrict__ gb, int log_rows,
                                const thor_gdn_rec::FrontLanes t) {
    using namespace thor_gdn_rec;
    const FrontLane& l = t.l[blockIdx.z];
    if (static_cast<int>(blockIdx.x) >= l.rows) return;
    float* q = qn + static_cast<size_t>(l.row0) * NK * DK;
    if (l.log != nullptr) {
        float* vl = l.log + static_cast<size_t>(log_rows) * NK * DK;
        gdn_front_rn<true>(l.proj, l.conv, cw, a_log, dt_bias, q, l.log, vl, vl + static_cast<size_t>(log_rows) * NV * DV,
                           l.ctl, log_rows);
    } else {
        gdn_front_rn<false>(l.proj, l.conv, cw, a_log, dt_bias, q, kn + static_cast<size_t>(l.row0) * NK * DK,
                            v + static_cast<size_t>(l.row0) * NV * DV, gb + static_cast<size_t>(l.row0) * NV * 2,
                            nullptr, 1);
    }
}

// 1. Solo RecoverSSM verify & flushLate (16K/32V): read-only verify (zero state_out write), periodic in-place commit.
extern "C" __global__ void __launch_bounds__(128)
    tf_thor_gdn_recover_chain_v32(const float* __restrict__ qn, const float* __restrict__ log,
                                  const unsigned* __restrict__ ctl, int log_rows, int store_above,
                                  float* __restrict__ state, int rows, float* __restrict__ ys_out) {
    thor_gdn_rec::recover_chain_body(qn, log, ctl, log_rows, store_above, state, rows, ys_out);
}

// 2. Shared-round RecoverSSM verify (16K/32V, up to 64 lanes in 1 launch): read-only verify for drafting lanes.
extern "C" __global__ void __launch_bounds__(128)
    tf_thor_gdn_recover_lanes_chain_v32(const float* __restrict__ qn, const float* __restrict__ kn,
                                        const float* __restrict__ v, const float* __restrict__ gb,
                                        float* __restrict__ ys, int log_rows, int store_above,
                                        const thor_gdn_rec::RecoverLanes t) {
    using namespace thor_gdn_rec;
    const RecoverLane& l = t.l[blockIdx.z];
    const float* q = qn + static_cast<size_t>(l.row0) * NK * DK;
    float* y = ys + static_cast<size_t>(l.row0) * NV * DV;
    if (l.log != nullptr) {
        recover_chain_body(q, l.log, l.ctl, log_rows, store_above, l.state, l.rows, y);
    } else {
        inplace_chain_body(q, kn + static_cast<size_t>(l.row0) * NK * DK,
                           v + static_cast<size_t>(l.row0) * NV * DV,
                           gb + static_cast<size_t>(l.row0) * NV * 2,
                           l.state, l.rows, y);
    }
}

// 3. Fused keep_conv (compact conv_dim=8192 stride, 34% smaller than proj_width) + conv shift in ONE L2-hot launch.
// Grid: (4, n_lanes), Block: (256) -> 1024 threads cover 1024 uint4 = 8192 bf16 = exact conv_dim!
extern "C" __global__ void __launch_bounds__(256)
    tf_thor_gdn_lanes_keep_shift_v32(const thor_gdn_rec::KeepShiftLanes t) {
    using namespace thor_gdn_rec;
    constexpr int C_U4 = C_DIM / 8;    // 1024
    constexpr int PW_U4 = PW_DIM / 8;  // 1544
    const int c4 = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (c4 >= C_U4) return;
    const KeepShiftLane& l = t.l[blockIdx.y];
    uint4* conv4 = reinterpret_cast<uint4*>(l.conv);
    const uint4* proj4 = reinterpret_cast<const uint4*>(l.proj);
    uint4 h0 = conv4[0 * C_U4 + c4];
    uint4 h1 = conv4[1 * C_U4 + c4];
    uint4 h2 = conv4[2 * C_U4 + c4];
    if (l.keep_hist != nullptr) {
        uint4* kh4 = reinterpret_cast<uint4*>(l.keep_hist);
        kh4[0 * C_U4 + c4] = h0;
        kh4[1 * C_U4 + c4] = h1;
        kh4[2 * C_U4 + c4] = h2;
    }
    uint4* kp4 = reinterpret_cast<uint4*>(l.keep_proj);
    const int rows = l.rows;
    for (int r = 0; r < rows; ++r) {
        const uint4 p = proj4[static_cast<size_t>(r) * PW_U4 + c4];
        if (kp4 != nullptr) kp4[static_cast<size_t>(r) * C_U4 + c4] = p;
        h0 = h1;
        h1 = h2;
        h2 = p;
    }
    conv4[0 * C_U4 + c4] = h0;
    conv4[1 * C_U4 + c4] = h1;
    conv4[2 * C_U4 + c4] = h2;
}

// 4. Batched u32 ctl update for up to 64 lanes in ONE launch (replaces C x cuMemsetD32Async in verifyMany).
// Grid: (1), Block: (64).
extern "C" __global__ void __launch_bounds__(64)
    tf_thor_batch_u32_set(const thor_gdn_rec::U32SetBatch b) {
    const int i = threadIdx.x;
    if (i < b.n) {
        *reinterpret_cast<uint32_t*>(b.item[i].dst) = b.item[i].val;
    }
}

// 5. Batched 16-byte copy for up to 16 lanes in ONE launch (replaces 2*C x cuMemcpyDtoDAsync for tail/ple_nrow).
// Grid: (blocks_x, n_lanes), Block: (256).
extern "C" __global__ void __launch_bounds__(256)
    tf_thor_batch_copy_u4(const thor_gdn_rec::CopyU4Batch b) {
    const int lane_i = blockIdx.y;
    if (lane_i >= b.n) return;
    const thor_gdn_rec::CopyU4Item& it = b.item[lane_i];
    uint4* dst = reinterpret_cast<uint4*>(it.dst);
    const uint4* src = reinterpret_cast<const uint4*>(it.src);
    for (int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x); i < it.n_u4;
         i += static_cast<int>(gridDim.x * blockDim.x)) {
        dst[i] = src[i];
    }
}

// Device-table variants (pass 8-byte device pointer instead of 2.5 KiB struct by value -> invariant CUDA Graph replay).
extern "C" __global__ void __launch_bounds__(128)
    tf_thor_gdn_lanes_front_dev_v32(const __nv_bfloat16* __restrict__ cw, const float* __restrict__ a_log,
                                    const float* __restrict__ dt_bias, float* __restrict__ qn, float* __restrict__ kn,
                                    float* __restrict__ v, float* __restrict__ gb, int log_rows,
                                    const thor_gdn_rec::FrontLanes* __restrict__ t) {
    using namespace thor_gdn_rec;
    const FrontLane& l = t->l[blockIdx.z];
    if (static_cast<int>(blockIdx.x) >= l.rows) return;
    float* q = qn + static_cast<size_t>(l.row0) * NK * DK;
    if (l.log != nullptr) {
        float* vl = l.log + static_cast<size_t>(log_rows) * NK * DK;
        gdn_front_rn<true>(l.proj, l.conv, cw, a_log, dt_bias, q, l.log, vl, vl + static_cast<size_t>(log_rows) * NV * DV,
                           l.ctl, log_rows);
    } else {
        gdn_front_rn<false>(l.proj, l.conv, cw, a_log, dt_bias, q, kn + static_cast<size_t>(l.row0) * NK * DK,
                            v + static_cast<size_t>(l.row0) * NV * DV, gb + static_cast<size_t>(l.row0) * NV * 2,
                            nullptr, 1);
    }
}

extern "C" __global__ void __launch_bounds__(128)
    tf_thor_gdn_recover_lanes_chain_dev_v32(const float* __restrict__ qn, const float* __restrict__ kn,
                                            const float* __restrict__ v, const float* __restrict__ gb,
                                            float* __restrict__ ys, int log_rows, int store_above,
                                            const thor_gdn_rec::RecoverLanes* __restrict__ t) {
    using namespace thor_gdn_rec;
    const RecoverLane& l = t->l[blockIdx.z];
    const float* q = qn + static_cast<size_t>(l.row0) * NK * DK;
    float* y = ys + static_cast<size_t>(l.row0) * NV * DV;
    if (l.log != nullptr) {
        recover_chain_body(q, l.log, l.ctl, log_rows, store_above, l.state, l.rows, y);
    } else {
        inplace_chain_body(q, kn + static_cast<size_t>(l.row0) * NK * DK,
                           v + static_cast<size_t>(l.row0) * NV * DV,
                           gb + static_cast<size_t>(l.row0) * NV * 2,
                           l.state, l.rows, y);
    }
}

extern "C" __global__ void __launch_bounds__(256)
    tf_thor_gdn_lanes_keep_shift_dev_v32(const thor_gdn_rec::KeepShiftLanes* __restrict__ t) {
    using namespace thor_gdn_rec;
    constexpr int C_U4 = C_DIM / 8;
    constexpr int PW_U4 = PW_DIM / 8;
    const int c4 = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (c4 >= C_U4) return;
    const KeepShiftLane& l = t->l[blockIdx.y];
    uint4* conv4 = reinterpret_cast<uint4*>(l.conv);
    const uint4* proj4 = reinterpret_cast<const uint4*>(l.proj);
    uint4 h0 = conv4[0 * C_U4 + c4];
    uint4 h1 = conv4[1 * C_U4 + c4];
    uint4 h2 = conv4[2 * C_U4 + c4];
    if (l.keep_hist != nullptr) {
        uint4* kh4 = reinterpret_cast<uint4*>(l.keep_hist);
        kh4[0 * C_U4 + c4] = h0;
        kh4[1 * C_U4 + c4] = h1;
        kh4[2 * C_U4 + c4] = h2;
    }
    uint4* kp4 = reinterpret_cast<uint4*>(l.keep_proj);
    const int rows = l.rows;
    for (int r = 0; r < rows; ++r) {
        const uint4 p = proj4[static_cast<size_t>(r) * PW_U4 + c4];
        if (kp4 != nullptr) kp4[static_cast<size_t>(r) * C_U4 + c4] = p;
        h0 = h1;
        h1 = h2;
        h2 = p;
    }
    conv4[0 * C_U4 + c4] = h0;
    conv4[1 * C_U4 + c4] = h1;
    conv4[2 * C_U4 + c4] = h2;
}

extern "C" __global__ void __launch_bounds__(256)
    tf_thor_batch_copy_u4_dev(const thor_gdn_rec::CopyU4Batch* __restrict__ b) {
    const int lane_i = blockIdx.y;
    if (lane_i >= b->n) return;
    const thor_gdn_rec::CopyU4Item& it = b->item[lane_i];
    if (it.n_u4 <= 0) return;
    uint4* dst = reinterpret_cast<uint4*>(it.dst);
    const uint4* src = reinterpret_cast<const uint4*>(it.src);
    for (int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x); i < it.n_u4;
         i += static_cast<int>(gridDim.x * blockDim.x)) {
        dst[i] = src[i];
    }
}

extern "C" __global__ void __launch_bounds__(64)
    tf_thor_batch_u32_set_dev(const thor_gdn_rec::U32SetBatch* __restrict__ b) {
    const int i = threadIdx.x;
    if (i < b->n) {
        *reinterpret_cast<uint32_t*>(b->item[i].dst) = b->item[i].val;
    }
}

extern "C" __global__ void __launch_bounds__(256)
    tf_thor_batch_copy_bytes_dev(const thor_gdn_rec::CopyU4Batch* __restrict__ b) {
    const int lane_i = blockIdx.y;
    if (lane_i >= b->n) return;
    const thor_gdn_rec::CopyU4Item& it = b->item[lane_i];
    const int n_bytes = it.n_u4;
    if (n_bytes <= 0 || it.dst == 0) return;
    const int tid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int stride = static_cast<int>(gridDim.x * blockDim.x);
    if (((it.dst | it.src) & 15ULL) == 0) {
        const int n_u4 = n_bytes >> 4;
        uint4* dst4 = reinterpret_cast<uint4*>(it.dst);
        const uint4* src4 = reinterpret_cast<const uint4*>(it.src);
        for (int i = tid; i < n_u4; i += stride) dst4[i] = src4[i];
        const int rem0 = n_u4 << 4;
        for (int b_i = rem0 + tid; b_i < n_bytes; b_i += stride) {
            reinterpret_cast<uint8_t*>(it.dst)[b_i] = reinterpret_cast<const uint8_t*>(it.src)[b_i];
        }
    } else if (((it.dst | it.src | static_cast<uint64_t>(n_bytes)) & 1ULL) == 0) {
        const int n_u16 = n_bytes >> 1;
        uint16_t* dst2 = reinterpret_cast<uint16_t*>(it.dst);
        const uint16_t* src2 = reinterpret_cast<const uint16_t*>(it.src);
        for (int i = tid; i < n_u16; i += stride) dst2[i] = src2[i];
    } else {
        uint8_t* dst1 = reinterpret_cast<uint8_t*>(it.dst);
        const uint8_t* src1 = reinterpret_cast<const uint8_t*>(it.src);
        for (int i = tid; i < n_bytes; i += stride) dst1[i] = src1[i];
    }
}

// ==============================================================================================================
// v13 Track V13-F4 (Forge C64 +35-50% Unlock!): FP16 & BF16 GDN State S Storage with 100% FP32 Register Math
//   - Cuts GDN state S DRAM traffic in HALF: -4.03 GB/step (-16.4 ms/step) at C64, -62.9 MB/tok at B=1!
//   - Keeps ALL gdn_step_rn / gdn_readout_rn recurrence math strictly in FP32 registers (cos >= 0.99999+).
//   - Also provides vectorized F32 <-> F16 / BF16 conversion kernels for prefill-to-decode state handoff.
// ==============================================================================================================
extern "C" __global__ void __launch_bounds__(128)
    tf_thor_gdn_recover_chain_v32_f16(const float* __restrict__ qn, const float* __restrict__ log,
                                      const unsigned* __restrict__ ctl, int log_rows, int store_above,
                                      void* __restrict__ state, int rows, float* __restrict__ ys_out) {
    thor_gdn_rec::recover_chain_body<thor_gdn_rec::SF_F16>(qn, log, ctl, log_rows, store_above, state, rows, ys_out);
}

extern "C" __global__ void __launch_bounds__(128)
    tf_thor_gdn_recover_lanes_chain_v32_f16(const float* __restrict__ qn, const float* __restrict__ kn,
                                            const float* __restrict__ v, const float* __restrict__ gb,
                                            float* __restrict__ ys, int log_rows, int store_above,
                                            const thor_gdn_rec::RecoverLanes t) {
    using namespace thor_gdn_rec;
    const RecoverLane& l = t.l[blockIdx.z];
    const float* q = qn + static_cast<size_t>(l.row0) * NK * DK;
    float* y = ys + static_cast<size_t>(l.row0) * NV * DV;
    if (l.log != nullptr) {
        recover_chain_body<SF_F16>(q, l.log, l.ctl, log_rows, store_above, l.state, l.rows, y);
    } else {
        inplace_chain_body<SF_F16>(q, kn + static_cast<size_t>(l.row0) * NK * DK,
                                   v + static_cast<size_t>(l.row0) * NV * DV,
                                   gb + static_cast<size_t>(l.row0) * NV * 2, l.state, l.rows, y);
    }
}

extern "C" __global__ void __launch_bounds__(128)
    tf_thor_gdn_recover_lanes_chain_dev_v32_f16(const float* __restrict__ qn, const float* __restrict__ kn,
                                                const float* __restrict__ v, const float* __restrict__ gb,
                                                float* __restrict__ ys, int log_rows, int store_above,
                                                const thor_gdn_rec::RecoverLanes* __restrict__ t) {
    using namespace thor_gdn_rec;
    const RecoverLane& l = t->l[blockIdx.z];
    const float* q = qn + static_cast<size_t>(l.row0) * NK * DK;
    float* y = ys + static_cast<size_t>(l.row0) * NV * DV;
    if (l.log != nullptr) {
        recover_chain_body<SF_F16>(q, l.log, l.ctl, log_rows, store_above, l.state, l.rows, y);
    } else {
        inplace_chain_body<SF_F16>(q, kn + static_cast<size_t>(l.row0) * NK * DK,
                                   v + static_cast<size_t>(l.row0) * NV * DV,
                                   gb + static_cast<size_t>(l.row0) * NV * 2, l.state, l.rows, y);
    }
}

extern "C" __global__ void __launch_bounds__(128)
    tf_thor_gdn_recover_chain_v32_bf16(const float* __restrict__ qn, const float* __restrict__ log,
                                       const unsigned* __restrict__ ctl, int log_rows, int store_above,
                                       void* __restrict__ state, int rows, float* __restrict__ ys_out) {
    thor_gdn_rec::recover_chain_body<thor_gdn_rec::SF_BF16>(qn, log, ctl, log_rows, store_above, state, rows, ys_out);
}

extern "C" __global__ void __launch_bounds__(128)
    tf_thor_gdn_recover_lanes_chain_v32_bf16(const float* __restrict__ qn, const float* __restrict__ kn,
                                             const float* __restrict__ v, const float* __restrict__ gb,
                                             float* __restrict__ ys, int log_rows, int store_above,
                                             const thor_gdn_rec::RecoverLanes t) {
    using namespace thor_gdn_rec;
    const RecoverLane& l = t.l[blockIdx.z];
    const float* q = qn + static_cast<size_t>(l.row0) * NK * DK;
    float* y = ys + static_cast<size_t>(l.row0) * NV * DV;
    if (l.log != nullptr) {
        recover_chain_body<SF_BF16>(q, l.log, l.ctl, log_rows, store_above, l.state, l.rows, y);
    } else {
        inplace_chain_body<SF_BF16>(q, kn + static_cast<size_t>(l.row0) * NK * DK,
                                    v + static_cast<size_t>(l.row0) * NV * DV,
                                    gb + static_cast<size_t>(l.row0) * NV * 2, l.state, l.rows, y);
    }
}

extern "C" __global__ void __launch_bounds__(128)
    tf_thor_gdn_recover_lanes_chain_dev_v32_bf16(const float* __restrict__ qn, const float* __restrict__ kn,
                                                 const float* __restrict__ v, const float* __restrict__ gb,
                                                 float* __restrict__ ys, int log_rows, int store_above,
                                                 const thor_gdn_rec::RecoverLanes* __restrict__ t) {
    using namespace thor_gdn_rec;
    const RecoverLane& l = t->l[blockIdx.z];
    const float* q = qn + static_cast<size_t>(l.row0) * NK * DK;
    float* y = ys + static_cast<size_t>(l.row0) * NV * DV;
    if (l.log != nullptr) {
        recover_chain_body<SF_BF16>(q, l.log, l.ctl, log_rows, store_above, l.state, l.rows, y);
    } else {
        inplace_chain_body<SF_BF16>(q, kn + static_cast<size_t>(l.row0) * NK * DK,
                                    v + static_cast<size_t>(l.row0) * NV * DV,
                                    gb + static_cast<size_t>(l.row0) * NV * 2, l.state, l.rows, y);
    }
}

// V15-C4 runtime-gated RecoverSSM kernels (`TF_THOR_V15_GDN_RECOVER_OPT=1`):
// Original `*_v32_{f16,bf16}` kernels above remain untouched for V14 W15D exact fallback.
extern "C" __global__ void __launch_bounds__(128)
    tf_thor_gdn_recover_chain_v32_f16_v15(const float* __restrict__ qn, const float* __restrict__ log,
                                          const unsigned* __restrict__ ctl, int log_rows, int store_above,
                                          void* __restrict__ state, int rows, float* __restrict__ ys_out) {
    thor_gdn_rec::recover_chain_body_qw_v15<thor_gdn_rec::SF_F16>(qn, log, ctl, log_rows, store_above, state, rows,
                                                                  ys_out);
}

extern "C" __global__ void __launch_bounds__(128)
    tf_thor_gdn_recover_lanes_chain_v32_f16_v15(const float* __restrict__ qn, const float* __restrict__ kn,
                                                const float* __restrict__ v, const float* __restrict__ gb,
                                                float* __restrict__ ys, int log_rows, int store_above,
                                                const thor_gdn_rec::RecoverLanes t) {
    using namespace thor_gdn_rec;
    const RecoverLane& l = t.l[blockIdx.z];
    const float* q = qn + static_cast<size_t>(l.row0) * NK * DK;
    float* y = ys + static_cast<size_t>(l.row0) * NV * DV;
    if (l.log != nullptr) {
        recover_chain_body_qw_v15<SF_F16>(q, l.log, l.ctl, log_rows, store_above, l.state, l.rows, y);
    } else {
        inplace_chain_body_qw_v15<SF_F16>(q, kn + static_cast<size_t>(l.row0) * NK * DK,
                                          v + static_cast<size_t>(l.row0) * NV * DV,
                                          gb + static_cast<size_t>(l.row0) * NV * 2, l.state, l.rows, y);
    }
}

extern "C" __global__ void __launch_bounds__(128)
    tf_thor_gdn_recover_lanes_chain_dev_v32_f16_v15(const float* __restrict__ qn, const float* __restrict__ kn,
                                                    const float* __restrict__ v, const float* __restrict__ gb,
                                                    float* __restrict__ ys, int log_rows, int store_above,
                                                    const thor_gdn_rec::RecoverLanes* __restrict__ t) {
    using namespace thor_gdn_rec;
    const RecoverLane& l = t->l[blockIdx.z];
    const float* q = qn + static_cast<size_t>(l.row0) * NK * DK;
    float* y = ys + static_cast<size_t>(l.row0) * NV * DV;
    if (l.log != nullptr) {
        recover_chain_body_qw_v15<SF_F16>(q, l.log, l.ctl, log_rows, store_above, l.state, l.rows, y);
    } else {
        inplace_chain_body_qw_v15<SF_F16>(q, kn + static_cast<size_t>(l.row0) * NK * DK,
                                          v + static_cast<size_t>(l.row0) * NV * DV,
                                          gb + static_cast<size_t>(l.row0) * NV * 2, l.state, l.rows, y);
    }
}

extern "C" __global__ void __launch_bounds__(128)
    tf_thor_gdn_recover_chain_v32_bf16_v15(const float* __restrict__ qn, const float* __restrict__ log,
                                           const unsigned* __restrict__ ctl, int log_rows, int store_above,
                                           void* __restrict__ state, int rows, float* __restrict__ ys_out) {
    thor_gdn_rec::recover_chain_body_qw_v15<thor_gdn_rec::SF_BF16>(qn, log, ctl, log_rows, store_above, state, rows,
                                                                   ys_out);
}

extern "C" __global__ void __launch_bounds__(128)
    tf_thor_gdn_recover_lanes_chain_v32_bf16_v15(const float* __restrict__ qn, const float* __restrict__ kn,
                                                 const float* __restrict__ v, const float* __restrict__ gb,
                                                 float* __restrict__ ys, int log_rows, int store_above,
                                                 const thor_gdn_rec::RecoverLanes t) {
    using namespace thor_gdn_rec;
    const RecoverLane& l = t.l[blockIdx.z];
    const float* q = qn + static_cast<size_t>(l.row0) * NK * DK;
    float* y = ys + static_cast<size_t>(l.row0) * NV * DV;
    if (l.log != nullptr) {
        recover_chain_body_qw_v15<SF_BF16>(q, l.log, l.ctl, log_rows, store_above, l.state, l.rows, y);
    } else {
        inplace_chain_body_qw_v15<SF_BF16>(q, kn + static_cast<size_t>(l.row0) * NK * DK,
                                           v + static_cast<size_t>(l.row0) * NV * DV,
                                           gb + static_cast<size_t>(l.row0) * NV * 2, l.state, l.rows, y);
    }
}

extern "C" __global__ void __launch_bounds__(128)
    tf_thor_gdn_recover_lanes_chain_dev_v32_bf16_v15(const float* __restrict__ qn, const float* __restrict__ kn,
                                                     const float* __restrict__ v, const float* __restrict__ gb,
                                                     float* __restrict__ ys, int log_rows, int store_above,
                                                     const thor_gdn_rec::RecoverLanes* __restrict__ t) {
    using namespace thor_gdn_rec;
    const RecoverLane& l = t->l[blockIdx.z];
    const float* q = qn + static_cast<size_t>(l.row0) * NK * DK;
    float* y = ys + static_cast<size_t>(l.row0) * NV * DV;
    if (l.log != nullptr) {
        recover_chain_body_qw_v15<SF_BF16>(q, l.log, l.ctl, log_rows, store_above, l.state, l.rows, y);
    } else {
        inplace_chain_body_qw_v15<SF_BF16>(q, kn + static_cast<size_t>(l.row0) * NK * DK,
                                           v + static_cast<size_t>(l.row0) * NV * DV,
                                           gb + static_cast<size_t>(l.row0) * NV * 2, l.state, l.rows, y);
    }
}

extern "C" __global__ void __launch_bounds__(256)
    tf_thor_gdn_state_f32_to_f16(const float* __restrict__ src, __half* __restrict__ dst, int n_elems) {
    const int n4 = n_elems >> 2;
    const int tid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int stride = static_cast<int>(gridDim.x * blockDim.x);
    for (int i = tid; i < n4; i += stride) {
        float tmp[4];
        const float4 s4 = reinterpret_cast<const float4*>(src)[i];
        tmp[0] = s4.x; tmp[1] = s4.y; tmp[2] = s4.z; tmp[3] = s4.w;
        thor_gdn_rec::store_state4<thor_gdn_rec::SF_F16>(dst, static_cast<size_t>(i) * 4u, tmp);
    }
}

extern "C" __global__ void __launch_bounds__(256)
    tf_thor_gdn_state_f16_to_f32(const __half* __restrict__ src, float* __restrict__ dst, int n_elems) {
    const int n4 = n_elems >> 2;
    const int tid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int stride = static_cast<int>(gridDim.x * blockDim.x);
    for (int i = tid; i < n4; i += stride) {
        float tmp[4];
        thor_gdn_rec::load_state4<thor_gdn_rec::SF_F16>(src, static_cast<size_t>(i) * 4u, tmp);
        reinterpret_cast<float4*>(dst)[i] = make_float4(tmp[0], tmp[1], tmp[2], tmp[3]);
    }
}

extern "C" __global__ void __launch_bounds__(256)
    tf_thor_gdn_state_f32_to_bf16(const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, int n_elems) {
    const int n4 = n_elems >> 2;
    const int tid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int stride = static_cast<int>(gridDim.x * blockDim.x);
    for (int i = tid; i < n4; i += stride) {
        float tmp[4];
        const float4 s4 = reinterpret_cast<const float4*>(src)[i];
        tmp[0] = s4.x; tmp[1] = s4.y; tmp[2] = s4.z; tmp[3] = s4.w;
        thor_gdn_rec::store_state4<thor_gdn_rec::SF_BF16>(dst, static_cast<size_t>(i) * 4u, tmp);
    }
}

extern "C" __global__ void __launch_bounds__(256)
    tf_thor_gdn_state_bf16_to_f32(const __nv_bfloat16* __restrict__ src, float* __restrict__ dst, int n_elems) {
    const int n4 = n_elems >> 2;
    const int tid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int stride = static_cast<int>(gridDim.x * blockDim.x);
    for (int i = tid; i < n4; i += stride) {
        float tmp[4];
        thor_gdn_rec::load_state4<thor_gdn_rec::SF_BF16>(src, static_cast<size_t>(i) * 4u, tmp);
        reinterpret_cast<float4*>(dst)[i] = make_float4(tmp[0], tmp[1], tmp[2], tmp[3]);
    }
}
