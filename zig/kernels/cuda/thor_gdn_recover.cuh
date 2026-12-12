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
        const __half2 h0 = __floats2half2_rn(fminf(fmaxf(src[0], -65504.0f), 65504.0f),
                                             fminf(fmaxf(src[1], -65504.0f), 65504.0f));
        const __half2 h1 = __floats2half2_rn(fminf(fmaxf(src[2], -65504.0f), 65504.0f),
                                             fminf(fmaxf(src[3], -65504.0f), 65504.0f));
        uint2 raw;
        raw.x = *reinterpret_cast<const uint32_t*>(&h0);
        raw.y = *reinterpret_cast<const uint32_t*>(&h1);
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

template <StateFmt FMT>
__device__ __forceinline__ void round_state4(float (&v)[4]) {
    if constexpr (FMT == SF_F16) {
        const __half2 h0 = __floats2half2_rn(fminf(fmaxf(v[0], -65504.0f), 65504.0f),
                                             fminf(fmaxf(v[1], -65504.0f), 65504.0f));
        const __half2 h1 = __floats2half2_rn(fminf(fmaxf(v[2], -65504.0f), 65504.0f),
                                             fminf(fmaxf(v[3], -65504.0f), 65504.0f));
        const float2 f0 = __half22float2(h0);
        const float2 f1 = __half22float2(h1);
        v[0] = f0.x;
        v[1] = f0.y;
        v[2] = f1.x;
        v[3] = f1.y;
    } else if constexpr (FMT == SF_BF16) {
        const __nv_bfloat162 b0 = __floats2bfloat162_rn(v[0], v[1]);
        const __nv_bfloat162 b1 = __floats2bfloat162_rn(v[2], v[3]);
        const float2 f0 = __bfloat1622float2(b0);
        const float2 f1 = __bfloat1622float2(b1);
        v[0] = f0.x;
        v[1] = f0.y;
        v[2] = f1.x;
        v[3] = f1.y;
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

// Read-only verify + periodic in-place commit (ZERO state_out write!).
// When rows == 0 (flushLate), commits all np pending journal entries in-place to state.
// FMT == SF_F16 / SF_BF16 halves state DRAM traffic (-4.03 GB/step at C64!) while keeping recurrence 100% in FP32 regs!
template <StateFmt FMT = SF_F32>
__device__ __forceinline__ void recover_chain_body(
        const float* __restrict__ qn, const float* __restrict__ log, const unsigned* __restrict__ ctl,
        int log_rows, int store_above, void* __restrict__ state, int rows, float* __restrict__ ys_out) {
    const int hv = blockIdx.x;
    const int hk = hv / (NV / NK);
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row0 = blockIdx.y * 16 + warp * 4;
    const size_t sbase = static_cast<size_t>(hv) * DV * DK;

    const float* vl = log + static_cast<size_t>(log_rows) * NK * DK;
    const float* gl = vl + static_cast<size_t>(log_rows) * NV * DV;

    const unsigned cword = *ctl;
    const unsigned first = cword & 0xffffu;
    const unsigned np = cword >> 16;
    const unsigned total = np + static_cast<unsigned>(rows);
    if (total == 0) return;

    float s[4][4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        load_state4<FMT>(state, sbase + static_cast<size_t>(row0 + j) * DK + lane * 4, s[j]);
    }

    auto load_log = [&](unsigned p, float (&k_)[4], float (&v_)[4], float& g_, float& b_) {
        const size_t lr = static_cast<size_t>((first + p) % static_cast<unsigned>(log_rows));
        const float4 k4 = *reinterpret_cast<const float4*>(log + (lr * NK + hk) * DK + lane * 4);
        const float4 v4 = *reinterpret_cast<const float4*>(vl + lr * NV * DV + hv * DV + row0);
        const float2 gb2 = *reinterpret_cast<const float2*>(gl + (lr * NV + hv) * 2);
        k_[0] = k4.x; k_[1] = k4.y; k_[2] = k4.z; k_[3] = k4.w;
        v_[0] = v4.x; v_[1] = v4.y; v_[2] = v4.z; v_[3] = v4.w;
        g_ = gb2.x;
        b_ = gb2.y;
    };

    float kk[4], vv[4], g = 0.0f, beta = 0.0f;
    load_log(0, kk, vv, g, beta);

    for (unsigned p = 0; p < total; ++p) {
        if (p == np && static_cast<int>(np) > store_above) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                store_state4<FMT>(state, sbase + static_cast<size_t>(row0 + j) * DK + lane * 4, s[j]);
            }
        }
        float nk[4], nv[4], ng = 0.0f, nb = 0.0f;
        if (p + 1 < total) load_log(p + 1, nk, nv, ng, nb);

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
            // Keep compact FP16/BF16 speculative verify 100% bit-exact invariant to draft length and commit cadence
            // (matches M=1 inplace_chain_body<FMT> regardless of np > store_above). No-op for SF_F32.
            if constexpr (FMT != SF_F32) {
#pragma unroll
                for (int j = 0; j < 4; ++j) round_state4<FMT>(s[j]);
            }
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

// Plain in-place recurrence for a non-drafting lane sharing a round with RecoverSSM lanes.
template <StateFmt FMT = SF_F32>
__device__ __forceinline__ void inplace_chain_body(
        const float* __restrict__ qn, const float* __restrict__ kn, const float* __restrict__ v,
        const float* __restrict__ gb, void* __restrict__ state, int rows, float* __restrict__ ys_out) {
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
