#pragma once

#include "../common/arch.hpp"
#include "../ops/common.hpp"

// sparse_parts with the same fp32 operations in the same order: 64-dim K LDS chunks, wave-uniform Q, batched V.

namespace {

constexpr int kLanesChunk = 64;
constexpr int kLanesChunkPad = kLanesChunk + 4;

template <int kVVec>
struct LanesVec;
template <>
struct LanesVec<4> {
    using Type = uint2;
};
template <>
struct LanesVec<8> {
    using Type = uint4;
};

template <int kKind>
__device__ __forceinline__ float lanes_widen_lo(uint32_t w) {
    if constexpr (kKind == 1) return __half2float(__ushort_as_half(static_cast<uint16_t>(w)));
    return __uint_as_float(w << 16);
}

template <int kKind>
__device__ __forceinline__ float lanes_widen_hi(uint32_t w) {
    if constexpr (kKind == 1) return __half2float(__ushort_as_half(static_cast<uint16_t>(w >> 16)));
    return __uint_as_float(w & 0xffff0000u);
}

template <int kKind, int kVHeads>
__device__ __forceinline__ void lanes_accum_v4(float (&o)[kVHeads][4], const float* ps_row, uint2 raw) {
    const float v0 = lanes_widen_lo<kKind>(raw.x), v1 = lanes_widen_hi<kKind>(raw.x);
    const float v2 = lanes_widen_lo<kKind>(raw.y), v3 = lanes_widen_hi<kKind>(raw.y);
    if constexpr (kVHeads == 8) {
        const float4 p0 = *reinterpret_cast<const float4*>(ps_row);
        const float4 p1 = *reinterpret_cast<const float4*>(ps_row + 4);
        o[0][0] += p0.x * v0; o[1][0] += p0.y * v0; o[2][0] += p0.z * v0; o[3][0] += p0.w * v0;
        o[4][0] += p1.x * v0; o[5][0] += p1.y * v0; o[6][0] += p1.z * v0; o[7][0] += p1.w * v0;
        o[0][1] += p0.x * v1; o[1][1] += p0.y * v1; o[2][1] += p0.z * v1; o[3][1] += p0.w * v1;
        o[4][1] += p1.x * v1; o[5][1] += p1.y * v1; o[6][1] += p1.z * v1; o[7][1] += p1.w * v1;
        o[0][2] += p0.x * v2; o[1][2] += p0.y * v2; o[2][2] += p0.z * v2; o[3][2] += p0.w * v2;
        o[4][2] += p1.x * v2; o[5][2] += p1.y * v2; o[6][2] += p1.z * v2; o[7][2] += p1.w * v2;
        o[0][3] += p0.x * v3; o[1][3] += p0.y * v3; o[2][3] += p0.z * v3; o[3][3] += p0.w * v3;
        o[4][3] += p1.x * v3; o[5][3] += p1.y * v3; o[6][3] += p1.z * v3; o[7][3] += p1.w * v3;
    } else if constexpr (kVHeads == 6) {
        const float4 p0 = *reinterpret_cast<const float4*>(ps_row);
        const float2 p1 = *reinterpret_cast<const float2*>(ps_row + 4);
        o[0][0] += p0.x * v0; o[1][0] += p0.y * v0; o[2][0] += p0.z * v0; o[3][0] += p0.w * v0;
        o[4][0] += p1.x * v0; o[5][0] += p1.y * v0;
        o[0][1] += p0.x * v1; o[1][1] += p0.y * v1; o[2][1] += p0.z * v1; o[3][1] += p0.w * v1;
        o[4][1] += p1.x * v1; o[5][1] += p1.y * v1;
        o[0][2] += p0.x * v2; o[1][2] += p0.y * v2; o[2][2] += p0.z * v2; o[3][2] += p0.w * v2;
        o[4][2] += p1.x * v2; o[5][2] += p1.y * v2;
        o[0][3] += p0.x * v3; o[1][3] += p0.y * v3; o[2][3] += p0.z * v3; o[3][3] += p0.w * v3;
        o[4][3] += p1.x * v3; o[5][3] += p1.y * v3;
    } else {
#pragma unroll
        for (int h = 0; h < kVHeads; ++h) {
            const float p = ps_row[h];
            o[h][0] += p * v0;
            o[h][1] += p * v1;
            o[h][2] += p * v2;
            o[h][3] += p * v3;
        }
    }
}

template <int kKind, int kVHeads>
__device__ __forceinline__ void lanes_accum_v8(float (&o)[kVHeads][8], const float* ps_row, uint4 raw) {
    const float v0 = lanes_widen_lo<kKind>(raw.x), v1 = lanes_widen_hi<kKind>(raw.x);
    const float v2 = lanes_widen_lo<kKind>(raw.y), v3 = lanes_widen_hi<kKind>(raw.y);
    const float v4 = lanes_widen_lo<kKind>(raw.z), v5 = lanes_widen_hi<kKind>(raw.z);
    const float v6 = lanes_widen_lo<kKind>(raw.w), v7 = lanes_widen_hi<kKind>(raw.w);
    if constexpr (kVHeads == 2) {
        const float2 p = *reinterpret_cast<const float2*>(ps_row);
        o[0][0] += p.x * v0; o[1][0] += p.y * v0; o[0][1] += p.x * v1; o[1][1] += p.y * v1;
        o[0][2] += p.x * v2; o[1][2] += p.y * v2; o[0][3] += p.x * v3; o[1][3] += p.y * v3;
        o[0][4] += p.x * v4; o[1][4] += p.y * v4; o[0][5] += p.x * v5; o[1][5] += p.y * v5;
        o[0][6] += p.x * v6; o[1][6] += p.y * v6; o[0][7] += p.x * v7; o[1][7] += p.y * v7;
    } else {
#pragma unroll
        for (int h = 0; h < kVHeads; ++h) {
            const float p = ps_row[h];
            o[h][0] += p * v0; o[h][1] += p * v1; o[h][2] += p * v2; o[h][3] += p * v3;
            o[h][4] += p * v4; o[h][5] += p * v5; o[h][6] += p * v6; o[h][7] += p * v7;
        }
    }
}

__device__ __forceinline__ uint4 lanes_load_k(const uint16_t* kp, int d0, bool valid) {
    return valid ? *reinterpret_cast<const uint4*>(kp + d0) : make_uint4(0, 0, 0, 0);
}

// Block (g, r, p) as sparse_parts over a kKind cache (1 fp16, 2 bf16): a lane a key, kQHeads heads per wave.
template <int kSparseGroup, int kKind, bool kTree = false>
__device__ __forceinline__ void sparse_lanes(const float* __restrict__ q, const void* __restrict__ k, const void* __restrict__ v,
                             const int* __restrict__ ids, long long id_stride, const int* __restrict__ count,
                             const int* __restrict__ sparse, float* __restrict__ parts_o, float* __restrict__ parts_ms,
                             int heads, int kv_heads, int dims, long long cap, float scale, int parts,
                             const int* __restrict__ tree_tab = nullptr, const int* __restrict__ t_base_ptr = nullptr) {
    constexpr int kWaves = kSparseGroup <= 8 ? 2 : 4;
    constexpr int kVVec = kSparseGroup <= 8 ? 4 : 8;
    constexpr int kThreads = kWaves * 32;
    constexpr int kQHeads = (kSparseGroup + kWaves - 1) / kWaves;
    constexpr int kVDimThreads = kSparseMostDims / kVVec;
    constexpr int kVHeadSplits = kThreads / kVDimThreads;
    constexpr int kVHeads = (kSparseGroup + kVHeadSplits - 1) / kVHeadSplits;
    constexpr int kPsStride = ((kSparseGroup + 3) / 4) * 4;
    constexpr int kU4PerRow = kLanesChunk / 8;
    constexpr int kRowsPerStep = kThreads / kU4PerRow;
    constexpr int kSteps = kSparseTile / kRowsPerStep;
    constexpr bool kLanes8 = kSparseGroup == 8 && !kTree;
    constexpr int kQUnroll = kLanes8 ? 4 : 2;
    constexpr int kVUnroll = kLanes8 ? 4 : 1;

    __shared__ __attribute__((aligned(16))) uint16_t ks[kSparseTile][kLanesChunkPad];
    __shared__ __attribute__((aligned(16))) float ps[kSparseTile][kPsStride];
    __shared__ float fs[kPsStride], m_sh[kPsStride], l_sh[kPsStride];
    __shared__ long long koffs[kSparseTile];

    // On a full 64-row slice, schedule four adjacent parts of a row together, one KV head at a time.
    // Neighboring rows often choose overlapping keys at slightly different positions in their sorted lists.
    constexpr int kRows = 64, kParts = 16, kRun = 4;
    const bool grouped = kLanes8 && gridDim.x == 2 && gridDim.y == kRows && gridDim.z == kParts;
    const int linear = (blockIdx.z * kRows + blockIdx.y) * 2 + blockIdx.x;
    const int g = grouped ? linear / (kRows * kParts) : blockIdx.x;
    const int r = grouped ? (linear / kRun) % kRows : blockIdx.y;
    const int part = grouped ? (linear / (kRows * kRun) * kRun) % kParts + linear % kRun : blockIdx.z;
    const int group = heads / kv_heads;
    const int t = threadIdx.x, lane = t & 31, wave = t >> 5;
    const int n = count[r];
    const bool listed = ids != nullptr && sparse != nullptr && sparse[r] != 0;
    const int lo = static_cast<int>(static_cast<long long>(part) * n / parts);
    const int hi = static_cast<int>(static_cast<long long>(part + 1) * n / parts);
    const long long head_base = static_cast<long long>(g) * cap * dims;
    const uint16_t* k16 = static_cast<const uint16_t*>(k) + head_base;
    const uint16_t* v16 = static_cast<const uint16_t*>(v) + head_base;
    const float* q_base = q + (static_cast<long long>(r) * heads + g * group) * dims;

    // Keep query-head bases scalar per wave32; on wave64 each 32-lane subwave owns distinct heads.
    const int h0 = (kLanes8 ? tf::subwave_id(t) : wave) * kQHeads;
    const float* qp[kQHeads];
#pragma unroll
    for (int a = 0; a < kQHeads; ++a) qp[a] = q_base + (h0 + a < group ? h0 + a : 0) * dims;

    if (t < kPsStride) {
        m_sh[t] = -INFINITY;
        l_sh[t] = 0.f;
        fs[t] = 0.f;
    }
    float m_w[kQHeads], l_w[kQHeads];
#pragma unroll
    for (int a = 0; a < kQHeads; ++a) {
        m_w[a] = -INFINITY;
        l_w[a] = 0.f;
    }

    float o[kVHeads][kVVec];
#pragma unroll
    for (int h = 0; h < kVHeads; ++h) {
#pragma unroll
        for (int i = 0; i < kVVec; ++i) o[h][i] = 0.f;
    }

    const int dp = (t & (kVDimThreads - 1)) * kVVec;
    const int hv0 = (t / kVDimThreads) * kVHeads;
    const bool dp_ok = dp < dims;
    const uint16_t* vp = v16 + dp;
    const int sub_k = t / kU4PerRow;
    const int sub_c = (t % kU4PerRow) * 8;

    const bool use_koffs = listed || kTree;
    for (int t0 = lo; t0 < hi; t0 += kSparseTile) {
        const int tn = min(kSparseTile, hi - t0);
        const bool live = lane < tn;
        if (use_koffs) {
            if (t < kSparseTile && t < tn) {
                long long kj = listed ? static_cast<long long>(ids[r * id_stride + t0 + t])
                                      : static_cast<long long>(t0 + t);
                if constexpr (kTree) {
                    const int tb = t_base_ptr[0];
                    if (kj >= tb) kj = tb + tree_tab[r * 19 + 3 + (kj - tb)];
                }
                koffs[t] = kj * dims;
            }
            __syncthreads();
        }
        const uint16_t* kp[kSteps];
        bool kvalid[kSteps];
#pragma unroll
        for (int s = 0; s < kSteps; ++s) {
            const int j = s * kRowsPerStep + sub_k;
            kvalid[s] = (j < tn);
            const long long off = kvalid[s] ? (use_koffs ? koffs[j] : static_cast<long long>(t0 + j) * dims) : 0;
            kp[s] = k16 + off + sub_c;
        }

        float sc[kQHeads];
#pragma unroll
        for (int a = 0; a < kQHeads; ++a) sc[a] = 0.f;

        for (int d0 = 0; d0 < dims; d0 += kLanesChunk) {
            const int dn = min(kLanesChunk, dims - d0);
            const bool c_ok = sub_c < dn;
            // Fetch independent keys together. Only the LDS stores must wait for readers of the previous chunk.
            uint4 next[kSteps];
            if constexpr (kLanes8) {
#pragma unroll
                for (int s = 0; s < kSteps; ++s) next[s] = lanes_load_k(kp[s], d0, kvalid[s] && c_ok);
            }
            if (d0 > 0) __syncthreads();
#pragma unroll
            for (int s = 0; s < kSteps; ++s) {
                const int j = s * kRowsPerStep + sub_k;
                const uint4 kv = kLanes8 ? next[s] : lanes_load_k(kp[s], d0, kvalid[s] && c_ok);
                // Row stride is 136 B (8-byte aligned on odd rows); split the 16-byte vector into two uint2 LDS stores.
                *reinterpret_cast<uint2*>(&ks[j][sub_c]) = make_uint2(kv.x, kv.y);
                *reinterpret_cast<uint2*>(&ks[j][sub_c + 4]) = make_uint2(kv.z, kv.w);
            }
            __syncthreads();
#pragma unroll kQUnroll
            for (int d = 0; d < dn; d += 4) {
                const uint2 w = *reinterpret_cast<const uint2*>(&ks[lane][d]);
                const float k0 = lanes_widen_lo<kKind>(w.x), k1 = lanes_widen_hi<kKind>(w.x);
                const float k2 = lanes_widen_lo<kKind>(w.y), k3 = lanes_widen_hi<kKind>(w.y);
                float4 xv[kQHeads];
#pragma unroll
                for (int a = 0; a < kQHeads; ++a) xv[a] = *reinterpret_cast<const float4*>(qp[a] + d0 + d);
#pragma unroll
                for (int a = 0; a < kQHeads; ++a) sc[a] += (xv[a].x * scale) * k0;
#pragma unroll
                for (int a = 0; a < kQHeads; ++a) sc[a] += (xv[a].y * scale) * k1;
#pragma unroll
                for (int a = 0; a < kQHeads; ++a) sc[a] += (xv[a].z * scale) * k2;
#pragma unroll
                for (int a = 0; a < kQHeads; ++a) sc[a] += (xv[a].w * scale) * k3;
            }
        }

#pragma unroll
        for (int a = 0; a < kQHeads; ++a) {
            const int h = h0 + a;
            if (h >= group) {
                ps[lane][h] = 0.f;
                continue;
            }
            float top = live ? sc[a] : -INFINITY;
#pragma unroll
            for (int mask = 16; mask > 0; mask >>= 1) top = fmaxf(top, __shfl_xor(top, mask, 32));
            top = fmaxf(top, m_w[a]);
            const float e = live ? expf(sc[a] - top) : 0.f;
            float sum = e;
#pragma unroll
            for (int mask = 16; mask > 0; mask >>= 1) sum += __shfl_xor(sum, mask, 32);
            const float f = expf(m_w[a] - top);
            l_w[a] = l_w[a] * f + sum;
            m_w[a] = top;
            ps[lane][h] = e;
            if (lane == 0) {
                fs[h] = f;
                m_sh[h] = top;
                l_sh[h] = l_w[a];
            }
        }
        __syncthreads();

        if (dp_ok) {
#pragma unroll
            for (int h = 0; h < kVHeads; ++h) {
                const float f = (hv0 + h < group) ? fs[hv0 + h] : 0.f;
#pragma unroll
                for (int i = 0; i < kVVec; ++i) o[h][i] *= f;
            }
            using VecT = typename LanesVec<kVVec>::Type;
            int j = 0;
#pragma unroll kVUnroll
            for (; j + 2 <= tn; j += 2) {
                const long long off0 = use_koffs ? koffs[j] : static_cast<long long>(t0 + j) * dims;
                const long long off1 = use_koffs ? koffs[j + 1] : static_cast<long long>(t0 + j + 1) * dims;
                const VecT v0 = *reinterpret_cast<const VecT*>(vp + off0);
                const VecT v1 = *reinterpret_cast<const VecT*>(vp + off1);
                if constexpr (kVVec == 8) {
                    lanes_accum_v8<kKind, kVHeads>(o, &ps[j][hv0], v0);
                    lanes_accum_v8<kKind, kVHeads>(o, &ps[j + 1][hv0], v1);
                } else {
                    lanes_accum_v4<kKind, kVHeads>(o, &ps[j][hv0], v0);
                    lanes_accum_v4<kKind, kVHeads>(o, &ps[j + 1][hv0], v1);
                }
            }
            if (j < tn) {
                const long long off = use_koffs ? koffs[j] : static_cast<long long>(t0 + j) * dims;
                const VecT raw = *reinterpret_cast<const VecT*>(vp + off);
                if constexpr (kVVec == 8) lanes_accum_v8<kKind, kVHeads>(o, &ps[j][hv0], raw);
                else lanes_accum_v4<kKind, kVHeads>(o, &ps[j][hv0], raw);
            }
        }
        __syncthreads();
    }

    if (dp_ok) {
#pragma unroll
        for (int h = 0; h < kVHeads; ++h) {
            if (hv0 + h >= group) continue;
            const long long out = (static_cast<long long>(r) * heads + g * group + hv0 + h) * parts + part;
            *reinterpret_cast<float4*>(parts_o + out * dims + dp) =
                make_float4(o[h][0], o[h][1], o[h][2], o[h][3]);
            if constexpr (kVVec == 8) {
                *reinterpret_cast<float4*>(parts_o + out * dims + dp + 4) =
                    make_float4(o[h][4], o[h][5], o[h][6], o[h][7]);
            }
        }
    }
    if (t < group) {
        const long long out = (static_cast<long long>(r) * heads + g * group + t) * parts + part;
        parts_ms[out * 2] = m_sh[t];
        parts_ms[out * 2 + 1] = l_sh[t];
    }
}

#if defined(__gfx942__)
#define TF_FN_LANES_BOUND64 __launch_bounds__(64)
#else
#define TF_FN_LANES_BOUND64 __launch_bounds__(64, 4)
#endif

extern "C" __global__ void TF_FN_LANES_BOUND64
tf_fn_sparse_lanes6_f16(const float* q, const void* k, const void* v, const int* ids, long long id_stride,
                        const int* count, const int* sparse, float* parts_o, float* parts_ms, int heads, int kv_heads,
                        int dims, long long cap, float scale, int parts) {
    sparse_lanes<6, 1>(q, k, v, ids, id_stride, count, sparse, parts_o, parts_ms, heads, kv_heads, dims, cap, scale,
                       parts);
}

extern "C" __global__ void TF_FN_LANES_BOUND64
tf_fn_sparse_lanes6_bf16(const float* q, const void* k, const void* v, const int* ids, long long id_stride,
                         const int* count, const int* sparse, float* parts_o, float* parts_ms, int heads, int kv_heads,
                         int dims, long long cap, float scale, int parts) {
    sparse_lanes<6, 2>(q, k, v, ids, id_stride, count, sparse, parts_o, parts_ms, heads, kv_heads, dims, cap, scale,
                       parts);
}

extern "C" __global__ void TF_FN_LANES_BOUND64
tf_fn_sparse_lanes8_f16(const float* q, const void* k, const void* v, const int* ids, long long id_stride,
                        const int* count, const int* sparse, float* parts_o, float* parts_ms, int heads, int kv_heads,
                        int dims, long long cap, float scale, int parts) {
    sparse_lanes<8, 1>(q, k, v, ids, id_stride, count, sparse, parts_o, parts_ms, heads, kv_heads, dims, cap, scale,
                       parts);
}

extern "C" __global__ void TF_FN_LANES_BOUND64
tf_fn_sparse_lanes8_bf16(const float* q, const void* k, const void* v, const int* ids, long long id_stride,
                         const int* count, const int* sparse, float* parts_o, float* parts_ms, int heads, int kv_heads,
                         int dims, long long cap, float scale, int parts) {
    sparse_lanes<8, 2>(q, k, v, ids, id_stride, count, sparse, parts_o, parts_ms, heads, kv_heads, dims, cap, scale,
                       parts);
}

#undef TF_FN_LANES_BOUND64

extern "C" __global__ void __launch_bounds__(128, 4)
tf_fn_sparse_lanes12_f16(const float* q, const void* k, const void* v, const int* ids, long long id_stride,
                         const int* count, const int* sparse, float* parts_o, float* parts_ms, int heads, int kv_heads,
                         int dims, long long cap, float scale, int parts) {
    sparse_lanes<12, 1>(q, k, v, ids, id_stride, count, sparse, parts_o, parts_ms, heads, kv_heads, dims, cap, scale,
                        parts);
}

extern "C" __global__ void __launch_bounds__(128, 4)
tf_fn_sparse_lanes12_bf16(const float* q, const void* k, const void* v, const int* ids, long long id_stride,
                          const int* count, const int* sparse, float* parts_o, float* parts_ms, int heads,
                          int kv_heads, int dims, long long cap, float scale, int parts) {
    sparse_lanes<12, 2>(q, k, v, ids, id_stride, count, sparse, parts_o, parts_ms, heads, kv_heads, dims, cap, scale,
                        parts);
}

}  // namespace
