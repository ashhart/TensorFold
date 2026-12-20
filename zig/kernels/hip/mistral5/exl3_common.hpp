// SPDX-License-Identifier: Apache-2.0 | Mistral 5 EXL3 mul1 decode, rotation and gfx1201 WMMA helpers.
#pragma once

#include "common.hpp"

#ifndef TF_DEVICE_WMMA_GFX12
#if defined(__gfx1201__)
#define TF_DEVICE_WMMA_GFX12 1
#else
#define TF_DEVICE_WMMA_GFX12 0
#endif
#endif

typedef _Float16 h2 __attribute__((ext_vector_type(2)));
typedef float f32x4 __attribute__((ext_vector_type(4)));
typedef float f32x8 __attribute__((ext_vector_type(8)));
typedef int i32x2 __attribute__((ext_vector_type(2)));
typedef int i32x8 __attribute__((ext_vector_type(8)));
typedef uint32_t u32x2 __attribute__((ext_vector_type(2)));
typedef uint32_t u32x4 __attribute__((ext_vector_type(4)));

constexpr float kMul1Scale = 0.00676727294921875f;
constexpr float kMul1Bias = -10.3828125f;
constexpr float kW8Scale = 4.0f * kMul1Scale;
constexpr float kW8Bias = 1024.0f * kMul1Scale + kMul1Bias - 0.5f * kMul1Scale;

__device__ __forceinline__ float opaque(float x) {
    asm volatile("" : "+v"(x));
    return x;
}

template <typename T>
__device__ __forceinline__ const __attribute__((address_space(1))) T* gl(const T* p) {
    return (const __attribute__((address_space(1))) T*)p;
}

__device__ __forceinline__ int uniform_i32(int v) { return __builtin_amdgcn_readfirstlane(v); }

template <typename T>
__device__ __forceinline__ const T* uniform_ptr(const T* p) {
    const uint64_t u = reinterpret_cast<uint64_t>(p);
    const uint32_t lo = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(u)));
    const uint32_t hi = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int>(u >> 32)));
    return reinterpret_cast<const T*>(static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32));
}

__device__ __forceinline__ void lds_fence() {
    __builtin_amdgcn_wave_barrier();
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
}

__device__ __forceinline__ void store_out4(void* y, int kind, long long idx, const float (&v)[4]) {
    if (kind == 1) {
        const uint32_t lo = static_cast<uint32_t>(f32_to_bf16_rn(v[0])) |
                            (static_cast<uint32_t>(f32_to_bf16_rn(v[1])) << 16);
        const uint32_t hi = static_cast<uint32_t>(f32_to_bf16_rn(v[2])) |
                            (static_cast<uint32_t>(f32_to_bf16_rn(v[3])) << 16);
        *reinterpret_cast<u32x2*>(static_cast<uint16_t*>(y) + idx) = u32x2{lo, hi};
    } else {
        *reinterpret_cast<f32x4*>(static_cast<float*>(y) + idx) = f32x4{v[0], v[1], v[2], v[3]};
    }
}

__device__ __forceinline__ void load_bf16_4(const uint16_t* p, float (&v)[4]) {
    const u32x2 raw = *reinterpret_cast<const u32x2*>(p);
    v[0] = __uint_as_float((raw[0] & 0xffffu) << 16);
    v[1] = __uint_as_float(raw[0] & 0xffff0000u);
    v[2] = __uint_as_float((raw[1] & 0xffffu) << 16);
    v[3] = __uint_as_float(raw[1] & 0xffff0000u);
}

__device__ __forceinline__ void load_f16_4(const __half* p, float (&v)[4]) {
    v[0] = __half2float(p[0]);
    v[1] = __half2float(p[1]);
    v[2] = __half2float(p[2]);
    v[3] = __half2float(p[3]);
}

template <int K2>
__host__ __device__ constexpr int stream_end(int p) {
    return (K2 & 1) ? ((p + 1) * K2 - ((p + 1) & 1)) / 2 : (p + 1) * (K2 / 2);
}

template <int K2>
struct LaneWin {
    static constexpr int TW = 4 * K2;
    static constexpr int D = stream_end<K2>(1) - stream_end<K2>(0);
    int hi[4], lo[4], sh[4];
    __device__ __forceinline__ explicit LaneWin(int lane) {
        const int c = lane & 15, h = lane >> 4;
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int p0 = 32 * (c & 7) + 8 * q + 4 * (c >> 3) + 2 * h;
            const int s = (stream_end<K2>(p0) - 16 + 128 * K2) % (128 * K2);
            const int o = s & 31;
            hi[q] = s >> 5;
            lo[q] = o ? (hi[q] + 1) % TW : hi[q];
            sh[q] = (32 - o) & 31;
        }
    }
};

template <int D>
__device__ __forceinline__ uint32_t decode_pair(uint32_t u) {
    const uint32_t w0 = u >> 16;
    const uint32_t w1 = __builtin_amdgcn_ubfe(u, 16 - D, 16);
    const uint32_t s0 = __builtin_amdgcn_sad_u8(w0 * 0x83DCD12Du, 0u, 0x64006400u);
    const uint32_t s = __builtin_amdgcn_sad_hi_u8(w1 * 0x83DCD12Du, 0u, s0);
    h2 hv = __builtin_bit_cast(h2, s);
    hv = __builtin_elementwise_fma(hv, __builtin_bit_cast(h2, 0x1eee1eeeu), __builtin_bit_cast(h2, 0xc931c931u));
    return __builtin_bit_cast(uint32_t, hv);
}

template <int K2>
__device__ __forceinline__ void decode_own(const uint32_t* tw, const LaneWin<K2>& w, uint32_t (&own)[4]) {
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const uint32_t u = __builtin_amdgcn_alignbit(tw[w.hi[q]], tw[w.lo[q]], w.sh[q]);
        own[q] = decode_pair<LaneWin<K2>::D>(u);
    }
}

__device__ __forceinline__ float dot2(uint32_t a, uint32_t b, float c) {
    return __builtin_amdgcn_fdot2(__builtin_bit_cast(h2, a), __builtin_bit_cast(h2, b), c, false);
}

__device__ __forceinline__ float partner(float x) {
    const uint32_t u = __builtin_bit_cast(uint32_t, x);
    return __builtin_bit_cast(float, __builtin_amdgcn_permlanex16(u, u, 0x76543210u, 0xfedcba98u, false, false));
}

template <int K2>
__device__ __forceinline__ void dot2_step8(const uint32_t* st, const LaneWin<K2>& win, const uint4& xv, float (&s)[8]) {
    constexpr int TW = 4 * K2;
#pragma unroll
    for (int t = 0; t < 8; ++t) {
        uint32_t own[4];
        decode_own<K2>(st + t * TW, win, own);
        float a = dot2(own[0], xv.x, s[t]);
        a = dot2(own[1], xv.y, a);
        a = dot2(own[2], xv.z, a);
        s[t] = dot2(own[3], xv.w, a);
    }
}

template <int K2>
__device__ __forceinline__ void stage8(uint32_t* st, const uint32_t* __restrict__ T, long long stride_k,
                                       int kt, int lane) {
    constexpr int TW = 4 * K2;
    const uint32_t* tp = T + static_cast<long long>(kt) * stride_k;
#pragma unroll
    for (int i = 0; i < K2; ++i) st[i * 32 + lane] = tp[i * 32 + lane];
}

template <int K2>
struct CompactWin {
    static constexpr int TW = 4 * K2;
    static constexpr int RING = 128 * K2;
    static constexpr int D = stream_end<K2>(1) - stream_end<K2>(0);
    int s0, sh0;
    __device__ __forceinline__ explicit CompactWin(int lane) {
        const int c = lane & 15, h = lane >> 4;
        const int p0 = 32 * (c & 7) + 4 * (c >> 3) + 2 * h;
        s0 = (stream_end<K2>(p0) - 16 + RING) % RING;
        sh0 = (32 - (s0 & 31)) & 31;
    }
};

__device__ __forceinline__ uint32_t mul1_u24(uint32_t w) {
    uint32_t lo = __umul24(w, 0x00DCD12Du);
    asm volatile("" : "+v"(lo));
    uint32_t hi = __umul24(w, 0x83u);
    asm volatile("" : "+v"(hi));
    return lo + (hi << 24);
}

template <int D>
__device__ __forceinline__ uint32_t decode_pair_u8(uint32_t u) {
    const uint32_t w0 = u >> 16;
    const uint32_t w1 = __builtin_amdgcn_ubfe(u, 16 - D, 16);
    const uint32_t q0 = __builtin_amdgcn_sad_u8(mul1_u24(w0), 0u, 2u) >> 2;
    const uint32_t q1 = __builtin_amdgcn_sad_u8(mul1_u24(w1), 0u, 2u) >> 2;
    return q0 | (q1 << 8);
}

template <int D>
__device__ __forceinline__ uint32_t decode_pair_u8_perm(uint32_t u, uint32_t k_lo, uint32_t k_hi) {
    const uint32_t w0 = u >> 16;
    const uint32_t w1 = __builtin_amdgcn_ubfe(u, 16 - D, 16);
    uint32_t lo0 = __umul24(w0, k_lo); asm volatile("" : "+v"(lo0));
    uint32_t hi0 = __umul24(w0, k_hi); asm volatile("" : "+v"(hi0));
    const uint32_t q0 = __builtin_amdgcn_sad_u8(lo0 + (hi0 << 24), 0u, 2u) >> 2;
    uint32_t lo1 = __umul24(w1, k_lo); asm volatile("" : "+v"(lo1));
    uint32_t hi1 = __umul24(w1, k_hi); asm volatile("" : "+v"(hi1));
    const uint32_t q1 = __builtin_amdgcn_sad_u8(lo1 + (hi1 << 24), 0u, 2u) >> 2;
    return __builtin_amdgcn_perm(q1, q0, 0x0c0c0400u);
}

template <int K2>
__device__ __forceinline__ i32x2 decode_tile_b_u8(const uint32_t* tw, const CompactWin<K2>& w) {
    constexpr int TW = CompactWin<K2>::TW;
    constexpr int RING = CompactWin<K2>::RING;
    constexpr int D = CompactWin<K2>::D;
    uint32_t p[4];
    if constexpr (K2 == 8) {
        const int hi0 = w.s0 >> 5;
        const uint32_t r0 = tw[hi0 & 31], r1 = tw[(hi0 + 1) & 31], r2 = tw[(hi0 + 2) & 31];
        const uint32_t r3 = tw[(hi0 + 3) & 31], r4 = tw[(hi0 + 4) & 31];
        p[0] = decode_pair_u8<D>(__builtin_amdgcn_alignbit(r0, r1, w.sh0));
        p[1] = decode_pair_u8<D>(__builtin_amdgcn_alignbit(r1, r2, w.sh0));
        p[2] = decode_pair_u8<D>(__builtin_amdgcn_alignbit(r2, r3, w.sh0));
        p[3] = decode_pair_u8<D>(__builtin_amdgcn_alignbit(r3, r4, w.sh0));
    } else if constexpr (K2 == 12) {
        const uint32_t k_lo = static_cast<uint32_t>(uniform_i32(0x00DCD12D));
        const uint32_t k_hi = static_cast<uint32_t>(uniform_i32(0x83));
        const int hi0 = w.s0 >> 5;
        const bool hi_half = (w.s0 & 31) >= 16;
        const int sh1 = (w.sh0 + 16) & 31;
        auto wrap48 = [](int x) -> int { return x >= 48 ? x - 48 : x; };
        const uint32_t r0 = tw[hi0], r1 = tw[wrap48(hi0 + 1)], r2 = tw[wrap48(hi0 + 2)], r3 = tw[wrap48(hi0 + 3)];
        p[0] = decode_pair_u8_perm<D>(__builtin_amdgcn_alignbit(r0, r1, w.sh0), k_lo, k_hi);
        p[1] = decode_pair_u8_perm<D>(__builtin_amdgcn_alignbit(hi_half ? r2 : r1, hi_half ? r3 : r2, sh1), k_lo, k_hi);
        const uint32_t r4 = tw[wrap48(hi0 + 4)], r5 = tw[wrap48(hi0 + 5)], r6 = tw[wrap48(hi0 + 6)];
        p[2] = decode_pair_u8_perm<D>(__builtin_amdgcn_alignbit(r3, r4, w.sh0), k_lo, k_hi);
        p[3] = decode_pair_u8_perm<D>(__builtin_amdgcn_alignbit(hi_half ? r5 : r4, hi_half ? r6 : r5, sh1), k_lo, k_hi);
        return i32x2{static_cast<int>(__builtin_amdgcn_perm(p[1], p[0], 0x05040100u)),
                     static_cast<int>(__builtin_amdgcn_perm(p[3], p[2], 0x05040100u))};
    } else if constexpr (K2 == 16) {
        const int hi0 = w.s0 >> 5;
#pragma unroll
        for (int g = 0; g < 2; ++g) {
            const uint32_t a0 = tw[(hi0 + 4 * g) & 63], b0 = tw[(hi0 + 4 * g + 1) & 63];
            const uint32_t a1 = tw[(hi0 + 4 * g + 2) & 63], b1 = tw[(hi0 + 4 * g + 3) & 63];
            p[2 * g] = decode_pair_u8<D>(__builtin_amdgcn_alignbit(a0, b0, w.sh0));
            p[2 * g + 1] = decode_pair_u8<D>(__builtin_amdgcn_alignbit(a1, b1, w.sh0));
        }
    } else {
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            int s = w.s0 + 4 * K2 * q;
            if (s >= RING) s -= RING;
            const int o = s & 31;
            const int hi = s >> 5;
            const int next = hi + 1 == TW ? 0 : hi + 1;
            const int lo = o ? next : hi;
            const int sh = (32 - o) & 31;
            p[q] = decode_pair_u8<D>(__builtin_amdgcn_alignbit(tw[hi], tw[lo], sh));
        }
    }
    return i32x2{static_cast<int>(p[0] | (p[1] << 16)), static_cast<int>(p[2] | (p[3] << 16))};
}

#if TF_DEVICE_WMMA_GFX12
__device__ __forceinline__ i32x8 wmma_i8(i32x2 a, i32x2 b, i32x8 c) {
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, false, b, c, false);
}
#endif

__device__ __forceinline__ void w4_sparse_mqa_fast_body(
    const uint16_t* __restrict__ q, const uint8_t* __restrict__ k_cache, const float* __restrict__ k_scale,
    const uint8_t* __restrict__ v_cache, const float* __restrict__ v_scale,
    const int32_t* __restrict__ topk_indices, uint16_t* __restrict__ out, int32_t start_pos, int32_t rows,
    int32_t n_heads, int32_t head_dim, int32_t topk, float scale, uint8_t* sh_k, uint8_t* sh_v,
    int32_t* sh_pos, float* sh_ks, float* sh_vs) {
    const int r = blockIdx.x;
    if (r >= rows) return;
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31, tid = threadIdx.x;
    const int h = blockIdx.y * 8 + wave;
    const int32_t seq_len = start_pos + r + 1;
    const int32_t num_active = (seq_len <= topk) ? seq_len : topk;
    const int32_t win_start = (seq_len <= topk) ? 0 : (seq_len - topk);
    const int32_t* tk_row = (topk_indices != nullptr) ? (topk_indices + static_cast<int64_t>(r) * topk) : nullptr;
    if (head_dim != 256) {
        if (h >= n_heads) return;
        const uint16_t* qh = q + (static_cast<int64_t>(r) * n_heads + h) * head_dim;
        float m = -1e30f, l = 0.0f;
        for (int32_t i = 0; i < num_active; ++i) {
            const int32_t pos = (seq_len > topk && tk_row != nullptr) ? tk_row[i] : (win_start + i);
            if (pos < 0 || pos >= seq_len) continue;
            const float ks = k_scale[pos];
            float dot = 0.0f;
            for (int d = lane; d < head_dim; d += 32) {
                const float qd = bf16_to_f32(qh[d]);
                const uint8_t kb = k_cache[static_cast<int64_t>(pos) * head_dim + d];
                dot += qd * (fp8_e4m3_to_f32(kb) * ks);
            }
            const float score = wave_reduce_sum(dot) * scale;
            const float mn = fmaxf(m, score);
            l = l * expf(m - mn) + expf(score - mn);
            m = mn;
        }
        for (int db = 0; db < head_dim; db += 32) {
            const int d = db + lane;
            float acc = 0.0f;
            for (int32_t i = 0; i < num_active; ++i) {
                const int32_t pos = (seq_len > topk && tk_row != nullptr) ? tk_row[i] : (win_start + i);
                if (pos < 0 || pos >= seq_len) continue;
                const float ks = k_scale[pos];
                float dot = 0.0f;
                for (int dd = lane; dd < head_dim; dd += 32) {
                    const float qd = bf16_to_f32(qh[dd]);
                    const uint8_t kb = k_cache[static_cast<int64_t>(pos) * head_dim + dd];
                    dot += qd * (fp8_e4m3_to_f32(kb) * ks);
                }
                const float score = wave_reduce_sum(dot) * scale;
                const float pw = (l > 0.0f) ? (expf(score - m) / l) : 0.0f;
                if (d < head_dim) {
                    const uint8_t vb = v_cache[static_cast<int64_t>(pos) * head_dim + d];
                    acc += pw * (fp8_e4m3_to_f32(vb) * v_scale[pos]);
                }
            }
            if (d < head_dim) out[(static_cast<int64_t>(r) * n_heads + h) * head_dim + d] = f32_to_bf16_rn(acc);
        }
        return;
    }
    float qv[8], acc[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) { qv[j] = 0.0f; acc[j] = 0.0f; }
    if (h < n_heads) {
        const uint16_t* qh = q + (static_cast<int64_t>(r) * n_heads + h) * 256 + lane * 8;
#pragma unroll
        for (int j = 0; j < 8; ++j) qv[j] = bf16_to_f32(qh[j]);
    }
    float m = -1e30f, l = 0.0f;
    for (int32_t base = 0; base < num_active; base += 16) {
        const int active = (num_active - base < 16) ? (num_active - base) : 16;
        const int ts = tid >> 4, c = tid & 15;
        int pos = -1;
        if (ts < active) {
            const int32_t idx = base + ts;
            const int32_t pp = (seq_len > topk && tk_row != nullptr) ? tk_row[idx] : (win_start + idx);
            if (pp >= 0 && pp < seq_len) pos = pp;
        }
        if (c == 0) sh_pos[ts] = pos;
        if (pos >= 0) {
            const int64_t off = static_cast<int64_t>(pos) * 256 + c * 16;
            *reinterpret_cast<uint4*>(sh_k + ts * 256 + c * 16) = *reinterpret_cast<const uint4*>(k_cache + off);
            *reinterpret_cast<uint4*>(sh_v + ts * 256 + c * 16) = *reinterpret_cast<const uint4*>(v_cache + off);
            if (c == 0) {
                sh_ks[ts] = k_scale[pos];
                sh_vs[ts] = v_scale[pos];
            }
        }
        __syncthreads();
        if (h < n_heads) {
            for (int i = 0; i < active; ++i) {
                if (sh_pos[i] < 0) continue;
                const float ks = sh_ks[i];
                const uint8_t* kp = sh_k + i * 256 + lane * 8;
                float dot = 0.0f;
#pragma unroll
                for (int j = 0; j < 8; ++j) dot += qv[j] * (fp8_e4m3_to_f32(kp[j]) * ks);
                const float score = wave_reduce_sum(dot) * scale;
                const float mn = fmaxf(m, score);
                const float alpha = expf(m - mn);
                const float pw = expf(score - mn);
                const uint8_t* vp = sh_v + i * 256 + lane * 8;
                const float vs = sh_vs[i];
#pragma unroll
                for (int j = 0; j < 8; ++j) acc[j] = acc[j] * alpha + pw * (fp8_e4m3_to_f32(vp[j]) * vs);
                l = l * alpha + pw;
                m = mn;
            }
        }
        __syncthreads();
    }
    if (h < n_heads) {
        uint16_t* dst = out + (static_cast<int64_t>(r) * n_heads + h) * 256 + lane * 8;
#pragma unroll
        for (int j = 0; j < 8; ++j) dst[j] = f32_to_bf16_rn(l > 0.0f ? (acc[j] / l) : 0.0f);
    }
}

__device__ __forceinline__ void w4_bf16_gemm_wmma_body(const uint16_t* __restrict__ W,
                                                        const uint16_t* __restrict__ x, void* __restrict__ y,
                                                        int y_dtype, int rows, int N, int K) {
    typedef __bf16 w4_bf16x8 __attribute__((ext_vector_type(8)));
    constexpr int Ld = 32;
    __shared__ __align__(16) uint16_t sa[2][64][Ld];
    __shared__ __align__(16) uint16_t sb[2][64][Ld];
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    const int n0 = blockIdx.x * 64, m0 = blockIdx.y * 64;
    const int steps = K >> 4;
    auto load_stage = [&](int buf, int k0) {
        const bool is_b = tid >= 128;
        const int idx = tid & 127;
        const int row = idx >> 1, half = idx & 1;
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (!is_b) {
            const int gr = m0 + row;
            if (gr < rows) v = *reinterpret_cast<const uint4*>(x + static_cast<int64_t>(gr) * K + k0 + half * 8);
            *reinterpret_cast<uint4*>(&sa[buf][row][half * 8]) = v;
        } else {
            const int gn = n0 + row;
            if (gn < N) v = *reinterpret_cast<const uint4*>(W + static_cast<int64_t>(gn) * K + k0 + half * 8);
            *reinterpret_cast<uint4*>(&sb[buf][row][half * 8]) = v;
        }
    };
    f32x8 acc0 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    f32x8 acc1 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const int wr = wave & 3, wp = wave >> 2;
    const int arow = wr * 16 + (lane & 15);
    const int koff = 8 * (lane >> 4);
    const int bcol0 = (wp * 2) * 16 + (lane & 15), bcol1 = (wp * 2 + 1) * 16 + (lane & 15);
    if (steps > 0) {
        load_stage(0, 0);
        __syncthreads();
        for (int s = 0; s < steps; ++s) {
            const int buf = s & 1;
            if (s + 1 < steps) load_stage(buf ^ 1, (s + 1) * 16);
            const w4_bf16x8 av = *reinterpret_cast<const w4_bf16x8*>(&sa[buf][arow][koff]);
            const w4_bf16x8 bv0 = *reinterpret_cast<const w4_bf16x8*>(&sb[buf][bcol0][koff]);
            const w4_bf16x8 bv1 = *reinterpret_cast<const w4_bf16x8*>(&sb[buf][bcol1][koff]);
            acc0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(av, bv0, acc0);
            acc1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(av, bv1, acc1);
            __syncthreads();
        }
    }
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int col = n0 + (wp * 2 + j) * 16 + (lane & 15);
        if (col >= N) continue;
        const f32x8& acc = (j == 0) ? acc0 : acc1;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int row = m0 + wr * 16 + koff + e;
            if (row >= rows) continue;
            const int64_t oidx = static_cast<int64_t>(row) * N + col;
            if (y_dtype == 1) static_cast<uint16_t*>(y)[oidx] = f32_to_bf16_rn(acc[e]);
            else static_cast<float*>(y)[oidx] = acc[e];
        }
    }
}
