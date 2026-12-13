#pragma once

#include "../ops/common.hpp"

// Score BF16 index rows and select top-512 through one or multiple workgroups using 11-bit histograms.

namespace {

using FnU32x4 = uint32_t __attribute__((ext_vector_type(4), aligned(4)));
using FnF32x4 = float __attribute__((ext_vector_type(4), aligned(4)));

__device__ __forceinline__ float fn_ld_g(const float* p) {
    return *(const __attribute__((address_space(1))) float*)p;
}

__device__ __forceinline__ FnF32x4 fn_ld_g_f4(const float* p) {
    return *(const __attribute__((address_space(1))) FnF32x4*)p;
}

__device__ __forceinline__ void fn_st_g_f4(float* p, FnF32x4 v) {
    *(__attribute__((address_space(1))) FnF32x4*)p = v;
}

__device__ __forceinline__ void fn_st_g_u4(void* p, FnU32x4 v) {
    *(__attribute__((address_space(1))) FnU32x4*)p = v;
}

template <int M>
__device__ __forceinline__ float fn_row_xor(float x) {
#if TF_WAVE == 32
    return __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, x), 0x160 + M, 0xf, 0xf, false));
#else
    return __shfl_xor(x, M, 32);
#endif
}

// Exact wave xor-tree sum (16, 8, 4, 2, 1) without LDS, matching __shfl_xor(16..1) bit for bit.
__device__ __forceinline__ float fn_wave_sum_dpp(float x) {
#if TF_WAVE == 32
    const int w = __builtin_bit_cast(int, x);
    x += __builtin_bit_cast(float, __builtin_amdgcn_permlanex16(w, w, 0x76543210u, 0xfedcba98u, false, false));
#else
    x += __shfl_xor(x, 16, 32);
#endif
    x += fn_row_xor<8>(x);
    x += fn_row_xor<4>(x);
    x += fn_row_xor<2>(x);
    return x + fn_row_xor<1>(x);
}

// Fast bf16 indexer scores for dims=128, heads=4: 2 waves x 4 blocks/wave, q cached in VGPRs, 0 LDS.
extern "C" __global__ void __launch_bounds__(64)
tf_fn_idx_scores_bf16_128_h4(const float* __restrict__ q, const void* __restrict__ pooled,
                             const int* __restrict__ complete, float* __restrict__ scores,
                             int rows, long long stride, int bound, int top) {
    constexpr int kDims = 128;
    constexpr int kBlk = 4;
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    const int r = blockIdx.y;
    if (r >= rows) return;
    const int nb = complete[r];
    if (nb <= top) return;
    const int b0 = (blockIdx.x * 2 + wave) * kBlk;
    if (b0 >= nb || b0 >= bound) return;

    float q0[4], q1[4], q2[4], q3[4];
#pragma unroll
    for (int h = 0; h < 4; ++h) {
        const float* qh = q + (static_cast<long long>(r) * 4 + h) * kDims;
        q0[h] = fn_ld_g(qh + lane + 0);
        q1[h] = fn_ld_g(qh + lane + 32);
        q2[h] = fn_ld_g(qh + lane + 64);
        q3[h] = fn_ld_g(qh + lane + 96);
    }

    const float norm = sqrtf(static_cast<float>(kDims));
    const __attribute__((address_space(1))) uint16_t* gp =
        (const __attribute__((address_space(1))) uint16_t*)pooled;

    float res[kBlk];
#pragma unroll
    for (int k = 0; k < kBlk; ++k) {
        const int b = b0 + k;
        if (b >= nb) {
            res[k] = 0.f;
            continue;
        }
        const long long base = static_cast<long long>(b) * kDims;
        const float kv0 = bf16_to_float(gp[base + lane + 0]);
        const float kv1 = bf16_to_float(gp[base + lane + 32]);
        const float kv2 = bf16_to_float(gp[base + lane + 64]);
        const float kv3 = bf16_to_float(gp[base + lane + 96]);
        float total = 0.f;
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            float dot = 0.f;
            dot += q0[h] * kv0;
            dot += q1[h] * kv1;
            dot += q2[h] * kv2;
            dot += q3[h] * kv3;
            dot = fn_wave_sum_dpp(dot);
            total += fmaxf(dot, 0.f);
        }
        res[k] = total / norm;
    }
    if (lane == 0) {
        float* dst = scores + r * stride + b0;
        if (b0 + 4 <= nb && ((b0 & 3) == 0)) {
            FnF32x4 v = {res[0], res[1], res[2], res[3]};
            fn_st_g_f4(dst, v);
        } else {
#pragma unroll
            for (int k = 0; k < kBlk; ++k) {
                if (b0 + k < nb) dst[k] = res[k];
            }
        }
    }
}

__device__ __forceinline__ int fn_scan512(int v, int* waves) {
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    int x = v;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int y = __shfl_up(x, off, 32);
        if (lane >= off) x += y;
    }
    __syncthreads();
    if (lane == 31) waves[wave] = x;
    __syncthreads();
    if (wave == 0) {
        int w = lane < 16 ? waves[lane] : 0;
#pragma unroll
        for (int off = 1; off < 16; off <<= 1) {
            const int y = __shfl_up(w, off, 32);
            if (lane >= off) w += y;
        }
        if (lane < 16) waves[lane] = w;
    }
    __syncthreads();
    return x - v + (wave > 0 ? waves[wave - 1] : 0);
}

// Hybrid intra-wave shfl + inter-wave LDS bitonic sort of 512 ints ascending (512 threads, 10 LDS merge stages).
__device__ __forceinline__ void fn_sort512(int* s, int t) {
    const int lane = t & 31;
    int v = s[t];
    const int wave_dir = (t >> 5) & 1;
    for (int k = 2; k <= 32; k <<= 1) {
        const bool asc = (k == 32) ? (wave_dir == 0) : (((lane & k) == 0) ^ (wave_dir != 0));
        for (int j = k >> 1; j > 0; j >>= 1) {
            const int o = __shfl_xor(v, j, 32);
            const bool lane_hi = (lane & j) != 0;
            v = (asc ^ lane_hi) ? min(v, o) : max(v, o);
        }
    }
    s[t] = v;
    __syncthreads();
    for (int k = 64; k <= 512; k <<= 1) {
        const bool asc = (t & k) == 0;
        for (int j = k >> 1; j >= 32; j >>= 1) {
            const int a = s[t], b = s[t ^ j];
            const bool hi = (t & j) != 0;
            const int res = (asc ^ hi) ? min(a, b) : max(a, b);
            __syncthreads();
            s[t] = res;
            __syncthreads();
        }
        int cur = s[t];
#pragma unroll
        for (int j = 16; j > 0; j >>= 1) {
            const int o = __shfl_xor(cur, j, 32);
            const bool hi = (lane & j) != 0;
            cur = (asc ^ hi) ? min(cur, o) : max(cur, o);
        }
        s[t] = cur;
        __syncthreads();
    }
}

// Exact 3x7-bit global fallback when more than cap candidates land in one 11-bit bucket (e.g. heavy ties).
__device__ __forceinline__ void fn_select_fallback512(const float* sc, int nb, unsigned t11, int need11, int* hist,
                                                      int* s_out, int* s_waves, unsigned* s_cut, int* s_need, int t) {
    const int nb4 = nb >> 2;
    unsigned prefix = t11 << 21, mask = 0xFFE00000u;
    int need = need11;
    for (int shift = 14; shift >= 0; shift -= 7) {
        if (t < 128) hist[t] = 0;
        __syncthreads();
        for (int i = t; i < nb4; i += 512) {
            const FnF32x4 v = fn_ld_g_f4(sc + (i << 2));
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const unsigned k = fn_order(v[c]);
                if ((k & mask) == prefix) atomicAdd(&hist[(k >> shift) & 127u], 1);
            }
        }
        if ((nb4 << 2) + t < nb) {
            const unsigned k = fn_order(fn_ld_g(sc + (nb4 << 2) + t));
            if ((k & mask) == prefix) atomicAdd(&hist[(k >> shift) & 127u], 1);
        }
        __syncthreads();
        if (t == 0) {
            int above = 0, bin = 127;
            while (bin > 0 && above + hist[bin] < need) above += hist[bin--];
            *s_cut = prefix | (static_cast<unsigned>(bin) << shift);
            *s_need = need - above;
        }
        __syncthreads();
        prefix = *s_cut;
        need = *s_need;
        mask |= 127u << shift;
    }
    const int chunk = (nb + 511) / 512;
    const int lo = min(nb, t * chunk), hi = min(nb, lo + chunk);
    int above = 0, equal = 0;
    for (int b = lo; b < hi; ++b) {
        const unsigned k = fn_order(fn_ld_g(sc + b));
        above += (k > prefix);
        equal += (k == prefix);
    }
    const int pa = fn_scan512(above, s_waves);
    int pe = fn_scan512(equal, s_waves);
    int out = pa + min(pe, need);
    for (int b = lo; b < hi; ++b) {
        const unsigned k = fn_order(fn_ld_g(sc + b));
        bool take = k > prefix;
        if (k == prefix) take = pe++ < need;
        if (take) s_out[out++] = b;
    }
    __syncthreads();
}

// Single-WG 2-pass 11-bit select for top=512: coalesced float4 loads, fast 512-sort, int4 token stores.
extern "C" __global__ void __launch_bounds__(512)
tf_fn_idx_select_1wg(const float* __restrict__ scores, long long stride, const int* __restrict__ complete,
                     const int* __restrict__ ends, int* __restrict__ keys, long long key_stride,
                     int* __restrict__ count, int* __restrict__ sparse, int top, int ratio) {
    __shared__ int hist[2048];
    __shared__ int s_out[512];
    __shared__ unsigned s_eq_k[2048];
    __shared__ int s_eq_b[2048];
    __shared__ int s_waves[16];
    __shared__ int s_t11, s_eq_total, s_gt_cnt, s_eq_cnt, s_need;
    __shared__ unsigned s_cut;

    const int r = blockIdx.x, t = threadIdx.x;
    const int nb = complete[r], end = ends[r];
    if (nb <= top) {
        if (t == 0) {
            count[r] = end;
            sparse[r] = 0;
        }
        return;
    }
    const float* sc = scores + r * stride;
    for (int i = t; i < 2048; i += 512) hist[i] = 0;
    __syncthreads();

    const int nb4 = nb >> 2;
    for (int i = t; i < nb4; i += 512) {
        const FnF32x4 v = fn_ld_g_f4(sc + (i << 2));
        atomicAdd(&hist[fn_order(v[0]) >> 21], 1);
        atomicAdd(&hist[fn_order(v[1]) >> 21], 1);
        atomicAdd(&hist[fn_order(v[2]) >> 21], 1);
        atomicAdd(&hist[fn_order(v[3]) >> 21], 1);
    }
    if ((nb4 << 2) + t < nb) atomicAdd(&hist[fn_order(fn_ld_g(sc + (nb4 << 2) + t)) >> 21], 1);
    __syncthreads();

    const int d0 = hist[2047 - (4 * t + 0)];
    const int d1 = hist[2047 - (4 * t + 1)];
    const int d2 = hist[2047 - (4 * t + 2)];
    const int d3 = hist[2047 - (4 * t + 3)];
    const int sum4 = d0 + d1 + d2 + d3;
    const int pref = fn_scan512(sum4, s_waves);
    if (pref < top && pref + sum4 >= top) {
        int above = pref, off = 0;
        if (above + d0 < top) {
            above += d0;
            off = 1;
            if (above + d1 < top) {
                above += d1;
                off = 2;
                if (above + d2 < top) above += d2, off = 3;
            }
        }
        const int bin = 2047 - (4 * t + off);
        s_t11 = bin;
        s_need = top - above;
        s_eq_total = hist[bin];
        s_gt_cnt = 0;
        s_eq_cnt = 0;
    }
    __syncthreads();

    const unsigned t11 = static_cast<unsigned>(s_t11);
    const int eq_total = s_eq_total;
    const int need11 = s_need;

    if (eq_total <= 2048) {
        for (int i = t; i < nb4; i += 512) {
            const FnF32x4 v = fn_ld_g_f4(sc + (i << 2));
            const int bbase = i << 2;
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const unsigned k = fn_order(v[c]);
                const unsigned hi = k >> 21;
                if (hi > t11) {
                    s_out[atomicAdd(&s_gt_cnt, 1)] = bbase + c;
                } else if (hi == t11) {
                    const int idx = atomicAdd(&s_eq_cnt, 1);
                    s_eq_k[idx] = k;
                    s_eq_b[idx] = bbase + c;
                }
            }
        }
        if ((nb4 << 2) + t < nb) {
            const int b = (nb4 << 2) + t;
            const unsigned k = fn_order(fn_ld_g(sc + b));
            const unsigned hi = k >> 21;
            if (hi > t11) {
                s_out[atomicAdd(&s_gt_cnt, 1)] = b;
            } else if (hi == t11) {
                const int idx = atomicAdd(&s_eq_cnt, 1);
                s_eq_k[idx] = k;
                s_eq_b[idx] = b;
            }
        }
        __syncthreads();

        unsigned prefix = t11 << 21, mask = 0xFFE00000u;
        int need = need11;
        for (int shift = 14; shift >= 0; shift -= 7) {
            if (t < 128) hist[t] = 0;
            __syncthreads();
            for (int i = t; i < eq_total; i += 512) {
                const unsigned k = s_eq_k[i];
                if ((k & mask) == prefix) atomicAdd(&hist[(k >> shift) & 127u], 1);
            }
            __syncthreads();
            if (t == 0) {
                int above = 0, bin = 127;
                while (bin > 0 && above + hist[bin] < need) above += hist[bin--];
                s_cut = prefix | (static_cast<unsigned>(bin) << shift);
                s_need = need - above;
            }
            __syncthreads();
            prefix = s_cut;
            need = s_need;
            mask |= 127u << shift;
        }
        if (t == 0) s_eq_cnt = 0;
        __syncthreads();
        for (int i = t; i < eq_total; i += 512) {
            const unsigned k = s_eq_k[i];
            if (k > prefix) s_out[atomicAdd(&s_gt_cnt, 1)] = s_eq_b[i];
            else if (k == prefix) hist[atomicAdd(&s_eq_cnt, 1)] = s_eq_b[i];
        }
        __syncthreads();
        const int tie_cnt = s_eq_cnt;
        if (need > 0) {
            if (tie_cnt <= need) {
                for (int i = t; i < tie_cnt; i += 512) s_out[atomicAdd(&s_gt_cnt, 1)] = hist[i];
            } else {
                for (int i = t; i < tie_cnt; i += 512) {
                    const int bi = hist[i];
                    int rank = 0;
                    for (int j = 0; j < tie_cnt; ++j) rank += (hist[j] < bi);
                    if (rank < need) s_out[atomicAdd(&s_gt_cnt, 1)] = bi;
                }
            }
        }
        __syncthreads();
    } else {
        fn_select_fallback512(sc, nb, t11, need11, hist, s_out, s_waves, &s_cut, &s_need, t);
    }

    fn_sort512(s_out, t);

    int* row = keys + r * key_stride;
    const int b = s_out[t];
    if (ratio == 4) {
        const FnU32x4 tok = {static_cast<uint32_t>(b * 4), static_cast<uint32_t>(b * 4 + 1),
                             static_cast<uint32_t>(b * 4 + 2), static_cast<uint32_t>(b * 4 + 3)};
        fn_st_g_u4(row + t * 4, tok);
    } else {
        for (int j = 0; j < ratio; ++j) row[t * ratio + j] = b * ratio + j;
    }
    for (int k = nb * ratio + t; k < end; k += 512) row[top * ratio + k - nb * ratio] = k;
    if (t == 0) {
        count[r] = top * ratio + end - nb * ratio;
        sparse[r] = 1;
    }
}

// Per-row scratch for multi-WG top-512 select (43072 B, 64-byte aligned, zeroed once at init and self-cleared by k3).
struct FnSelWork {
    int hist[2048];
    int gt_cnt;
    int eq_cnt;
    int t11;
    int need11;
    int eq_total;
    int pad[11];
    int gt_b[512];
    unsigned eq_k[4096];
    int eq_b[4096];
};

extern "C" __global__ void __launch_bounds__(256)
tf_fn_idx_sel_k1_hist(const float* __restrict__ scores, long long stride, const int* __restrict__ complete,
                      void* __restrict__ work_v, int top) {
    const int r = blockIdx.y, wg = blockIdx.x, nwg = gridDim.x, t = threadIdx.x;
    const int nb = complete[r];
    if (nb <= top) return;
    __shared__ int sh[2048];
    for (int i = t; i < 2048; i += 256) sh[i] = 0;
    __syncthreads();
    const float* sc = scores + r * stride;
    const int nb4 = nb >> 2;
    const int chunk4 = (nb4 + nwg - 1) / nwg;
    const int lo4 = wg * chunk4, hi4 = min(nb4, lo4 + chunk4);
    for (int i = lo4 + t; i < hi4; i += 256) {
        const FnF32x4 v = fn_ld_g_f4(sc + (i << 2));
        atomicAdd(&sh[fn_order(v[0]) >> 21], 1);
        atomicAdd(&sh[fn_order(v[1]) >> 21], 1);
        atomicAdd(&sh[fn_order(v[2]) >> 21], 1);
        atomicAdd(&sh[fn_order(v[3]) >> 21], 1);
    }
    if (wg == nwg - 1 && (nb4 << 2) + t < nb) atomicAdd(&sh[fn_order(fn_ld_g(sc + (nb4 << 2) + t)) >> 21], 1);
    __syncthreads();
    FnSelWork* work = static_cast<FnSelWork*>(work_v);
    int* gh = work[r].hist;
    for (int i = t; i < 2048; i += 256) {
        const int c = sh[i];
        if (c) atomicAdd(&gh[i], c);
    }
}

extern "C" __global__ void __launch_bounds__(256)
tf_fn_idx_sel_k2_gather(const float* __restrict__ scores, long long stride, const int* __restrict__ complete,
                        void* __restrict__ work_v, int top) {
    const int r = blockIdx.y, wg = blockIdx.x, nwg = gridDim.x, t = threadIdx.x;
    const int nb = complete[r];
    if (nb <= top) return;
    FnSelWork* work = static_cast<FnSelWork*>(work_v);
    __shared__ int s_waves[8], s_t11, s_eq_total, s_gt_n, s_eq_n, s_gt_off, s_eq_off;
    __shared__ int l_gt[512];
    __shared__ unsigned l_eq_k[512];
    __shared__ int l_eq_b[512];

    const int* gh = work[r].hist;
    int s8 = 0, d[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        d[j] = gh[2047 - (t * 8 + j)];
        s8 += d[j];
    }
    const int lane = t & 31, wave = t >> 5;
    int x = s8;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int y = __shfl_up(x, off, 32);
        if (lane >= off) x += y;
    }
    __syncthreads();
    if (lane == 31) s_waves[wave] = x;
    __syncthreads();
    if (wave == 0) {
        int w = lane < 8 ? s_waves[lane] : 0;
#pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            const int y = __shfl_up(w, off, 32);
            if (lane >= off) w += y;
        }
        if (lane < 8) s_waves[lane] = w;
    }
    __syncthreads();
    const int pref = x - s8 + (wave > 0 ? s_waves[wave - 1] : 0);
    if (pref < top && pref + s8 >= top) {
        int above = pref, off = 0;
#pragma unroll
        for (int j = 0; j < 7; ++j) {
            if (above + d[j] < top) {
                above += d[j];
                off = j + 1;
            } else {
                break;
            }
        }
        const int bin = 2047 - (t * 8 + off);
        s_t11 = bin;
        s_eq_total = d[off];
        if (wg == 0) {
            work[r].t11 = bin;
            work[r].need11 = top - above;
            work[r].eq_total = d[off];
        }
    }
    if (t == 0) {
        s_gt_n = 0;
        s_eq_n = 0;
    }
    __syncthreads();
    if (s_eq_total > 4096) return;

    const unsigned t11 = static_cast<unsigned>(s_t11);
    const float* sc = scores + r * stride;
    const int nb4 = nb >> 2;
    const int chunk4 = (nb4 + nwg - 1) / nwg;
    const int lo4 = wg * chunk4, hi4 = min(nb4, lo4 + chunk4);
    for (int i = lo4 + t; i < hi4; i += 256) {
        const FnF32x4 v = fn_ld_g_f4(sc + (i << 2));
        const int bbase = i << 2;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const unsigned k = fn_order(v[c]);
            const unsigned hi = k >> 21;
            if (hi > t11) {
                const int idx = atomicAdd(&s_gt_n, 1);
                if (idx < 512) l_gt[idx] = bbase + c;
            } else if (hi == t11) {
                const int idx = atomicAdd(&s_eq_n, 1);
                if (idx < 512) {
                    l_eq_k[idx] = k;
                    l_eq_b[idx] = bbase + c;
                } else {
                    const int gi = atomicAdd(&work[r].eq_cnt, 1);
                    if (gi < 4096) {
                        work[r].eq_k[gi] = k;
                        work[r].eq_b[gi] = bbase + c;
                    }
                }
            }
        }
    }
    if (wg == nwg - 1 && (nb4 << 2) + t < nb) {
        const int b = (nb4 << 2) + t;
        const unsigned k = fn_order(fn_ld_g(sc + b));
        const unsigned hi = k >> 21;
        if (hi > t11) {
            const int idx = atomicAdd(&s_gt_n, 1);
            if (idx < 512) l_gt[idx] = b;
        } else if (hi == t11) {
            const int idx = atomicAdd(&s_eq_n, 1);
            if (idx < 512) {
                l_eq_k[idx] = k;
                l_eq_b[idx] = b;
            } else {
                const int gi = atomicAdd(&work[r].eq_cnt, 1);
                if (gi < 4096) {
                    work[r].eq_k[gi] = k;
                    work[r].eq_b[gi] = b;
                }
            }
        }
    }
    __syncthreads();
    const int n_gt = min(s_gt_n, 512);
    const int n_eq = min(s_eq_n, 512);
    if (t == 0) {
        s_gt_off = n_gt ? atomicAdd(&work[r].gt_cnt, n_gt) : 0;
        s_eq_off = n_eq ? atomicAdd(&work[r].eq_cnt, n_eq) : 0;
    }
    __syncthreads();
    for (int i = t; i < n_gt; i += 256) work[r].gt_b[s_gt_off + i] = l_gt[i];
    for (int i = t; i < n_eq; i += 256) {
        const int gi = s_eq_off + i;
        if (gi < 4096) {
            work[r].eq_k[gi] = l_eq_k[i];
            work[r].eq_b[gi] = l_eq_b[i];
        }
    }
}

#include "indexer_fast_finish.hpp"

}  // namespace
