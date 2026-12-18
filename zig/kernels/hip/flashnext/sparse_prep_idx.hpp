#pragma once

// Run sparse preparation beside index stripes; the last arriving stripe selects and sorts the top-512 keys.

#include "indexer_fast.hpp"
#include "sparse_prep.hpp"

namespace {

struct FnSparsePrepIdxArgs {
    const void* qg;
    const void* keys;
    const void* values;
    const void* idx;
    const float* q_norm;
    const float* k_norm;
    const float* iq_norm;
    const float* ik_norm;
    const int* pos;
    const int* complete;
    const int* ends;
    float* q32;
    void* kv_k;
    void* kv_v;
    void* raw;
    void* pooled;
    float* scores;
    void* work;
    int* keys_out;
    int* count_out;
    int* sparse_out;
    long long score_stride;
    long long key_stride;
    int rows;
    int heads;
    int kv_heads;
    int cap;
    int raw_cap;
    int nwg;
    int q_wgs;
    int do_qkv;
    float theta;
    float eps;
    const FnSparseSlot* slots;  // null: every row is of the stream kv_k/kv_v/raw/pooled/cap/raw_cap name
};

__device__ __forceinline__ void sp_lds_barrier() {
#if defined(__GFX11__) || defined(__GFX12__)
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#else
    __syncthreads();
#endif
}

__device__ __forceinline__ int sp_scan256(int v, int* waves) {
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    int x = v;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int y = __shfl_up(x, off, 32);
        if (lane >= off) x += y;
    }
    sp_lds_barrier();
    if (lane == 31) waves[wave] = x;
    sp_lds_barrier();
    if (wave == 0) {
        int w = lane < 8 ? waves[lane] : 0;
#pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            const int y = __shfl_up(w, off, 32);
            if (lane >= off) w += y;
        }
        if (lane < 8) waves[lane] = w;
    }
    sp_lds_barrier();
    return x - v + (wave > 0 ? waves[wave - 1] : 0);
}

// 256-thread bitonic sort of 512 ints ascending in LDS (each thread owns 1 compare-swap pair per stage).
__device__ __forceinline__ void sp_sort512_256t(int* s, int t) {
    for (int k = 2; k <= 512; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            const int lo = t & (j - 1);
            const int i = ((t - lo) << 1) | lo;
            const int ix = i | j;
            const bool asc = (i & k) == 0;
            const int a = s[i], b = s[ix];
            if ((a > b) == asc) {
                s[i] = b;
                s[ix] = a;
            }
            sp_lds_barrier();
        }
    }
}

// Exact 3x7-bit fallback for 256 threads when > 4096 candidates share one 11-bit bucket.
__device__ __forceinline__ void sp_select_fallback256(const float* sc, int nb, unsigned t11, int need11, int* hist,
                                                      int* s_out, int* s_waves, unsigned* s_cut, int* s_need, int t) {
    const int nb4 = nb >> 2;
    unsigned prefix = t11 << 21, mask = 0xFFE00000u;
    int need = need11;
    for (int shift = 14; shift >= 0; shift -= 7) {
        if (t < 128) hist[t] = 0;
        sp_lds_barrier();
        for (int i = t; i < nb4; i += 256) {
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
        sp_lds_barrier();
        if (t == 0) {
            int above = 0, bin = 127;
            while (bin > 0 && above + hist[bin] < need) above += hist[bin--];
            *s_cut = prefix | (static_cast<unsigned>(bin) << shift);
            *s_need = need - above;
        }
        sp_lds_barrier();
        prefix = *s_cut;
        need = *s_need;
        mask |= 127u << shift;
    }
    const int chunk = (nb + 255) / 256;
    const int lo = min(nb, t * chunk), hi = min(nb, lo + chunk);
    int above = 0, equal = 0;
    for (int b = lo; b < hi; ++b) {
        const unsigned k = fn_order(fn_ld_g(sc + b));
        above += (k > prefix);
        equal += (k == prefix);
    }
    const int pa = sp_scan256(above, s_waves);
    int pe = sp_scan256(equal, s_waves);
    int out = pa + min(pe, need);
    for (int b = lo; b < hi; ++b) {
        const unsigned k = fn_order(fn_ld_g(sc + b));
        bool take = k > prefix;
        if (k == prefix) take = pe++ < need;
        if (take) s_out[out++] = b;
    }
    sp_lds_barrier();
}

// Compute bf16 pooled+normed+rotated block `b` on the fly for tail blocks completed inside this batch (b*4 + 3 >= p0).
__device__ __forceinline__ void sp_pool_tail_bf16(const uint16_t* raw16, const uint16_t* idx16, const float* ik_norm,
                                                  int b, int p0, int raw_cap, float theta, float eps, int lane,
                                                  float (&kv)[4]) {
    constexpr int kDi = 128;
    constexpr int kIdxStride = 5 * kDi;
    float x[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int d = lane + 32 * j;
        float m = 0.f;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int tok = b * 4 + k;
            uint16_t bits;
            if (tok < p0) {
                bits = raw16[static_cast<long long>(tok % raw_cap) * kDi + d];
            } else {
                const int rr = tok - p0;
                bits = idx16[static_cast<long long>(rr) * kIdxStride + 4 * kDi + d];
            }
            m += bf16_to_float(bits);
        }
        x[j] = rounded(m * 0.25f, 2);
    }
    const float s0 = sp_wave_sum(x[0] * x[0]);
    const float s1 = sp_wave_sum(x[1] * x[1]);
    const float s2 = sp_wave_sum(x[2] * x[2]);
    const float s3 = sp_wave_sum(x[3] * x[3]);
    const float rinv = rsqrtf((((s0 + s1) + s2) + s3) / static_cast<float>(kDi) + eps);
    float nv[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) nv[j] = rounded(x[j] * rinv * ik_norm[lane + 32 * j], 2);
    const float freq = 1.f / powf(theta, static_cast<float>(lane) / 32.f);
    const float ang = static_cast<float>(b * 4) * freq;
    const float c = cosf(ang);
    const float sn = sinf(ang);
    kv[0] = rounded(nv[0] * c - nv[1] * sn, 2);
    kv[1] = rounded(nv[0] * sn + nv[1] * c, 2);
    kv[2] = rounded(nv[2], 2);
    kv[3] = rounded(nv[3], 2);
}

// Launch (nwg + preparation workgroups, rows, 1) blocks of 256 threads for BF16 hd=256, di=128, top=512.
extern "C" __global__ void __launch_bounds__(256)
tf_fn_sparse_prep_idx_sel_bf16(const FnSparsePrepIdxArgs a) {
    constexpr int kHd = 256, kDi = 128, kTop = 512, kRatio = 4, kIHeads = 4;
    constexpr int kIdxStride = (kIHeads + 1) * kDi;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int bx = blockIdx.x;
    const int r = blockIdx.y;
    if (r >= a.rows) return;

    // Row r's caches, and its stream's first row r0 (the stream's rows follow it, in position order).
    void* kv_k = a.kv_k;
    void* kv_v = a.kv_v;
    void* raw = a.raw;
    void* pooled = a.pooled;
    int cap = a.cap, raw_cap = a.raw_cap, r0 = 0;
    if (a.slots != nullptr) {
        const FnSparseSlot sl = a.slots[r];
        kv_k = sl.kv_k;
        kv_v = sl.kv_v;
        raw = sl.raw;
        pooled = sl.pooled;
        cap = sl.cap;
        raw_cap = sl.raw_cap;
        r0 = r;
        while (r0 > 0 && a.slots[r0 - 1].raw == raw) --r0;
    }

    // Disjoint prep WGs (bx >= a.nwg): Q norm+RoPE, K norm+RoPE, V copy, IK raw+pooled update.
    if (bx >= a.nwg) {
        const int p = a.pos[r];
        const int pb = bx - a.nwg;
        if (a.do_qkv) {
            if (pb < a.q_wgs) {
                const int h = pb * 8 + wave;
                if (h < a.heads) {
                    const long long at = (static_cast<long long>(r) * a.heads + h) * (2 * kHd);
                    float* out = a.q32 + (static_cast<long long>(r) * a.heads + h) * kHd;
                    sp_norm_rope<2, 8>(a.qg, at, a.q_norm, a.eps, p, a.theta, out, nullptr, 0);
                }
                return;
            }
            const int w = (pb - a.q_wgs) * 8 + wave;
            if (w < a.kv_heads) {
                const long long at = (static_cast<long long>(r) * a.kv_heads + w) * kHd;
                const long long slot = (static_cast<long long>(w) * cap + p) * kHd;
                sp_norm_rope<2, 8>(a.keys, at, a.k_norm, a.eps, p, a.theta, nullptr, kv_k, slot);
                return;
            }
            const int w1 = w - a.kv_heads;
            if (w1 < a.kv_heads) {
                const uint16_t* src = static_cast<const uint16_t*>(a.values) +
                                      (static_cast<long long>(r) * a.kv_heads + w1) * kHd;
                uint16_t* dst = static_cast<uint16_t*>(kv_v) + (static_cast<long long>(w1) * cap + p) * kHd;
                *reinterpret_cast<uint4*>(dst + lane * 8) = *reinterpret_cast<const uint4*>(src + lane * 8);
                return;
            }
            if (w1 != a.kv_heads || r != r0) return;
        } else {
            if (pb != 0 || wave != 0 || r != r0) return;
        }
        // Single wave (the stream's first row): write its rows' raw ring and pool completed blocks into pooled.
        const uint16_t* idx16 = static_cast<const uint16_t*>(a.idx);
        uint16_t* raw16 = static_cast<uint16_t*>(raw);
        for (int rr = r0; rr < a.rows && (a.slots == nullptr || a.slots[rr].raw == raw); ++rr) {
            const int pr = a.pos[rr];
            const long long src_row = static_cast<long long>(rr) * kIdxStride + static_cast<long long>(kIHeads) * kDi;
            const long long dst_row = static_cast<long long>(pr % raw_cap) * kDi;
            *reinterpret_cast<uint2*>(raw16 + dst_row + lane * 4) =
                *reinterpret_cast<const uint2*>(idx16 + src_row + lane * 4);
            const int end = pr + 1;
            if (end % kRatio != 0) continue;
            const int b = end / kRatio - 1;
            const long long ring0 = static_cast<long long>((b * kRatio) % raw_cap);
            float x[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int d = lane + 32 * j;
                float m = 0.f;
#pragma unroll
                for (int k = 0; k < kRatio; ++k) m += bf16_to_float(raw16[(ring0 + k) * kDi + d]);
                x[j] = rounded(m * 0.25f, 2);
            }
            const float s0 = sp_wave_sum(x[0] * x[0]);
            const float s1 = sp_wave_sum(x[1] * x[1]);
            const float s2 = sp_wave_sum(x[2] * x[2]);
            const float s3 = sp_wave_sum(x[3] * x[3]);
            const float rinv = rsqrtf((((s0 + s1) + s2) + s3) / static_cast<float>(kDi) + a.eps);
            float nv[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) nv[j] = rounded(x[j] * rinv * a.ik_norm[lane + 32 * j], 2);
            const float freq = 1.f / powf(a.theta, static_cast<float>(lane) / 32.f);
            const float ang = static_cast<float>(b * kRatio) * freq;
            const float c = cosf(ang);
            const float sn = sinf(ang);
            const long long slot = static_cast<long long>(b) * kDi;
            store(pooled, 2, slot + lane, rounded(nv[0] * c - nv[1] * sn, 2));
            store(pooled, 2, slot + 32 + lane, rounded(nv[0] * sn + nv[1] * c, 2));
            store(pooled, 2, slot + 64 + lane, rounded(nv[2], 2));
            store(pooled, 2, slot + 96 + lane, rounded(nv[3], 2));
        }
        return;
    }

    // Indexer score + 11-bit top-512 select WGs (bx < a.nwg).
    const int nb = a.complete[r];
    const int end = a.ends[r];
    if (nb <= kTop) {
        if (bx == 0 && tid == 0) {
            a.count_out[r] = end;
            a.sparse_out[r] = 0;
        }
        return;
    }

    __shared__ int sh[2048];
    __shared__ float sq[kIHeads][kDi];
    __shared__ int s_out[512];
    __shared__ int s_waves[8];
    __shared__ int s_t11, s_eq_total, s_gt_cnt, s_eq_cnt, s_need, s_is_last;
    __shared__ unsigned s_cut;

    // 1. Compute IQ[r, 0..3] in LDS (waves 0..3) while clearing local histogram sh[0..2047].
    if (wave < kIHeads) {
        const long long at = static_cast<long long>(r) * kIdxStride + static_cast<long long>(wave) * kDi;
        sp_norm_rope<2, 4>(a.idx, at, a.iq_norm, a.eps, a.pos[r], a.theta, sq[wave], nullptr, 0);
    }
    for (int i = tid; i < 2048; i += 256) sh[i] = 0;
    sp_lds_barrier();

    float q0[4], q1[4], q2[4], q3[4];
#pragma unroll
    for (int h = 0; h < kIHeads; ++h) {
        q0[h] = sq[h][lane + 0];
        q1[h] = sq[h][lane + 32];
        q2[h] = sq[h][lane + 64];
        q3[h] = sq[h][lane + 96];
    }

    // 2. Score this WG's stripe of blocks [b_lo, b_hi) and accumulate local 11-bit histogram.
    const int chunk = (nb + a.nwg - 1) / a.nwg;
    const int b_lo = bx * chunk;
    const int b_hi = min(nb, b_lo + chunk);
    const int p0 = a.pos[r0];
    const float norm = sqrtf(static_cast<float>(kDi));
    const __attribute__((address_space(1))) uint16_t* gp =
        (const __attribute__((address_space(1))) uint16_t*)pooled;
    const uint16_t* raw16 = static_cast<const uint16_t*>(raw);
    const uint16_t* idx16 = static_cast<const uint16_t*>(a.idx) + static_cast<long long>(r0) * kIdxStride;
    float* sc = a.scores + r * a.score_stride;

    for (int b = b_lo + wave; b < b_hi; b += 8) {
        float kv[4];
        if (b * kRatio + (kRatio - 1) < p0) {
            const long long base = static_cast<long long>(b) * kDi;
            kv[0] = bf16_to_float(gp[base + lane + 0]);
            kv[1] = bf16_to_float(gp[base + lane + 32]);
            kv[2] = bf16_to_float(gp[base + lane + 64]);
            kv[3] = bf16_to_float(gp[base + lane + 96]);
        } else {
            sp_pool_tail_bf16(raw16, idx16, a.ik_norm, b, p0, raw_cap, a.theta, a.eps, lane, kv);
        }
        float total = 0.f;
#pragma unroll
        for (int h = 0; h < kIHeads; ++h) {
            float dot = 0.f;
            dot += q0[h] * kv[0];
            dot += q1[h] * kv[1];
            dot += q2[h] * kv[2];
            dot += q3[h] * kv[3];
            dot = fn_wave_sum_dpp(dot);
            total += fmaxf(dot, 0.f);
        }
        if (lane == 0) {
            const float val = total / norm;
            sc[b] = val;
            atomicAdd(&sh[fn_order(val) >> 21], 1);
        }
    }
    sp_lds_barrier();

    // 3. Flush local histogram to work[r].hist and arrive on work[r].pad[0] (zero spin-wait).
    FnSelWork* work = static_cast<FnSelWork*>(a.work);
    int* gh = work[r].hist;
    for (int i = tid; i < 2048; i += 256) {
        const int c = sh[i];
        if (c) atomicAdd(&gh[i], c);
    }
    __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
    sp_lds_barrier();
    if (tid == 0) {
        unsigned int* done = reinterpret_cast<unsigned int*>(&work[r].pad[0]);
        const unsigned int prev = __scoped_atomic_fetch_add(done, 1u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
        s_is_last = (static_cast<int>(prev) == a.nwg - 1) ? 1 : 0;
        if (s_is_last) __scoped_atomic_store_n(done, 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
    }
    sp_lds_barrier();
    if (!s_is_last) return;
    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE);

    // 4. Last-arriving WG: scan global histogram (while clearing it to 0) to find threshold t11.
    int s8 = 0, d[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int bin = 2047 - (tid * 8 + j);
        d[j] = gh[bin];
        gh[bin] = 0;
        s8 += d[j];
    }
    const int pref = sp_scan256(s8, s_waves);
    if (pref < kTop && pref + s8 >= kTop) {
        int above = pref, off = 0;
#pragma unroll
        for (int j = 0; j < 7; ++j) {
            if (above + d[j] < kTop) {
                above += d[j];
                off = j + 1;
            } else {
                break;
            }
        }
        const int bin = 2047 - (tid * 8 + off);
        s_t11 = bin;
        s_need = kTop - above;
        s_eq_total = d[off];
        s_gt_cnt = 0;
        s_eq_cnt = 0;
    }
    sp_lds_barrier();

    const unsigned t11 = static_cast<unsigned>(s_t11);
    const int eq_total = s_eq_total;
    const int need11 = s_need;

    if (eq_total <= 2048) {
        unsigned* eq_k = work[r].eq_k;
        int* eq_b = work[r].eq_b;
        const int nb4 = nb >> 2;
        for (int i = tid; i < nb4; i += 256) {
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
                    eq_k[idx] = k;
                    eq_b[idx] = bbase + c;
                }
            }
        }
        if ((nb4 << 2) + tid < nb) {
            const int b = (nb4 << 2) + tid;
            const unsigned k = fn_order(fn_ld_g(sc + b));
            const unsigned hi = k >> 21;
            if (hi > t11) {
                s_out[atomicAdd(&s_gt_cnt, 1)] = b;
            } else if (hi == t11) {
                const int idx = atomicAdd(&s_eq_cnt, 1);
                eq_k[idx] = k;
                eq_b[idx] = b;
            }
        }
        sp_lds_barrier();

        unsigned prefix = t11 << 21, mask = 0xFFE00000u;
        int need = need11;
        for (int shift = 14; shift >= 0; shift -= 7) {
            if (tid < 128) sh[tid] = 0;
            sp_lds_barrier();
            for (int i = tid; i < eq_total; i += 256) {
                const unsigned k = eq_k[i];
                if ((k & mask) == prefix) atomicAdd(&sh[(k >> shift) & 127u], 1);
            }
            sp_lds_barrier();
            if (tid == 0) {
                int above = 0, bin = 127;
                while (bin > 0 && above + sh[bin] < need) above += sh[bin--];
                s_cut = prefix | (static_cast<unsigned>(bin) << shift);
                s_need = need - above;
            }
            sp_lds_barrier();
            prefix = s_cut;
            need = s_need;
            mask |= 127u << shift;
        }
        if (tid == 0) s_eq_cnt = 0;
        sp_lds_barrier();
        for (int i = tid; i < eq_total; i += 256) {
            const unsigned k = eq_k[i];
            if (k > prefix) s_out[atomicAdd(&s_gt_cnt, 1)] = eq_b[i];
            else if (k == prefix) sh[atomicAdd(&s_eq_cnt, 1)] = eq_b[i];
        }
        sp_lds_barrier();
        const int tie_cnt = s_eq_cnt;
        if (need > 0) {
            if (tie_cnt <= need) {
                for (int i = tid; i < tie_cnt; i += 256) s_out[atomicAdd(&s_gt_cnt, 1)] = sh[i];
            } else {
                for (int i = tid; i < tie_cnt; i += 256) {
                    const int bi = sh[i];
                    int rank = 0;
                    for (int j = 0; j < tie_cnt; ++j) rank += (sh[j] < bi);
                    if (rank < need) s_out[atomicAdd(&s_gt_cnt, 1)] = bi;
                }
            }
        }
        sp_lds_barrier();
    } else {
        sp_select_fallback256(sc, nb, t11, need11, sh, s_out, s_waves, &s_cut, &s_need, tid);
    }

    sp_sort512_256t(s_out, tid);

    int* row = a.keys_out + r * a.key_stride;
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int idx_out = tid + p * 256;
        const int b = s_out[idx_out];
        const FnU32x4 tok = {static_cast<uint32_t>(b * 4), static_cast<uint32_t>(b * 4 + 1),
                             static_cast<uint32_t>(b * 4 + 2), static_cast<uint32_t>(b * 4 + 3)};
        fn_st_g_u4(row + idx_out * 4, tok);
    }
    for (int k = nb * kRatio + tid; k < end; k += 256) row[kTop * kRatio + k - nb * kRatio] = k;
    if (tid == 0) {
        a.count_out[r] = kTop * kRatio + end - nb * kRatio;
        a.sparse_out[r] = 1;
    }
}

}  // namespace
