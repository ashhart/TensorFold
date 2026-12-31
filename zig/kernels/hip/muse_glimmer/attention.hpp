// Muse Glimmer verbatim BF16 GQA-16 attention on gfx12: 32 query heads over 2 KV heads, head dim 128, 64-key pages.
// S^T = K Q^T with a row's 16 heads as WMMA columns so P^T stays in registers as the B operand of O^T = V^T P^T.
// Pages store K and V^T fragments in WMMA order so every fragment is one contiguous wave read.
// All paths (prefill, decode, verify) share 32-key online softmax (matching CUDA attn_mma.cuh) and sequential
// chunk-aligned folding so prefill, decode and verify produce bitwise-identical BF16 outputs at every position.
#pragma once

#include <math.h>

#include "muse_glimmer/attention_abi.hpp"

namespace mg_attn {

// Pages hold WMMA fragments in order, lane l's 8 elements at (fragment * 32 + l) * 8. K fragment (key block b, dims
// 16 st) is 8 b + st with lane (key & 15) + 16 (dim bit 3); V^T fragment (dims 16 j, key block b) is 4 j + b with
// lane (dim & 15) + 16 (key bit 3).
__host__ __device__ __forceinline__ int k_at(int key, int d) {
    return (((key >> 4) * 8 + (d >> 4)) * 32 + ((d >> 3) & 1) * 16 + (key & 15)) * 8 + (d & 7);
}
__host__ __device__ __forceinline__ int v_at(int key, int d) {
    return (((d >> 4) * 4 + (key >> 4)) * 32 + ((key >> 3) & 1) * 16 + (d & 15)) * 8 + (key & 7);
}

__host__ __device__ __forceinline__ float bits_to_f32(uint32_t u) {
#ifdef __HIP_DEVICE_COMPILE__
    return __uint_as_float(u);
#else
    return __builtin_bit_cast(float, u);
#endif
}

__host__ __device__ __forceinline__ float bf16_bits_to_f32(uint16_t b) {
    return bits_to_f32(static_cast<uint32_t>(b) << 16);
}

// e^x matching CUDA glue_math.cuh:15-34 op-for-op (IEEE fma/sub/mul, degree-7 Taylor, exact 2^j factors).
__host__ __device__ __forceinline__ float tf_exp(float x) {
    if (!(x == x)) return x;
    if (x > 104.0f) return bits_to_f32(0x7f800000u);
    if (x < -104.0f) return 0.0f;
    const float j = fmaf(x, 0x1.715476p+0f, 0x1.8p+23f) - 0x1.8p+23f;
    float f = fmaf(j, -0x1.62e4p-1f, x);
    f = fmaf(j, -0x1.7f7d1cp-20f, f);
    float p = 0x1.a01a02p-13f;
    p = fmaf(p, f, 0x1.6c16c2p-10f);
    p = fmaf(p, f, 0x1.111112p-7f);
    p = fmaf(p, f, 0x1.555556p-5f);
    p = fmaf(p, f, 0x1.555556p-3f);
    p = fmaf(p, f, 0.5f);
    p = fmaf(p, f, 1.0f);
    p = fmaf(p, f, 1.0f);
    const int i = static_cast<int>(j);
    const float a = bits_to_f32(i > 0 ? 0x7f000000u : 0x02000000u);
    const float b = bits_to_f32(static_cast<uint32_t>(i > 0 ? (i << 23) : ((i + 250) << 23)));
    return (p * a) * b;
}

__host__ __device__ __forceinline__ float tf_sigmoid(float x) { return 1.0f / (1.0f + tf_exp(-x)); }

// Chunk-fold scales shared by prefill, merge and merge128 (preserves +Inf, -Inf, NaN and -0.0 semantics).
__host__ __device__ __forceinline__ float fold_init_scale(float m0) {
    return (m0 == -INFINITY) ? 0.f : (isfinite(m0) ? 1.f : tf_exp(m0 - m0));
}

__host__ __device__ __forceinline__ void fold_step_scales(float M, float mj, float& mn, float& e_old, float& e_new) {
    mn = fmaxf(M, mj);
    e_old = (M == -INFINITY) ? 0.f : ((mn == M) ? 1.f : tf_exp(M - mn));
    e_new = (mj == -INFINITY) ? 0.f : ((mn == mj) ? 1.f : tf_exp(mj - mn));
}

#if TF_DEVICE_WMMA_GFX12

// Local-memory workgroup barrier for LDS page staging (avoids the global_inv of __syncthreads).
__device__ __forceinline__ void lds_sync() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}

__device__ __forceinline__ f32x8 mma(bf16x8 a, bf16x8 b, f32x8 c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c);
}

// lane l's x from lane l ^ 16
__device__ __forceinline__ float swap16(float x) {
    return __int_as_float(__builtin_amdgcn_permlanex16(__float_as_int(x), __float_as_int(x), 0x76543210, 0xfedcba98, false, false));
}

// two floats as a bf16 pair (a low), round to nearest with ties to even (NaN to 0x7fc0, matching PyTorch/CUDA).
__device__ __forceinline__ unsigned pack2(float a, float b) {
    unsigned ua = __float_as_uint(a);
    unsigned ub = __float_as_uint(b);
    ua = ((ua & 0x7fffffffu) > 0x7f800000u) ? 0x7fc00000u : (ua + 0x7fffu + ((ua >> 16) & 1u));
    ub = ((ub & 0x7fffffffu) > 0x7f800000u) ? 0x7fc00000u : (ub + 0x7fffu + ((ub >> 16) & 1u));
    return __builtin_amdgcn_perm(ub, ua, 0x07060302u);
}

__device__ __forceinline__ bf16x8 pack8(const f32x8& p) {
    u32x4 w;
    w.x = pack2(p[0], p[1]);
    w.y = pack2(p[2], p[3]);
    w.z = pack2(p[4], p[5]);
    w.w = pack2(p[6], p[7]);
    return __builtin_bit_cast(bf16x8, w);
}

__device__ __forceinline__ unsigned page_of(const unsigned* table, int wrap, int p) {
    int t = p >> 6;
    if (wrap > 0) t %= wrap;
    return table[t];
}

__device__ __forceinline__ long long page_base(unsigned pg, unsigned count, int kvh) {
    return (static_cast<long long>(kvh) * count + pg) * (kPage * kD);
}

// A K page's 1024 16-byte pieces staged by T threads into LDS, in fragment order.
template <int T>
struct Stage {
    static constexpr int KC = 1024 / T;
    u32x4 rk[KC];
    __device__ __forceinline__ void fetch(const __bf16* kpool, long long base) {
        const u32x4* kp = reinterpret_cast<const u32x4*>(kpool + base);
#pragma unroll
        for (int i = 0; i < KC; ++i) rk[i] = kp[threadIdx.x + i * T];
    }
    __device__ __forceinline__ void stash(u32x4* sK) const {
#pragma unroll
        for (int i = 0; i < KC; ++i) sK[threadIdx.x + i * T] = rk[i];
    }
};

__device__ __forceinline__ bf16x8 page_frag(const __bf16* pool, long long base, int f) {
    const int lane = threadIdx.x & 31;
    return *reinterpret_cast<const bf16x8*>(pool + base + (f * 32 + lane) * 8);
}

// The bf16 lanes of a V^T fragment whose keys k .. k + 7 lie in [lo, P]; the others read 0.
template <class F>
__device__ __forceinline__ bf16x8 keep_keys(bf16x8 f, int k, int lo, int P) {
    if constexpr (F::keep_masked_v) return f;
    u32x4 w = __builtin_bit_cast(u32x4, f);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int a = k + 2 * i;
        w[i] &= (a >= lo && a <= P ? 0xffffu : 0u) | (a + 1 >= lo && a + 1 <= P ? 0xffff0000u : 0u);
    }
    return __builtin_bit_cast(bf16x8, w);
}

// Scheduling masks of K fragment reads: LDS or global.
constexpr int kDs = 0x100, kVm = 0x020;

// The last tile a row at P reads; Exact reads through P, the drop control stops a tile short.
template <class F>
__device__ __forceinline__ int last_tile(int P) {
    return (P >> 6) - (F::drop_last_tile ? 1 : 0);
}

// 32-key half-page online softmax step (blocks b0 and b0 + 1), matching CUDA attn_mma.cuh boundary semantics.
template <bool PART, class F, int VBATCH, class KF, class VF>
__device__ __forceinline__ void half_tile(const bf16x8 (&qf)[8], f32x8 (&o)[8], float& m, float& l, int k0, int b0,
                                          int lo, int P, float sm_scale, KF kf, VF vf) {
    const int hi = (threadIdx.x & 31) >> 4;
    f32x8 s0 = f32x8{}, s1 = f32x8{};
#pragma unroll
    for (int st = 0; st < 8; ++st) {
        const bf16x8 k0f = kf(b0, st), k1f = kf(b0 + 1, st);
        __builtin_amdgcn_sched_barrier(0);
        s0 = mma(k0f, qf[st], s0);
        s1 = mma(k1f, qf[st], s1);
    }
    float tm = -INFINITY;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int key0 = k0 + 16 * b0 + 8 * hi + i;
        const int key1 = k0 + 16 * (b0 + 1) + 8 * hi + i;
        s0[i] = (PART && (key0 < lo || key0 > P)) ? -INFINITY : s0[i] * sm_scale;
        s1[i] = (PART && (key1 < lo || key1 > P)) ? -INFINITY : s1[i] * sm_scale;
        tm = fmaxf(tm, fmaxf(s0[i], s1[i]));
    }
    tm = fmaxf(tm, swap16(tm));
    const float mn = fmaxf(m, tm);
    const float alpha = (m == -INFINITY) ? 0.f : ((mn == m) ? 1.f : tf_exp(m - mn));
    float ls = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        s0[i] = (s0[i] == -INFINITY) ? 0.f : tf_exp(s0[i] - mn);
        s1[i] = (s1[i] == -INFINITY) ? 0.f : tf_exp(s1[i] - mn);
        ls += s0[i] + s1[i];
    }
    ls += swap16(ls);
    l = fmaf(l, alpha, ls);
    m = mn;
    const bf16x8 pf0 = pack8(s0);
    const bf16x8 pf1 = pack8(s1);
    if (__builtin_amdgcn_ballot_w32(alpha != 1.f)) {
#pragma unroll
        for (int j = 0; j < 8; ++j) o[j] *= alpha;
    }
#pragma unroll
    for (int base = 0; base < 8; base += VBATCH) {
        bf16x8 v0[VBATCH];
#pragma unroll
        for (int j = 0; j < VBATCH; ++j) v0[j] = vf(b0, base + j);
        __builtin_amdgcn_sched_barrier(0);
#pragma unroll
        for (int j = 0; j < VBATCH; ++j) {
            bf16x8 v = v0[j];
            if constexpr (PART) v = keep_keys<F>(v, k0 + 16 * b0 + 8 * hi, lo, P);
            o[base + j] = mma(v, pf0, o[base + j]);
        }
        bf16x8 v1[VBATCH];
#pragma unroll
        for (int j = 0; j < VBATCH; ++j) v1[j] = vf(b0 + 1, base + j);
        __builtin_amdgcn_sched_barrier(0);
#pragma unroll
        for (int j = 0; j < VBATCH; ++j) {
            bf16x8 v = v1[j];
            if constexpr (PART) v = keep_keys<F>(v, k0 + 16 * (b0 + 1) + 8 * hi, lo, P);
            o[base + j] = mma(v, pf1, o[base + j]);
        }
    }
}

// 64-key page processed as two sequential 32-key half-tiles.
template <bool PART, class F, int VBATCH, class KF, class VF>
__device__ __forceinline__ void tile_step(const bf16x8 (&qf)[8], f32x8 (&o)[8], float& m, float& l, int k0, int lo,
                                          int P, float sm_scale, KF kf, VF vf) {
    half_tile<PART, F, VBATCH>(qf, o, m, l, k0, 0, lo, P, sm_scale, kf, vf);
    half_tile<PART, F, VBATCH>(qf, o, m, l, k0, 2, lo, P, sm_scale, kf, vf);
}

template <class F, int KM, class KF, class VF>
__device__ __forceinline__ void tile_lr(const bf16x8 (&qf)[8], f32x8 (&o)[8], float& m, float& l, int k0, int lo,
                                        int P, float sm_scale, KF kf, VF vf) {
    if (k0 >= lo && k0 + 63 <= P) tile_step<false, F, 4>(qf, o, m, l, k0, lo, P, sm_scale, kf, vf);
    else tile_step<true, F, 4>(qf, o, m, l, k0, lo, P, sm_scale, kf, vf);
}

// A tile with K from the staged LDS page and V^T straight from the V page at vbase.
template <class F, class A>
__device__ __forceinline__ void lds_tile(const A& a, const bf16x8 (&qf)[8], f32x8 (&o)[8], float& m, float& l, int k0,
                                         int lo, int P, const u32x4* sK, long long vbase) {
    const int lane = threadIdx.x & 31;
    const auto kf = [&](int b, int st) { return __builtin_bit_cast(bf16x8, sK[(8 * b + st) * 32 + lane]); };
    const auto vf = [&](int b, int j) { return page_frag(a.vpool, vbase, 4 * j + b); };
    tile_lr<F, kDs>(qf, o, m, l, k0, lo, P, a.sm_scale, kf, vf);
}

__device__ __forceinline__ void load_q(const __bf16* q, int q_ld, int row, int kvh, bf16x8 (&qf)[8]) {
    const int lane = threadIdx.x & 31;
    const __bf16* qr = q + static_cast<long long>(row) * q_ld + (kvh * kG + (lane & 15)) * kD + 8 * (lane >> 4);
#pragma unroll
    for (int s = 0; s < 8; ++s) qf[s] = *reinterpret_cast<const bf16x8*>(qr + 16 * s);
}

// o / l (times tf_sigmoid(gate) if set) as bf16 at the row's 16 heads of KV head kvh.
__device__ __forceinline__ void store_row(__bf16* out, int o_ld, const __bf16* gate, int g_ld, int row, int kvh,
                                          const f32x8 (&o)[8], float l) {
    const int lane = threadIdx.x & 31, c16 = lane & 15, hi = lane >> 4;
    const float inv = 1.f / l;
    const long long h = kvh * kG + c16;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int d0 = 16 * j + 8 * hi;
        f32x8 v = o[j] * inv;
        if (gate) {
            const bf16x8 g = *reinterpret_cast<const bf16x8*>(gate + static_cast<long long>(row) * g_ld + h * kD + d0);
#pragma unroll
            for (int i = 0; i < 8; ++i) v[i] *= tf_sigmoid(static_cast<float>(g[i]));
        }
        bf16x8 ob;
#pragma unroll
        for (int i = 0; i < 8; ++i) ob[i] = static_cast<__bf16>(v[i]);
        *reinterpret_cast<bf16x8*>(out + static_cast<long long>(row) * o_ld + h * kD + d0) = ob;
    }
}

// Double-buffered 64 KiB LDS BF16 prefill on 16 waves (512 threads): grid (ceil(rows / 16), 2).
// Uses 32-key half-tiles and folds at absolute chunk boundaries identically to decode + merge.
template <class F>
__device__ __forceinline__ void prefill(const PrefillArgs& a) {
    __shared__ u32x4 sK[2][1024];
    __shared__ u32x4 sV[2][1024];
    constexpr int W = 16;
    const int kvh = blockIdx.y;
    const int r0 = (gridDim.x - 1 - blockIdx.x) * W;  // longest rows first
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = r0 + wave;
    const bool live = row < a.rows;
    const int rr = live ? row : a.rows - 1;
    const int p0 = a.p0_dev ? *a.p0_dev : a.p0;
    const int P = p0 + rr, lo = row_lo(P, a.window), Ck = chunk_keys(P, a.window), tl = last_tile<F>(P);
    const int last = min(r0 + W, a.rows) - 1;
    const int t0 = row_lo(p0 + r0, a.window) >> 6, t1 = (p0 + last) >> 6;
    bf16x8 qf[8];
    load_q(a.q, a.q_ld, rr, kvh, qf);
    f32x8 o[8], O_acc[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        o[j] = f32x8{};
        O_acc[j] = f32x8{};
    }
    float m = -INFINITY, l = 0.f;
    float M_acc = -INFINITY, L_acc = 0.f;
    bool has_acc = false;
    auto stage_kv = [&](long long base, int buf) {
        const u32x4* kp = reinterpret_cast<const u32x4*>(a.kpool + base);
        const u32x4* vp = reinterpret_cast<const u32x4*>(a.vpool + base);
        const u32x4 rk0 = kp[threadIdx.x], rk1 = kp[threadIdx.x + 512];
        const u32x4 rv0 = vp[threadIdx.x], rv1 = vp[threadIdx.x + 512];
        sK[buf][threadIdx.x] = rk0;
        sK[buf][threadIdx.x + 512] = rk1;
        sV[buf][threadIdx.x] = rv0;
        sV[buf][threadIdx.x + 512] = rv1;
    };
    stage_kv(page_base(page_of(a.table, a.wrap, t0 * 64), a.count, kvh), 0);
    lds_sync();
    for (int t = t0; t <= t1; ++t) {
        const int cur = (t - t0) & 1;
        const int k0 = t * 64;
        if (live && k0 + 63 >= lo && t <= tl) {
            const auto kf = [&](int b, int st) { return __builtin_bit_cast(bf16x8, sK[cur][(8 * b + st) * 32 + lane]); };
            const auto vf = [&](int b, int jj) { return __builtin_bit_cast(bf16x8, sV[cur][(4 * jj + b) * 32 + lane]); };
            if (k0 >= lo && k0 + 63 <= P) tile_step<false, F, 2>(qf, o, m, l, k0, lo, P, a.sm_scale, kf, vf);
            else tile_step<true, F, 2>(qf, o, m, l, k0, lo, P, a.sm_scale, kf, vf);
            if (((k0 + 64) & (Ck - 1)) == 0 || t == tl) {
                if (!has_acc) {
                    const float e0 = fold_init_scale(m);
                    M_acc = m;
                    L_acc = fmaf(l, e0, 0.f);
#pragma unroll
                    for (int jj = 0; jj < 8; ++jj)
#pragma unroll
                        for (int i = 0; i < 8; ++i) O_acc[jj][i] = fmaf(o[jj][i], e0, 0.f);
                    has_acc = true;
                } else {
                    float mn, e_old, e_new;
                    fold_step_scales(M_acc, m, mn, e_old, e_new);
                    L_acc = fmaf(L_acc, e_old, l * e_new);
#pragma unroll
                    for (int jj = 0; jj < 8; ++jj)
#pragma unroll
                        for (int i = 0; i < 8; ++i) O_acc[jj][i] = fmaf(O_acc[jj][i], e_old, o[jj][i] * e_new);
                    M_acc = mn;
                }
#pragma unroll
                for (int jj = 0; jj < 8; ++jj) o[jj] = f32x8{};
                l = 0.f;
            }
        }
        if (t < t1) {
            stage_kv(page_base(page_of(a.table, a.wrap, (t + 1) * 64), a.count, kvh), cur ^ 1);
            lds_sync();
        }
    }
    if (live) store_row(a.out, a.o_ld, a.gate, a.g_ld, row, kvh, O_acc, L_acc);
}

// Loads the exclusive prefix max m_in[j] written by decode_max/verify_max + prefix_max.
__device__ __forceinline__ float load_prefix_max(const DecodeArgs& a, int row, int kvh, int j) {
    if (j == 0) return -INFINITY;
    const int c16 = threadIdx.x & 15;
    const long long slot = (static_cast<long long>(row) * kHeads + kvh * kG + c16) * a.max_chunks + j;
    return a.part_ml[slot * 2];
}

// A chunk's partial (scaled m, full-wave l, o) at the row's slot j.
__device__ __forceinline__ void store_partial(const DecodeArgs& a, int row, int kvh, int j, float m, float l,
                                              const f32x8 (&o)[8]) {
    const int lane = threadIdx.x & 31, c16 = lane & 15, hi = lane >> 4;
    const long long slot = (static_cast<long long>(row) * kHeads + kvh * kG + c16) * a.max_chunks + j;
    if (hi == 0) {
        a.part_ml[slot * 2] = m;
        a.part_ml[slot * 2 + 1] = l;
    }
    float* po = a.part_o + slot * kD + 8 * hi;
#pragma unroll
    for (int jj = 0; jj < 8; ++jj) *reinterpret_cast<f32x8*>(po + 16 * jj) = o[jj];
}

// grid (ceil(max_chunks / 4), 2, rows), 128 threads: decode with 32-key half-tiles and prefix max.
template <class F>
__device__ __forceinline__ void decode_lr(const DecodeArgs& a) {
    const int row = blockIdx.z, kvh = blockIdx.y, wave = threadIdx.x >> 5;
    const RowMeta mt = a.meta[row];
    const int P = mt.pos, lo = row_lo(P, a.window), Ck = chunk_keys(P, a.window);
    const int j = blockIdx.x * 4 + wave;
    const int c = lo / Ck + j;
    if (c > P / Ck) return;
    const unsigned* table = a.tables + static_cast<long long>(mt.seq) * a.table_ld;
    bf16x8 qf[8];
    load_q(a.q, a.q_ld, row, kvh, qf);
    f32x8 o[8];
#pragma unroll
    for (int jj = 0; jj < 8; ++jj) o[jj] = f32x8{};
    float m = load_prefix_max(a, row, kvh, j), l = 0.f;
    const int t0 = max(c * Ck, lo) >> 6, t1 = min(min(c * Ck + Ck - 1, P) >> 6, last_tile<F>(P));
#pragma unroll 1
    for (int t = t0; t <= t1; ++t) {
        const int k0 = t * 64;
        const long long base = page_base(page_of(table, a.wrap, k0), a.count, kvh);
        const auto kf = [&](int b, int s) { return page_frag(a.kpool, base, 8 * b + s); };
        const auto vf = [&](int b, int jj) { return page_frag(a.vpool, base, 4 * jj + b); };
        tile_lr<F, kVm>(qf, o, m, l, k0, lo, P, a.sm_scale, kf, vf);
    }
    store_partial(a, row, kvh, j, m, l, o);
}

// grid (super-chunks from each group's first row on, 2, groups), W * 32 threads: a wave a row of the group.
template <class F, int W = kVerifyWaves>
__device__ __forceinline__ void verify(const DecodeArgs& a) {
    __shared__ u32x4 sK[1024];
    const int kvh = blockIdx.y, wave = threadIdx.x >> 5;
    const int2 g = a.groups[blockIdx.z];
    const RowMeta first = a.meta[g.x];
    const int glo = row_lo(first.pos, a.window);
    const int plast = a.meta[g.x + g.y - 1].pos;
    const int S = super_keys_for(a.window, plast);
    const int sc = glo / S + blockIdx.x;
    if (sc * S > plast) return;
    const bool live = wave < g.y;
    const int row = g.x + min(wave, g.y - 1);
    const int P = a.meta[row].pos, lo = row_lo(P, a.window), Ck = chunk_keys(P, a.window), tl = last_tile<F>(P);
    const unsigned* table = a.tables + static_cast<long long>(first.seq) * a.table_ld;
    bf16x8 qf[8];
    load_q(a.q, a.q_ld, row, kvh, qf);
    f32x8 o[8];
#pragma unroll
    for (int jj = 0; jj < 8; ++jj) o[jj] = f32x8{};
    float m = -INFINITY, l = 0.f;
    int cur = -1;
    const int t0 = max(sc * S, glo) >> 6, t1 = min(sc * S + S - 1, plast) >> 6;
    Stage<W * 32> st;
    long long base = page_base(page_of(table, a.wrap, t0 * 64), a.count, kvh);
    st.fetch(a.kpool, base);
    for (int t = t0; t <= t1; ++t) {
        __syncthreads();
        st.stash(sK);
        __syncthreads();
        const long long vbase = base;
        if (t < t1) {
            base = page_base(page_of(table, a.wrap, (t + 1) * 64), a.count, kvh);
            st.fetch(a.kpool, base);
        }
        const int k0 = t * 64;
        if (!live || k0 + 63 < lo || k0 > P) continue;
        if (k0 / Ck != cur) {
            if (cur >= 0) {
                store_partial(a, row, kvh, cur - lo / Ck, m, l, o);
#pragma unroll
                for (int jj = 0; jj < 8; ++jj) o[jj] = f32x8{};
                l = 0.f;
            }
            cur = k0 / Ck;
            m = load_prefix_max(a, row, kvh, cur - lo / Ck);
        }
        if (t <= tl) lds_tile<F>(a, qf, o, m, l, k0, lo, P, sK, vbase);
    }
    if (cur >= 0) store_partial(a, row, kvh, cur - lo / Ck, m, l, o);
}

#endif  // TF_DEVICE_WMMA_GFX12

}  // namespace mg_attn

#include "muse_glimmer/attention_max.hpp"
#include "muse_glimmer/attention_merge.hpp"
