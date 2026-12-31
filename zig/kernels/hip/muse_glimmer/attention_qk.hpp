// Fused QK RMSNorm + RoPE + verbatim BF16 KV page write inside Muse Glimmer decode/verify attention.
// Bit-exact with tf_mg_qk_kv + attention: eliminates per-layer QK launch and d.qn round-trip traffic.
#pragma once

#include "muse_glimmer/attention.hpp"

namespace mg_attn {

#if TF_DEVICE_WMMA_GFX12

__device__ __forceinline__ void rope_cs(const float* inv, int P, int lane, float& c0, float& s0, float& c1, float& s1) {
    const float fp = static_cast<float>(P);
    const float f0 = fp * inv[lane];
    const float f1 = fp * inv[lane + 32];
    c0 = cosf(f0);
    s0 = sinf(f0);
    c1 = cosf(f1);
    s1 = sinf(f1);
}

__device__ __forceinline__ float wsum32(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor(v, o, 32);
    return v;
}

// Writes normed (+ RoPE) K and verbatim BF16 V of (row, kvh) into its page. Caller waits on storecnt before reads.
template <bool WGP_VIS>
__device__ __forceinline__ void write_kv_fused(const DecodeArgs& a, const QkParams& qk, int row, int kvh, int P,
                                               const unsigned* table, float c0, float s0, float c1, float s1) {
    const int lane = threadIdx.x & 31;
    const long long base_at = static_cast<long long>(row) * (2 * kD) + kvh * kD;
    const __bf16* ksrc = qk.k + base_at;
    float v0 = static_cast<float>(ksrc[lane]);
    float v1 = static_cast<float>(ksrc[lane + 32]);
    float v2 = static_cast<float>(ksrc[lane + 64]);
    float v3 = static_cast<float>(ksrc[lane + 96]);
    const float total = ((wsum32(v0 * v0) + wsum32(v1 * v1)) + wsum32(v2 * v2)) + wsum32(v3 * v3);
    const float inv_rms = rsqrtf(total / kD + qk.eps);
    v0 *= inv_rms;
    v1 *= inv_rms;
    v2 *= inv_rms;
    v3 *= inv_rms;
    if (qk.inv) {
        const float o0 = v0 * c0 - v2 * s0, o2 = v2 * c0 + v0 * s0;
        const float o1 = v1 * c1 - v3 * s1, o3 = v3 * c1 + v1 * s1;
        v0 = o0;
        v1 = o1;
        v2 = o2;
        v3 = o3;
    }
    const long long base = page_base(page_of(table, a.wrap, P), a.count, kvh);
    const int slot = P & 63;
    auto st16 = [](uint16_t* p, uint16_t val) {
        if constexpr (WGP_VIS) __hip_atomic_store(p, val, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP);
        else *p = val;
    };
    uint16_t* kp = reinterpret_cast<uint16_t*>(const_cast<__bf16*>(a.kpool)) + base;
    uint16_t* vp = reinterpret_cast<uint16_t*>(const_cast<__bf16*>(a.vpool)) + base;
    auto to_b16 = [](float x) -> uint16_t { return __builtin_bit_cast(uint16_t, static_cast<__bf16>(x)); };
    st16(kp + k_at(slot, lane), to_b16(v0));
    st16(kp + k_at(slot, lane + 32), to_b16(v1));
    st16(kp + k_at(slot, lane + 64), to_b16(v2));
    st16(kp + k_at(slot, lane + 96), to_b16(v3));
    const uint16_t* vs16 = reinterpret_cast<const uint16_t*>(qk.v + base_at);
    st16(vp + v_at(slot, lane), vs16[lane]);
    st16(vp + v_at(slot, lane + 32), vs16[lane + 32]);
    st16(vp + v_at(slot, lane + 64), vs16[lane + 64]);
    st16(vp + v_at(slot, lane + 96), vs16[lane + 96]);
}

// Loads raw Q directly into WMMA fragments with exact RMSNorm and RoPE (via wave-broadcast cos/sin).
__device__ __forceinline__ void load_q_qk(const __bf16* q_raw, int q_ld, const QkParams& qk, int row, int kvh,
                                          float c0, float s0, float c1, float s1, bf16x8 (&qf)[8]) {
    const int lane = threadIdx.x & 31, c16 = lane & 15, hi = lane >> 4;
    const __bf16* qr = q_raw + static_cast<long long>(row) * q_ld + (kvh * kG + c16) * kD + 8 * hi;
    f32x8 q[8];
#pragma unroll
    for (int s = 0; s < 8; ++s) {
        const bf16x8 b = *reinterpret_cast<const bf16x8*>(qr + 16 * s);
#pragma unroll
        for (int i = 0; i < 8; ++i) q[s][i] = static_cast<float>(b[i]);
    }
    float blk_sum[4];
#pragma unroll
    for (int b = 0; b < 4; ++b) {
        float t[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float a0 = q[2 * b][i], a1 = q[2 * b + 1][i];
            const float p16 = a0 * a0 + a1 * a1;
            t[i] = p16 + swap16(p16);
        }
        const float u0 = t[0] + t[4], u1 = t[1] + t[5], u2 = t[2] + t[6], u3 = t[3] + t[7];
        blk_sum[b] = (u0 + u2) + (u1 + u3);
    }
    const float total = ((blk_sum[0] + blk_sum[1]) + blk_sum[2]) + blk_sum[3];
    const float inv_rms = rsqrtf(total / kD + qk.eps);
#pragma unroll
    for (int s = 0; s < 8; ++s)
#pragma unroll
        for (int i = 0; i < 8; ++i) q[s][i] = (q[s][i] * inv_rms) * qk.qk_scale;
    if (qk.inv) {
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const float cs_src = s < 2 ? c0 : c1;
            const float sn_src = s < 2 ? s0 : s1;
            const int base_lane = (s & 1) * 16 + 8 * hi;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float cs = __shfl(cs_src, base_lane + i, 32);
                const float sn = __shfl(sn_src, base_lane + i, 32);
                const float lo_v = q[s][i], hi_v = q[s + 4][i];
                q[s][i] = lo_v * cs - hi_v * sn;
                q[s + 4][i] = hi_v * cs + lo_v * sn;
            }
        }
    }
#pragma unroll
    for (int s = 0; s < 8; ++s)
#pragma unroll
        for (int i = 0; i < 8; ++i) qf[s][i] = static_cast<__bf16>(q[s][i]);
}

// Per-chunk max for c < P / Ck with fused QK norm/RoPE on Q (distinct sequences per row: c < P/Ck never reads P).
__device__ __forceinline__ void decode_max_qk(const DecodeArgs& a, const QkParams& qk) {
    const int row = blockIdx.z, kvh = blockIdx.y, wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const RowMeta mt = a.meta[row];
    const int P = mt.pos, lo = row_lo(P, a.window), Ck = chunk_keys(P, a.window);
    const int j = blockIdx.x * 4 + wave;
    const int c = lo / Ck + j;
    if (c >= P / Ck) return;
    const unsigned* table = a.tables + static_cast<long long>(mt.seq) * a.table_ld;
    float c0 = 0.f, s0 = 0.f, c1 = 0.f, s1 = 0.f;
    if (qk.inv) rope_cs(qk.inv, P, lane, c0, s0, c1, s1);
    bf16x8 qf[8];
    load_q_qk(a.q, a.q_ld, qk, row, kvh, c0, s0, c1, s1, qf);
    float m = -INFINITY;
    const int t0 = max(c * Ck, lo) >> 6, t1 = min(c * Ck + Ck - 1, P) >> 6;
#pragma unroll 1
    for (int t = t0; t <= t1; ++t) {
        const int k0 = t * 64;
        const long long base = page_base(page_of(table, a.wrap, k0), a.count, kvh);
        const auto kf = [&](int b, int s) { return page_frag(a.kpool, base, 8 * b + s); };
        tile_max<kVm>(qf, m, k0, lo, P, a.sm_scale, kf);
    }
    store_chunk_max(a, row, kvh, j, m);
}

// Per-chunk max for multi-chunk verify_qk: writes each live row's K and V once (at P / S == sc) before chunk max.
template <int W = kVerifyWaves>
__device__ __forceinline__ void verify_max_qk(const DecodeArgs& a, const QkParams& qk) {
    __shared__ u32x4 sK[1024];
    const int kvh = blockIdx.y, wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int2 g = a.groups[blockIdx.z];
    const RowMeta first = a.meta[g.x];
    const int glo = row_lo(first.pos, a.window);
    const int plast = a.meta[g.x + g.y - 1].pos;
    const int S = super_keys_for(a.window, plast);
    const int sc = glo / S + blockIdx.x;
    if (sc * S > plast) return;
    const bool live = wave < g.y;
    const int row = g.x + min(wave, g.y - 1);
    const int P = a.meta[row].pos;
    const unsigned* table = a.tables + static_cast<long long>(first.seq) * a.table_ld;
    float c0 = 0.f, s0 = 0.f, c1 = 0.f, s1 = 0.f;
    if (qk.inv) rope_cs(qk.inv, P, lane, c0, s0, c1, s1);
    const bool wrote = live && (P / S == sc);
    if (wrote) write_kv_fused<true>(a, qk, row, kvh, P, table, c0, s0, c1, s1);
    bf16x8 qf[8];
    load_q_qk(a.q, a.q_ld, qk, row, kvh, c0, s0, c1, s1, qf);
    if (first.pos / S <= sc) {
        if (wrote) {
            asm volatile("s_wait_storecnt 0" ::: "memory");
            __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup");
        }
        __syncthreads();
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
    }
    const int lo = row_lo(P, a.window), Ck = chunk_keys(P, a.window);
    float m = -INFINITY;
    int cur = -1;
    const int t0 = max(sc * S, glo) >> 6, t1 = min(sc * S + S - 1, plast) >> 6;
    Stage<W * 32> st;
    long long base = page_base(page_of(table, a.wrap, t0 * 64), a.count, kvh);
    st.fetch(a.kpool, base);
    const auto kf = [&](int b, int s) { return __builtin_bit_cast(bf16x8, sK[(8 * b + s) * 32 + lane]); };
    for (int t = t0; t <= t1; ++t) {
        __syncthreads();
        st.stash(sK);
        __syncthreads();
        if (t < t1) {
            base = page_base(page_of(table, a.wrap, (t + 1) * 64), a.count, kvh);
            st.fetch(a.kpool, base);
        }
        const int k0 = t * 64;
        if (!live || k0 + 63 < lo || k0 > P || (k0 / Ck) >= (P / Ck)) continue;
        if (k0 / Ck != cur) {
            if (cur >= 0) {
                store_chunk_max(a, row, kvh, cur - lo / Ck, m);
                m = -INFINITY;
            }
            cur = k0 / Ck;
        }
        tile_max<kDs>(qf, m, k0, lo, P, a.sm_scale, kf);
    }
    if (cur >= 0) store_chunk_max(a, row, kvh, cur - lo / Ck, m);
}

template <class F>
__device__ __forceinline__ void decode_lr_qk(const DecodeArgs& a, const QkParams& qk) {
    const int row = blockIdx.z, kvh = blockIdx.y, wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const RowMeta mt = a.meta[row];
    const int P = mt.pos, lo = row_lo(P, a.window), Ck = chunk_keys(P, a.window);
    const int j = blockIdx.x * 4 + wave;
    const int c = lo / Ck + j;
    if (c > P / Ck) return;
    const unsigned* table = a.tables + static_cast<long long>(mt.seq) * a.table_ld;
    float c0 = 0.f, s0 = 0.f, c1 = 0.f, s1 = 0.f;
    if (qk.inv) rope_cs(qk.inv, P, lane, c0, s0, c1, s1);
    const bool wrote = (c == P / Ck);
    if (wrote) write_kv_fused<false>(a, qk, row, kvh, P, table, c0, s0, c1, s1);
    bf16x8 qf[8];
    load_q_qk(a.q, a.q_ld, qk, row, kvh, c0, s0, c1, s1, qf);
    if (wrote) asm volatile("s_wait_storecnt 0" ::: "memory");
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

template <class F, int W = kVerifyWaves>
__device__ __forceinline__ void verify_qk(const DecodeArgs& a, const QkParams& qk) {
    __shared__ u32x4 sK[1024];
    const int kvh = blockIdx.y, wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int2 g = a.groups[blockIdx.z];
    const RowMeta first = a.meta[g.x];
    const int glo = row_lo(first.pos, a.window);
    const int plast = a.meta[g.x + g.y - 1].pos;
    const int S = super_keys_for(a.window, plast);
    const int sc = glo / S + blockIdx.x;
    if (sc * S > plast) return;
    const bool live = wave < g.y;
    const int row = g.x + min(wave, g.y - 1);
    const int P = a.meta[row].pos;
    const unsigned* table = a.tables + static_cast<long long>(first.seq) * a.table_ld;
    float c0 = 0.f, s0 = 0.f, c1 = 0.f, s1 = 0.f;
    if (qk.inv) rope_cs(qk.inv, P, lane, c0, s0, c1, s1);
    // When max_chunks > 1, verify_max_qk already wrote every row's K and V into the pools.
    const bool wrote = (a.max_chunks == 1) && live && (P / S == sc);
    if (wrote) write_kv_fused<true>(a, qk, row, kvh, P, table, c0, s0, c1, s1);
    bf16x8 qf[8];
    load_q_qk(a.q, a.q_ld, qk, row, kvh, c0, s0, c1, s1, qf);
    if (a.max_chunks == 1 && first.pos / S <= sc) {
        if (wrote) {
            asm volatile("s_wait_storecnt 0" ::: "memory");
            __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup");
        }
        __syncthreads();
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
    }
    const int lo = row_lo(P, a.window), Ck = chunk_keys(P, a.window), tl = last_tile<F>(P);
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
