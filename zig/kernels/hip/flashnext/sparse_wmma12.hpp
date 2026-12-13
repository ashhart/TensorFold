#pragma once

// gfx12 WMMA FlashAttention for Flash Next QSA prefill (D=256, GQA up to 8 per tile), with optional fused attn_gate: 1. Dense causal rows (sparse[r] == 0): BQ=16 x 8 Q-heads share 32-key sK/sV tiles in 32 KiB LDS (1.5 WGs/CU), zero spills, zero loadcnt FIFO stall (V prefetched after Q*K^T over softmax+rescale; K[step+1] over P*V). 2. Sparse gathered rows (per-row fallback, sparse[r] != 0): 1 row x 8 Q-heads per WG, 4 waves split K with zero sK LDS, Q permanent in 64 VGPRs, 12.5 KiB LDS (2.5 WGs/CU = 10 waves/CU), in-WG LDS merge.

#include "rope_qsa.hpp"

namespace {

#if TF_DEVICE_WMMA_GFX12

// Dense causal prefill over flat KV cache [kv_heads, cap, 256], pre-packed 16-bit Q [rows, heads, 256]. When qg != nullptr, writes gated 16-bit output (or pre-rotated EXL3 FP16 when suh != nullptr); else FP32. Grid: (ceil(rows / 16), kv_heads, ceil(gqa / 8)), Block: 256 threads.
template <int kKind, bool kDualP>
__device__ void qsa_dense_wmma12_d256(const uint16_t* __restrict__ q, const void* __restrict__ k,
                                      const void* __restrict__ v, const int* __restrict__ count,
                                      const int* __restrict__ sparse, const void* __restrict__ qg,
                                      const void* __restrict__ suh, void* __restrict__ out, int rows, int heads,
                                      int kv_heads, long long cap, float scale) {
    using T = QsaWmmaTraits<kKind>;
    using frag_t = typename T::frag_t;
    constexpr int D = 256, BQ = 16, BK = 32;

    const int qb = static_cast<int>(gridDim.x) - 1 - static_cast<int>(blockIdx.x);
    const int kv_head = static_cast<int>(blockIdx.y);
    const int hg0 = static_cast<int>(blockIdx.z) * 8;
    const int q0 = qb * BQ;
    if (q0 >= rows) return;

    const int gqa = heads / kv_heads;
    const int tid = static_cast<int>(threadIdx.x);
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int lane = tid & 31, l_id = lane & 15, l_hi = lane >> 4;
    const int my_q = q0 + l_id, h_in_g = hg0 + wave;
    const bool h_live = h_in_g < gqa;
    const int head = kv_head * gqa + (h_live ? h_in_g : 0);

    __shared__ __attribute__((aligned(16))) tf_qsa_u32x4 sK[1024];  // 16 KiB
    __shared__ __attribute__((aligned(16))) tf_qsa_u32x4 sV[1024];  // 16 KiB

    int* s_vis = reinterpret_cast<int*>(sK);
    if (tid < BQ) {
        const int r = q0 + tid;
        s_vis[tid] = (r < rows && (sparse == nullptr || sparse[r] == 0)) ? count[r] : 0;
    }
    qsa_lds_sync();
    if (tid == 0) {
        int mx = 0, mn = 0x7fffffff;
        for (int i = 0; i < BQ; ++i) {
            if (s_vis[i] > mx) mx = s_vis[i];
            if (s_vis[i] > 0 && s_vis[i] < mn) mn = s_vis[i];
        }
        s_vis[BQ] = mx;
        s_vis[BQ + 1] = mx > 0 ? mn : 0;
    }
    qsa_lds_sync();
    const int max_vis = s_vis[BQ], min_vis = s_vis[BQ + 1], my_vis = s_vis[l_id];
    const bool q_live = (my_q < rows) && (sparse == nullptr || sparse[my_q] == 0) && h_live;
    qsa_lds_sync();

    if (max_vis <= 0) {
        if (q_live) {
            tf_qsa_f32x8 Z[16];
#pragma unroll
            for (int dt = 0; dt < 16; ++dt) Z[dt] = tf_qsa_f32x8{};
            qsa_store_row<kKind>(Z, 0.0f, qg, suh, out, my_q, head, heads, l_hi);
        }
        return;
    }

    const tf_qsa_u32x4* qrow =
        reinterpret_cast<const tf_qsa_u32x4*>(q + (static_cast<long long>(q_live ? my_q : 0) * heads + head) * D);
    const uint16_t* kbase = static_cast<const uint16_t*>(k) + static_cast<long long>(kv_head) * cap * D;
    const uint16_t* vbase = static_cast<const uint16_t*>(v) + static_cast<long long>(kv_head) * cap * D;

    tf_qsa_f32x8 O_acc[16];
#pragma unroll
    for (int dt = 0; dt < 16; ++dt) O_acc[dt] = tf_qsa_f32x8{};
    float m_run = -INFINITY, l_run = 0.0f;
    const float scale_log2e = scale * 1.4426950408889634f;
    const int t_k = tid >> 5, t_d = tid & 31, kg_st = t_k >> 1, half_st = t_k & 1;

    auto load_kv = [&](const uint16_t* base, int k0, int rem, bool full, tf_qsa_u32x4 dst[4]) {
        const uint16_t* row0 = base + static_cast<long long>(k0) * D;
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int kk = 4 * t_k + r;
            dst[r] = (full || kk < rem) ? *qsa_gl<tf_qsa_u32x4>(row0 + static_cast<long long>(kk) * D + 8 * t_d)
                                        : tf_qsa_u32x4{0, 0, 0, 0};
        }
    };

    tf_qsa_u32x4 kv_buf[4];
    load_kv(kbase, 0, max_vis, BK <= min_vis, kv_buf);

    for (int k0 = 0; k0 < max_vis; k0 += BK) {
        const bool full = (k0 + BK <= min_vis);
        const bool more = (k0 + BK < max_vis);
        const int rem = max_vis - k0;
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int kk = 4 * t_k + r;
            sK[kk * 32 + (t_d ^ (kk & 7))] = kv_buf[r];
        }
        qsa_lds_sync();

        tf_qsa_f32x8 S[2] = {tf_qsa_f32x8{}, tf_qsa_f32x8{}};
#pragma unroll 4
        for (int c = 0; c < 16; ++c) {
            const int d_chunk = 2 * c + l_hi;
            const frag_t qf = __builtin_bit_cast(frag_t, qsa_gl<tf_qsa_u32x4>(qrow)[d_chunk]);
            const frag_t kf0 = __builtin_bit_cast(frag_t, sK[l_id * 32 + (d_chunk ^ (l_id & 7))]);
            const frag_t kf1 = __builtin_bit_cast(frag_t, sK[(16 + l_id) * 32 + (d_chunk ^ (l_id & 7))]);
            S[0] = T::mma(kf0, qf, S[0]);
            S[1] = T::mma(kf1, qf, S[1]);
        }
        // Issue V loads after Q*K^T (zero loadcnt FIFO stall on qrow!) and overlap V with softmax + O rescale.
        load_kv(vbase, k0, rem, full, kv_buf);

        float tile_max = -INFINITY;
#pragma unroll
        for (int kt = 0; kt < 2; ++kt) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int key = k0 + 16 * kt + 8 * l_hi + e;
                const float val = (full || (q_live && key < my_vis)) ? (S[kt][e] * scale_log2e) : -INFINITY;
                S[kt][e] = val;
                tile_max = fmaxf(tile_max, val);
            }
        }
        tile_max = fmaxf(tile_max, __shfl_xor(tile_max, 16, 32));
        const float next_m = fmaxf(m_run, tile_max);
        const float alpha = (next_m == -INFINITY) ? 1.0f : exp2f(m_run - next_m);

        frag_t p_hi[2], p_lo[2];
        float sum = 0.0f;
#pragma unroll
        for (int kt = 0; kt < 2; ++kt) {
            float pv[8];
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float p = (next_m == -INFINITY) ? 0.0f : exp2f(S[kt][e] - next_m);
                pv[e] = p;
                sum += p;
            }
            if constexpr (kDualP) T::split2(pv, p_hi[kt], p_lo[kt]);
            else p_hi[kt] = T::pack8(pv);
        }
        sum += __shfl_xor(sum, 16, 32);
        l_run = alpha * l_run + sum;
        m_run = next_m;

        if (__any(alpha != 1.0f)) {
#pragma unroll
            for (int dt = 0; dt < 16; ++dt)
#pragma unroll
                for (int e = 0; e < 8; ++e) O_acc[dt][e] *= alpha;
        }
        qsa_store_v_transposed(kv_buf, sV, t_d, kg_st, half_st);
        qsa_lds_sync();
        if (more) load_kv(kbase, k0 + BK, max_vis - (k0 + BK), k0 + 2 * BK <= min_vis, kv_buf);

        auto load_sv = [&](int dt, int kt) __attribute__((always_inline)) {
            const int d = 16 * dt + l_id;
            const int swz = (2 * kt + l_hi) ^ ((d >> 1) & 3) ^ ((d >> 3) & 3);
            return __builtin_bit_cast(frag_t, sV[d * 4 + swz]);
        };
        frag_t vf = load_sv(0, 0);
#pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            const frag_t nxt = (dt < 15) ? load_sv(dt + 1, 0) : load_sv(0, 1);
            if constexpr (kDualP) O_acc[dt] = T::mma(vf, p_lo[0], O_acc[dt]);
            O_acc[dt] = T::mma(vf, p_hi[0], O_acc[dt]);
            vf = nxt;
        }
#pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            const frag_t nxt = (dt < 15) ? load_sv(dt + 1, 1) : vf;
            if constexpr (kDualP) O_acc[dt] = T::mma(vf, p_lo[1], O_acc[dt]);
            O_acc[dt] = T::mma(vf, p_hi[1], O_acc[dt]);
            vf = nxt;
        }
    }

    if (q_live) {
        const float inv_l = l_run > 0.0f ? (1.0f / l_run) : 0.0f;
        qsa_store_row<kKind>(O_acc, inv_l, qg, suh, out, my_q, head, heads, l_hi);
    }
}

// Sparse gathered prefill over flat KV cache [kv_heads, cap, 256], row-major Q/O [rows, heads, 256]. Accepts FP32 Q (q_is_16 == 0) or pre-packed 16-bit Q (q_is_16 != 0); optional fused gate (qg) + EXL3 rot_in (suh). Grid: (rows, kv_heads, ceil(gqa / 8)), Block: 128 threads (4 waves split K, merged in LDS).
template <int kKind, bool kDualP>
__device__ void qsa_sparse_wmma12_d256(const void* __restrict__ q, const void* __restrict__ k,
                                       const void* __restrict__ v, const int* __restrict__ ids, long long id_stride,
                                       const int* __restrict__ count, const int* __restrict__ sparse,
                                       const void* __restrict__ qg, const void* __restrict__ suh,
                                       void* __restrict__ out, int rows, int heads, int kv_heads, long long cap,
                                       float scale, int skip_dense, int q_is_16) {
    using T = QsaWmmaTraits<kKind>;
    using frag_t = typename T::frag_t;
    constexpr int D = 256, kWaves = 4, kG = 8;

    const int r = static_cast<int>(blockIdx.x);
    const int kv_head = static_cast<int>(blockIdx.y);
    const int hg0 = static_cast<int>(blockIdx.z) * kG;
    if (r >= rows) return;

    const bool listed = ids != nullptr && sparse != nullptr && sparse[r] != 0;
    if (skip_dense && !listed) return;

    const int gqa = heads / kv_heads;
    const int g_live = min(kG, gqa - hg0);
    const int n = count[r];
    const int tid = static_cast<int>(threadIdx.x), lane = tid & 31;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int l_id = lane & 15, l_hi = lane >> 4;

    if (n <= 0) {
        for (int i = tid; i < g_live * D; i += kWaves * 32) {
            const int h = i / D, d = i % D;
            const long long idx = (static_cast<long long>(r) * heads + kv_head * gqa + hg0 + h) * D + d;
            if (qg != nullptr) store(out, kKind, idx, 0.f);
            else static_cast<float*>(out)[idx] = 0.f;
        }
        return;
    }

    __shared__ __attribute__((aligned(16))) union {
        uint16_t vt[kWaves][64][24];
        float o[kWaves][kG][64];
    } smem;
    __shared__ float s_m[kWaves][kG];
    __shared__ float s_l[kWaves][kG];

    frag_t q_reg[16];
    const bool q_ok = l_id < g_live;
    const long long q_base = (static_cast<long long>(r) * heads + kv_head * gqa + hg0 + (q_ok ? l_id : 0)) * D + 8 * l_hi;
    if (q_is_16) {
        const uint16_t* q16 = static_cast<const uint16_t*>(q) + q_base;
#pragma unroll
        for (int ks = 0; ks < 16; ++ks)
            q_reg[ks] = __builtin_bit_cast(frag_t, q_ok ? *qsa_gl<tf_qsa_u32x4>(q16 + 16 * ks) : tf_qsa_u32x4{0, 0, 0, 0});
    } else {
        const float* qrow = static_cast<const float*>(q) + q_base;
#pragma unroll
        for (int ks = 0; ks < 16; ++ks) {
            float qv[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            if (q_ok) {
                const float4 qa = *qsa_gl<float4>(qrow + 16 * ks), qb = *qsa_gl<float4>(qrow + 16 * ks + 4);
                qv[0] = qa.x; qv[1] = qa.y; qv[2] = qa.z; qv[3] = qa.w;
                qv[4] = qb.x; qv[5] = qb.y; qv[6] = qb.z; qv[7] = qb.w;
            }
            q_reg[ks] = T::pack8(qv);
        }
    }

    const int total_tiles = (n + 15) >> 4;
    const int t_lo = (total_tiles * wave) / kWaves;
    const int t_hi = (total_tiles * (wave + 1)) / kWaves;
    const uint16_t* khead = static_cast<const uint16_t*>(k) + static_cast<long long>(kv_head) * cap * D;
    const uint16_t* vhead = static_cast<const uint16_t*>(v) + static_cast<long long>(kv_head) * cap * D;
    const int* row_ids = listed ? (ids + static_cast<long long>(r) * id_stride) : nullptr;
    const float scale_log2e = scale * 1.4426950408889634f;

    tf_qsa_f32x8 O_acc[16];
#pragma unroll
    for (int dt = 0; dt < 16; ++dt) O_acc[dt] = tf_qsa_f32x8{};
    float m_run = -INFINITY, l_run = 0.0f;
    uint16_t (*my_vt)[24] = smem.vt[wave];

    for (int tile = t_lo; tile < t_hi; ++tile) {
        const int k_base = tile * 16, k_pos = k_base + l_id;
        const bool k_live = k_pos < n;
        const long long tok = k_live ? static_cast<long long>(listed ? qsa_gl<int>(row_ids)[k_pos] : k_pos) : 0;
        const tf_qsa_u32x4* kptr = reinterpret_cast<const tf_qsa_u32x4*>(khead + tok * D);
        const tf_qsa_u32x4* vptr = reinterpret_cast<const tf_qsa_u32x4*>(vhead + tok * D);

        tf_qsa_f32x8 S = tf_qsa_f32x8{};
        tf_qsa_u32x4 k_cur = k_live ? qsa_gl<tf_qsa_u32x4>(kptr)[l_hi] : tf_qsa_u32x4{0, 0, 0, 0};
#pragma unroll
        for (int ks = 0; ks < 16; ++ks) {
            tf_qsa_u32x4 k_nxt =
                (ks < 15 && k_live) ? qsa_gl<tf_qsa_u32x4>(kptr)[2 * (ks + 1) + l_hi] : tf_qsa_u32x4{0, 0, 0, 0};
            S = T::mma(__builtin_bit_cast(frag_t, k_cur), q_reg[ks], S);
            k_cur = k_nxt;
        }

        tf_qsa_u32x4 v_buf[4];
#pragma unroll
        for (int j = 0; j < 4; ++j)
            v_buf[j] = k_live ? qsa_gl<tf_qsa_u32x4>(vptr)[2 * j + l_hi] : tf_qsa_u32x4{0, 0, 0, 0};

        float tmax = -INFINITY;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int kp = k_base + 8 * l_hi + e;
            const float val = (q_ok && kp < n) ? (S[e] * scale_log2e) : -INFINITY;
            S[e] = val;
            tmax = fmaxf(tmax, val);
        }
        tmax = fmaxf(tmax, __shfl_xor(tmax, 16, 32));
        const float next_m = fmaxf(m_run, tmax);
        const float alpha = (next_m == -INFINITY) ? 1.0f : exp2f(m_run - next_m);

        float pv[8], psum = 0.0f;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const float p = (next_m == -INFINITY) ? 0.0f : exp2f(S[e] - next_m);
            pv[e] = p;
            psum += p;
        }
        psum += __shfl_xor(psum, 16, 32);
        l_run = alpha * l_run + psum;
        m_run = next_m;

        frag_t p_hi, p_lo;
        if constexpr (kDualP) T::split2(pv, p_hi, p_lo);
        else p_hi = T::pack8(pv);

        if (__any(alpha != 1.0f)) {
#pragma unroll
            for (int dt = 0; dt < 16; ++dt)
#pragma unroll
                for (int e = 0; e < 8; ++e) O_acc[dt][e] *= alpha;
        }

#pragma unroll
        for (int cg = 0; cg < 4; ++cg) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int d0 = 16 * j + 8 * l_hi;
                const tf_qsa_u32x4 vr = v_buf[j];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    my_vt[d0 + 2 * i][l_id] = static_cast<uint16_t>(vr[i] & 0xFFFFu);
                    my_vt[d0 + 2 * i + 1][l_id] = static_cast<uint16_t>(vr[i] >> 16);
                }
            }
            qsa_wave_sync();
            if (cg < 3) {
                const int base_w = 8 * (cg + 1);
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    v_buf[j] = k_live ? qsa_gl<tf_qsa_u32x4>(vptr)[base_w + 2 * j + l_hi] : tf_qsa_u32x4{0, 0, 0, 0};
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const frag_t vf =
                    __builtin_bit_cast(frag_t, *reinterpret_cast<const tf_qsa_u32x4*>(&my_vt[16 * j + l_id][8 * l_hi]));
                if constexpr (kDualP) O_acc[4 * cg + j] = T::mma(vf, p_lo, O_acc[4 * cg + j]);
                O_acc[4 * cg + j] = T::mma(vf, p_hi, O_acc[4 * cg + j]);
            }
            qsa_wave_sync();
        }
    }

    if (q_ok && l_hi == 0) { s_m[wave][l_id] = m_run; s_l[wave][l_id] = l_run; }
    qsa_lds_sync();

    for (int cg = 0; cg < 4; ++cg) {
        if (q_ok) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float* dst = &smem.o[wave][l_id][16 * j + 8 * l_hi];
                *reinterpret_cast<float4*>(dst) =
                    float4{O_acc[4 * cg + j][0], O_acc[4 * cg + j][1], O_acc[4 * cg + j][2], O_acc[4 * cg + j][3]};
                *reinterpret_cast<float4*>(dst + 4) =
                    float4{O_acc[4 * cg + j][4], O_acc[4 * cg + j][5], O_acc[4 * cg + j][6], O_acc[4 * cg + j][7]};
            }
        }
        qsa_lds_sync();
        for (int i = tid; i < g_live * 64; i += kWaves * 32) {
            const int h = i >> 6, d = i & 63;
            float m_tot = -INFINITY;
#pragma unroll
            for (int w = 0; w < kWaves; ++w) m_tot = fmaxf(m_tot, s_m[w][h]);
            float o_sum = 0.0f, l_sum = 0.0f;
#pragma unroll
            for (int w = 0; w < kWaves; ++w) {
                const float mw = s_m[w][h];
                const float sc = (mw == -INFINITY) ? 0.0f : exp2f(mw - m_tot);
                o_sum = fmaf(smem.o[w][h][d], sc, o_sum);
                l_sum = fmaf(s_l[w][h], sc, l_sum);
            }
            const float res = l_sum > 0.0f ? (o_sum / l_sum) : 0.0f;
            const int h_abs = kv_head * gqa + hg0 + h;
            const long long oidx = (static_cast<long long>(r) * heads + h_abs) * D + 64 * cg + d;
            if (qg != nullptr) {
                const float g = load(qg, kKind, ((static_cast<long long>(r) * heads + h_abs) * 2 + 1) * D + 64 * cg + d);
                store(out, kKind, oidx, res * sigmoid(g));
            } else {
                static_cast<float*>(out)[oidx] = res;
            }
        }
        if (cg < 3) qsa_lds_sync();
    }
    if (qg != nullptr && suh != nullptr) {
        constexpr float kHadScale = 0.08838834764831845f;
        qsa_lds_sync();
        const uint16_t* suh16 = static_cast<const uint16_t*>(suh);
        uint16_t* out16 = static_cast<uint16_t*>(out);
        for (int pair = wave; pair < g_live * 2; pair += kWaves) {
            const int h_abs = kv_head * gqa + hg0 + (pair >> 1);
            const int blk = pair & 1;
            const long long k_off = static_cast<long long>(h_abs) * D + blk * 128 + 4 * lane;
            const long long o_off = (static_cast<long long>(r) * heads + h_abs) * D + blk * 128 + 4 * lane;
            float fv[4];
#pragma unroll
            for (int j = 0; j < 4; ++j)
                fv[j] = T::unpack(out16[o_off + j]) * __half2float(__ushort_as_half(suh16[k_off + j]));
            qsa_fwht128_wave(fv, lane);
#pragma unroll
            for (int j = 0; j < 4; ++j)
                out16[o_off + j] = static_cast<uint16_t>(__half_as_ushort(__float2half_rn(fv[j] * kHadScale)));
        }
    }
}

#endif  // TF_DEVICE_WMMA_GFX12

extern "C" __global__ void __launch_bounds__(256, 2)
tf_fn_dense_attn_wmma12_bf16(const uint16_t* __restrict__ q, const void* __restrict__ k, const void* __restrict__ v,
                             const int* __restrict__ count, const int* __restrict__ sparse, const void* __restrict__ qg,
                             const void* __restrict__ suh, void* __restrict__ out, int rows, int heads, int kv_heads,
                             long long cap, float scale) {
#if TF_DEVICE_WMMA_GFX12
    qsa_dense_wmma12_d256<2, false>(q, k, v, count, sparse, qg, suh, out, rows, heads, kv_heads, cap, scale);
#else
    (void)q; (void)k; (void)v; (void)count; (void)sparse; (void)qg; (void)suh; (void)out;
    (void)rows; (void)heads; (void)kv_heads; (void)cap; (void)scale;
    __builtin_trap();
#endif
}

extern "C" __global__ void __launch_bounds__(256, 2)
tf_fn_dense_attn_wmma12_f16(const uint16_t* __restrict__ q, const void* __restrict__ k, const void* __restrict__ v,
                            const int* __restrict__ count, const int* __restrict__ sparse, const void* __restrict__ qg,
                            const void* __restrict__ suh, void* __restrict__ out, int rows, int heads, int kv_heads,
                            long long cap, float scale) {
#if TF_DEVICE_WMMA_GFX12
    qsa_dense_wmma12_d256<1, false>(q, k, v, count, sparse, qg, suh, out, rows, heads, kv_heads, cap, scale);
#else
    (void)q; (void)k; (void)v; (void)count; (void)sparse; (void)qg; (void)suh; (void)out;
    (void)rows; (void)heads; (void)kv_heads; (void)cap; (void)scale;
    __builtin_trap();
#endif
}

extern "C" __global__ void __launch_bounds__(128)
tf_fn_sparse_attn_wmma12_bf16(const void* __restrict__ q, const void* __restrict__ k, const void* __restrict__ v,
                              const int* __restrict__ ids, long long id_stride, const int* __restrict__ count,
                              const int* __restrict__ sparse, const void* __restrict__ qg,
                              const void* __restrict__ suh, void* __restrict__ out, int rows, int heads, int kv_heads,
                              long long cap, float scale, int skip_dense, int q_is_16) {
#if TF_DEVICE_WMMA_GFX12
    qsa_sparse_wmma12_d256<2, false>(q, k, v, ids, id_stride, count, sparse, qg, suh, out, rows, heads, kv_heads, cap,
                                     scale, skip_dense, q_is_16);
#else
    (void)q; (void)k; (void)v; (void)ids; (void)id_stride; (void)count; (void)sparse; (void)qg; (void)suh; (void)out;
    (void)rows; (void)heads; (void)kv_heads; (void)cap; (void)scale; (void)skip_dense; (void)q_is_16;
    __builtin_trap();
#endif
}

extern "C" __global__ void __launch_bounds__(128)
tf_fn_sparse_attn_wmma12_f16(const void* __restrict__ q, const void* __restrict__ k, const void* __restrict__ v,
                             const int* __restrict__ ids, long long id_stride, const int* __restrict__ count,
                             const int* __restrict__ sparse, const void* __restrict__ qg,
                             const void* __restrict__ suh, void* __restrict__ out, int rows, int heads, int kv_heads,
                             long long cap, float scale, int skip_dense, int q_is_16) {
#if TF_DEVICE_WMMA_GFX12
    qsa_sparse_wmma12_d256<1, false>(q, k, v, ids, id_stride, count, sparse, qg, suh, out, rows, heads, kv_heads, cap,
                                     scale, skip_dense, q_is_16);
#else
    (void)q; (void)k; (void)v; (void)ids; (void)id_stride; (void)count; (void)sparse; (void)qg; (void)suh; (void)out;
    (void)rows; (void)heads; (void)kv_heads; (void)cap; (void)scale; (void)skip_dense; (void)q_is_16;
    __builtin_trap();
#endif
}

extern "C" __global__ void __launch_bounds__(128)
tf_fn_sparse_attn_wmma12_dual_bf16(const void* __restrict__ q, const void* __restrict__ k, const void* __restrict__ v,
                                   const int* __restrict__ ids, long long id_stride, const int* __restrict__ count,
                                   const int* __restrict__ sparse, const void* __restrict__ qg,
                                   const void* __restrict__ suh, void* __restrict__ out, int rows, int heads,
                                   int kv_heads, long long cap, float scale, int skip_dense, int q_is_16) {
#if TF_DEVICE_WMMA_GFX12
    qsa_sparse_wmma12_d256<2, true>(q, k, v, ids, id_stride, count, sparse, qg, suh, out, rows, heads, kv_heads, cap,
                                    scale, skip_dense, q_is_16);
#else
    (void)q; (void)k; (void)v; (void)ids; (void)id_stride; (void)count; (void)sparse; (void)qg; (void)suh; (void)out;
    (void)rows; (void)heads; (void)kv_heads; (void)cap; (void)scale; (void)skip_dense; (void)q_is_16;
    __builtin_trap();
#endif
}

}  // namespace
