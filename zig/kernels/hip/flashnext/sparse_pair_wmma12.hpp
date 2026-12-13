#pragma once

// Zero-LDS, zero-barrier gfx12 WMMA paired-row (BQ=2) sparse QSA prefill kernel (D=256, GQA up to 8 per tile). Each wave32 owns a phase-aligned pair of rows x 8 Q-heads (= 16 Q vectors, 100% full 16x16x16 WMMA), merges their ascending 4-token block lists inline in SALU (no build_union8, no union arena buffers, no overflow fallback), uses branchless 2-ahead K/V prefetch and hardware global_load_tr_b128 V transpose (0 B LDS, 0 spills, 6 w/SIMD).

#include "rope_qsa.hpp"

namespace {

#if TF_DEVICE_WMMA_GFX12

typedef short tf_qsa_i16x8 __attribute__((ext_vector_type(8)));

template <int kKind>
__device__ __forceinline__ typename QsaWmmaTraits<kKind>::frag_t qsa_load_tr16(const uint16_t* p) {
    auto* gp = (__attribute__((address_space(1))) tf_qsa_i16x8*)(uintptr_t)p;
    return __builtin_bit_cast(typename QsaWmmaTraits<kKind>::frag_t,
                              __builtin_amdgcn_global_load_tr_b128_v8i16(gp));
}

// Paired-row sparse QSA prefill (D=256, ratio=4 ascending block lists + optional 0..3 open-tail tokens). With q_norm == nullptr, q16 holds rotated [rows, heads, 256] Q; otherwise q16 holds raw interleaved [rows, heads, 2, 256] (q, gate) rows and the Q RMS-norm + RoPE at qpos[row] runs in registers, bit-exact with tf_fn_qk_rope_q16. Grid: (ceil((rows + (row_phase & 1)) / 8), kv_heads, ceil(gqa / 8)), Block: 128 threads (4 waves = 8 rows/WG).
template <int kKind, int kPre>
__device__ void qsa_sparse_pair_wmma12_d256(const uint16_t* __restrict__ q16, const void* __restrict__ k,
                                            const void* __restrict__ v, const int* __restrict__ ids,
                                            long long id_stride, const int* __restrict__ count,
                                            const int* __restrict__ sparse, const void* __restrict__ qg,
                                            const void* __restrict__ suh, void* __restrict__ out, int rows, int heads,
                                            int kv_heads, long long cap, float scale, int top, int row_phase,
                                            int compact, const float* __restrict__ q_norm, float eps, float theta,
                                            const int* __restrict__ qpos) {
    using T = QsaWmmaTraits<kKind>;
    using frag_t = typename T::frag_t;
    constexpr int D = 256;

    const int tid = static_cast<int>(threadIdx.x);
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int lane = tid & 31, l_id = lane & 15, l_hi = lane >> 4;
    const int tile = __builtin_amdgcn_readfirstlane(static_cast<int>(blockIdx.x) * 4 + wave);
    const int kv_head = __builtin_amdgcn_readfirstlane(static_cast<int>(blockIdx.y));
    const int hg0 = __builtin_amdgcn_readfirstlane(static_cast<int>(blockIdx.z) * 8);
    const int r0 = tile * 2 - (row_phase & 1);
    const int r1 = r0 + 1;

    const bool live0 = (r0 >= 0 && r0 < rows && (sparse == nullptr || __builtin_amdgcn_readfirstlane(sparse[r0]) != 0));
    const bool live1 = (r1 >= 0 && r1 < rows && (sparse == nullptr || __builtin_amdgcn_readfirstlane(sparse[r1]) != 0));
    if (!live0 && !live1) return;

    const int gqa = heads / kv_heads;
    const int ri_in_tile = l_id >> 3;
    const int h_in_g = hg0 + (l_id & 7);
    const bool row_live = (ri_in_tile == 0) ? live0 : live1;
    const bool q_live = row_live && (h_in_g < gqa);
    const int my_q = q_live ? (r0 + ri_in_tile) : 0;
    const int head = kv_head * gqa + (h_in_g < gqa ? h_in_g : 0);

    frag_t q_reg[16];
    if (q_norm != nullptr) {
        qsa_rope_q_frags<kKind>(q16 + (static_cast<long long>(my_q) * heads + head) * 2 * D, q_norm, eps, theta,
                                qpos[my_q], l_id, l_hi, q_reg);
    } else {
        const tf_qsa_u32x4* qrow =
            reinterpret_cast<const tf_qsa_u32x4*>(q16 + (static_cast<long long>(my_q) * heads + head) * D);
#pragma unroll
        for (int ks = 0; ks < 16; ++ks)
            q_reg[ks] = __builtin_bit_cast(frag_t, qsa_gl<tf_qsa_u32x4>(qrow)[2 * ks + l_hi]);
    }

    const uint16_t* khead = static_cast<const uint16_t*>(k) + static_cast<long long>(kv_head) * cap * D;
    const uint16_t* vhead = static_cast<const uint16_t*>(v) + static_cast<long long>(kv_head) * cap * D;
    const int* ids0 = live0 ? (ids + static_cast<long long>(r0) * id_stride) : nullptr;
    const int* ids1 = live1 ? (ids + static_cast<long long>(r1) * id_stride) : nullptr;

    const int c0 = live0 ? __builtin_amdgcn_readfirstlane(count[r0]) : 0;
    const int c1 = live1 ? __builtin_amdgcn_readfirstlane(count[r1]) : 0;
    const int nb0 = min(top, c0 >> 2);
    const int nb1 = min(top, c1 >> 2);
    const int tl0 = c0 - nb0 * 4;
    const int tl1 = c1 - nb1 * 4;

    tf_qsa_f32x8 O_acc[16];
#pragma unroll
    for (int dt = 0; dt < 16; ++dt) O_acc[dt] = tf_qsa_f32x8{};
    float m_run = -INFINITY, l_run = 0.0f;
    const float scale_log2e = scale * 1.4426950408889634f;
    const uint32_t rbit = 1u << ri_in_tile;
    const int tr_tok_idx = 8 * l_hi + (l_id & 7);
    const int tr_d_sub = (l_id & 8);
    const int k_blk_lane = l_id >> 2;
    const int v_blk_lane = tr_tok_idx >> 2;

    const uint16_t* ids0_u16 = reinterpret_cast<const uint16_t*>(ids0);
    const uint16_t* ids1_u16 = reinterpret_cast<const uint16_t*>(ids1);
    auto read_blk = [&](const int* p, const uint16_t* p16, int idx) __attribute__((always_inline)) {
        if (compact == 2) return __builtin_amdgcn_readfirstlane(static_cast<int>(p16[idx]));
        return compact != 0 ? __builtin_amdgcn_readfirstlane(p[idx])
                            : __builtin_amdgcn_readfirstlane(p[4 * idx] >> 2);
    };

    // Inline 2-way merge of the two rows' sorted 4-token block lists (wave-uniform in SALU).
    int i0 = 0, i1 = 0;
    int b0 = (i0 < nb0) ? read_blk(ids0, ids0_u16, 0) : 0x7fffffff;
    int b1 = (i1 < nb1) ? read_blk(ids1, ids1_u16, 0) : 0x7fffffff;

    auto next_batch = [&](int blk[4], uint32_t& m4) __attribute__((always_inline)) {
        blk[0] = blk[1] = blk[2] = blk[3] = -1;
        m4 = 0u;
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            if (i0 >= nb0 && i1 >= nb1) break;
            const int take0 = (b0 <= b1) ? 1 : 0;
            const int take1 = (b1 <= b0) ? 1 : 0;
            blk[s] = take0 ? b0 : b1;
            m4 |= static_cast<uint32_t>(take0 | (take1 << 1)) << (8 * s);
            if (take0) {
                ++i0;
                b0 = (i0 < nb0) ? read_blk(ids0, ids0_u16, i0) : 0x7fffffff;
            }
            if (take1) {
                ++i1;
                b1 = (i1 < nb1) ? read_blk(ids1, ids1_u16, i1) : 0x7fffffff;
            }
        }
    };

    if (i0 < nb0 || i1 < nb1) {
        int cur_blk[4];
        uint32_t cur_m4 = 0u;
        next_batch(cur_blk, cur_m4);
        while (true) {
            const int kb = (k_blk_lane == 0) ? cur_blk[0]
                         : (k_blk_lane == 1) ? cur_blk[1]
                         : (k_blk_lane == 2) ? cur_blk[2] : cur_blk[3];
            const tf_qsa_u32x4* kptr = reinterpret_cast<const tf_qsa_u32x4*>(
                khead + (kb >= 0 ? (static_cast<long long>(kb) * 4 + (l_id & 3)) : 0LL) * D);

            // Branchless kPre-ahead K prefetch with explicit sched_barrier to prevent load/WMMA serialization.
            tf_qsa_f32x8 S = tf_qsa_f32x8{};
            tf_qsa_u32x4 k_pre[kPre];
#pragma unroll
            for (int p = 0; p < kPre; ++p) k_pre[p] = qsa_gl<tf_qsa_u32x4>(kptr)[2 * p + l_hi];
            __builtin_amdgcn_sched_barrier(0);
#pragma unroll
            for (int ks = 0; ks < 16; ++ks) {
                const frag_t kf = __builtin_bit_cast(frag_t, k_pre[ks % kPre]);
                if (ks + kPre < 16) k_pre[ks % kPre] = qsa_gl<tf_qsa_u32x4>(kptr)[2 * (ks + kPre) + l_hi];
                S = T::mma(kf, q_reg[ks], S);
                __builtin_amdgcn_sched_barrier(0);
            }

            // Issue initial V transpose loads before softmax to overlap DRAM/L2 latency with exp2 + rescale.
            const int vb = (v_blk_lane == 0) ? cur_blk[0]
                         : (v_blk_lane == 1) ? cur_blk[1]
                         : (v_blk_lane == 2) ? cur_blk[2] : cur_blk[3];
            const uint16_t* vptr =
                vhead + (vb >= 0 ? (static_cast<long long>(vb) * 4 + (tr_tok_idx & 3)) : 0LL) * D + tr_d_sub;
            frag_t v_pre[kPre];
#pragma unroll
            for (int p = 0; p < kPre; ++p) v_pre[p] = qsa_load_tr16<kKind>(vptr + 16 * p);
            __builtin_amdgcn_sched_barrier(0);

            const uint32_t m_lo = cur_m4 >> (16 * l_hi);
            const uint32_t vis8 = ((m_lo & rbit) ? 0x0fu : 0u) | (((m_lo >> 8) & rbit) ? 0xf0u : 0u);
            float tmax = -INFINITY;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float val = (q_live && (((vis8 >> e) & 1u) != 0u)) ? (S[e] * scale_log2e) : -INFINITY;
                S[e] = val;
                tmax = fmaxf(tmax, val);
            }
            tmax = fmaxf(tmax, __shfl_xor(tmax, 16, 32));
            const float nm = fmaxf(m_run, tmax);
            const float alpha = (nm == -INFINITY) ? 1.0f : exp2f(m_run - nm);
            float pv[8], sum = 0.0f;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float p = (nm == -INFINITY) ? 0.0f : exp2f(S[e] - nm);
                pv[e] = p;
                sum += p;
            }
            const frag_t pf = T::pack8(pv);
            sum += __shfl_xor(sum, 16, 32);
            l_run = alpha * l_run + sum;
            m_run = nm;
            if (__any(alpha != 1.0f)) {
#pragma unroll
                for (int dt = 0; dt < 16; ++dt)
#pragma unroll
                    for (int e = 0; e < 8; ++e) O_acc[dt][e] *= alpha;
            }

            const bool has_more = (i0 < nb0 || i1 < nb1);
            if (has_more) next_batch(cur_blk, cur_m4);

#pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                const frag_t vf = v_pre[dt % kPre];
                if (dt + kPre < 16) v_pre[dt % kPre] = qsa_load_tr16<kKind>(vptr + 16 * (dt + kPre));
                O_acc[dt] = T::mma(vf, pf, O_acc[dt]);
                __builtin_amdgcn_sched_barrier(0);
            }
            if (!has_more) break;
        }
    }

    // Open-tail epilogue: merges 0..3 open-block tokens per row (at most 1 BK=16 step for ratio=4, branchless loads).
    if (tl0 > 0 || tl1 > 0) {
        int ti0 = 0, ti1 = 0;
        const int off0 = (compact == 2) ? ((nb0 + 1) >> 1) : (compact != 0 ? nb0 : nb0 * 4);
        const int off1 = (compact == 2) ? ((nb1 + 1) >> 1) : (compact != 0 ? nb1 : nb1 * 4);
        const int* tsrc0 = (tl0 > 0) ? (ids0 + off0) : nullptr;
        const int* tsrc1 = (tl1 > 0) ? (ids1 + off1) : nullptr;
        while (ti0 < tl0 || ti1 < tl1) {
            int k_tok = -1;
            uint32_t vis0 = 0u, vis1 = 0u;
            for (int t = 0; t < 16 && (ti0 < tl0 || ti1 < tl1); ++t) {
                const int a = (ti0 < tl0) ? __builtin_amdgcn_readfirstlane(tsrc0[ti0]) : 0x7fffffff;
                const int b = (ti1 < tl1) ? __builtin_amdgcn_readfirstlane(tsrc1[ti1]) : 0x7fffffff;
                const bool take0 = (a <= b);
                const bool take1 = (b <= a);
                const int tk = take0 ? a : b;
                if (l_id == t) k_tok = tk;
                if (take0) { vis0 |= (1u << t); ++ti0; }
                if (take1) { vis1 |= (1u << t); ++ti1; }
            }
            const int v_tok = __shfl(k_tok, tr_tok_idx, 32);
            const tf_qsa_u32x4* kptr =
                reinterpret_cast<const tf_qsa_u32x4*>(khead + (k_tok >= 0 ? static_cast<long long>(k_tok) : 0LL) * D);
            const uint16_t* vptr = vhead + (v_tok >= 0 ? static_cast<long long>(v_tok) : 0LL) * D + tr_d_sub;

            tf_qsa_f32x8 S = tf_qsa_f32x8{};
            tf_qsa_u32x4 kp[2] = {qsa_gl<tf_qsa_u32x4>(kptr)[l_hi], qsa_gl<tf_qsa_u32x4>(kptr)[2 + l_hi]};
#pragma unroll
            for (int ks = 0; ks < 16; ++ks) {
                const frag_t kf = __builtin_bit_cast(frag_t, kp[ks & 1]);
                if (ks + 2 < 16) kp[ks & 1] = qsa_gl<tf_qsa_u32x4>(kptr)[2 * (ks + 2) + l_hi];
                S = T::mma(kf, q_reg[ks], S);
            }
            frag_t vp[2] = {qsa_load_tr16<kKind>(vptr), qsa_load_tr16<kKind>(vptr + 16)};
            const uint32_t vis8 = ((ri_in_tile == 0 ? vis0 : vis1) >> (8 * l_hi)) & 0xffu;
            float tmax = -INFINITY;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float val = (q_live && (((vis8 >> e) & 1u) != 0u)) ? (S[e] * scale_log2e) : -INFINITY;
                S[e] = val;
                tmax = fmaxf(tmax, val);
            }
            tmax = fmaxf(tmax, __shfl_xor(tmax, 16, 32));
            const float nm = fmaxf(m_run, tmax);
            const float alpha = (nm == -INFINITY) ? 1.0f : exp2f(m_run - nm);
            float pv[8], sum = 0.0f;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float p = (nm == -INFINITY) ? 0.0f : exp2f(S[e] - nm);
                pv[e] = p;
                sum += p;
            }
            const frag_t pf = T::pack8(pv);
            sum += __shfl_xor(sum, 16, 32);
            l_run = alpha * l_run + sum;
            m_run = nm;
            if (__any(alpha != 1.0f)) {
#pragma unroll
                for (int dt = 0; dt < 16; ++dt)
#pragma unroll
                    for (int e = 0; e < 8; ++e) O_acc[dt][e] *= alpha;
            }
#pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                const frag_t vf = vp[dt & 1];
                if (dt + 2 < 16) vp[dt & 1] = qsa_load_tr16<kKind>(vptr + 16 * (dt + 2));
                O_acc[dt] = T::mma(vf, pf, O_acc[dt]);
            }
        }
    }

    if (q_live) {
        const float inv_l = l_run > 0.0f ? (1.0f / l_run) : 0.0f;
        qsa_store_row<kKind>(O_acc, inv_l, qg, suh, out, my_q, head, heads, l_hi);
    }
}

#endif  // TF_DEVICE_WMMA_GFX12

extern "C" __global__ void __launch_bounds__(128, 5)
tf_fn_sparse_pair_wmma12_bf16(const uint16_t* __restrict__ q16, const void* __restrict__ k,
                              const void* __restrict__ v, const int* __restrict__ ids, long long id_stride,
                              const int* __restrict__ count, const int* __restrict__ sparse,
                              const void* __restrict__ qg, const void* __restrict__ suh, void* __restrict__ out,
                              int rows, int heads, int kv_heads, long long cap, float scale, int top, int row_phase,
                              int compact, const float* __restrict__ q_norm, float eps, float theta,
                              const int* __restrict__ qpos) {
#if TF_DEVICE_WMMA_GFX12
    qsa_sparse_pair_wmma12_d256<2, 4>(q16, k, v, ids, id_stride, count, sparse, qg, suh, out, rows, heads, kv_heads,
                                      cap, scale, top, row_phase, compact, q_norm, eps, theta, qpos);
#else
    (void)q16; (void)k; (void)v; (void)ids; (void)id_stride; (void)count; (void)sparse; (void)qg; (void)suh; (void)out;
    (void)rows; (void)heads; (void)kv_heads; (void)cap; (void)scale; (void)top; (void)row_phase; (void)compact;
    (void)q_norm; (void)eps; (void)theta; (void)qpos;
    __builtin_trap();
#endif
}

extern "C" __global__ void __launch_bounds__(128, 6)
tf_fn_sparse_pair_wmma12_f16(const uint16_t* __restrict__ q16, const void* __restrict__ k,
                             const void* __restrict__ v, const int* __restrict__ ids, long long id_stride,
                             const int* __restrict__ count, const int* __restrict__ sparse,
                             const void* __restrict__ qg, const void* __restrict__ suh, void* __restrict__ out,
                             int rows, int heads, int kv_heads, long long cap, float scale, int top, int row_phase,
                             int compact, const float* __restrict__ q_norm, float eps, float theta,
                             const int* __restrict__ qpos) {
#if TF_DEVICE_WMMA_GFX12
    qsa_sparse_pair_wmma12_d256<1, 2>(q16, k, v, ids, id_stride, count, sparse, qg, suh, out, rows, heads, kv_heads,
                                      cap, scale, top, row_phase, compact, q_norm, eps, theta, qpos);
#else
    (void)q16; (void)k; (void)v; (void)ids; (void)id_stride; (void)count; (void)sparse; (void)qg; (void)suh; (void)out;
    (void)rows; (void)heads; (void)kv_heads; (void)cap; (void)scale; (void)top; (void)row_phase; (void)compact;
    (void)q_norm; (void)eps; (void)theta; (void)qpos;
    __builtin_trap();
#endif
}

}  // namespace
