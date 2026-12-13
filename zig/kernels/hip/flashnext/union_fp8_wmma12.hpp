#pragma once

// Opt-in FP8 E4M3FN WMMA 128T block-union 8-row sparse FlashAttention (BQ=8 x GQA=8 = 64 Q-vectors, 4 waves = 128T = 4 row-pairs, BK=32 = 8 blocks, gfx1201): 1. tf_fn_quant_q_fp8_{bf16,f16}: 1 wave per (row, head) D=256 quantizes pre-packed q16 -> (q_fp8, q_scale). 2. tf_fn_quant_kv_fp8_{bf16,f16}: 1 wave per (kv_head, tok) quantizes K & V once per layer -> compact FP8 + scale (eliminates ~250x redundant inner-loop KV quantization and halves global KV memory traffic). 3. tf_fn_sparse_union8_wmma12_fp8_{bf16,f16}: 2x WMMA throughput (382 TFLOPs), zero inner-loop KV quantization, zero final merge (only 2 barriers/step, 4-wave barriers), 6 WGs/WGP (24 waves/WGP), half the O_acc rescales, 64-bit coalesced FP8 KV loads, padded sK (32x33) + sV (16x65) in 17.0 KiB LDS (0-conflict ds_load_b64), running o_scale (0 dO temps, 0 extra FMAs/step), fused attn_gate + EXL3 suh rot_in epilogue, 0 spills.

#include "sparse_wmma12.hpp"

namespace {

#if TF_DEVICE_WMMA_GFX12

typedef int tf_qsa_i32x2 __attribute__((ext_vector_type(2)));

static constexpr float kQsaFp8Scale = 447.5f;  // |v * (447.5 / amax)| <= 447.5001 < 448.0 -> no clamp needed!
static constexpr float kQsaFp8InvScale = 1.0f / 447.5f;
static constexpr float kQsaFp8MinAmax = 1e-30f;

__device__ __forceinline__ tf_qsa_f32x8 qsa_wmma_fp8(tf_qsa_i32x2 a, tf_qsa_i32x2 b, tf_qsa_f32x8 c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a, b, c);
}

__device__ __forceinline__ uint32_t qsa_pack4_fp8(float v0, float v1, float v2, float v3, float inv) {
    const uint32_t p = __builtin_amdgcn_cvt_pk_fp8_f32(v0 * inv, v1 * inv, 0u, false);
    return __builtin_amdgcn_cvt_pk_fp8_f32(v2 * inv, v3 * inv, p, true);
}

__device__ __forceinline__ float qsa_wave_max(float v) {
    v = fmaxf(v, __shfl_xor(v, 16, 32));
    v = fmaxf(v, __shfl_xor(v, 8, 32));
    v = fmaxf(v, __shfl_xor(v, 4, 32));
    v = fmaxf(v, __shfl_xor(v, 2, 32));
    return fmaxf(v, __shfl_xor(v, 1, 32));
}

template <int kKind>
__device__ __forceinline__ tf_qsa_u32x2 qsa_quant_tok_fp8(tf_qsa_u32x4 raw, float& out_scale) {
    using T = QsaWmmaTraits<kKind>;
    const float v0 = T::unpack(static_cast<uint16_t>(raw[0] & 0xFFFFu));
    const float v1 = T::unpack(static_cast<uint16_t>(raw[0] >> 16));
    const float v2 = T::unpack(static_cast<uint16_t>(raw[1] & 0xFFFFu));
    const float v3 = T::unpack(static_cast<uint16_t>(raw[1] >> 16));
    const float v4 = T::unpack(static_cast<uint16_t>(raw[2] & 0xFFFFu));
    const float v5 = T::unpack(static_cast<uint16_t>(raw[2] >> 16));
    const float v6 = T::unpack(static_cast<uint16_t>(raw[3] & 0xFFFFu));
    const float v7 = T::unpack(static_cast<uint16_t>(raw[3] >> 16));
    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v4), fabsf(v5)), fmaxf(fabsf(v6), fabsf(v7))));
    amax = qsa_wave_max(amax);
    out_scale = (amax > kQsaFp8MinAmax) ? (amax * kQsaFp8InvScale) : 0.0f;
    const float inv = (amax > kQsaFp8MinAmax) ? (kQsaFp8Scale * __frcp_rn(amax)) : 0.0f;
    return tf_qsa_u32x2{qsa_pack4_fp8(v0, v1, v2, v3, inv), qsa_pack4_fp8(v4, v5, v6, v7, inv)};
}

// 4x4 byte transpose of 4 consecutive tokens' FP8 bytes into 4 dims' 4-byte words (8 v_perm_b32, 0 LDS).
__device__ __forceinline__ void qsa_transpose4x4_u8(uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3,
                                                    uint32_t& t0, uint32_t& t1, uint32_t& t2, uint32_t& t3) {
    const uint32_t a01 = __builtin_amdgcn_perm(w1, w0, 0x05010400u);
    const uint32_t a23 = __builtin_amdgcn_perm(w3, w2, 0x05010400u);
    const uint32_t b01 = __builtin_amdgcn_perm(w1, w0, 0x07030602u);
    const uint32_t b23 = __builtin_amdgcn_perm(w3, w2, 0x07030602u);
    t0 = __builtin_amdgcn_perm(a23, a01, 0x05040100u);
    t1 = __builtin_amdgcn_perm(a23, a01, 0x07060302u);
    t2 = __builtin_amdgcn_perm(b23, b01, 0x05040100u);
    t3 = __builtin_amdgcn_perm(b23, b01, 0x07060302u);
}

// Grid: (ceil(n_vecs / 8), 1, 1), Block: 256 threads (8 waves). Quantizes [n_vecs, 256] 16-bit Q -> FP8 + scale.
template <int kKind>
__device__ void qsa_quant_q_fp8_body(const uint16_t* __restrict__ q16, uint8_t* __restrict__ q_fp8,
                                     float* __restrict__ q_scale, long long n_vecs) {
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const long long vec = static_cast<long long>(blockIdx.x) * 8 + (tid >> 5);
    if (vec >= n_vecs) return;
    const tf_qsa_u32x4 raw = *qsa_gl<tf_qsa_u32x4>(q16 + vec * 256 + 8 * lane);
    float sc = 0.0f;
    const tf_qsa_u32x2 pk = qsa_quant_tok_fp8<kKind>(raw, sc);
    *reinterpret_cast<tf_qsa_u32x2*>(q_fp8 + vec * 256 + 8 * lane) = pk;
    if (lane == 0) q_scale[vec] = sc;
}

// Grid: (ceil(n_kv / 8), kv_heads, 2), Block: 256 threads (8 waves). Quantizes K (z=0) & V (z=1) once per layer from [kv_heads, src_cap, 256] 16-bit cache into compact [kv_heads, n_kv, 256] FP8 + [kv_heads, n_kv] scales.
template <int kKind>
__device__ void qsa_quant_kv_fp8_body(const void* __restrict__ k, const void* __restrict__ v,
                                      uint8_t* __restrict__ k_fp8, float* __restrict__ k_scale,
                                      uint8_t* __restrict__ v_fp8, float* __restrict__ v_scale, int kv_heads,
                                      long long src_cap, int n_kv) {
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int tok = static_cast<int>(blockIdx.x) * 8 + (tid >> 5);
    const int h = static_cast<int>(blockIdx.y);
    const bool is_v = blockIdx.z != 0;
    if (tok >= n_kv || h >= kv_heads) return;
    const uint16_t* src = static_cast<const uint16_t*>(is_v ? v : k);
    uint8_t* dst = is_v ? v_fp8 : k_fp8;
    float* dst_sc = is_v ? v_scale : k_scale;
    const long long s_vec = static_cast<long long>(h) * src_cap + tok;
    const long long d_vec = static_cast<long long>(h) * n_kv + tok;
    const tf_qsa_u32x4 raw = *qsa_gl<tf_qsa_u32x4>(src + s_vec * 256 + 8 * lane);
    float sc = 0.0f;
    const tf_qsa_u32x2 pk = qsa_quant_tok_fp8<kKind>(raw, sc);
    *reinterpret_cast<tf_qsa_u32x2*>(dst + d_vec * 256 + 8 * lane) = pk;
    if (lane == 0) dst_sc[d_vec] = sc;
}

// Grid: (ceil((rows + row_phase) / 8), kv_heads, ceil(gqa / 8)), Block: 128 threads (4 waves = 4 row-pairs).
template <int kKind>
__device__ void qsa_union8_fp8_wmma12_d256(const uint8_t* __restrict__ q_fp8, const float* __restrict__ q_scale,
                                           const uint8_t* __restrict__ k_fp8, const float* __restrict__ k_scale,
                                           const uint8_t* __restrict__ v_fp8, const float* __restrict__ v_scale,
                                           const int* __restrict__ row_perm, const int* __restrict__ union_blks,
                                           const uint8_t* __restrict__ union_mask, const int* __restrict__ union_len,
                                           const int* __restrict__ tail_toks, const uint8_t* __restrict__ tail_mask,
                                           const int* __restrict__ tail_len, const void* __restrict__ qg,
                                           const void* __restrict__ suh, void* __restrict__ out, int rows, int heads,
                                           int kv_heads, long long cap, float scale, int max_union, int row_phase) {
    constexpr int D = 256;
    constexpr int kSKStride = 33;  // +1 u32x2 pad: 0-conflict write & read, 1 base VGPR + immediate offsets.
    constexpr int kSVStride = 65;  // +1 u32x2 pad per dt: 0-conflict read, 1 base VGPR + immediate offsets.

    const int tile = static_cast<int>(blockIdx.x);
    const int kv_head = static_cast<int>(blockIdx.y);
    const int hg0 = static_cast<int>(blockIdx.z) * 8;
    const int ulen = union_len[tile];
    if (ulen <= 0) return;

    const int tlen = tail_len[tile];
    const int r0 = (tile == 0) ? 0 : (tile * 8 - row_phase);
    const int n_live = (tile == 0) ? min(rows, 8 - row_phase) : min(8, rows - r0);
    const int gqa = heads / kv_heads;
    const int tid = static_cast<int>(threadIdx.x);
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);  // 0..3 (row-pair)
    const int lane = tid & 31, l_id = lane & 15, l_hi = lane >> 4;
    const int ri_in_tile = 2 * wave + (l_id >> 3);
    const int h_in_g = hg0 + (l_id & 7);
    const int slot_q = r0 + ri_in_tile;
    const bool q_live = (ri_in_tile < n_live) && (h_in_g < gqa);
    const int my_q = q_live ? (row_perm ? row_perm[slot_q] : slot_q) : 0;
    const int head = kv_head * gqa + (h_in_g < gqa ? h_in_g : 0);

    // Padded sK (8448 B) + sV (8320 B) + scales (256 B) = 17,024 B (6 WGs/WGP = 102 KiB <= 128 KiB WGP LDS).
    __shared__ __attribute__((aligned(16))) tf_qsa_u32x2 sK[32 * kSKStride];
    __shared__ __attribute__((aligned(16))) tf_qsa_u32x2 sV[16 * kSVStride];
    __shared__ float sK_scale[32];
    __shared__ float sV_scale[32];

    const long long q_vec = static_cast<long long>(my_q) * heads + head;
    const tf_qsa_u32x2* qrow = reinterpret_cast<const tf_qsa_u32x2*>(q_fp8 + q_vec * D);
    const float q_scale_log2e = (*qsa_gl<float>(q_scale + q_vec)) * scale * 1.4426950408889634f;
    tf_qsa_i32x2 q_reg[4];
#pragma unroll
    for (int c = 0; c < 4; ++c)
        q_reg[c] = __builtin_bit_cast(tf_qsa_i32x2, qsa_gl<tf_qsa_u32x2>(qrow)[2 * c + l_hi]);

    const uint8_t* kbase = k_fp8 + static_cast<long long>(kv_head) * cap * D;
    const float* ksbase = k_scale + static_cast<long long>(kv_head) * cap;
    const uint8_t* vbase = v_fp8 + static_cast<long long>(kv_head) * cap * D;
    const float* vsbase = v_scale + static_cast<long long>(kv_head) * cap;
    const int* ublks = union_blks + static_cast<long long>(tile) * max_union;
    const uint8_t* umsks = union_mask + static_cast<long long>(tile) * max_union;
    const int* ttoks = tail_toks + static_cast<long long>(tile) * 32;
    const uint8_t* tmsks = tail_mask + static_cast<long long>(tile) * 32;

    tf_qsa_f32x8 O_acc[16];
#pragma unroll
    for (int dt = 0; dt < 16; ++dt) O_acc[dt] = tf_qsa_f32x8{};
    float m_run = -INFINITY, l_run = 0.0f, o_scale = 0.0f;
    const int t_d = lane;

    // 4 waves cooperatively load 8 blocks (32 tokens): each wave loads 2 blocks (wave and wave + 4).
    auto load_main_kv = [&](const uint8_t* base, const float* sbase, int tok0, int tok1, tf_qsa_u32x2 dst[8],
                            float& sc0, float& sc1) __attribute__((always_inline)) {
        const bool ok0 = tok0 >= 0;
        const uint8_t* b0 = base + static_cast<long long>(ok0 ? tok0 : 0) * D;
#pragma unroll
        for (int r = 0; r < 4; ++r)
            dst[r] = ok0 ? *qsa_gl<tf_qsa_u32x2>(b0 + static_cast<long long>(r) * D + 8 * t_d) : tf_qsa_u32x2{0, 0};
        if (t_d < 4) sc0 = ok0 ? *qsa_gl<float>(sbase + tok0 + t_d) : 0.0f;
        const bool ok1 = tok1 >= 0;
        const uint8_t* b1 = base + static_cast<long long>(ok1 ? tok1 : 0) * D;
#pragma unroll
        for (int r = 0; r < 4; ++r)
            dst[4 + r] = ok1 ? *qsa_gl<tf_qsa_u32x2>(b1 + static_cast<long long>(r) * D + 8 * t_d) : tf_qsa_u32x2{0, 0};
        if (t_d < 4) sc1 = ok1 ? *qsa_gl<float>(sbase + tok1 + t_d) : 0.0f;
    };
    auto load_tail_kv = [&](const uint8_t* base, const float* sbase, tf_qsa_u32x2 dst[8], float& sc0, float& sc1)
        __attribute__((always_inline)) {
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int tk = wave + 4 * p;
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int kk = 4 * tk + r;
                const bool ok = kk < tlen;
                const int tok = ok ? qsa_gl<int>(ttoks)[kk] : 0;
                dst[4 * p + r] = ok ? *qsa_gl<tf_qsa_u32x2>(base + static_cast<long long>(tok) * D + 8 * t_d)
                                    : tf_qsa_u32x2{0, 0};
            }
            if (t_d < 4) {
                const int kk = 4 * tk + t_d;
                const float sc = (kk < tlen) ? *qsa_gl<float>(sbase + qsa_gl<int>(ttoks)[kk]) : 0.0f;
                if (p == 0) sc0 = sc;
                else sc1 = sc;
            }
        }
    };
    auto store_k = [&](const tf_qsa_u32x2 src[8], float sc0, float sc1) __attribute__((always_inline)) {
        tf_qsa_u32x2* const w0 = sK + t_d * kSKStride + 4 * wave;
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            w0[r] = src[r];
            w0[16 + r] = src[4 + r];
        }
        if (t_d < 4) {
            sK_scale[4 * wave + t_d] = sc0;
            sK_scale[16 + 4 * wave + t_d] = sc1;
        }
    };
    auto store_v = [&](const tf_qsa_u32x2 src[8], float sc0, float sc1) __attribute__((always_inline)) {
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int tk = wave + 4 * p;
            uint32_t* const dst =
                reinterpret_cast<uint32_t*>(sV + (t_d >> 1) * kSVStride + (tk >> 1) * 16 + ((t_d & 1) << 3)) + (tk & 1);
            uint32_t t0, t1, t2, t3;
            qsa_transpose4x4_u8(src[4 * p + 0][0], src[4 * p + 1][0], src[4 * p + 2][0], src[4 * p + 3][0], t0, t1, t2,
                                t3);
            dst[0] = t0; dst[2] = t1; dst[4] = t2; dst[6] = t3;
            qsa_transpose4x4_u8(src[4 * p + 0][1], src[4 * p + 1][1], src[4 * p + 2][1], src[4 * p + 3][1], t0, t1, t2,
                                t3);
            dst[8] = t0; dst[10] = t1; dst[12] = t2; dst[14] = t3;
        }
        if (t_d < 4) {
            sV_scale[4 * wave + t_d] = sc0;
            sV_scale[16 + 4 * wave + t_d] = sc1;
        }
    };

    const int n_main = (ulen + 7) >> 3;
    const int n_steps = n_main + (tlen > 0 ? 1 : 0);
    tf_qsa_u32x2 kv[8];
    float kv_sc0 = 0.0f, kv_sc1 = 0.0f;
    int tok0 = -1, tok1 = -1;
    if (n_steps > 0) {
        if (0 < n_main) {
            tok0 = __builtin_amdgcn_readfirstlane((wave < ulen) ? (qsa_gl<int>(ublks)[wave] * 4) : -1);
            tok1 = __builtin_amdgcn_readfirstlane((wave + 4 < ulen) ? (qsa_gl<int>(ublks)[wave + 4] * 4) : -1);
            load_main_kv(kbase, ksbase, tok0, tok1, kv, kv_sc0, kv_sc1);
        } else {
            load_tail_kv(kbase, ksbase, kv, kv_sc0, kv_sc1);
        }
    }

    // Exact 2-barrier/step 128T pipeline with zero inner-loop KV quantization and zero final merge.
    for (int step = 0; step < n_steps; ++step) {
        const bool is_main = step < n_main;
        store_k(kv, kv_sc0, kv_sc1);

        uint32_t vis0 = 0u, vis1 = 0u;
        if (is_main) {
            const uint32_t rbit = 1u << ri_in_tile;
            const uint32_t m4_0 = *qsa_gl<uint32_t>(umsks + step * 8);
            const uint32_t m4_1 = *qsa_gl<uint32_t>(umsks + step * 8 + 4);
            vis0 = ((((m4_0 >> (16 * l_hi)) & 0xffu) & rbit) ? 0x0fu : 0u) |
                   ((((m4_0 >> (16 * l_hi + 8)) & 0xffu) & rbit) ? 0xf0u : 0u);
            vis1 = ((((m4_1 >> (16 * l_hi)) & 0xffu) & rbit) ? 0x0fu : 0u) |
                   ((((m4_1 >> (16 * l_hi + 8)) & 0xffu) & rbit) ? 0xf0u : 0u);
        } else {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int k0 = 8 * l_hi + e;
                if (k0 < tlen && (((qsa_gl<uint8_t>(tmsks)[k0] >> ri_in_tile) & 1u) != 0u)) vis0 |= (1u << e);
                const int k1 = 16 + 8 * l_hi + e;
                if (k1 < tlen && (((qsa_gl<uint8_t>(tmsks)[k1] >> ri_in_tile) & 1u) != 0u)) vis1 |= (1u << e);
            }
        }
        qsa_lds_sync();  // Barrier 1: sK/sK_scale[step] ready; all waves finished reading sV[step-1].

        // Overlap 64-bit FP8 V[step] global load with Q*K^T FP8 WMMA.
        if (is_main) load_main_kv(vbase, vsbase, tok0, tok1, kv, kv_sc0, kv_sc1);
        else load_tail_kv(vbase, vsbase, kv, kv_sc0, kv_sc1);

        const bool act0 = __any(vis0 != 0u);
        const bool act1 = __any(vis1 != 0u);
        tf_qsa_f32x8 S0 = tf_qsa_f32x8{}, S1 = tf_qsa_f32x8{};
        const tf_qsa_u32x2* const sK_rd = sK + l_hi * kSKStride + l_id;
        if (act0 || act1) {
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const tf_qsa_u32x2* const sr = sK_rd + 2 * c * kSKStride;
                if (act0) S0 = qsa_wmma_fp8(__builtin_bit_cast(tf_qsa_i32x2, sr[0]), q_reg[c], S0);
                if (act1) S1 = qsa_wmma_fp8(__builtin_bit_cast(tf_qsa_i32x2, sr[16]), q_reg[c], S1);
            }
#pragma unroll 4
            for (int c = 4; c < 16; ++c) {
                const tf_qsa_i32x2 qf = __builtin_bit_cast(tf_qsa_i32x2, qsa_gl<tf_qsa_u32x2>(qrow)[2 * c + l_hi]);
                const tf_qsa_u32x2* const sr = sK_rd + 2 * c * kSKStride;
                if (act0) S0 = qsa_wmma_fp8(__builtin_bit_cast(tf_qsa_i32x2, sr[0]), qf, S0);
                if (act1) S1 = qsa_wmma_fp8(__builtin_bit_cast(tf_qsa_i32x2, sr[16]), qf, S1);
            }
        }

        float alpha = 1.0f;
        if (act0 || act1) {
            float tmax = -INFINITY;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float v0 = (q_live && (((vis0 >> e) & 1u) != 0u))
                                     ? (S0[e] * (q_scale_log2e * sK_scale[8 * l_hi + e]))
                                     : -INFINITY;
                const float v1 = (q_live && (((vis1 >> e) & 1u) != 0u))
                                     ? (S1[e] * (q_scale_log2e * sK_scale[16 + 8 * l_hi + e]))
                                     : -INFINITY;
                S0[e] = v0;
                S1[e] = v1;
                tmax = fmaxf(tmax, fmaxf(v0, v1));
            }
            tmax = fmaxf(tmax, __shfl_xor(tmax, 16, 32));
            const float nm = fmaxf(m_run, tmax);
            alpha = (nm == -INFINITY) ? 1.0f : exp2f(m_run - nm);
            float sum = 0.0f;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float p0 = (nm == -INFINITY) ? 0.0f : exp2f(S0[e] - nm);
                const float p1 = (nm == -INFINITY) ? 0.0f : exp2f(S1[e] - nm);
                S0[e] = p0;
                S1[e] = p1;
                sum += p0 + p1;
            }
            sum += __shfl_xor(sum, 16, 32);
            l_run = alpha * l_run + sum;
            m_run = nm;
        }
        store_v(kv, kv_sc0, kv_sc1);
        qsa_lds_sync();  // Barrier 2: sV/sV_scale[step] ready; all waves finished reading sK[step].

        if (step + 1 < n_steps) {
            if (step + 1 < n_main) {
                const int u0 = (step + 1) * 8 + wave;
                tok0 = __builtin_amdgcn_readfirstlane((u0 < ulen) ? (qsa_gl<int>(ublks)[u0] * 4) : -1);
                tok1 = __builtin_amdgcn_readfirstlane((u0 + 4 < ulen) ? (qsa_gl<int>(ublks)[u0 + 4] * 4) : -1);
                load_main_kv(kbase, ksbase, tok0, tok1, kv, kv_sc0, kv_sc1);
            } else {
                load_tail_kv(kbase, ksbase, kv, kv_sc0, kv_sc1);
            }
        }

        // Running o_scale: absorb sV_scale into P_tilde, quantize P_tilde / s_new -> direct WMMA into O_acc!
        if (act0 || act1) {
            float pmax = 0.0f;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                S0[e] *= sV_scale[8 * l_hi + e];
                S1[e] *= sV_scale[16 + 8 * l_hi + e];
                pmax = fmaxf(pmax, fmaxf(S0[e], S1[e]));
            }
            pmax = fmaxf(pmax, __shfl_xor(pmax, 16, 32));
            const float p_scale = (pmax > kQsaFp8MinAmax) ? (pmax * kQsaFp8InvScale) : 0.0f;
            const float s_old = o_scale * alpha;
            const float s_new = fmaxf(s_old, p_scale);
            const float inv_s = (s_new > kQsaFp8MinAmax) ? __frcp_rn(s_new) : 0.0f;
            const float gamma = (s_new > kQsaFp8MinAmax) ? (s_old * inv_s) : 1.0f;
            o_scale = s_new;
            const tf_qsa_i32x2 pf0 = __builtin_bit_cast(
                tf_qsa_i32x2, tf_qsa_u32x2{qsa_pack4_fp8(S0[0], S0[1], S0[2], S0[3], inv_s),
                                           qsa_pack4_fp8(S0[4], S0[5], S0[6], S0[7], inv_s)});
            const tf_qsa_i32x2 pf1 = __builtin_bit_cast(
                tf_qsa_i32x2, tf_qsa_u32x2{qsa_pack4_fp8(S1[0], S1[1], S1[2], S1[3], inv_s),
                                           qsa_pack4_fp8(S1[4], S1[5], S1[6], S1[7], inv_s)});
            if (__any(gamma != 1.0f)) {
#pragma unroll
                for (int dt = 0; dt < 16; ++dt)
#pragma unroll
                    for (int e = 0; e < 8; ++e) O_acc[dt][e] *= gamma;
            }
            const tf_qsa_u32x2* const sV_rd0 = sV + l_hi * 16 + l_id;
            const tf_qsa_u32x2* const sV_rd1 = sV + (2 + l_hi) * 16 + l_id;
            if (act0) {
#pragma unroll
                for (int dt = 0; dt < 16; ++dt)
                    O_acc[dt] = qsa_wmma_fp8(__builtin_bit_cast(tf_qsa_i32x2, sV_rd0[dt * kSVStride]), pf0, O_acc[dt]);
            }
            if (act1) {
#pragma unroll
                for (int dt = 0; dt < 16; ++dt)
                    O_acc[dt] = qsa_wmma_fp8(__builtin_bit_cast(tf_qsa_i32x2, sV_rd1[dt * kSVStride]), pf1, O_acc[dt]);
            }
        }
    }

    if (q_live) {
        const float inv_l = (l_run > 0.0f) ? (o_scale * __frcp_rn(l_run)) : 0.0f;
        __builtin_amdgcn_sched_barrier(0);
        qsa_store_row<kKind>(O_acc, inv_l, qg, suh, out, my_q, head, heads, l_hi);
    }
}

#endif  // TF_DEVICE_WMMA_GFX12

extern "C" __global__ void __launch_bounds__(256)
tf_fn_quant_q_fp8_bf16(const uint16_t* __restrict__ q16, uint8_t* __restrict__ q_fp8, float* __restrict__ q_scale,
                       long long n_vecs) {
#if TF_DEVICE_WMMA_GFX12
    qsa_quant_q_fp8_body<2>(q16, q_fp8, q_scale, n_vecs);
#else
    (void)q16; (void)q_fp8; (void)q_scale; (void)n_vecs;
    __builtin_trap();
#endif
}

extern "C" __global__ void __launch_bounds__(256)
tf_fn_quant_q_fp8_f16(const uint16_t* __restrict__ q16, uint8_t* __restrict__ q_fp8, float* __restrict__ q_scale,
                      long long n_vecs) {
#if TF_DEVICE_WMMA_GFX12
    qsa_quant_q_fp8_body<1>(q16, q_fp8, q_scale, n_vecs);
#else
    (void)q16; (void)q_fp8; (void)q_scale; (void)n_vecs;
    __builtin_trap();
#endif
}

extern "C" __global__ void __launch_bounds__(256)
tf_fn_quant_kv_fp8_bf16(const void* __restrict__ k, const void* __restrict__ v, uint8_t* __restrict__ k_fp8,
                        float* __restrict__ k_scale, uint8_t* __restrict__ v_fp8, float* __restrict__ v_scale,
                        int kv_heads, long long src_cap, int n_kv) {
#if TF_DEVICE_WMMA_GFX12
    qsa_quant_kv_fp8_body<2>(k, v, k_fp8, k_scale, v_fp8, v_scale, kv_heads, src_cap, n_kv);
#else
    (void)k; (void)v; (void)k_fp8; (void)k_scale; (void)v_fp8; (void)v_scale;
    (void)kv_heads; (void)src_cap; (void)n_kv;
    __builtin_trap();
#endif
}

extern "C" __global__ void __launch_bounds__(256)
tf_fn_quant_kv_fp8_f16(const void* __restrict__ k, const void* __restrict__ v, uint8_t* __restrict__ k_fp8,
                       float* __restrict__ k_scale, uint8_t* __restrict__ v_fp8, float* __restrict__ v_scale,
                       int kv_heads, long long src_cap, int n_kv) {
#if TF_DEVICE_WMMA_GFX12
    qsa_quant_kv_fp8_body<1>(k, v, k_fp8, k_scale, v_fp8, v_scale, kv_heads, src_cap, n_kv);
#else
    (void)k; (void)v; (void)k_fp8; (void)k_scale; (void)v_fp8; (void)v_scale;
    (void)kv_heads; (void)src_cap; (void)n_kv;
    __builtin_trap();
#endif
}

extern "C" __global__ void __attribute__((amdgpu_flat_work_group_size(128, 128), amdgpu_waves_per_eu(6, 8)))
tf_fn_sparse_union8_wmma12_fp8_bf16(const uint8_t* __restrict__ q_fp8, const float* __restrict__ q_scale,
                                    const uint8_t* __restrict__ k_fp8, const float* __restrict__ k_scale,
                                    const uint8_t* __restrict__ v_fp8, const float* __restrict__ v_scale,
                                    const int* __restrict__ row_perm, const int* __restrict__ union_blks,
                                    const uint8_t* __restrict__ union_mask, const int* __restrict__ union_len,
                                    const int* __restrict__ tail_toks, const uint8_t* __restrict__ tail_mask,
                                    const int* __restrict__ tail_len, const void* __restrict__ qg,
                                    const void* __restrict__ suh, void* __restrict__ out, int rows, int heads,
                                    int kv_heads, long long cap, float scale, int max_union, int row_phase) {
#if TF_DEVICE_WMMA_GFX12
    qsa_union8_fp8_wmma12_d256<2>(q_fp8, q_scale, k_fp8, k_scale, v_fp8, v_scale, row_perm, union_blks, union_mask,
                                  union_len, tail_toks, tail_mask, tail_len, qg, suh, out, rows, heads, kv_heads, cap,
                                  scale, max_union, row_phase);
#else
    (void)q_fp8; (void)q_scale; (void)k_fp8; (void)k_scale; (void)v_fp8; (void)v_scale; (void)row_perm;
    (void)union_blks; (void)union_mask; (void)union_len; (void)tail_toks; (void)tail_mask; (void)tail_len;
    (void)qg; (void)suh; (void)out; (void)rows; (void)heads; (void)kv_heads; (void)cap; (void)scale;
    (void)max_union; (void)row_phase;
    __builtin_trap();
#endif
}

extern "C" __global__ void __attribute__((amdgpu_flat_work_group_size(128, 128), amdgpu_waves_per_eu(6, 8)))
tf_fn_sparse_union8_wmma12_fp8_f16(const uint8_t* __restrict__ q_fp8, const float* __restrict__ q_scale,
                                   const uint8_t* __restrict__ k_fp8, const float* __restrict__ k_scale,
                                   const uint8_t* __restrict__ v_fp8, const float* __restrict__ v_scale,
                                   const int* __restrict__ row_perm, const int* __restrict__ union_blks,
                                   const uint8_t* __restrict__ union_mask, const int* __restrict__ union_len,
                                   const int* __restrict__ tail_toks, const uint8_t* __restrict__ tail_mask,
                                   const int* __restrict__ tail_len, const void* __restrict__ qg,
                                   const void* __restrict__ suh, void* __restrict__ out, int rows, int heads,
                                   int kv_heads, long long cap, float scale, int max_union, int row_phase) {
#if TF_DEVICE_WMMA_GFX12
    qsa_union8_fp8_wmma12_d256<1>(q_fp8, q_scale, k_fp8, k_scale, v_fp8, v_scale, row_perm, union_blks, union_mask,
                                  union_len, tail_toks, tail_mask, tail_len, qg, suh, out, rows, heads, kv_heads, cap,
                                  scale, max_union, row_phase);
#else
    (void)q_fp8; (void)q_scale; (void)k_fp8; (void)k_scale; (void)v_fp8; (void)v_scale; (void)row_perm;
    (void)union_blks; (void)union_mask; (void)union_len; (void)tail_toks; (void)tail_mask; (void)tail_len;
    (void)qg; (void)suh; (void)out; (void)rows; (void)heads; (void)kv_heads; (void)cap; (void)scale;
    (void)max_union; (void)row_phase;
    __builtin_trap();
#endif
}

}  // namespace
