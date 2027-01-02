// SM 121 prompt entries of tf_mg_gqa_flash_mma: one split, no tree, 32 query heads over 2 KV heads, transposed V loads.
#pragma once

#if __CUDA_ARCH__ == 1210
#include "common/ldmatrix2t.cuh"
#include "common/qmm_frag.cuh"

namespace mg_attn {

constexpr int kPromptQHeads = 32;
constexpr int kPromptKvHeads = 2;
constexpr int kPromptGroup = kPromptQHeads / kPromptKvHeads;

/// The first key position `pos` sees: 0 on a full layer (RingWindow 0), else its window's start.
template <int RingWindow>
__device__ __forceinline__ int64_t prompt_lo(int64_t pos) {
    return (RingWindow > 0 && pos + 1 > RingWindow) ? (pos + 1 - RingWindow) : 0;
}

/// Load one 32-key tile of `cache` into shared memory, zero outside [lo_min, hi_max).
template <int RingWindow>
__device__ __forceinline__ void prompt_tile(
    uint16_t (&s_kv)[32][kMmaDimPad], const uint16_t* cache, int64_t kv_base, int64_t lo_min,
    int64_t hi_max, int64_t kv_slots, int kvh, int tid) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int idx = i * 128 + tid;
        const int kr = idx >> 4;
        const int c8 = idx & 15;
        const int64_t kv_pos = kv_base + kr;
        uint4* dst = reinterpret_cast<uint4*>(&s_kv[kr][c8 * 8]);
        if (kv_pos >= lo_min && kv_pos < hi_max) {
            const int64_t slot = (RingWindow > 0) ? (kv_pos % kv_slots) : kv_pos;
            const int64_t off = (slot * kPromptKvHeads + kvh) * kHeadDim + c8 * 8;
            *dst = *reinterpret_cast<const uint4*>(cache + off);
        } else {
            *dst = make_uint4(0u, 0u, 0u, 0u);
        }
    }
}

/// Normalize, gate and store this lane's two columns of every 8-column step of one row; `o` picks the row's half of O.
__device__ __forceinline__ void prompt_store(
    const float (&O)[16][4], int o, float l_row, const uint16_t* gate, uint16_t* __restrict__ out,
    int64_t ob, int t) {
    const float inv = (l_row > 0.0f) ? __fdiv_rn(1.0f, l_row) : 0.0f;
#pragma unroll
    for (int di = 0; di < 16; ++di) {
        const int c0 = di * 8 + t * 2;
        const float g0 = gate ? tf_sigmoid(__bfloat162float(__ushort_as_bfloat16(gate[ob + c0]))) : 1.0f;
        const float g1 = gate ? tf_sigmoid(__bfloat162float(__ushort_as_bfloat16(gate[ob + c0 + 1]))) : 1.0f;
        out[ob + c0] = __bfloat16_as_ushort(__float2bfloat16_rn(__fmul_rn(__fmul_rn(O[di][o], inv), g0)));
        out[ob + c0 + 1] = __bfloat16_as_ushort(__float2bfloat16_rn(__fmul_rn(__fmul_rn(O[di][o + 1], inv), g1)));
    }
}

/// tf_mg_gqa_flash_mma at splits = 1 without a tree: every operation and its order are that kernel's.
template <int RingWindow>
__device__ __forceinline__ void prompt_mma(
    const uint16_t* q, const uint16_t* k_cache, const uint16_t* v_cache,
    const uint16_t* gate, uint16_t* __restrict__ out, const int64_t* positions, int rows,
    int64_t kv_slots, float sm_scale) {
    __shared__ __align__(16) uint16_t s_q[4][16][kMmaDimPad];
    __shared__ __align__(16) uint16_t s_kv[32][kMmaDimPad];
    __shared__ int64_t s_pos[16];

    const int bx = static_cast<int>(blockIdx.x);
    const int kvh = bx / (kPromptGroup / 4);
    const int m0 = static_cast<int>(blockIdx.y) * 16;
    if (kvh >= kPromptKvHeads || m0 >= rows) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int q_head = bx * 4 + warp;

    if (tid < 16) {
        const int r = m0 + tid;
        s_pos[tid] = (r < rows) ? positions[r] : positions[rows - 1];
    }
    for (int idx = lane; idx < 256; idx += 32) {
        const int r = idx >> 4;
        const int c8 = idx & 15;
        const int gr = m0 + r;
        uint4* dst = reinterpret_cast<uint4*>(&s_q[warp][r][c8 * 8]);
        if (gr < rows) {
            const int64_t q_off = (static_cast<int64_t>(gr) * kPromptQHeads + q_head) * kHeadDim + c8 * 8;
            *dst = *reinterpret_cast<const uint4*>(q + q_off);
        } else {
            *dst = make_uint4(0u, 0u, 0u, 0u);
        }
    }
    __syncthreads();

    const int valid_rows = min(16, rows - m0);
    int64_t p_min = s_pos[0];
    int64_t p_max = s_pos[0];
    for (int r = 1; r < valid_rows; ++r) {
        if (s_pos[r] < p_min) p_min = s_pos[r];
        if (s_pos[r] > p_max) p_max = s_pos[r];
    }
    const int64_t lo_min = prompt_lo<RingWindow>(p_min);
    const int64_t hi_max = p_max + 1;
    const int64_t t_last = (hi_max + 31) >> 5;

    const int r0 = m0 + g;
    const int r1 = m0 + g + 8;
    const int64_t pos0 = (r0 < rows) ? s_pos[g] : -1;
    const int64_t pos1 = (r1 < rows) ? s_pos[g + 8] : -1;
    const int64_t lo0 = prompt_lo<RingWindow>(pos0);
    const int64_t lo1 = prompt_lo<RingWindow>(pos1);

    float O[16][4];
#pragma unroll
    for (int di = 0; di < 16; ++di) {
        O[di][0] = 0.0f; O[di][1] = 0.0f; O[di][2] = 0.0f; O[di][3] = 0.0f;
    }
    float m0_row = -INFINITY, m1_row = -INFINITY;
    float l0_row = 0.0f, l1_row = 0.0f;

    for (int64_t tile = lo_min >> 5; tile < t_last; ++tile) {
        const int64_t kv_base = tile << 5;
        prompt_tile<RingWindow>(s_kv, k_cache, kv_base, lo_min, hi_max, kv_slots, kvh, tid);
        __syncthreads();

        float S[4][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f},
                         {0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const int k_off = ks * 16;
            const uint32_t* qr0 = reinterpret_cast<const uint32_t*>(&s_q[warp][g][k_off]);
            const uint32_t* qr8 = reinterpret_cast<const uint32_t*>(&s_q[warp][g + 8][k_off]);
            const uint32_t a0 = qr0[t], a1 = qr8[t], a2 = qr0[t + 4], a3 = qr8[t + 4];
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const uint32_t* kr = reinterpret_cast<const uint32_t*>(&s_kv[ni * 8 + g][k_off]);
                mma_m16n8k16_bf16(S[ni][0], S[ni][1], S[ni][2], S[ni][3], a0, a1, a2, a3, kr[t], kr[t + 4]);
            }
        }

        float m_tile0 = -INFINITY;
        float m_tile1 = -INFINITY;
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int64_t c0 = kv_base + ni * 8 + t * 2;
            const int64_t c1 = c0 + 1;
            const bool ok00 = (r0 < rows && c0 >= lo0 && c0 <= pos0);
            const bool ok01 = (r0 < rows && c1 >= lo0 && c1 <= pos0);
            const bool ok10 = (r1 < rows && c0 >= lo1 && c0 <= pos1);
            const bool ok11 = (r1 < rows && c1 >= lo1 && c1 <= pos1);
            S[ni][0] = ok00 ? __fmul_rn(S[ni][0], sm_scale) : -INFINITY;
            S[ni][1] = ok01 ? __fmul_rn(S[ni][1], sm_scale) : -INFINITY;
            S[ni][2] = ok10 ? __fmul_rn(S[ni][2], sm_scale) : -INFINITY;
            S[ni][3] = ok11 ? __fmul_rn(S[ni][3], sm_scale) : -INFINITY;
            m_tile0 = fmaxf(m_tile0, fmaxf(S[ni][0], S[ni][1]));
            m_tile1 = fmaxf(m_tile1, fmaxf(S[ni][2], S[ni][3]));
        }
        m_tile0 = fmaxf(m_tile0, __shfl_xor_sync(0xffffffffu, m_tile0, 1));
        m_tile0 = fmaxf(m_tile0, __shfl_xor_sync(0xffffffffu, m_tile0, 2));
        m_tile1 = fmaxf(m_tile1, __shfl_xor_sync(0xffffffffu, m_tile1, 1));
        m_tile1 = fmaxf(m_tile1, __shfl_xor_sync(0xffffffffu, m_tile1, 2));

        const float m_new0 = fmaxf(m0_row, m_tile0);
        const float m_new1 = fmaxf(m1_row, m_tile1);
        const float rs0 = (m0_row == -INFINITY) ? 0.0f : ((m_new0 == m0_row) ? 1.0f : tf_exp(__fsub_rn(m0_row, m_new0)));
        const float rs1 = (m1_row == -INFINITY) ? 0.0f : ((m_new1 == m1_row) ? 1.0f : tf_exp(__fsub_rn(m1_row, m_new1)));
        if (rs0 != 1.0f) {
#pragma unroll
            for (int di = 0; di < 16; ++di) {
                O[di][0] = __fmul_rn(O[di][0], rs0);
                O[di][1] = __fmul_rn(O[di][1], rs0);
            }
        }
        if (rs1 != 1.0f) {
#pragma unroll
            for (int di = 0; di < 16; ++di) {
                O[di][2] = __fmul_rn(O[di][2], rs1);
                O[di][3] = __fmul_rn(O[di][3], rs1);
            }
        }
        uint32_t pa[2][4];
        float l_tile0 = 0.0f;
        float l_tile1 = 0.0f;
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int n0 = ks * 2;
            const int n1 = n0 + 1;
            const float p00 = isfinite(S[n0][0]) ? tf_exp(__fsub_rn(S[n0][0], m_new0)) : 0.0f;
            const float p01 = isfinite(S[n0][1]) ? tf_exp(__fsub_rn(S[n0][1], m_new0)) : 0.0f;
            const float p02 = isfinite(S[n0][2]) ? tf_exp(__fsub_rn(S[n0][2], m_new1)) : 0.0f;
            const float p03 = isfinite(S[n0][3]) ? tf_exp(__fsub_rn(S[n0][3], m_new1)) : 0.0f;
            const float p10 = isfinite(S[n1][0]) ? tf_exp(__fsub_rn(S[n1][0], m_new0)) : 0.0f;
            const float p11 = isfinite(S[n1][1]) ? tf_exp(__fsub_rn(S[n1][1], m_new0)) : 0.0f;
            const float p12 = isfinite(S[n1][2]) ? tf_exp(__fsub_rn(S[n1][2], m_new1)) : 0.0f;
            const float p13 = isfinite(S[n1][3]) ? tf_exp(__fsub_rn(S[n1][3], m_new1)) : 0.0f;
            l_tile0 = __fadd_rn(l_tile0, __fadd_rn(__fadd_rn(p00, p01), __fadd_rn(p10, p11)));
            l_tile1 = __fadd_rn(l_tile1, __fadd_rn(__fadd_rn(p02, p03), __fadd_rn(p12, p13)));
            pa[ks][0] = pack_bf16x2(p00, p01);
            pa[ks][1] = pack_bf16x2(p02, p03);
            pa[ks][2] = pack_bf16x2(p10, p11);
            pa[ks][3] = pack_bf16x2(p12, p13);
        }
        l_tile0 = __fadd_rn(l_tile0, __shfl_xor_sync(0xffffffffu, l_tile0, 1));
        l_tile0 = __fadd_rn(l_tile0, __shfl_xor_sync(0xffffffffu, l_tile0, 2));
        l_tile1 = __fadd_rn(l_tile1, __shfl_xor_sync(0xffffffffu, l_tile1, 1));
        l_tile1 = __fadd_rn(l_tile1, __shfl_xor_sync(0xffffffffu, l_tile1, 2));
        l0_row = __fmaf_rn(l0_row, rs0, l_tile0);
        l1_row = __fmaf_rn(l1_row, rs1, l_tile1);
        m0_row = m_new0;
        m1_row = m_new1;
        __syncthreads();

        prompt_tile<RingWindow>(s_kv, v_cache, kv_base, lo_min, hi_max, kv_slots, kvh, tid);
        __syncthreads();

#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
#pragma unroll
            for (int di = 0; di < 16; ++di) {
                // Two transposed 8x8 tiles put column di*8+g of keys (2t, 2t+1) and (2t+8, 2t+9) in b.
                uint32_t b[2];
                qmm_frag::ldmatrix2t(b, &s_kv[ks * 16 + (lane & 15)][di * 8]);
                mma_m16n8k16_bf16(O[di][0], O[di][1], O[di][2], O[di][3],
                                  pa[ks][0], pa[ks][1], pa[ks][2], pa[ks][3], b[0], b[1]);
            }
        }
        __syncthreads();
    }

    const int64_t row_cols = static_cast<int64_t>(kPromptQHeads) * kHeadDim;
    const int64_t head_col = static_cast<int64_t>(q_head) * kHeadDim;
    if (r0 < rows) prompt_store(O, 0, l0_row, gate, out, r0 * row_cols + head_col, t);
    if (r1 < rows) prompt_store(O, 2, l1_row, gate, out, r1 * row_cols + head_col, t);
}

}  // namespace mg_attn

// tf_mg_gqa_flash_mma's launch arguments; the unnamed ones are the split, tree and layout values these entries fix.
#define TF_MG_PROMPT_ENTRY(NAME, WINDOW) \
    extern "C" __global__ void __launch_bounds__(128) NAME( \
        const uint16_t* q, const uint16_t* k_cache, const uint16_t* v_cache, \
        const uint16_t* gate, uint16_t* __restrict__ out, float* __restrict__, float* __restrict__, \
        float* __restrict__, const int64_t* positions, const uint16_t*, \
        const int64_t*, int rows, int, int, int64_t kv_slots, int, int, float sm_scale) { \
        qmm_frag::grid_launch(); \
        qmm_frag::grid_wait(); \
        mg_attn::prompt_mma<WINDOW>(q, k_cache, v_cache, gate, out, positions, rows, kv_slots, sm_scale); \
    }

TF_MG_PROMPT_ENTRY(tf_mg_gqa_prefill_full, 0)
TF_MG_PROMPT_ENTRY(tf_mg_gqa_prefill_sliding, 2048)
#undef TF_MG_PROMPT_ENTRY
#endif
