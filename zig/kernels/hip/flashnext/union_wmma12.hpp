#pragma once

// Block-union multi-row sparse FlashAttention (BQ=8 x GQA=8 = 64 Q-vectors sharing BK=32 in LDS) + MinHash clustering: 1. tf_fn_cluster_rows: 1-WG MinHash (2-hash argmin of selected block IDs) + bitonic sort in 16 KiB LDS producing row_perm[0..rows-1] so rows with high Jaccard block overlap share BQ=8 tiles (exact, <=24 tail tokens guaranteed). 2. tf_fn_build_union8: merges 8 sparse rows' selected 4-token blocks in a 20 KiB LDS hash table (kHT=4096, packed 8-bit masks -> 2 WGs/CU) into (union_blks, uint8_t union_mask, union_len) + open-tail (tail_toks[<=32]). 3. tf_fn_sparse_union8_wmma12_{bf16,f16}: 4 waves (128 threads), 2 rows x 8 Q-heads = 16 Q-vectors/wave (100% WMMA, 64 FLOP/byte), BK=32 (8 blocks), zero loadcnt FIFO stall (V prefetched after Q*K^T over softmax+rescale), optional fused attn_gate epilogue (qg != nullptr -> 16-bit gated out), 0 spills.

#include "sparse_wmma12.hpp"

namespace {

#if TF_DEVICE_WMMA_GFX12

__device__ __forceinline__ uint32_t qsa_mix32(uint32_t x, uint32_t seed) {
    x = (x ^ seed) * 0x85ebca6bu;
    x = (x ^ (x >> 13)) * 0xc2b2ae35u;
    return x ^ (x >> 16);
}

// Grid: (1, 1, 1), Block: 256 threads (8 waves). Sorts rows <= 2048 by 2-hash MinHash signature of selected blocks.
__device__ void qsa_cluster_rows_body(const int* __restrict__ ids, long long id_stride, const int* __restrict__ sparse,
                                      int* __restrict__ row_perm, int rows, int top) {
    constexpr int kCap = 2048;
    __shared__ uint32_t s_key[kCap];
    __shared__ int s_idx[kCap];
    const int tid = static_cast<int>(threadIdx.x), lane = tid & 31;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    int pow2 = 1;
    while (pow2 < rows) pow2 <<= 1;
    for (int i = tid; i < pow2; i += 256) { s_key[i] = 0xffffffffu; s_idx[i] = i; }
    qsa_lds_sync();

    // Each wave computes 2-hash MinHash (argmin block IDs) for rows wave, wave+8, ...
    for (int r = wave; r < rows; r += 8) {
        uint32_t best0 = 0xffffffffu, arg0 = 0xffffu;
        uint32_t best1 = 0xffffffffu, arg1 = 0xffffu;
        if (sparse == nullptr || sparse[r] != 0) {
            const int* rids = ids + static_cast<long long>(r) * id_stride;
            for (int b = lane; b < top; b += 32) {
                const uint32_t blk = static_cast<uint32_t>(qsa_gl<int>(rids)[4 * b] >> 2);
                const uint32_t h0 = qsa_mix32(blk, 0x9e3779b1u);
                const uint32_t h1 = qsa_mix32(blk, 0x517cc1b7u);
                if (h0 < best0) { best0 = h0; arg0 = blk & 0xffffu; }
                if (h1 < best1) { best1 = h1; arg1 = blk & 0xffffu; }
            }
#pragma unroll
            for (int m = 16; m > 0; m >>= 1) {
                const uint32_t oh0 = __shfl_xor(best0, m, 32), oa0 = __shfl_xor(arg0, m, 32);
                if (oh0 < best0 || (oh0 == best0 && oa0 < arg0)) { best0 = oh0; arg0 = oa0; }
                const uint32_t oh1 = __shfl_xor(best1, m, 32), oa1 = __shfl_xor(arg1, m, 32);
                if (oh1 < best1 || (oh1 == best1 && oa1 < arg1)) { best1 = oh1; arg1 = oa1; }
            }
            if (lane == 0) {
                const uint32_t k = (arg0 << 16) | arg1;
                s_key[r] = k == 0xffffffffu ? 0xfffffffeu : k;
            }
        }
    }
    qsa_lds_sync();

    // Bitonic sort ascending on (s_key, s_idx) over pow2 <= 2048 elements.
    for (int k = 2; k <= pow2; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int base = 0; base < pow2; base += 256) {
                const int i = base + tid, ixj = i ^ j;
                if (ixj > i && ixj < pow2) {
                    const uint32_t ka = s_key[i], kb = s_key[ixj];
                    const int ia = s_idx[i], ib = s_idx[ixj];
                    const bool swap_asc = (ka > kb) || (ka == kb && ia > ib);
                    const bool asc = (i & k) == 0;
                    if ((asc && swap_asc) || (!asc && !swap_asc)) {
                        s_key[i] = kb; s_idx[i] = ib;
                        s_key[ixj] = ka; s_idx[ixj] = ia;
                    }
                }
            }
            qsa_lds_sync();
        }
    }
    for (int i = tid; i < rows; i += 256) row_perm[i] = s_idx[i];
}

// Grid: (ceil((rows + row_phase) / 8), 1, 1), Block: 256 threads.
__device__ void qsa_build_union8_body(const int* __restrict__ ids, long long id_stride, const int* __restrict__ count,
                                      const int* __restrict__ sparse, const int* __restrict__ row_perm,
                                      int* __restrict__ union_blks, uint8_t* __restrict__ union_mask,
                                      int* __restrict__ union_len, int* __restrict__ tail_toks,
                                      uint8_t* __restrict__ tail_mask, int* __restrict__ tail_len,
                                      int* __restrict__ fallback_sparse, int rows, int top, int max_union,
                                      int row_phase) {
    constexpr int kHT = 4096;  // 16 KiB keys + 4 KiB masks + 8 KiB sort buf = 28 KiB LDS -> 2 WGs/CU, deterministic!
    __shared__ uint32_t ht_blk[kHT];
    __shared__ uint32_t ht_msk[kHT / 4];
    __shared__ uint32_t s_arr[2048];
    __shared__ int s_rows[8];
    __shared__ int s_cnt, s_all_sparse, s_overflow, s_w;

    const int tile = static_cast<int>(blockIdx.x);
    const int r0 = (tile == 0) ? 0 : (tile * 8 - row_phase);
    const int tid = static_cast<int>(threadIdx.x), lane = tid & 31;
    const int n_live = (tile == 0) ? min(rows, 8 - row_phase) : min(8, rows - r0);

    if (tid < 32) {
        const int r = (tid < n_live) ? (row_perm ? row_perm[r0 + tid] : (r0 + tid)) : -1;
        if (tid < 8) s_rows[tid] = r;
        const bool ok_sp = (r < 0) || (sparse != nullptr && sparse[r] != 0);
        const int all_sp = __all(ok_sp) ? 1 : 0;
        if (tid == 0) { s_cnt = 0; s_all_sparse = all_sp; s_overflow = 0; s_w = 0; }
    }
    for (int i = tid; i < kHT; i += 256) ht_blk[i] = 0xffffffffu;
    for (int i = tid; i < kHT / 4; i += 256) ht_msk[i] = 0u;
    qsa_lds_sync();

    if (s_all_sparse == 0) {
        if (tid == 0) { union_len[tile] = -1; tail_len[tile] = 0; }
        if (tid < n_live) {
            const int r = s_rows[tid];
            fallback_sparse[r] = (sparse != nullptr) ? sparse[r] : 0;
        }
        return;
    }

    const int total = n_live * top;
    for (int idx = tid; idx < total; idx += 256) {
        if (s_overflow != 0) break;
        const int ri = idx / top;
        const int b_i = idx - ri * top;
        const int r = s_rows[ri];
        const uint32_t blk =
            static_cast<uint32_t>(qsa_gl<int>(ids + static_cast<long long>(r) * id_stride)[4 * b_i] >> 2);
        if (blk >= (1u << 20)) { atomicOr(&s_overflow, 1); break; }
        uint32_t slot = (blk * 2654435761u) & (kHT - 1);
        for (int probe = 0; probe < kHT; ++probe) {
            const uint32_t prev = atomicCAS(&ht_blk[slot], 0xffffffffu, blk);
            if (prev == 0xffffffffu || prev == blk) {
                atomicOr(&ht_msk[slot >> 2], (1u << ri) << ((slot & 3u) * 8u));
                if (prev == 0xffffffffu && atomicAdd(&s_cnt, 1) >= max_union) atomicOr(&s_overflow, 1);
                break;
            }
            slot = (slot + 1u) & (kHT - 1);
            if (probe == kHT - 1) atomicOr(&s_overflow, 1);
        }
    }
    qsa_lds_sync();

    if (s_overflow != 0 || s_cnt > max_union || s_cnt > 2048) {
        if (tid == 0) { union_len[tile] = -1; tail_len[tile] = 0; }
        if (tid < n_live) fallback_sparse[s_rows[tid]] = 1;
        return;
    }

    // Compact into s_arr[0..s_cnt-1] keyed by (wave_bucket << 28) | (blk << 8) | m, then bitonic sort in LDS for 100% deterministic reduction order independent of thread scheduling and chunk boundaries.
    static constexpr uint8_t kWmBkt[16] = {15, 11, 12, 5, 13, 6, 7, 1, 14, 8, 9, 2, 10, 3, 4, 0};
    auto mask_bucket = [](uint8_t m) __attribute__((always_inline)) -> uint32_t {
        const uint32_t wm = ((m & 0x03u) ? 1u : 0u) | ((m & 0x0cu) ? 2u : 0u) |
                            ((m & 0x30u) ? 4u : 0u) | ((m & 0xc0u) ? 8u : 0u);
        return static_cast<uint32_t>(kWmBkt[wm]);
    };
    for (int i = tid; i < kHT; i += 256) {
        const uint32_t blk = ht_blk[i];
        if (blk != 0xffffffffu) {
            const uint32_t m = (ht_msk[i >> 2] >> ((i & 3) * 8)) & 0xffu;
            const uint32_t packed = (mask_bucket(static_cast<uint8_t>(m)) << 28) | (blk << 8) | m;
            s_arr[atomicAdd(&s_w, 1)] = packed;
        }
    }
    qsa_lds_sync();

    const int n_u = s_w;
    int pow2 = 32;
    while (pow2 < n_u) pow2 <<= 1;
    for (int i = n_u + tid; i < pow2; i += 256) s_arr[i] = 0xffffffffu;
    qsa_lds_sync();

    // Warp-shuffle bitonic sort: k <= 32 and all j <= 16 run in registers via __shfl_xor (27 barriers vs 66 for 2048).
    auto warp_bitonic_merge = [&](uint32_t v, bool asc, int j_start) __attribute__((always_inline)) -> uint32_t {
        for (int j = j_start; j > 0; j >>= 1) {
            const uint32_t o = __shfl_xor(v, j, 32);
            const bool want_min = (asc == ((lane & j) == 0));
            v = want_min ? min(v, o) : max(v, o);
        }
        return v;
    };
    for (int base = 0; base < pow2; base += 256) {
        const int idx = base + tid;
        if (idx < pow2) {
            uint32_t v = s_arr[idx];
            v = warp_bitonic_merge(v, (idx & 2) == 0, 1);
            v = warp_bitonic_merge(v, (idx & 4) == 0, 2);
            v = warp_bitonic_merge(v, (idx & 8) == 0, 4);
            v = warp_bitonic_merge(v, (idx & 16) == 0, 8);
            v = warp_bitonic_merge(v, (idx & 32) == 0, 16);
            s_arr[idx] = v;
        }
    }
    if (pow2 > 32) qsa_lds_sync();

    for (int k = 64; k <= pow2; k <<= 1) {
        for (int j = k >> 1; j >= 32; j >>= 1) {
            for (int base = 0; base < pow2; base += 256) {
                const int i = base + tid, ixj = i ^ j;
                if (ixj > i && ixj < pow2) {
                    const uint32_t a = s_arr[i], b = s_arr[ixj];
                    const bool asc = (i & k) == 0;
                    if ((asc && a > b) || (!asc && a < b)) { s_arr[i] = b; s_arr[ixj] = a; }
                }
            }
            qsa_lds_sync();
        }
        for (int base = 0; base < pow2; base += 256) {
            const int idx = base + tid;
            if (idx < pow2) {
                const uint32_t v = warp_bitonic_merge(s_arr[idx], (idx & k) == 0, 16);
                s_arr[idx] = v;
            }
        }
        if (k < pow2) qsa_lds_sync();
    }

    int* out_b = union_blks + static_cast<long long>(tile) * max_union;
    uint8_t* out_m = union_mask + static_cast<long long>(tile) * max_union;
    const int pad_u = min(max_union, (n_u + 7) & ~7);
    for (int i = tid; i < pad_u; i += 256) {
        if (i < n_u) {
            const uint32_t v = s_arr[i];
            out_b[i] = static_cast<int>((v >> 8) & 0xfffffu);
            out_m[i] = static_cast<uint8_t>(v & 0xffu);
        } else {
            out_m[i] = 0u;
        }
    }
    qsa_lds_sync();

    // Deduplicate open-tail tokens (<= 8*3 = 24).
    if (tid == 0) {
        int t_cnt = 0, t_tok[24];
        uint8_t t_msk[24];
        const int base_t = top * 4;
        bool tail_ok = true;
        for (int ri = 0; ri < n_live; ++ri) {
            const int r = s_rows[ri];
            const int cnt = count[r];
            const int* rids = ids + static_cast<long long>(r) * id_stride;
            for (int k = base_t; k < cnt; ++k) {
                const int tok = rids[k];
                int f = -1;
                for (int j = 0; j < t_cnt; ++j) if (t_tok[j] == tok) { f = j; break; }
                if (f >= 0) t_msk[f] |= static_cast<uint8_t>(1u << ri);
                else if (t_cnt < 24) { t_tok[t_cnt] = tok; t_msk[t_cnt] = static_cast<uint8_t>(1u << ri); ++t_cnt; }
                else tail_ok = false;
            }
        }
        if (!tail_ok) {
            union_len[tile] = -1; tail_len[tile] = 0;
            for (int ri = 0; ri < n_live; ++ri) fallback_sparse[s_rows[ri]] = 1;
        } else {
            union_len[tile] = s_cnt; tail_len[tile] = t_cnt;
            int* ot = tail_toks + static_cast<long long>(tile) * 32;
            uint8_t* om = tail_mask + static_cast<long long>(tile) * 32;
            for (int j = 0; j < t_cnt; ++j) { ot[j] = t_tok[j]; om[j] = t_msk[j]; }
            for (int ri = 0; ri < n_live; ++ri) fallback_sparse[s_rows[ri]] = 0;
        }
    }
}

// Block-union 8-row sparse FlashAttention (BQ=8 x 8 Q-heads = 64 Q-vectors, 4 waves = 128T, BK=32 = 8 blocks). 16 KiB shared LDS (3 WGs/CU), peeled tail step, cached ublks across K/V, scalar uint64 mask load, hoisted act0/act1, optional fused attn_gate (qg != nullptr) + EXL3 rot_in (suh != nullptr), optional row_perm, row_phase, 0 spills. Grid: (ceil((rows + row_phase) / 8), kv_heads, ceil(gqa / 8)), Block: 128 threads.
template <int kKind, bool kShareLDS>
__device__ void qsa_union8_wmma12_d256(const uint16_t* __restrict__ q16, const void* __restrict__ k,
                                       const void* __restrict__ v, const int* __restrict__ row_perm,
                                       const int* __restrict__ union_blks, const uint8_t* __restrict__ union_mask,
                                       const int* __restrict__ union_len, const int* __restrict__ tail_toks,
                                       const uint8_t* __restrict__ tail_mask, const int* __restrict__ tail_len,
                                       const void* __restrict__ qg, const void* __restrict__ suh,
                                       void* __restrict__ out, int rows, int heads, int kv_heads, long long cap,
                                       float scale, int max_union, int row_phase) {
    using T = QsaWmmaTraits<kKind>;
    using frag_t = typename T::frag_t;
    constexpr int D = 256;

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
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);  // 0..3
    const int lane = tid & 31, l_id = lane & 15, l_hi = lane >> 4;
    const int ri_in_tile = 2 * wave + (l_id >> 3);
    const int h_in_g = hg0 + (l_id & 7);
    const int slot_q = r0 + ri_in_tile;
    const bool q_live = (ri_in_tile < n_live) && (h_in_g < gqa);
    const int my_q = q_live ? (row_perm ? row_perm[slot_q] : slot_q) : 0;
    const int head = kv_head * gqa + (h_in_g < gqa ? h_in_g : 0);

    __shared__ __attribute__((aligned(16))) tf_qsa_u32x4 sBuf[kShareLDS ? 1024 : 2048];
    tf_qsa_u32x4* sK = sBuf;
    tf_qsa_u32x4* sV = kShareLDS ? sBuf : (sBuf + 1024);

    const tf_qsa_u32x4* qrow =
        reinterpret_cast<const tf_qsa_u32x4*>(q16 + (static_cast<long long>(my_q) * heads + head) * D);
    const uint16_t* kbase = static_cast<const uint16_t*>(k) + static_cast<long long>(kv_head) * cap * D;
    const uint16_t* vbase = static_cast<const uint16_t*>(v) + static_cast<long long>(kv_head) * cap * D;
    const int* ublks = union_blks + static_cast<long long>(tile) * max_union;
    const uint8_t* umsks = union_mask + static_cast<long long>(tile) * max_union;

    tf_qsa_f32x8 O_acc[16];
#pragma unroll
    for (int dt = 0; dt < 16; ++dt) O_acc[dt] = tf_qsa_f32x8{};
    float m_run = -INFINITY, l_run = 0.0f;
    const float scale_log2e = scale * 1.4426950408889634f;
    const int t_k = __builtin_amdgcn_readfirstlane(tid >> 5), t_d = tid & 31;

    auto load_main_kv = [&](const uint16_t* base, int tok0, tf_qsa_u32x4 dst[4]) __attribute__((always_inline)) {
        const bool ok = tok0 >= 0;
        const uint16_t* brow = base + static_cast<long long>(ok ? tok0 : 0) * D;
#pragma unroll
        for (int r = 0; r < 4; ++r)
            dst[r] = ok ? *qsa_gl<tf_qsa_u32x4>(brow + static_cast<long long>(r) * D + 8 * t_d)
                        : tf_qsa_u32x4{0, 0, 0, 0};
    };
    auto load_tail_kv = [&](const uint16_t* base, int half_blk, tf_qsa_u32x4 dst[4]) __attribute__((always_inline)) {
        const int* ttoks = tail_toks + static_cast<long long>(tile) * 32;
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int kk = 16 * half_blk + 4 * t_k + r;
            const bool ok = kk < tlen;
            const int tok = ok ? qsa_gl<int>(ttoks)[kk] : 0;
            dst[r] = ok ? *qsa_gl<tf_qsa_u32x4>(base + static_cast<long long>(tok) * D + 8 * t_d)
                        : tf_qsa_u32x4{0, 0, 0, 0};
        }
    };
    auto store_half_k = [&](int half_blk, const tf_qsa_u32x4 src[4]) __attribute__((always_inline)) {
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int kk = 16 * half_blk + 4 * t_k + r;
            sK[kk * 32 + (t_d ^ (kk & 7))] = src[r];
        }
    };
    auto store_half_v = [&](int half_blk, const tf_qsa_u32x4 src[4]) __attribute__((always_inline)) {
        const int blk_idx = 4 * half_blk + t_k;
        qsa_store_v_transposed(src, sV, t_d, blk_idx >> 1, blk_idx & 1);
    };

    const int n_main = (ulen + 7) >> 3;
    const int n_steps = n_main + (tlen > 0 ? 1 : 0);
    tf_qsa_u32x4 kv0[4];
    int tok0_h0 = -1;
    if (n_steps > 0) {
        if (0 < n_main) {
            tok0_h0 = (t_k < ulen) ? (qsa_gl<int>(ublks)[t_k] * 4) : -1;
            load_main_kv(kbase, tok0_h0, kv0);
        } else {
            load_tail_kv(kbase, 0, kv0);
        }
    }

    for (int step = 0; step < n_steps; ++step) {
        const bool is_main = step < n_main;
        if constexpr (kShareLDS) { if (step > 0) qsa_lds_sync(); }
        store_half_k(0, kv0);
        int tok0_h1 = -1;
        if (is_main) {
            const int u1 = step * 8 + 4 + t_k;
            tok0_h1 = (u1 < ulen) ? (qsa_gl<int>(ublks)[u1] * 4) : -1;
            load_main_kv(kbase, tok0_h1, kv0);
        } else {
            load_tail_kv(kbase, 1, kv0);
        }

        uint32_t vis16 = 0u;
        if (is_main) {
            const uint64_t m8 = *qsa_gl<uint64_t>(umsks + step * 8);
            const uint32_t m_lo = static_cast<uint32_t>(m8 >> (16 * l_hi));
            const uint32_t m_hi = static_cast<uint32_t>(m8 >> (32 + 16 * l_hi));
            const uint32_t rbit = 1u << ri_in_tile;
            vis16 = ((m_lo & rbit) ? 0x000fu : 0u) | (((m_lo >> 8) & rbit) ? 0x00f0u : 0u) |
                    ((m_hi & rbit) ? 0x0f00u : 0u) | (((m_hi >> 8) & rbit) ? 0xf000u : 0u);
        } else {
            const uint8_t* tmsks = tail_mask + static_cast<long long>(tile) * 32;
#pragma unroll
            for (int kt = 0; kt < 2; ++kt)
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int kl = 16 * kt + 8 * l_hi + e;
                    if (kl < tlen && (((qsa_gl<uint8_t>(tmsks)[kl] >> ri_in_tile) & 1u) != 0u))
                        vis16 |= (1u << (8 * kt + e));
                }
        }
        store_half_k(1, kv0);
        qsa_lds_sync();

        const bool act0 = __any((vis16 & 0x00ffu) != 0u);
        const bool act1 = __any((vis16 & 0xff00u) != 0u);
        tf_qsa_f32x8 S0 = tf_qsa_f32x8{}, S1 = tf_qsa_f32x8{};

        // Hoist act0/act1 outside c=0..15 so LLVM pipelines ds_load/global_load with v_wmma (zero inner branches).
        if (act0 && act1) {
#pragma unroll 4
            for (int c = 0; c < 16; ++c) {
                const int dc = 2 * c + l_hi;
                const frag_t qf = __builtin_bit_cast(frag_t, qsa_gl<tf_qsa_u32x4>(qrow)[dc]);
                const frag_t kf0 = __builtin_bit_cast(frag_t, sK[l_id * 32 + (dc ^ (l_id & 7))]);
                const frag_t kf1 = __builtin_bit_cast(frag_t, sK[(16 + l_id) * 32 + (dc ^ (l_id & 7))]);
                S0 = T::mma(kf0, qf, S0);
                S1 = T::mma(kf1, qf, S1);
            }
        } else if (act0) {
#pragma unroll 4
            for (int c = 0; c < 16; ++c) {
                const int dc = 2 * c + l_hi;
                const frag_t qf = __builtin_bit_cast(frag_t, qsa_gl<tf_qsa_u32x4>(qrow)[dc]);
                S0 = T::mma(__builtin_bit_cast(frag_t, sK[l_id * 32 + (dc ^ (l_id & 7))]), qf, S0);
            }
        } else if (act1) {
#pragma unroll 4
            for (int c = 0; c < 16; ++c) {
                const int dc = 2 * c + l_hi;
                const frag_t qf = __builtin_bit_cast(frag_t, qsa_gl<tf_qsa_u32x4>(qrow)[dc]);
                S1 = T::mma(__builtin_bit_cast(frag_t, sK[(16 + l_id) * 32 + (dc ^ (l_id & 7))]), qf, S1);
            }
        }

        if (is_main) load_main_kv(vbase, tok0_h0, kv0);
        else load_tail_kv(vbase, 0, kv0);
        if constexpr (kShareLDS) qsa_lds_sync();
        store_half_v(0, kv0);
        if (is_main) load_main_kv(vbase, tok0_h1, kv0);
        else load_tail_kv(vbase, 1, kv0);

        frag_t pf0{}, pf1{};
        if (act0 || act1) {
            float tmax = -INFINITY;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float v0 = (q_live && (((vis16 >> e) & 1u) != 0u)) ? (S0[e] * scale_log2e) : -INFINITY;
                const float v1 = (q_live && (((vis16 >> (8 + e)) & 1u) != 0u)) ? (S1[e] * scale_log2e) : -INFINITY;
                S0[e] = v0; S1[e] = v1;
                tmax = fmaxf(tmax, fmaxf(v0, v1));
            }
            tmax = fmaxf(tmax, __shfl_xor(tmax, 16, 32));
            const float nm = fmaxf(m_run, tmax);
            const float alpha = (nm == -INFINITY) ? 1.0f : exp2f(m_run - nm);

            float sum = 0.0f;
            {
                float pv[8];
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const float p = (nm == -INFINITY) ? 0.0f : exp2f(S0[e] - nm);
                    pv[e] = p; sum += p;
                }
                pf0 = T::pack8(pv);
            }
            {
                float pv[8];
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const float p = (nm == -INFINITY) ? 0.0f : exp2f(S1[e] - nm);
                    pv[e] = p; sum += p;
                }
                pf1 = T::pack8(pv);
            }
            sum += __shfl_xor(sum, 16, 32);
            l_run = alpha * l_run + sum;
            m_run = nm;

            if (__any(alpha != 1.0f)) {
#pragma unroll
                for (int dt = 0; dt < 16; ++dt)
#pragma unroll
                    for (int e = 0; e < 8; ++e) O_acc[dt][e] *= alpha;
            }
        }
        store_half_v(1, kv0);
        qsa_lds_sync();
        if (step + 1 < n_steps) {
            if (step + 1 < n_main) {
                const int u0 = (step + 1) * 8 + t_k;
                tok0_h0 = (u0 < ulen) ? (qsa_gl<int>(ublks)[u0] * 4) : -1;
                load_main_kv(kbase, tok0_h0, kv0);
            } else {
                load_tail_kv(kbase, 0, kv0);
            }
        }

        auto load_sv = [&](int dt, int half) __attribute__((always_inline)) {
            const int d = 16 * dt + l_id;
            const int swz = (2 * half + l_hi) ^ ((d >> 1) & 3) ^ ((d >> 3) & 3);
            return __builtin_bit_cast(frag_t, sV[d * 4 + swz]);
        };
        if (act0) {
            frag_t vf = load_sv(0, 0);
#pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                const frag_t nxt = (dt < 15) ? load_sv(dt + 1, 0) : vf;
                O_acc[dt] = T::mma(vf, pf0, O_acc[dt]);
                vf = nxt;
            }
        }
        if (act1) {
            frag_t vf = load_sv(0, 1);
#pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                const frag_t nxt = (dt < 15) ? load_sv(dt + 1, 1) : vf;
                O_acc[dt] = T::mma(vf, pf1, O_acc[dt]);
                vf = nxt;
            }
        }
    }

    if (q_live) {
        const float inv_l = l_run > 0.0f ? (1.0f / l_run) : 0.0f;
        qsa_store_row<kKind>(O_acc, inv_l, qg, suh, out, my_q, head, heads, l_hi);
    }
}

#endif  // TF_DEVICE_WMMA_GFX12

extern "C" __global__ void __launch_bounds__(256)
tf_fn_cluster_rows(const int* __restrict__ ids, long long id_stride, const int* __restrict__ sparse,
                   int* __restrict__ row_perm, int rows, int top) {
#if TF_DEVICE_WMMA_GFX12
    qsa_cluster_rows_body(ids, id_stride, sparse, row_perm, rows, top);
#else
    (void)ids; (void)id_stride; (void)sparse; (void)row_perm; (void)rows; (void)top;
    __builtin_trap();
#endif
}

extern "C" __global__ void __launch_bounds__(256, 2)
tf_fn_build_union8(const int* __restrict__ ids, long long id_stride, const int* __restrict__ count,
                   const int* __restrict__ sparse, const int* __restrict__ row_perm, int* __restrict__ union_blks,
                   uint8_t* __restrict__ union_mask, int* __restrict__ union_len, int* __restrict__ tail_toks,
                   uint8_t* __restrict__ tail_mask, int* __restrict__ tail_len, int* __restrict__ fallback_sparse,
                   int rows, int top, int max_union, int row_phase) {
#if TF_DEVICE_WMMA_GFX12
    qsa_build_union8_body(ids, id_stride, count, sparse, row_perm, union_blks, union_mask, union_len, tail_toks,
                          tail_mask, tail_len, fallback_sparse, rows, top, max_union, row_phase);
#else
    (void)ids; (void)id_stride; (void)count; (void)sparse; (void)row_perm; (void)union_blks; (void)union_mask;
    (void)union_len; (void)tail_toks; (void)tail_mask; (void)tail_len; (void)fallback_sparse;
    (void)rows; (void)top; (void)max_union; (void)row_phase;
    __builtin_trap();
#endif
}

extern "C" __global__ void __launch_bounds__(128, 6)
tf_fn_sparse_union8_wmma12_bf16(const uint16_t* __restrict__ q16, const void* __restrict__ k,
                                const void* __restrict__ v, const int* __restrict__ row_perm,
                                const int* __restrict__ union_blks, const uint8_t* __restrict__ union_mask,
                                const int* __restrict__ union_len, const int* __restrict__ tail_toks,
                                const uint8_t* __restrict__ tail_mask, const int* __restrict__ tail_len,
                                const void* __restrict__ qg, const void* __restrict__ suh, void* __restrict__ out,
                                int rows, int heads, int kv_heads, long long cap, float scale, int max_union,
                                int row_phase) {
#if TF_DEVICE_WMMA_GFX12
    qsa_union8_wmma12_d256<2, true>(q16, k, v, row_perm, union_blks, union_mask, union_len, tail_toks, tail_mask,
                                    tail_len, qg, suh, out, rows, heads, kv_heads, cap, scale, max_union, row_phase);
#else
    (void)q16; (void)k; (void)v; (void)row_perm; (void)union_blks; (void)union_mask; (void)union_len;
    (void)tail_toks; (void)tail_mask; (void)tail_len; (void)qg; (void)suh; (void)out;
    (void)rows; (void)heads; (void)kv_heads; (void)cap; (void)scale; (void)max_union; (void)row_phase;
    __builtin_trap();
#endif
}

extern "C" __global__ void __launch_bounds__(128, 6)
tf_fn_sparse_union8_wmma12_f16(const uint16_t* __restrict__ q16, const void* __restrict__ k,
                               const void* __restrict__ v, const int* __restrict__ row_perm,
                               const int* __restrict__ union_blks, const uint8_t* __restrict__ union_mask,
                               const int* __restrict__ union_len, const int* __restrict__ tail_toks,
                               const uint8_t* __restrict__ tail_mask, const int* __restrict__ tail_len,
                               const void* __restrict__ qg, const void* __restrict__ suh, void* __restrict__ out,
                               int rows, int heads, int kv_heads, long long cap, float scale, int max_union,
                               int row_phase) {
#if TF_DEVICE_WMMA_GFX12
    qsa_union8_wmma12_d256<1, true>(q16, k, v, row_perm, union_blks, union_mask, union_len, tail_toks, tail_mask,
                                    tail_len, qg, suh, out, rows, heads, kv_heads, cap, scale, max_union, row_phase);
#else
    (void)q16; (void)k; (void)v; (void)row_perm; (void)union_blks; (void)union_mask; (void)union_len;
    (void)tail_toks; (void)tail_mask; (void)tail_len; (void)qg; (void)suh; (void)out;
    (void)rows; (void)heads; (void)kv_heads; (void)cap; (void)scale; (void)max_union; (void)row_phase;
    __builtin_trap();
#endif
}

}  // namespace
