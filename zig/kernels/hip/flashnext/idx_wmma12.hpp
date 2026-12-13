#pragma once

// gfx12 WMMA tiled indexer prefill with fused 2-pass LDS histogram top-K selection (no full score writeout). BQ=16 query rows (64 Q-vectors) share BK=64 coalesced 256-byte pooled K-blocks in 16 KiB sK (64 FLOP/byte), total LDS <= 32 KiB (2 WGs/CU = 16 waves/CU). Single 8-bit sub-bin refinement narrows any crowded coarse bin by 256x; exact multi-way ties break strictly by lower block id and emit ascending block ids expanded by ratio + tail.

#include "common/arch.hpp"
#include "ops/common.hpp"

namespace {

#if TF_DEVICE_WMMA_GFX12

typedef short tf_fn_bf16x8 __attribute__((ext_vector_type(8)));
typedef _Float16 tf_fn_f16x8 __attribute__((ext_vector_type(8)));
typedef float tf_fn_f32x8 __attribute__((ext_vector_type(8)));
typedef unsigned tf_fn_u32x4 __attribute__((ext_vector_type(4)));

template <typename T>
__device__ __forceinline__ const __attribute__((address_space(1))) T* fn_gl(const void* p) {
    return (const __attribute__((address_space(1))) T*)p;
}

__device__ __forceinline__ void fn_lds_sync() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}

// Monotonic uint32 key for non-negative float: larger float -> larger key; -0 -> +0, NaN -> 0.
__device__ __forceinline__ uint32_t fn_idx_order(float v) {
    uint32_t u = __float_as_uint(v);
    if ((u & 0x7fffffffu) > 0x7f800000u) return 0x80000000u;
    if (u == 0x80000000u) u = 0u;
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// Pass-1 240-bin map: bin 0 = exact 0.0f, bin 1 = (0, 2^-14), bins 2..238 = [2^-14, 2^15.625) (8/oct), 239 = top.
__device__ __forceinline__ uint32_t fn_idx_coarse_bin(uint32_t key) {
    if (key <= 0x80000000u) return 0u;
    const uint32_t u = key & 0x7fffffffu;
    if (u < 0x38800000u) return 1u;
    const uint32_t b = (u >> 20) - 902u;
    return b > 239u ? 239u : b;
}

template <int kKind>
struct FnIdxWmmaTraits;

template <>
struct FnIdxWmmaTraits<2> {
    using frag_t = tf_fn_bf16x8;
    static __device__ __forceinline__ frag_t pack8(const float v[8]) {
        tf_fn_u32x4 out;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t a = float_to_bf16(v[2 * i]);
            const uint32_t b = float_to_bf16(v[2 * i + 1]);
            out[i] = a | (b << 16);
        }
        return __builtin_bit_cast(frag_t, out);
    }
    static __device__ __forceinline__ tf_fn_f32x8 mma(frag_t a, frag_t b, tf_fn_f32x8 c) {
        return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c);
    }
};

template <>
struct FnIdxWmmaTraits<1> {
    using frag_t = tf_fn_f16x8;
    static __device__ __forceinline__ frag_t pack8(const float v[8]) {
        tf_fn_u32x4 out;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t a = static_cast<uint32_t>(__half_as_ushort(__float2half_rn(v[2 * i])));
            const uint32_t b = static_cast<uint32_t>(__half_as_ushort(__float2half_rn(v[2 * i + 1])));
            out[i] = a | (b << 16);
        }
        return __builtin_bit_cast(frag_t, out);
    }
    static __device__ __forceinline__ tf_fn_f32x8 mma(frag_t a, frag_t b, tf_fn_f32x8 c) {
        return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c);
    }
};

__device__ __forceinline__ uint32_t fn_idx_wave_excl(uint32_t v, int lane) {
    uint32_t x = v;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const uint32_t y = __shfl_up(x, o, 32);
        if (lane >= o) x += y;
    }
    return x - v;
}

// One wave (32 lanes) finds the highest bin in hist[nbins-1..0] (nbins <= 256) where cumulative count >= target.
__device__ void fn_idx_pick_bin_wave(const uint32_t* hist, int nbins, int target, int lane, uint32_t& out_bin,
                                     int& out_above, int& out_cnt) {
    uint32_t run = 0u, found_bin = 0u, found_above = 0u, found_cnt = 0u;
    bool done = false;
    const int groups = (nbins + 31) >> 5;
    for (int g = 0; g < groups; ++g) {
        const int b = (nbins - 1) - (g * 32 + lane);
        const uint32_t c = b >= 0 ? hist[b] : 0u;
        const uint32_t ex = fn_idx_wave_excl(c, lane);
        const uint32_t before = run + ex;
        const bool hit =
            !done && b >= 0 && before < static_cast<uint32_t>(target) && before + c >= static_cast<uint32_t>(target);
        const uint32_t bm = static_cast<uint32_t>(__ballot(hit));
        if (bm != 0u) {
            const int win_lane = __ffs(bm) - 1;
            found_bin = static_cast<uint32_t>(__shfl(b, win_lane, 32));
            found_above = __shfl(before, win_lane, 32);
            found_cnt = __shfl(c, win_lane, 32);
            done = true;
        }
        run += __shfl(ex + c, 31, 32);
    }
    out_bin = done ? found_bin : 0u;
    out_above = static_cast<int>(done ? found_above : run);
    out_cnt = static_cast<int>(done ? found_cnt : 0u);
}

// One wave (32 lanes) sorts up to 512 int32s ascending in LDS (elements >= n padded with INT_MAX).
__device__ void fn_idx_sort512_wave(int* a, int lane) {
    for (int k = 2; k <= 512; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int base = 0; base < 512; base += 32) {
                const int i = base + lane;
                const int ixj = i ^ j;
                if (ixj > i) {
                    const int va = a[i];
                    const int vb = a[ixj];
                    const bool asc = (i & k) == 0;
                    if ((asc && va > vb) || (!asc && va < vb)) {
                        a[i] = vb;
                        a[ixj] = va;
                    }
                }
            }
            __builtin_amdgcn_wave_barrier();
        }
    }
}

// One wave selects exact top `need` from `cand_k[0..len-1], cand_id[0..len-1]` (len <= 120), ties -> lower id.
__device__ void fn_idx_select_cand_wave(uint32_t* ck, int* cid, int len, int need, int lane, int* out_ids, int out0,
                                        int* scratch_sort) {
    // Copy into 128-slot scratch (zero-padded) and bitonic sort by (key desc, id asc), 1 wave, zero WG barriers.
    uint32_t* sk = reinterpret_cast<uint32_t*>(scratch_sort);
    int* si = scratch_sort + 128;
    for (int i = lane; i < 128; i += 32) {
        sk[i] = i < len ? ck[i] : 0u;
        si[i] = i < len ? cid[i] : 0x7fffffff;
    }
    __builtin_amdgcn_wave_barrier();
    for (int k = 2; k <= 128; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int base = 0; base < 128; base += 32) {
                const int i = base + lane;
                const int ixj = i ^ j;
                if (ixj > i) {
                    const uint32_t ka = sk[i], kb = sk[ixj];
                    const int ia = si[i], ib = si[ixj];
                    const bool a_worse = (ka < kb) || (ka == kb && ia > ib);
                    const bool asc = (i & k) == 0;
                    if ((asc && a_worse) || (!asc && !a_worse)) {
                        sk[i] = kb;
                        si[i] = ib;
                        sk[ixj] = ka;
                        si[ixj] = ia;
                    }
                }
            }
            __builtin_amdgcn_wave_barrier();
        }
    }
    for (int i = lane; i < need; i += 32) out_ids[out0 + i] = si[i];
    __builtin_amdgcn_wave_barrier();
}

// Grid: (ceil(rows / 16), 1, 1), Block: 256 threads (8 waves). Exact <= 32 KiB LDS (16 KiB sK + 15.36 KiB hist/cand + 0.5 KiB meta = 32,256 B -> 2 WGs/CU = 16 waves/CU!).
template <int kKind>
__device__ void fn_idx_prefill_wmma12_body(const void* __restrict__ q, const void* __restrict__ pooled,
                                           const int* __restrict__ complete, const int* __restrict__ ends,
                                           int* __restrict__ keys, long long key_stride, int* __restrict__ count,
                                           int* __restrict__ sparse, int rows, int top, int ratio, int q_is_16) {
    using T = FnIdxWmmaTraits<kKind>;
    using frag_t = typename T::frag_t;
    constexpr int kBQ = 16, kHeads = 4, kDims = 128, kBK = 64, kBins = 240, kCandCap = 120;

    // 16,384 + 15,360 + 520 = 32,264 B <= 32,768 B -> 2 WGs/CU = 16 waves/CU on gfx1201!
    __shared__ __attribute__((aligned(16))) tf_fn_u32x4 sK[kBK * 16];  // 16,384 B
    __shared__ __attribute__((aligned(16))) union {
        uint32_t hist[kBQ][kBins];  // 15,360 B
        struct {
            uint32_t ck[kBQ][kCandCap];  // 7,680 B
            int cid[kBQ][kCandCap];      // 7,680 B
        } cand;
    } scratch;
    __shared__ int s_nb[kBQ], s_end[kBQ];
    __shared__ uint32_t s_cbin[kBQ], s_sub[kBQ], s_prefix[kBQ], s_mask[kBQ];
    __shared__ int s_need[kBQ], s_cand_len[kBQ], s_win_len[kBQ], s_mode[kBQ];
    __shared__ uint32_t s_tie_mask[kBQ][2];
    __shared__ int s_need_sub, s_need_radix, s_max_nb;
    // s_mode: 0 = coarse only (cnt <= 120), 1 = 7-bit sub-bin ((key>>13)&127), 2 = full radix, 3 = exact tie.

    const int rb = static_cast<int>(gridDim.x) - 1 - static_cast<int>(blockIdx.x);
    const int r0 = rb * kBQ, tid = static_cast<int>(threadIdx.x), lane = tid & 31;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int l_id = lane & 15, l_hi = lane >> 4, strip = wave >> 1, khalf = wave & 1;

    if (tid < kBQ) {
        const int r = r0 + tid;
        const bool ok = r < rows;
        const int nb = ok ? complete[r] : 0;
        const int en = ok ? ends[r] : 0;
        s_nb[tid] = nb; s_end[tid] = en;
        s_cbin[tid] = 0u; s_sub[tid] = 0u; s_prefix[tid] = 0u; s_mask[tid] = 0u;
        s_need[tid] = ok ? top : 0; s_cand_len[tid] = 0; s_win_len[tid] = 0; s_mode[tid] = 0;
        if (ok && nb <= top) { count[r] = en; sparse[r] = 0; }
    }
    fn_lds_sync();
    if (tid == 0) {
        int mx = 0;
        for (int i = 0; i < kBQ; ++i) if (s_nb[i] > top && s_nb[i] > mx) mx = s_nb[i];
        s_max_nb = mx;
    }
    fn_lds_sync();
    const int max_nb = s_max_nb;
    if (max_nb == 0) return;

    frag_t qf[8];
    const int q_h = l_id & 3;
    const int my_ri = 4 * strip + (l_id >> 2);
    const int my_r = r0 + my_ri;
    const int my_nb = s_nb[my_ri];
    const bool q_live = my_r < rows && my_nb > top;
    const long long q_base = (static_cast<long long>(q_live ? my_r : 0) * kHeads + q_h) * kDims + 8 * l_hi;
    if (q_is_16) {
        const uint16_t* q16 = static_cast<const uint16_t*>(q) + q_base;
#pragma unroll
        for (int ks = 0; ks < 8; ++ks)
            qf[ks] = __builtin_bit_cast(frag_t, q_live ? *fn_gl<tf_fn_u32x4>(q16 + 16 * ks) : tf_fn_u32x4{0, 0, 0, 0});
    } else {
        const float* qrow = static_cast<const float*>(q) + q_base;
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            float v[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            if (q_live) {
                const float4 a = *fn_gl<float4>(qrow + 16 * ks), b = *fn_gl<float4>(qrow + 16 * ks + 4);
                v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w;
                v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
            }
            qf[ks] = T::pack8(v);
        }
    }

    const uint16_t* p16 = static_cast<const uint16_t*>(pooled);
    const float inv_sqrt_d = 1.0f / sqrtf(static_cast<float>(kDims));
    const bool leader = (l_id & 3) == 0;
    const int ld_b = tid >> 4;
    const int ld_c = tid & 15;

    auto fetch_k = [&](int b0, tf_fn_u32x4 dst[4]) __attribute__((always_inline)) {
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int b = b0 + 16 * it + ld_b;
            dst[it] = b < max_nb ? *fn_gl<tf_fn_u32x4>(p16 + static_cast<long long>(b) * kDims + 8 * ld_c)
                                 : tf_fn_u32x4{0, 0, 0, 0};
        }
    };
    auto stash_k = [&](const tf_fn_u32x4 src[4]) __attribute__((always_inline)) {
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int kk = 16 * it + ld_b;
            sK[kk * 16 + (ld_c ^ (kk & 7))] = src[it];
        }
    };

    // Software-pipelined full pass over [0..max_nb) calling emit(b, key) on leader lanes.
    auto run_pass = [&](auto emit) __attribute__((always_inline)) {
        tf_fn_u32x4 kbuf[4];
        fetch_k(0, kbuf);
        const int kb0 = 32 * khalf;
        for (int b0 = 0; b0 < max_nb; b0 += kBK) {
            stash_k(kbuf);
            fn_lds_sync();
            if (b0 + kBK < max_nb) fetch_k(b0 + kBK, kbuf);
            tf_fn_f32x8 acc0 = tf_fn_f32x8{};
            tf_fn_f32x8 acc1 = tf_fn_f32x8{};
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                const int dc = 2 * ks + l_hi;
                const frag_t kf0 = __builtin_bit_cast(frag_t, sK[(kb0 + l_id) * 16 + (dc ^ (l_id & 7))]);
                const frag_t kf1 = __builtin_bit_cast(frag_t, sK[(kb0 + 16 + l_id) * 16 + (dc ^ (l_id & 7))]);
                acc0 = T::mma(kf0, qf[ks], acc0);
                acc1 = T::mma(kf1, qf[ks], acc1);
            }
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                float v0 = fmaxf(acc0[e], 0.f);
                v0 += __shfl_xor(v0, 1, 32);
                v0 += __shfl_xor(v0, 2, 32);
                float v1 = fmaxf(acc1[e], 0.f);
                v1 += __shfl_xor(v1, 1, 32);
                v1 += __shfl_xor(v1, 2, 32);
                if (leader && q_live) {
                    const int b_a = b0 + kb0 + 8 * l_hi + e;
                    const int b_b = b_a + 16;
                    if (b_a < my_nb) emit(b_a, fn_idx_order(v0 * inv_sqrt_d));
                    if (b_b < my_nb) emit(b_b, fn_idx_order(v1 * inv_sqrt_d));
                }
            }
            fn_lds_sync();
        }
    };

    // PASS 1: Coarse 240-bin histogram in LDS (bin 0 = exact 0.0f is skipped to avoid LDS atomic contention).
    for (int i = tid; i < kBQ * kBins; i += 256) scratch.hist[i / kBins][i % kBins] = 0u;
    fn_lds_sync();
    run_pass([&](int, uint32_t key) __attribute__((always_inline)) {
        if (key > 0x80000000u) atomicAdd(&scratch.hist[my_ri][fn_idx_coarse_bin(key)], 1u);
    });

    if (tid == 0) {
        s_need_sub = 0;
        s_need_radix = 0;
    }
    fn_lds_sync();
    for (int rj = 0; rj < 2; ++rj) {
        const int ri = 2 * wave + rj;
        if (s_nb[ri] <= top) continue;
        uint32_t bin = 0u;
        int above = 0, cnt = 0;
        fn_idx_pick_bin_wave(scratch.hist[ri], kBins, top, lane, bin, above, cnt);
        if (lane == 0) {
            if (cnt == 0) {
                // Fewer than `top` positive blocks: exact cutoff is 0.0f (0x80000000u), resolved inline in Pass 2!
                s_cbin[ri] = 0u;
                s_prefix[ri] = 0x80000000u;
                s_need[ri] = top - above;
                s_mode[ri] = 3;
            } else {
                s_cbin[ri] = bin;
                s_need[ri] = top - above;
                if (cnt > kCandCap) {
                    if (bin >= 2u && bin <= 238u) { s_mode[ri] = 1; atomicOr(&s_need_sub, 1); }
                    else { s_mode[ri] = 2; atomicOr(&s_need_radix, 1); }
                }
            }
        }
    }
    fn_lds_sync();

    // Optional single 7-bit sub-bin refinement (narrows a [2..238] coarse bin by 128x via bits 13..19).
    if (s_need_sub != 0) {
        for (int i = tid; i < kBQ * 128; i += 256) scratch.hist[i >> 7][i & 127] = 0u;
        fn_lds_sync();
        const uint32_t my_cb = s_cbin[my_ri];
        const int my_m = s_mode[my_ri];
        run_pass([&](int, uint32_t key) __attribute__((always_inline)) {
            if (my_m == 1 && fn_idx_coarse_bin(key) == my_cb) {
                atomicAdd(&scratch.hist[my_ri][(key >> 13) & 127u], 1u);
            }
        });
        for (int rj = 0; rj < 2; ++rj) {
            const int ri = 2 * wave + rj;
            if (s_nb[ri] <= top || s_mode[ri] != 1) continue;
            uint32_t sub = 0u;
            int above = 0, cnt = 0;
            fn_idx_pick_bin_wave(scratch.hist[ri], 128, s_need[ri], lane, sub, above, cnt);
            if (lane == 0) {
                s_sub[ri] = sub;
                s_need[ri] -= above;
                if (cnt > kCandCap) {
                    s_mode[ri] = 2;
                    atomicOr(&s_need_radix, 1);
                }
            }
        }
        fn_lds_sync();
    }

    // Rare fallback (only when >120 blocks share the exact 19-bit prefix or fall in tiny bin 1 / overflow bin 239).
    if (s_need_radix != 0) {
        if (tid < kBQ && s_mode[tid] == 2) {
            s_prefix[tid] = 0u;
            s_mask[tid] = 0u;
            s_need[tid] = top;
        }
        fn_lds_sync();
        static constexpr int kShifts[5] = {25, 18, 12, 6, 0};
        static constexpr uint32_t kMasks[5] = {127u, 127u, 63u, 63u, 63u};
        static constexpr int kNBins[5] = {128, 128, 64, 64, 64};
        for (int pass = 0; pass < 5; ++pass) {
            const int sh = kShifts[pass];
            const uint32_t bm = kMasks[pass];
            const int nb_p = kNBins[pass];
            for (int i = tid; i < kBQ * nb_p; i += 256) scratch.hist[i / nb_p][i % nb_p] = 0u;
            fn_lds_sync();
            const uint32_t my_pre = s_prefix[my_ri];
            const uint32_t my_msk = s_mask[my_ri];
            const int my_m = s_mode[my_ri];
            run_pass([&](int, uint32_t key) __attribute__((always_inline)) {
                if (my_m == 2 && (key & my_msk) == my_pre) atomicAdd(&scratch.hist[my_ri][(key >> sh) & bm], 1u);
            });
            if (tid == 0) s_need_radix = 0;
            fn_lds_sync();
            for (int rj = 0; rj < 2; ++rj) {
                const int ri = 2 * wave + rj;
                if (s_nb[ri] <= top || s_mode[ri] != 2) continue;
                uint32_t bin = 0u;
                int above = 0, cnt = 0;
                fn_idx_pick_bin_wave(scratch.hist[ri], nb_p, s_need[ri], lane, bin, above, cnt);
                if (lane == 0) {
                    s_prefix[ri] |= (bin << sh);
                    s_mask[ri] |= (bm << sh);
                    s_need[ri] -= above;
                    if (cnt > kCandCap && pass < 4) atomicOr(&s_need_radix, 1);
                    if (pass == 4 && cnt > kCandCap) s_mode[ri] = 3;  // exact multi-way tie at cut_key
                }
            }
            fn_lds_sync();
            if (s_need_radix == 0) break;
        }
    }

    // PASS 2: Collect definite winners (> cutoff) into keys[r] and cutoff candidates into LDS. Exact-tie rows (s_mode == 3, including exact 0.0f cutoffs) are resolved inline in the same single pass!
    const uint32_t my_cb = s_cbin[my_ri];
    const uint32_t my_sub = s_sub[my_ri];
    const uint32_t my_pre = s_prefix[my_ri];
    const uint32_t my_msk = s_mask[my_ri];
    const int my_m = s_mode[my_ri];
    int* my_row_keys = q_live ? (keys + static_cast<long long>(my_r) * key_stride) : nullptr;

    int any_tie = 0;
    for (int i = 0; i < kBQ; ++i) any_tie |= (s_mode[i] == 3 ? 1 : 0);

    auto emit_pass2 = [&](int b, uint32_t key, int b0) __attribute__((always_inline)) {
        if (my_m == 0) {
            const uint32_t cb = fn_idx_coarse_bin(key);
            if (cb > my_cb) my_row_keys[atomicAdd(&s_win_len[my_ri], 1)] = b;
            else if (cb == my_cb) {
                const int pos = atomicAdd(&s_cand_len[my_ri], 1);
                if (pos < kCandCap) { scratch.cand.ck[my_ri][pos] = key; scratch.cand.cid[my_ri][pos] = b; }
            }
        } else if (my_m == 1) {
            const uint32_t cb = fn_idx_coarse_bin(key);
            if (cb > my_cb) my_row_keys[atomicAdd(&s_win_len[my_ri], 1)] = b;
            else if (cb == my_cb) {
                const uint32_t sb = (key >> 13) & 127u;
                if (sb > my_sub) my_row_keys[atomicAdd(&s_win_len[my_ri], 1)] = b;
                else if (sb == my_sub) {
                    const int pos = atomicAdd(&s_cand_len[my_ri], 1);
                    if (pos < kCandCap) { scratch.cand.ck[my_ri][pos] = key; scratch.cand.cid[my_ri][pos] = b; }
                }
            }
        } else if (my_m == 2) {
            const uint32_t km = key & my_msk;
            if (km > my_pre) my_row_keys[atomicAdd(&s_win_len[my_ri], 1)] = b;
            else if (km == my_pre) {
                const int pos = atomicAdd(&s_cand_len[my_ri], 1);
                if (pos < kCandCap) { scratch.cand.ck[my_ri][pos] = key; scratch.cand.cid[my_ri][pos] = b; }
            }
        } else {
            if (key > my_pre) my_row_keys[atomicAdd(&s_win_len[my_ri], 1)] = b;
            else if (key == my_pre) atomicOr(&s_tie_mask[my_ri][(b - b0) >> 5], 1u << ((b - b0) & 31));
        }
    };

    // Single pipelined Pass 2: handles normal rows (s_mode 0/1/2) and exact-tie rows (s_mode 3, incl. 0.0f) together!
    {
        tf_fn_u32x4 kbuf[4];
        fetch_k(0, kbuf);
        const int kb0 = 32 * khalf;
        for (int b0 = 0; b0 < max_nb; b0 += kBK) {
            if (any_tie != 0 && tid < kBQ * 2) s_tie_mask[tid >> 1][tid & 1] = 0u;
            stash_k(kbuf);
            fn_lds_sync();
            if (b0 + kBK < max_nb) fetch_k(b0 + kBK, kbuf);
            tf_fn_f32x8 acc0 = tf_fn_f32x8{}, acc1 = tf_fn_f32x8{};
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                const int dc = 2 * ks + l_hi;
                const frag_t kf0 = __builtin_bit_cast(frag_t, sK[(kb0 + l_id) * 16 + (dc ^ (l_id & 7))]);
                const frag_t kf1 = __builtin_bit_cast(frag_t, sK[(kb0 + 16 + l_id) * 16 + (dc ^ (l_id & 7))]);
                acc0 = T::mma(kf0, qf[ks], acc0);
                acc1 = T::mma(kf1, qf[ks], acc1);
            }
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                float v0 = fmaxf(acc0[e], 0.f);
                v0 += __shfl_xor(v0, 1, 32);
                v0 += __shfl_xor(v0, 2, 32);
                float v1 = fmaxf(acc1[e], 0.f);
                v1 += __shfl_xor(v1, 1, 32);
                v1 += __shfl_xor(v1, 2, 32);
                if (leader && q_live) {
                    const int b_a = b0 + kb0 + 8 * l_hi + e, b_b = b_a + 16;
                    if (b_a < my_nb) emit_pass2(b_a, fn_idx_order(v0 * inv_sqrt_d), b0);
                    if (b_b < my_nb) emit_pass2(b_b, fn_idx_order(v1 * inv_sqrt_d), b0);
                }
            }
            fn_lds_sync();
            if (any_tie != 0) {
                for (int rj = 0; rj < 2; ++rj) {
                    const int ri = 2 * wave + rj;
                    if (s_mode[ri] != 3 || s_cand_len[ri] >= s_need[ri]) continue;
                    const uint32_t m0 = s_tie_mask[ri][0], m1 = s_tie_mask[ri][1], lm = (1u << lane) - 1u;
                    const int have = s_cand_len[ri], want = s_need[ri], w0 = top - want;
                    int* rk = keys + static_cast<long long>(r0 + ri) * key_stride;
                    const int p0 = __popc(m0 & lm), c0 = __popc(m0), p1 = __popc(m1 & lm);
                    if (((m0 >> lane) & 1u) && have + p0 < want) rk[w0 + have + p0] = b0 + lane;
                    if (((m1 >> lane) & 1u) && have + c0 + p1 < want) rk[w0 + have + c0 + p1] = b0 + 32 + lane;
                    if (lane == 0) s_cand_len[ri] = min(want, have + c0 + __popc(m1));
                }
                fn_lds_sync();
            }
        }
    }

    // Finalize all 16 rows: 8 waves process 2 rows each IN PARALLEL, reusing 16 KiB sK as sort buffer (8 x 512 ints).
    int* s_sort = reinterpret_cast<int*>(sK);
    int* my_sort = s_sort + wave * 512;
    for (int rj = 0; rj < 2; ++rj) {
        const int ri = 2 * wave + rj;
        const int nb = s_nb[ri];
        if (nb <= top) continue;
        const int r = r0 + ri;
        const int en = s_end[ri];
        int* rk = keys + static_cast<long long>(r) * key_stride;
        const int wlen = s_win_len[ri];
        const int need = s_need[ri];
        if (s_mode[ri] != 3 && need > 0) {
            fn_idx_select_cand_wave(scratch.cand.ck[ri], scratch.cand.cid[ri], s_cand_len[ri], need, lane, rk, wlen,
                                    my_sort);
        }
        for (int i = lane; i < top; i += 32) my_sort[i] = rk[i];
        __builtin_amdgcn_wave_barrier();
        for (int i = top + lane; i < 512; i += 32) my_sort[i] = 0x7fffffff;
        __builtin_amdgcn_wave_barrier();
        fn_idx_sort512_wave(my_sort, lane);
        for (int i = lane; i < top; i += 32) {
            const int b = my_sort[i];
            if (ratio == 4) {
                *reinterpret_cast<int4*>(rk + 4 * i) = make_int4(4 * b, 4 * b + 1, 4 * b + 2, 4 * b + 3);
            } else {
                for (int j = 0; j < ratio; ++j) rk[i * ratio + j] = b * ratio + j;
            }
        }
        const int tail0 = nb * ratio;
        for (int k = tail0 + lane; k < en; k += 32) rk[top * ratio + k - tail0] = k;
        if (lane == 0) {
            count[r] = top * ratio + en - tail0;
            sparse[r] = 1;
        }
    }
}

#endif  // TF_DEVICE_WMMA_GFX12

extern "C" __global__ void __launch_bounds__(256, 2)
tf_fn_idx_prefill_wmma12_bf16(const void* __restrict__ q, const void* __restrict__ pooled,
                              const int* __restrict__ complete, const int* __restrict__ ends, int* __restrict__ keys,
                              long long key_stride, int* __restrict__ count, int* __restrict__ sparse, int rows,
                              int top, int ratio, int q_is_16) {
#if TF_DEVICE_WMMA_GFX12
    fn_idx_prefill_wmma12_body<2>(q, pooled, complete, ends, keys, key_stride, count, sparse, rows, top, ratio, q_is_16);
#else
    (void)q; (void)pooled; (void)complete; (void)ends; (void)keys; (void)key_stride; (void)count; (void)sparse;
    (void)rows; (void)top; (void)ratio; (void)q_is_16;
    __builtin_trap();
#endif
}

extern "C" __global__ void __launch_bounds__(256, 2)
tf_fn_idx_prefill_wmma12_f16(const void* __restrict__ q, const void* __restrict__ pooled,
                             const int* __restrict__ complete, const int* __restrict__ ends, int* __restrict__ keys,
                             long long key_stride, int* __restrict__ count, int* __restrict__ sparse, int rows,
                             int top, int ratio, int q_is_16) {
#if TF_DEVICE_WMMA_GFX12
    fn_idx_prefill_wmma12_body<1>(q, pooled, complete, ends, keys, key_stride, count, sparse, rows, top, ratio, q_is_16);
#else
    (void)q; (void)pooled; (void)complete; (void)ends; (void)keys; (void)key_stride; (void)count; (void)sparse;
    (void)rows; (void)top; (void)ratio; (void)q_is_16;
    __builtin_trap();
#endif
}

}  // namespace
