// MXFP8 x MXFP4 grouped prompt kernels: quantizer, SwiGLU up, column-grouped down, and L2-fused down+combine.
#pragma once

#include "common/l2_policy.cuh"
#include "mma4_mxf8.cuh"

namespace tf_ck_mxf8 {

constexpr int PM = 128, PN = 128, PSTAGES = 3;

// One 64-input (2 x k32) stage: swizzled MXFP8 activations, UE8M0 row scales, two 64-col MXFP4 tiles and scales.
struct Stage {
    uint4 a[PM][4];
    uint8_t sa[PM][2];
    uint32_t b[2][2][256];
    uint8_t sb[2][2][64];
};

// Reused shared epilogue buffer for SwiGLU + per-32 MXFP8 re-quantization (fits inside PSTAGES * sizeof(Stage)).
struct EpiBuf {
    float val[PM][64];
    float amax16[PM][4];
};

// Reused shared scratch for warp-level sorted combine (zero local stack spill).
struct CombBuf {
    int ord[8][16];
    int eid[8][16];
    float wr[8][16];
};

union Shared {
    Stage st[PSTAGES];
    EpiBuf epi;
    CombBuf comb;
};

static_assert(sizeof(Shared) <= 49152, "MXFP8 prompt shared memory must fit within 48 KiB static limit");

// Check whether plan item `it` is the only tile for expert `e` (single-tile weights stream with evict_first).
__device__ __forceinline__ bool is_single_tile(const int* __restrict__ items, int it, int n_items, int e) {
    const bool prev_same = it > 0 && __ldg(items + 3 * (it - 1)) == e;
    const bool next_same = it + 1 < n_items && __ldg(items + 3 * (it + 1)) == e;
    return !prev_same && !next_same;
}

// Compute one 128-row x (64 or 128)-col MXFP8 x MXFP4 tile into warp accumulators; SWIGLU folds gate/up per CTA.
template <bool SWIGLU>
__device__ __forceinline__ void tile_gemm(Shared& sh, const uint8_t* __restrict__ codes,
                                          const uint8_t* __restrict__ xs, int slots, const uint32_t* __restrict__ w,
                                          const uint8_t* __restrict__ ws, const float* __restrict__ alpha, int K,
                                          int nb_w, int tile0, int nb_group, int e, int first, int cnt, int u_ct,
                                          uint64_t l2_act, uint64_t l2_w, const int* __restrict__ members,
                                          float (&acc)[4][4][4]) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
    const int wm = warp >> 2, wn = warp & 3;
    const int KG = K / 64;
    const int ch = tid & 3, r_base = tid >> 2, bt = tid >> 7, bq = tid & 127;
    const int lrow = (lane & 7) + ((lane >> 3) & 1) * 8, lchunk = lane >> 4;
    const uint8_t* a_src[2];
    const uint8_t* sa_src[2];
#pragma unroll
    for (int c = 0; c < 2; ++c) {
        const int r = r_base + c * 64;
        const int pair = r < cnt ? __ldg(members + first + r) : 0;
        const size_t xr = slots ? pair / slots : pair;
        a_src[c] = codes + xr * K + ch * 16;
        sa_src[c] = xs + xr * (K / 32);
    }
    const int local_tile = SWIGLU ? (u_ct * 2 + bt) : min(u_ct * 2 + bt, nb_group - 1);
    const size_t tile = static_cast<size_t>(e) * nb_w + tile0 + local_tile;
    const uint4* b_src = reinterpret_cast<const uint4*>(w) + tile * KG * 128 + bq;
    const uint4* sb_src = reinterpret_cast<const uint4*>(ws) + tile * KG * 8 + bq;
    const bool stream_w = l2_w != 0ull;
    auto load_async = [&](int stage, int kg) {
        Stage& p = sh.st[stage];
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            const int r = r_base + c * 64;
            qmm_frag::cp16z(&p.a[r][mma4::chunk<mma4::A8>(r, ch)], a_src[c] + kg * 64, true);
        }
        if (stream_w) {
            tf_common::cp16_l2(reinterpret_cast<uint4*>(p.b[bt]) + bq, b_src + kg * 128, true, l2_w);
            if (bq < 8) tf_common::cp16_l2(reinterpret_cast<uint4*>(p.sb[bt]) + bq, sb_src + kg * 8, true, l2_w);
        } else {
            qmm_frag::cp16z(reinterpret_cast<uint4*>(p.b[bt]) + bq, b_src + kg * 128, true);
            if (bq < 8) qmm_frag::cp16z(reinterpret_cast<uint4*>(p.sb[bt]) + bq, sb_src + kg * 8, true);
        }
    };
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.0f;
#pragma unroll
    for (int s = 0; s < PSTAGES - 1; ++s) {
        if (s < KG) {
            load_async(s, s);
            if (ch == 0) {
#pragma unroll
                for (int c = 0; c < 2; ++c)
                    *reinterpret_cast<uint16_t*>(sh.st[s].sa[r_base + c * 64]) =
                        __ldg(reinterpret_cast<const uint16_t*>(sa_src[c] + s * 2));
            }
        }
        qmm_frag::commit();
    }
    const bool cols = SWIGLU ? true : (u_ct * PN + wn * 32 < nb_group * 64);
    for (int step = 0; step < KG; ++step) {
        qmm_frag::wait<PSTAGES - 2>();
        __syncthreads();
        const int next = step + PSTAGES - 1;
        uint16_t nsa0 = 0u, nsa1 = 0u;
        if (next < KG) {
            load_async(next % PSTAGES, next);
            if (ch == 0) {
                nsa0 = __ldg(reinterpret_cast<const uint16_t*>(sa_src[0] + next * 2));
                nsa1 = __ldg(reinterpret_cast<const uint16_t*>(sa_src[1] + next * 2));
            }
        }
        qmm_frag::commit();
        if (cols) {
            const Stage& p = sh.st[step % PSTAGES];
            uint16_t sa2[4];
#pragma unroll
            for (int i = 0; i < 4; ++i)
                sa2[i] = *reinterpret_cast<const uint16_t*>(p.sa[wm * 64 + i * 16 + g + (t & 1) * 8]);
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                uint32_t b0[4], b1[4], sb[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int btile = SWIGLU ? (j >> 1) : (wn >> 1);
                    const int nt = SWIGLU ? (wn * 2 + (j & 1)) : ((wn & 1) * 4 + j);
                    const uint32_t packed = p.b[btile][h][nt * 32 + lane];
                    b0[j] = mma4::e2m1x4_to_breg(static_cast<uint16_t>(packed & 0xFFFFu));
                    b1[j] = mma4::e2m1x4_to_breg(static_cast<uint16_t>(packed >> 16));
                    sb[j] = static_cast<uint32_t>(p.sb[btile][h][nt * 8 + g]);
                }
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int r0 = wm * 64 + i * 16;
                    if (r0 >= cnt) break;
                    uint32_t a[4];
                    const int r = r0 + lrow;
                    qmm_frag::ldmatrix4(a, &p.a[r][mma4::chunk<mma4::A8>(r, 2 * h + lchunk)]);
                    const uint32_t sa = h ? static_cast<uint32_t>(sa2[i] >> 8) : static_cast<uint32_t>(sa2[i] & 0xFFu);
#pragma unroll
                    for (int j = 0; j < 4; ++j) mma4::mma_mxf8_e2m1(acc[i][j], a, b0[j], b1[j], sa, sb[j]);
                }
            }
        }
        if (next < KG && ch == 0) {
            Stage& np = sh.st[next % PSTAGES];
            *reinterpret_cast<uint16_t*>(np.sa[r_base]) = nsa0;
            *reinterpret_cast<uint16_t*>(np.sa[r_base + 64]) = nsa1;
        }
    }
    qmm_frag::wait<0>();
    if (alpha && cols) {
        const float al0 = SWIGLU ? __ldg(alpha + 2 * e) : __ldg(alpha + e);
        const float al1 = SWIGLU ? __ldg(alpha + 2 * e + 1) : al0;
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float al = (SWIGLU && j >= 2) ? al1 : al0;
#pragma unroll
                for (int c = 0; c < 4; ++c) acc[i][j][c] *= al;
            }
    }
}

// Deterministic ascending-(expert_id, slot) combine of one column group from L2-resident dout, vectorized float4.
__device__ __noinline__ void combine_col_group(CombBuf& comb, float* __restrict__ dout_cg, void* __restrict__ out,
                                               int out_f32, int N, int col_start, int cg_cols, int cg_valid,
                                               int tokens, int topk, const int* __restrict__ picks,
                                               const float* __restrict__ weights, uint64_t l2_stream) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int n_fast = topk <= 16 ? topk : 0;
    for (int tok = warp; tok < tokens; tok += 8) {
        if (n_fast > 0) {
            if (lane == 0) {
                for (int s = 0; s < n_fast; ++s) {
                    comb.eid[warp][s] = __ldg(picks + static_cast<size_t>(tok) * topk + s);
                    comb.wr[warp][s] = weights ? __ldg(weights + static_cast<size_t>(tok) * topk + s) : 1.0f;
                    comb.ord[warp][s] = s;
                }
                for (int a = 1; a < n_fast; ++a) {
                    const int key_s = comb.ord[warp][a], key_e = comb.eid[warp][key_s];
                    int b = a - 1;
                    while (b >= 0 && (comb.eid[warp][comb.ord[warp][b]] > key_e ||
                                      (comb.eid[warp][comb.ord[warp][b]] == key_e && comb.ord[warp][b] > key_s))) {
                        comb.ord[warp][b + 1] = comb.ord[warp][b];
                        --b;
                    }
                    comb.ord[warp][b + 1] = key_s;
                }
            }
            __syncwarp();
        }
        for (int c0 = 0; c0 < cg_valid; c0 += 128) {
            const int c = c0 + lane * 4;
            if (c >= cg_valid) continue;
            float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (n_fast > 0) {
                for (int k = 0; k < n_fast; ++k) {
                    const int slot = comb.ord[warp][k];
                    const size_t pair = static_cast<size_t>(tok) * topk + slot;
                    float* ptr = dout_cg + pair * cg_cols + c;
                    const uint4 raw = tf_common::ld_global_l2(reinterpret_cast<const uint4*>(ptr), l2_stream);
                    const float4 v = *reinterpret_cast<const float4*>(&raw);
                    const float wv = comb.wr[warp][slot];
                    acc.x = __fadd_rn(acc.x, weights ? __fmul_rn(v.x, wv) : v.x);
                    acc.y = __fadd_rn(acc.y, weights ? __fmul_rn(v.y, wv) : v.y);
                    acc.z = __fadd_rn(acc.z, weights ? __fmul_rn(v.z, wv) : v.z);
                    acc.w = __fadd_rn(acc.w, weights ? __fmul_rn(v.w, wv) : v.w);
                }
            } else {
                int prev_e = -2147483647 - 1, prev_s = -1;
                for (int k = 0; k < topk; ++k) {
                    int best_e = 2147483647, best_s = -1;
                    for (int s = 0; s < topk; ++s) {
                        const int e = __ldg(picks + static_cast<size_t>(tok) * topk + s);
                        const bool after_prev = e > prev_e || (e == prev_e && s > prev_s);
                        const bool better = e < best_e || (e == best_e && s < best_s);
                        if (after_prev && (best_s < 0 || better)) {
                            best_e = e;
                            best_s = s;
                        }
                    }
                    prev_e = best_e;
                    prev_s = best_s;
                    const size_t pair = static_cast<size_t>(tok) * topk + best_s;
                    float* ptr = dout_cg + pair * cg_cols + c;
                    const uint4 raw = tf_common::ld_global_l2(reinterpret_cast<const uint4*>(ptr), l2_stream);
                    const float4 v = *reinterpret_cast<const float4*>(&raw);
                    const float wv = weights ? __ldg(weights + pair) : 1.0f;
                    acc.x = __fadd_rn(acc.x, weights ? __fmul_rn(v.x, wv) : v.x);
                    acc.y = __fadd_rn(acc.y, weights ? __fmul_rn(v.y, wv) : v.y);
                    acc.z = __fadd_rn(acc.z, weights ? __fmul_rn(v.z, wv) : v.z);
                    acc.w = __fadd_rn(acc.w, weights ? __fmul_rn(v.w, wv) : v.w);
                }
            }
            const size_t dst = static_cast<size_t>(tok) * N + col_start + c;
            if (out_f32) {
                *reinterpret_cast<float4*>(static_cast<float*>(out) + dst) = acc;
            } else {
                __nv_bfloat162* dst2 = reinterpret_cast<__nv_bfloat162*>(static_cast<__nv_bfloat16*>(out) + dst);
                dst2[0] = __floats2bfloat162_rn(acc.x, acc.y);
                dst2[1] = __floats2bfloat162_rn(acc.z, acc.w);
            }
        }
    }
}

}  // namespace tf_ck_mxf8

// BF16 [M, K] (stride ldx) -> row-major E4M3 codes [M, K] and per-32 UE8M0 scales [M, K/32]; 4 threads per 32-block.
extern "C" __global__ void __launch_bounds__(128)
    tf_ck_mxf8_quant(const __nv_bfloat16* __restrict__ x, int ldx, int M, int K, uint8_t* __restrict__ codes,
                     uint8_t* __restrict__ scales) {
    tf_common::pdl_wait();
    const long long tid = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    const long long total = static_cast<long long>(M) * (K / 8);
    const bool active = tid < total;
    const int q = static_cast<int>(tid & 3);
    const long long blk_idx = tid >> 2;
    const int nblk = K / 32;
    const int row = static_cast<int>(blk_idx / nblk);
    const int blk = static_cast<int>(blk_idx - static_cast<long long>(row) * nblk);
    float f[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float amax = 0.0f;
    if (active) {
        const uint4 raw = *reinterpret_cast<const uint4*>(x + static_cast<size_t>(row) * ldx + blk * 32 + q * 8);
        tf_ck4::unpack8(raw, f);
#pragma unroll
        for (int i = 0; i < 8; ++i) amax = tf_ck4::max_nan(amax, fabsf(f[i]));
    }
    amax = tf_ck4::max_nan(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = tf_ck4::max_nan(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    if (active) {
        const uint8_t sf = mma4::act_quant_mxf8_scale(amax);
        const float inv = mma4::ue8m0_inv_scale(sf);
        uint32_t w0 = 0u, w1 = 0u;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            w0 |= static_cast<uint32_t>(__nv_cvt_float_to_fp8(f[i] * inv, __NV_SATFINITE, __NV_E4M3)) << (8 * i);
            w1 |= static_cast<uint32_t>(__nv_cvt_float_to_fp8(f[i + 4] * inv, __NV_SATFINITE, __NV_E4M3)) << (8 * i);
        }
        *reinterpret_cast<uint2*>(codes + static_cast<size_t>(row) * K + blk * 32 + q * 8) = make_uint2(w0, w1);
        if (q == 0) scales[static_cast<size_t>(row) * nblk + blk] = sf;
    }
    tf_common::pdl_launch();
}

// MXFP8 acts x MXFP4 interleaved gate+up -> SwiGLU (+ optional routing weight) + per-32 MXFP8 re-quant epilogue.
extern "C" __global__ void __launch_bounds__(256)
    tf_ck_mxf8_up_swiglu_prompt(const uint8_t* __restrict__ codes, const uint8_t* __restrict__ xs, int slots,
                                const uint32_t* __restrict__ w, const uint8_t* __restrict__ ws,
                                const float* __restrict__ alpha, const float* __restrict__ weights, int K, int N,
                                const int* __restrict__ items, const int* __restrict__ counts,
                                const int* __restrict__ members, uint8_t* __restrict__ out,
                                uint8_t* __restrict__ out_scales, float limit) {
    using namespace tf_ck_mxf8;
    __shared__ __align__(128) Shared sh;
    const uint64_t l2_act = tf_common::l2_evict_last_policy();
    const uint64_t l2_w_stream = tf_common::l2_evict_first_policy();
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
    const int wm = warp >> 2, wn = warp & 3;
    const int NT = N / 64, nb_w = 2 * NT;
    tf_common::pdl_wait();
    const int n_items = __ldg(counts);
    const int units = n_items * NT;
    for (int unit = blockIdx.x; unit < units; unit += gridDim.x) {
        const int it = unit / NT, u_ct = unit - it * NT;
        const int e = __ldg(items + 3 * it), first = __ldg(items + 3 * it + 1), cnt = __ldg(items + 3 * it + 2);
        const uint64_t l2_w = is_single_tile(items, it, n_items, e) ? l2_w_stream : 0ull;
        float acc[4][4][4];
        tile_gemm<true>(sh, codes, xs, slots, w, ws, alpha, K, nb_w, 0, nb_w, e, first, cnt, u_ct, l2_act, l2_w,
                        members, acc);
        __syncthreads();
#pragma unroll
        for (int i = 0; i < 4; ++i) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int r = wm * 64 + i * 16 + g + h * 8;
                const bool valid = r < cnt;
                float amax = 0.0f;
                if (valid) {
                    const float rw = weights ? __ldg(weights + __ldg(members + first + r)) : 1.0f;
#pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        const float y0 = tf_ck4::swiglu(acc[i][j][2 * h], acc[i][2 + j][2 * h], limit) * rw;
                        const float y1 = tf_ck4::swiglu(acc[i][j][2 * h + 1], acc[i][2 + j][2 * h + 1], limit) * rw;
                        sh.epi.val[r][wn * 16 + j * 8 + 2 * t] = y0;
                        sh.epi.val[r][wn * 16 + j * 8 + 2 * t + 1] = y1;
                        amax = tf_ck4::max_nan(amax, tf_ck4::max_nan(fabsf(y0), fabsf(y1)));
                    }
                }
                amax = tf_ck4::max_nan(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
                amax = tf_ck4::max_nan(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
                if (valid && t == 0) sh.epi.amax16[r][wn] = amax;
            }
        }
        __syncthreads();
        if (unit + gridDim.x >= units) tf_common::pdl_launch();
        const int r = tid >> 1, b = tid & 1;
        if (r < cnt) {
            const size_t row = __ldg(members + first + r);
            const float amax = tf_ck4::max_nan(sh.epi.amax16[r][2 * b], sh.epi.amax16[r][2 * b + 1]);
            const uint8_t sf = mma4::act_quant_mxf8_scale(amax);
            const float inv = mma4::ue8m0_inv_scale(sf);
            uint32_t out_w[8];
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                uint32_t pk = 0u;
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const float v = sh.epi.val[r][32 * b + 4 * k + q];
                    pk |= static_cast<uint32_t>(__nv_cvt_float_to_fp8(v * inv, __NV_SATFINITE, __NV_E4M3)) << (8 * q);
                }
                out_w[k] = pk;
            }
            uint4* dst = reinterpret_cast<uint4*>(out + row * N + u_ct * 64 + 32 * b);
            tf_common::st_global_l2(dst, make_uint4(out_w[0], out_w[1], out_w[2], out_w[3]), l2_act);
            tf_common::st_global_l2(dst + 1, make_uint4(out_w[4], out_w[5], out_w[6], out_w[7]), l2_act);
            out_scales[row * (N / 32) + u_ct * 2 + b] = sf;
        }
        __syncthreads();
    }
    if (blockIdx.x >= units) tf_common::pdl_launch();
}

// MXFP8 intermediate x MXFP4 down -> BF16 or FP32 over column group [col0, col0 + cols) with stride out_ld.
extern "C" __global__ void __launch_bounds__(256)
    tf_ck_mxf8_down_prompt(const uint8_t* __restrict__ codes, const uint8_t* __restrict__ xs, int slots,
                           const uint32_t* __restrict__ w, const uint8_t* __restrict__ ws,
                           const float* __restrict__ alpha, int K, int N, int col0, int cols, int out_ld, int out_f32,
                           const int* __restrict__ items, const int* __restrict__ counts,
                           const int* __restrict__ members, void* __restrict__ out) {
    using namespace tf_ck_mxf8;
    __shared__ __align__(128) Shared sh;
    const uint64_t l2_act = tf_common::l2_evict_last_policy();
    const uint64_t l2_w_stream = tf_common::l2_evict_first_policy();
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
    const int wm = warp >> 2, wn = warp & 3;
    const int nb_w = N / 64, tile0 = col0 / 64, nb_g = cols / 64, NT = (nb_g + 1) / 2;
    tf_common::pdl_wait();
    const int n_items = __ldg(counts);
    const int units = n_items * NT;
    for (int unit = blockIdx.x; unit < units; unit += gridDim.x) {
        const int it = unit / NT, u_ct = unit - it * NT;
        const int e = __ldg(items + 3 * it), first = __ldg(items + 3 * it + 1), cnt = __ldg(items + 3 * it + 2);
        const uint64_t l2_w = is_single_tile(items, it, n_items, e) ? l2_w_stream : 0ull;
        float acc[4][4][4];
        tile_gemm<false>(sh, codes, xs, slots, w, ws, alpha, K, nb_w, tile0, nb_g, e, first, cnt, u_ct, l2_act, l2_w,
                         members, acc);
        if (unit + gridDim.x >= units) tf_common::pdl_launch();
        if (u_ct * PN + wn * 32 < cols) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int r = wm * 64 + i * 16 + g + h * 8;
                    if (r >= cnt) continue;
                    const size_t dst = static_cast<size_t>(__ldg(members + first + r)) * out_ld;
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int col = u_ct * PN + wn * 32 + j * 8 + 2 * t;
                        const float v0 = acc[i][j][2 * h], v1 = acc[i][j][2 * h + 1];
                        if (out_f32) {
                            *reinterpret_cast<float2*>(static_cast<float*>(out) + dst + col) = make_float2(v0, v1);
                        } else {
                            *reinterpret_cast<__nv_bfloat162*>(static_cast<__nv_bfloat16*>(out) + dst + col) =
                                __floats2bfloat162_rn(v0, v1);
                        }
                    }
                }
            }
        }
        __syncthreads();
    }
    if (blockIdx.x >= units) tf_common::pdl_launch();
}

// Column-block-major MXFP8xMXFP4 down + deterministic ascending-expert-id in-L2 combine with dead dout line discard.
extern "C" __global__ void __launch_bounds__(256)
    tf_ck_mxf8_down_fused_prompt(const uint8_t* __restrict__ codes, const uint8_t* __restrict__ xs,
                                 const uint32_t* __restrict__ w, const uint8_t* __restrict__ ws,
                                 const float* __restrict__ alpha, int K, int N, int cg_cols, int tokens, int topk,
                                 const int* __restrict__ picks, const float* __restrict__ weights,
                                 const int* __restrict__ items, const int* __restrict__ counts,
                                 const int* __restrict__ members, float* __restrict__ dout, int* __restrict__ cg_done,
                                 void* __restrict__ out, int out_f32) {
    using namespace tf_ck_mxf8;
    __shared__ __align__(128) Shared sh;
    __shared__ int done_flag;
    const uint64_t l2_act = tf_common::l2_evict_last_policy();
    const uint64_t l2_w_stream = tf_common::l2_evict_first_policy();
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
    const int wm = warp >> 2, wn = warp & 3;
    const int nb_w = N / 64, n_cg = (N + cg_cols - 1) / cg_cols;
    const size_t pairs = static_cast<size_t>(tokens) * topk;
    tf_common::pdl_wait();
    const int n_items = __ldg(counts);
    if (n_items <= 0 || tokens <= 0 || topk <= 0) {
        tf_common::pdl_launch();
        return;
    }
    int total_units = 0;
    for (int cg = 0; cg < n_cg; ++cg) {
        const int cg_valid = min(cg_cols, N - cg * cg_cols);
        total_units += n_items * (((cg_valid / 64) + 1) / 2);
    }
    for (int unit = blockIdx.x; unit < total_units; unit += gridDim.x) {
        int rem = unit, cg = 0, nt_cg = 0, cg_valid = 0;
        for (; cg < n_cg; ++cg) {
            cg_valid = min(cg_cols, N - cg * cg_cols);
            nt_cg = ((cg_valid / 64) + 1) / 2;
            const int cg_units = n_items * nt_cg;
            if (rem < cg_units) break;
            rem -= cg_units;
        }
        const int it = rem / nt_cg, u_ct = rem - it * nt_cg;
        const int e = __ldg(items + 3 * it), first = __ldg(items + 3 * it + 1), cnt = __ldg(items + 3 * it + 2);
        const uint64_t l2_w = is_single_tile(items, it, n_items, e) ? l2_w_stream : 0ull;
        float acc[4][4][4];
        tile_gemm<false>(sh, codes, xs, 0, w, ws, alpha, K, nb_w, (cg * cg_cols) / 64, cg_valid / 64, e, first, cnt,
                         u_ct, l2_act, l2_w, members, acc);
        float* dout_cg = dout + static_cast<size_t>(cg) * pairs * cg_cols;
        if (u_ct * PN + wn * 32 < cg_valid) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int r = wm * 64 + i * 16 + g + h * 8;
                    if (r >= cnt) continue;
                    const size_t dst = static_cast<size_t>(__ldg(members + first + r)) * cg_cols;
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int col = u_ct * PN + wn * 32 + j * 8 + 2 * t;
                        *reinterpret_cast<float2*>(dout_cg + dst + col) =
                            make_float2(acc[i][j][2 * h], acc[i][j][2 * h + 1]);
                    }
                }
            }
        }
        __threadfence();
        __syncthreads();
        if (tid == 0) done_flag = atomicAdd(cg_done + cg, 1) + 1;
        __syncthreads();
        if (done_flag == n_items * nt_cg) {
            __threadfence();
            combine_col_group(sh.comb, dout_cg, out, out_f32, N, cg * cg_cols, cg_cols, cg_valid, tokens, topk, picks,
                              weights, l2_w_stream);
            __syncthreads();
            if (tid == 0) cg_done[cg] = 0;
        }
        __syncthreads();
    }
    tf_common::pdl_launch();
}
