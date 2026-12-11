// AGX Thor (sm_110a) Dual-Resident 3.25-bpw Hadamard-64 QTIP L=16 HYB-2048 LUT4 Decode MoE Kernels.
// Apache-2.0 clean port of ALDRISE Q4 QTIP kernels adapted directly to TensorFold's grouped routing plan
// (items [max_items*3], counts [2], members [M*8]) and unweighted FP32 slot output s.y [M*slots, 2048].
//
// ZERO sm_12x-only PTX: pure mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 + ldmatrix + dual-FMAF warp-dot.
// Bank-conflict-free 4-KB LUT4 (`sLUT4[256*4]`) on both cnt==1 and cnt>=2 paths.
//
// Verified exact invariants vs ALDRISE `q4_qtip_w13_optA_tp1.bin` & `q4_qtip_w2_353b_tp1.bin`:
//   - Routed experts: 0..255 (shared expert 256 runs separately in TensorFold's slot 8 via cuda_batch_side.zig)
//   - W13_q:  [256, 32(n_blks), 128(k16), 2*BITS_X2] uint4  (tile0 = gate[0..15], tile1 = up[16..31])
//   - W13_rs: [256, 32(n_blks), 32] __half                  (0..15 = gate scale, 16..31 = up scale)
//   - W2_q:   [256, 64(h_blk), 32(k16), 2*BITS_X2] uint4    (tile0 = rows 0..15, tile1 = rows 16..31)
//   - W2_rs:  [256, 2048] __half                            (per-row FP16 scale)
//   - SwiGLU: silu(gate) * up
//   - Had-64: exact Sylvester FWHT-64 with 0.125f normalization
//   - Output: UNWEIGHTED FP32 `y_out[pair * 2048 + h]` (TensorFold hcWriteback / fn_moe_sum multiplies s.wts once!)

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

namespace tf_thor_qtip {

__device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + __expf(-x));
}

__device__ __forceinline__ int32_t ld_cg_i32(const int32_t* ptr) {
    int32_t v;
    asm volatile("ld.global.cg.s32 %0, [%1];" : "=r"(v) : "l"(ptr));
    return v;
}

__device__ __forceinline__ float ld_cg_f32(const float* ptr) {
    float v;
    asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint4 ld_cs_u4(const uint4* ptr) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint4 ld_ca_u4(const uint4* ptr) {
    uint4 v;
    asm volatile("ld.global.ca.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ void atomic_max_pos_f32(float* addr, float val) {
    if (val > 0.0f) {
        atomicMax(reinterpret_cast<uint32_t*>(addr), __float_as_uint(val));
    }
}

__device__ __forceinline__ void ldmatrix_x4(
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, const void* smem_ptr
) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                 : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x2(
    uint32_t& b0, uint32_t& b1, const void* smem_ptr
) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];"
                 : "=r"(b0), "=r"(b1)
                 : "r"(addr));
}

__device__ __forceinline__ void mma_m16n8k16_f32_f16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// Exact Sylvester Had-64 across one warp (lane holds elements `lane` and `lane + 32`).
__device__ __forceinline__ void had64_warp(float& a, float& b, int lane) {
    float t0 = a + b;
    float t1 = a - b;
    a = t0;
    b = t1;
    #pragma unroll
    for (int o = 1; o <= 16; o <<= 1) {
        float oa = __shfl_xor_sync(0xffffffffu, a, o);
        a = (lane & o) ? (oa - a) : (a + oa);
        float ob = __shfl_xor_sync(0xffffffffu, b, o);
        b = (lane & o) ? (ob - b) : (b + ob);
    }
    a *= 0.125f;
    b *= 0.125f;
}

__device__ __forceinline__ uint32_t qtip_hash16(uint32_t s) {
    uint32_t h = (s & 0xFFFFu) * 0x9E3779B1u + 0x85EBCA6Bu;
    h ^= (h >> 16);
    h *= 0xC2B2AE35u;
    return h;
}

__device__ __forceinline__ uint32_t qtip_decode_hyb2048_lut4(
    uint32_t win, const uint32_t* __restrict__ sLUT4_u32, int bank_q
) {
    uint32_t h = qtip_hash16(win);
    uint32_t w = sLUT4_u32[(((h >> 23) & 0xFFu) << 2) + bank_q];
    uint32_t w_swp = __byte_perm(w, w, 0x1032u);
    w = (h & 0x00400000u) ? w_swp : w;
    w ^= (h & 0x80008000u);
    return w;
}

template <int BITS_X2>
__device__ __forceinline__ void qtip_store_row16_sW_lut4(
    const uint32_t* __restrict__ tile_u32,
    int r,
    const uint32_t* __restrict__ sLUT4_u32,
    int bank_q,
    __half2* __restrict__ sW_row,
    int sw_lane
) {
    constexpr int WORDS = 4 * BITS_X2;
    const int start_bit = (8 * r + 1) * BITS_X2 - 16;
    const int widx = start_bit >> 5;
    const int bsh = start_bit & 31;
    const uint32_t w0 = (widx >= 0) ? tile_u32[widx] : 0u;
    const uint32_t w1 = tile_u32[widx + 1];
    const uint32_t w2 = (widx + 2 < WORDS) ? tile_u32[widx + 2] : 0u;

    const uint32_t lo32 = __funnelshift_r(w0, w1, bsh);
    const uint32_t hi32 = __funnelshift_r(w1, w2, bsh);
    uint32_t ex32 = 0u;
    if constexpr (BITS_X2 == 7) {
        const uint32_t w3 = (widx + 3 < WORDS) ? tile_u32[widx + 3] : 0u;
        ex32 = __funnelshift_r(w2, w3, bsh);
    }

    auto dec_at = [&](int bit_off) -> uint32_t {
        uint32_t win;
        if (bit_off == 0) {
            win = lo32 & 0xFFFFu;
        } else if (bit_off < 32) {
            win = __funnelshift_r(lo32, hi32, bit_off) & 0xFFFFu;
        } else if constexpr (BITS_X2 == 7) {
            win = __funnelshift_r(hi32, ex32, bit_off - 32) & 0xFFFFu;
        } else {
            win = (hi32 >> (bit_off - 32)) & 0xFFFFu;
        }
        return qtip_decode_hyb2048_lut4(win, sLUT4_u32, bank_q);
    };

    reinterpret_cast<uint4*>(sW_row + sw_lane * 4)[0] =
        make_uint4(dec_at(0 * BITS_X2), dec_at(1 * BITS_X2), dec_at(2 * BITS_X2), dec_at(3 * BITS_X2));
    reinterpret_cast<uint4*>(sW_row + (sw_lane ^ 1) * 4)[0] =
        make_uint4(dec_at(4 * BITS_X2), dec_at(5 * BITS_X2), dec_at(6 * BITS_X2), dec_at(7 * BITS_X2));
}

template <int BITS_X2>
__device__ __forceinline__ float qtip_dot_row16_f32_lut4(
    const uint32_t* __restrict__ tile_u32,
    int r,
    const uint32_t* __restrict__ sLUT4_u32,
    int bank_q,
    const __half2* __restrict__ sx
) {
    constexpr int WORDS = 4 * BITS_X2;
    const int start_bit = (8 * r + 1) * BITS_X2 - 16;
    const int widx = start_bit >> 5;
    const int bsh = start_bit & 31;
    const uint32_t w0 = (widx >= 0) ? tile_u32[widx] : 0u;
    const uint32_t w1 = tile_u32[widx + 1];
    const uint32_t w2 = (widx + 2 < WORDS) ? tile_u32[widx + 2] : 0u;
    const uint32_t lo32 = __funnelshift_r(w0, w1, bsh);
    const uint32_t hi32 = __funnelshift_r(w1, w2, bsh);
    uint32_t ex32 = 0u;
    if constexpr (BITS_X2 == 7) {
        const uint32_t w3 = (widx + 3 < WORDS) ? tile_u32[widx + 3] : 0u;
        ex32 = __funnelshift_r(w2, w3, bsh);
    }

    float acc0 = 0.0f, acc1 = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int bit_off = j * BITS_X2;
        uint32_t win;
        if (bit_off == 0) {
            win = lo32 & 0xFFFFu;
        } else if (bit_off < 32) {
            win = __funnelshift_r(lo32, hi32, bit_off) & 0xFFFFu;
        } else if constexpr (BITS_X2 == 7) {
            win = __funnelshift_r(hi32, ex32, bit_off - 32) & 0xFFFFu;
        } else {
            win = (hi32 >> (bit_off - 32)) & 0xFFFFu;
        }
        uint32_t u = qtip_decode_hyb2048_lut4(win, sLUT4_u32, bank_q);
        __half2 w;
        memcpy(&w, &u, sizeof(w));
        float2 wf = __half22float2(w);
        float2 xf = __half22float2(sx[j]);
        acc0 = fmaf(wf.x, xf.x, acc0);
        acc1 = fmaf(wf.y, xf.y, acc1);
    }
    return acc0 + acc1;
}

// Stage 1 (W13 Gate+Up + Fused SwiGLU + inter_amax) over TensorFold grouped items.
// Grid: dim3(32, max_items, 1), Block: dim3(128, 1, 1).
template <int BITS_X2, int M_TILE>
__device__ __forceinline__ void moe_qtip_w13_impl(
    const __half2* __restrict__ X_had_h2,   // [M, 1024]
    const float* __restrict__ X_sc,         // [M]
    const uint4* __restrict__ W13_q,        // [256, 32, 128, 2 * BITS_X2]
    const __half* __restrict__ W13_rs,      // [256, 32, 32] (0..15=gate, 16..31=up)
    const uint32_t* __restrict__ d_lut256,  // [256] HYB-2048 LUT
    const int32_t* __restrict__ items,      // [max_items * 3]: {e, first, cnt}
    const int32_t* __restrict__ counts,     // [2]: {num_items, active_experts}
    const int32_t* __restrict__ members,    // [M * 8]: pair = tok * slots + slt
    float* __restrict__ inter_out,          // [M * 8, 512] FP32
    float* __restrict__ inter_amax,         // [M * 8] FP32 (zeroed by had64_prerot)
    int32_t slots
) {
    const int it = static_cast<int>(blockIdx.y);
    if (it >= ld_cg_i32(counts)) return;

    const int e = ld_cg_i32(items + 3 * it + 0);
    const int off_base = ld_cg_i32(items + 3 * it + 1);
    const int cnt = ld_cg_i32(items + 3 * it + 2);
    if (e < 0 || e >= 256 || cnt <= 0) return;

    const int n_blk = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int kwid = tid >> 5;
    const int lane = tid & 31;
    const int bank_q = lane & 3;

    constexpr int N_BLKS = 32;
    constexpr int I_R = 512;
    constexpr int U4_PAIR = 2 * BITS_X2;
    constexpr int BURST_K = 2;
    constexpr int BURST_U4 = BURST_K * U4_PAIR;
    constexpr int WORDS_TILE = 4 * BITS_X2;
    constexpr int N_BURSTS_W = 16;

    __shared__ uint32_t sLUT4[256 * 4];
    {
        const uint32_t v0 = __ldg(d_lut256 + tid);
        const uint32_t v1 = __ldg(d_lut256 + tid + 128);
        reinterpret_cast<uint4*>(sLUT4)[tid] = make_uint4(v0, v0, v0, v0);
        reinterpret_cast<uint4*>(sLUT4)[tid + 128] = make_uint4(v1, v1, v1, v1);
    }

    __shared__ int s_toks[M_TILE];
    alignas(16) __shared__ __half2 s_W[4][32][8];
    alignas(16) __shared__ __half2 s_X[4][M_TILE][16];
    __shared__ uint4 s_B[4][BURST_U4];

    W13_q += ((static_cast<int64_t>(e) * N_BLKS + n_blk) * 128 + kwid * 32) * U4_PAIR;

    const int r_in_tile = lane & 15;
    const int tile_half = lane >> 4;  // 0 = gate (0..15), 1 = up (16..31)
    const uint32_t* my_sB = reinterpret_cast<const uint32_t*>(&s_B[kwid][0]);

    // Fast single-token warp-dot FMAF path (cnt == 1)
    if (cnt == 1) {
        __syncthreads();
        const int pair = ld_cg_i32(members + off_base);
        const int tok = pair / slots;
        const __half2* px = X_had_h2 + static_cast<int64_t>(tok) * 1024;
        float acc = 0.0f;
        uint4 pref_q = make_uint4(0, 0, 0, 0);
        if (lane < BURST_U4) {
            pref_q = ld_cs_u4(W13_q + lane);
        }

        #pragma unroll 1
        for (int burst = 0; burst < N_BURSTS_W; ++burst) {
            const int k0 = kwid * 32 + burst * BURST_K;
            if (lane < BURST_U4) s_B[kwid][lane] = pref_q;
            const int next_b = burst + 1;
            if (next_b < N_BURSTS_W && lane < BURST_U4) {
                pref_q = ld_cs_u4(W13_q + next_b * BURST_U4 + lane);
            }
            if (lane < 16) s_X[kwid][0][lane] = px[k0 * 8 + lane];
            __syncwarp();

            const __half2* sx_burst = &s_X[kwid][0][0];
            acc += qtip_dot_row16_f32_lut4<BITS_X2>(my_sB + tile_half * WORDS_TILE, r_in_tile, sLUT4, bank_q, sx_burst);
            acc += qtip_dot_row16_f32_lut4<BITS_X2>(my_sB + (2 + tile_half) * WORDS_TILE, r_in_tile, sLUT4, bank_q, sx_burst + 8);
            __syncwarp();
        }

        float* s_red = reinterpret_cast<float*>(&s_W[0][0][0]);
        s_red[kwid * 32 + lane] = acc;
        __syncthreads();

        if (kwid == 0) {
            const int64_t rs_base = (static_cast<int64_t>(e) * N_BLKS + n_blk) * 32;
            const float rs = __half2float(W13_rs[rs_base + lane]);
            float val = (s_red[0 * 32 + lane] + s_red[1 * 32 + lane] +
                         s_red[2 * 32 + lane] + s_red[3 * 32 + lane]) * rs * X_sc[tok];
            float partner = __shfl_xor_sync(0xffffffffu, val, 16);
            float y = (lane < 16) ? (silu_f32(val) * partner) : 0.0f;
            if (lane < 16) {
                inter_out[static_cast<int64_t>(off_base) * I_R + n_blk * 16 + lane] = y;
            }
            if (inter_amax) {
                float am = fabsf(y);
                #pragma unroll
                for (int o = 8; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
                if (lane == 0) atomic_max_pos_f32(&inter_amax[off_base], am);
            }
        }
        return;
    }

    // Tensor Core path (mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32, cnt in [2..M_TILE])
    const int nc = (cnt < M_TILE) ? cnt : M_TILE;
    const bool keep_l2 = (M_TILE >= 32 && nc == M_TILE);
    uint4 pref_q = make_uint4(0, 0, 0, 0);
    if (lane < BURST_U4) {
        pref_q = keep_l2 ? ld_ca_u4(W13_q + lane) : ld_cs_u4(W13_q + lane);
    }
    if (tid < nc) {
        s_toks[tid] = ld_cg_i32(members + off_base + tid) / slots;
    }
    __syncthreads();

    const __half2* X_had_w = X_had_h2 + kwid * 256;
    const int sw_l = (lane >> 2) & 1;
    const int ld_r = lane & 15;
    const int ld_c = ((lane >> 4) ^ ((ld_r >> 2) & 1)) * 4;
    const int xb_r = lane & 7;
    const int xb_c0 = (((lane >> 3) & 1) ^ (xb_r >> 1)) * 4;

    constexpr int NG = M_TILE / 8;
    float acc0[NG][4];
    float acc1[NG][4];
    #pragma unroll
    for (int g = 0; g < NG; ++g) {
        acc0[g][0] = 0.0f; acc0[g][1] = 0.0f; acc0[g][2] = 0.0f; acc0[g][3] = 0.0f;
        acc1[g][0] = 0.0f; acc1[g][1] = 0.0f; acc1[g][2] = 0.0f; acc1[g][3] = 0.0f;
    }

    #pragma unroll 1
    for (int burst = 0; burst < N_BURSTS_W; ++burst) {
        const int x_off = burst * 16;
        if (lane < BURST_U4) s_B[kwid][lane] = pref_q;
        const int next_b = burst + 1;
        if (next_b < N_BURSTS_W && lane < BURST_U4) {
            pref_q = keep_l2 ? ld_ca_u4(W13_q + next_b * BURST_U4 + lane)
                             : ld_cs_u4(W13_q + next_b * BURST_U4 + lane);
        }

        // Coalesced 4-lane (64B = k32) zero-bank-conflict X load
        {
            const int m = lane >> 2;
            const int c4 = lane & 3;
            const int dst_c4 = c4 ^ (m >> 1);
            #pragma unroll
            for (int g = 0; g < NG; ++g) {
                if (g == 0 || nc > g * 8) {
                    const int mg = g * 8 + m;
                    uint4 xv = (mg < nc)
                        ? reinterpret_cast<const uint4*>(X_had_w + static_cast<int64_t>(s_toks[mg]) * 1024 + x_off)[c4]
                        : make_uint4(0, 0, 0, 0);
                    reinterpret_cast<uint4*>(s_X[kwid][mg])[dst_c4] = xv;
                }
            }
        }
        __syncwarp();

        // lk = 0
        qtip_store_row16_sW_lut4<BITS_X2>(my_sB + tile_half * WORDS_TILE, r_in_tile, sLUT4, bank_q, &s_W[kwid][lane][0], sw_l);
        __syncwarp();
        {
            uint32_t a0, a1, a2, a3, b0, b1;
            ldmatrix_x4(a0, a1, a2, a3, &s_W[kwid][ld_r][ld_c]);
            #pragma unroll
            for (int g = 0; g < NG; ++g) {
                if (g == 0 || nc > g * 8) {
                    ldmatrix_x2(b0, b1, &s_X[kwid][g * 8 + xb_r][xb_c0]);
                    mma_m16n8k16_f32_f16(acc0[g][0], acc0[g][1], acc0[g][2], acc0[g][3], a0, a1, a2, a3, b0, b1);
                }
            }
            ldmatrix_x4(a0, a1, a2, a3, &s_W[kwid][16 + ld_r][ld_c]);
            #pragma unroll
            for (int g = 0; g < NG; ++g) {
                if (g == 0 || nc > g * 8) {
                    ldmatrix_x2(b0, b1, &s_X[kwid][g * 8 + xb_r][xb_c0]);
                    mma_m16n8k16_f32_f16(acc1[g][0], acc1[g][1], acc1[g][2], acc1[g][3], a0, a1, a2, a3, b0, b1);
                }
            }
        }
        __syncwarp();

        // lk = 1
        qtip_store_row16_sW_lut4<BITS_X2>(my_sB + (2 + tile_half) * WORDS_TILE, r_in_tile, sLUT4, bank_q, &s_W[kwid][lane][0], sw_l);
        __syncwarp();
        {
            const int xb_c1 = xb_c0 ^ 8;
            uint32_t a0, a1, a2, a3, b0, b1;
            ldmatrix_x4(a0, a1, a2, a3, &s_W[kwid][ld_r][ld_c]);
            #pragma unroll
            for (int g = 0; g < NG; ++g) {
                if (g == 0 || nc > g * 8) {
                    ldmatrix_x2(b0, b1, &s_X[kwid][g * 8 + xb_r][xb_c1]);
                    mma_m16n8k16_f32_f16(acc0[g][0], acc0[g][1], acc0[g][2], acc0[g][3], a0, a1, a2, a3, b0, b1);
                }
            }
            ldmatrix_x4(a0, a1, a2, a3, &s_W[kwid][16 + ld_r][ld_c]);
            #pragma unroll
            for (int g = 0; g < NG; ++g) {
                if (g == 0 || nc > g * 8) {
                    ldmatrix_x2(b0, b1, &s_X[kwid][g * 8 + xb_r][xb_c1]);
                    mma_m16n8k16_f32_f16(acc1[g][0], acc1[g][1], acc1[g][2], acc1[g][3], a0, a1, a2, a3, b0, b1);
                }
            }
        }
        __syncwarp();
    }

    // Epilogue: split-K reduce + W13_rs + X_sc + SwiGLU + inter_amax
    const int64_t rs_base = (static_cast<int64_t>(e) * N_BLKS + n_blk) * 32;
    float* s_red = reinterpret_cast<float*>(&s_W[0][0][0]);
    const int gid = lane >> 2;
    const int t4 = lane & 3;
    float* my_r = s_red + kwid * 256;

    auto flush_8 = [&](int m_off, int m_cnt,
                       float r0_0, float r0_1, float r0_2, float r0_3,
                       float r1_0, float r1_1, float r1_2, float r1_3) {
        __syncthreads();
        my_r[(t4 * 2 + 0) * 32 + gid]      = r0_0; my_r[(t4 * 2 + 1) * 32 + gid]      = r0_1;
        my_r[(t4 * 2 + 0) * 32 + gid + 8]  = r0_2; my_r[(t4 * 2 + 1) * 32 + gid + 8]  = r0_3;
        my_r[(t4 * 2 + 0) * 32 + 16 + gid] = r1_0; my_r[(t4 * 2 + 1) * 32 + 16 + gid] = r1_1;
        my_r[(t4 * 2 + 0) * 32 + 24 + gid] = r1_2; my_r[(t4 * 2 + 1) * 32 + 24 + gid] = r1_3;
        __syncthreads();
        const int c = tid >> 4;
        const int col = tid & 15;
        float y = 0.0f;
        if (c < m_cnt) {
            const float rs_g = __half2float(W13_rs[rs_base + col]);
            const float rs_u = __half2float(W13_rs[rs_base + 16 + col]);
            const float sc_t = X_sc[s_toks[m_off + c]];
            float gv = (s_red[0 * 256 + c * 32 + col]      + s_red[1 * 256 + c * 32 + col] +
                        s_red[2 * 256 + c * 32 + col]      + s_red[3 * 256 + c * 32 + col]) * rs_g * sc_t;
            float uv = (s_red[0 * 256 + c * 32 + 16 + col] + s_red[1 * 256 + c * 32 + 16 + col] +
                        s_red[2 * 256 + c * 32 + 16 + col] + s_red[3 * 256 + c * 32 + 16 + col]) * rs_u * sc_t;
            y = silu_f32(gv) * uv;
            inter_out[static_cast<int64_t>(off_base + m_off + c) * I_R + n_blk * 16 + col] = y;
        }
        if (inter_amax) {
            float am = (c < m_cnt) ? fabsf(y) : 0.0f;
            #pragma unroll
            for (int o = 8; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
            if (c < m_cnt && col == 0) atomic_max_pos_f32(&inter_amax[off_base + m_off + c], am);
        }
    };

    #pragma unroll
    for (int g = 0; g < NG; ++g) {
        if (g == 0 || nc > g * 8) {
            const int rem = nc - g * 8;
            flush_8(g * 8, (rem < 8) ? rem : 8,
                    acc0[g][0], acc0[g][1], acc0[g][2], acc0[g][3],
                    acc1[g][0], acc1[g][1], acc1[g][2], acc1[g][3]);
        }
    }
}

// Stage 2 (Inline Had-64 + W2 Down -> UNWEIGHTED FP32 s.y [pairs, 2048]) over TensorFold grouped items.
// Grid: dim3(16, max_items, 1), Block: dim3(128, 1, 1).
template <int BITS_X2, int M_TILE>
__device__ __forceinline__ void moe_qtip_w2_impl(
    const float* __restrict__ inter_in,     // [M * 8, 512] FP32
    const float* __restrict__ inter_amax,   // [M * 8] FP32
    const uint4* __restrict__ W2_q,         // [256, 64, 32, 2 * BITS_X2]
    const __half* __restrict__ W2_rs,       // [256, 2048]
    const uint32_t* __restrict__ d_lut256,  // [256] HYB-2048 LUT
    const int32_t* __restrict__ items,      // [max_items * 3]: {e, first, cnt}
    const int32_t* __restrict__ counts,     // [2]: {num_items, active_experts}
    const int32_t* __restrict__ members,    // [M * 8]: pair = tok * slots + slt
    float* __restrict__ y_out               // [M * slots, 2048] UNWEIGHTED FP32
) {
    const int it = static_cast<int>(blockIdx.y);
    if (it >= ld_cg_i32(counts)) return;

    const int e = ld_cg_i32(items + 3 * it + 0);
    const int off_base = ld_cg_i32(items + 3 * it + 1);
    const int cnt = ld_cg_i32(items + 3 * it + 2);
    if (e < 0 || e >= 256 || cnt <= 0) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int bank_q = lane & 3;
    const int h_blk = static_cast<int>(blockIdx.x) * 4 + wid;
    const int h = h_blk * 32 + lane;

    constexpr int I_R = 512;
    constexpr int G_DOWN = 32;
    constexpr int U4_PAIR = 2 * BITS_X2;
    constexpr int BURST_K = 2;
    constexpr int BURST_U4 = BURST_K * U4_PAIR;
    constexpr int WORDS_TILE = 4 * BITS_X2;
    constexpr int HAD64_PER_KTILE = 2;
    constexpr int N_KTILES = 4;
    constexpr int N_BURSTS_KT = 4;
    constexpr int N_BURSTS_TOT = 16;
    constexpr int K_TILE_E = 128;
    constexpr int K_TILE_H2 = 68;  // 64 + 4 padding -> 0 bank conflicts, 16B aligned

    W2_q += (static_cast<int64_t>(e) * 64 + h_blk) * G_DOWN * U4_PAIR;

    __shared__ uint32_t sLUT4[256 * 4];
    {
        const uint32_t v0 = __ldg(d_lut256 + tid);
        const uint32_t v1 = __ldg(d_lut256 + tid + 128);
        reinterpret_cast<uint4*>(sLUT4)[tid] = make_uint4(v0, v0, v0, v0);
        reinterpret_cast<uint4*>(sLUT4)[tid + 128] = make_uint4(v1, v1, v1, v1);
    }

    alignas(16) __shared__ __half2 s_I[M_TILE][K_TILE_H2];
    __shared__ float s_Isc[M_TILE];
    __shared__ int s_pairs[M_TILE];
    alignas(16) __shared__ __half2 s_W[4][32][8];
    __shared__ uint4 s_B[4][BURST_U4];

    const int r_in_tile = lane & 15;
    const int tile_half = lane >> 4;
    const uint32_t* my_sB = reinterpret_cast<const uint32_t*>(&s_B[wid][0]);

    // Fast single-token warp-dot FMAF path (cnt == 1)
    if (cnt == 1) {
        uint4 pref_q = make_uint4(0, 0, 0, 0);
        if (lane < BURST_U4) pref_q = ld_cs_u4(W2_q + lane);
        __syncthreads();

        const float* pin = inter_in + static_cast<int64_t>(off_base) * I_R;
        float sc;
        if (inter_amax) {
            sc = fmaxf(ld_cg_f32(inter_amax + off_base) * (1.0f / 256.0f), 1e-6f);
        } else {
            __shared__ float s_am[4];
            float am = 0.0f;
            for (int i = tid; i < I_R; i += 128) am = fmaxf(am, fabsf(ld_cg_f32(pin + i)));
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
            if (lane == 0) s_am[wid] = am;
            __syncthreads();
            if (tid == 0) {
                s_Isc[0] = fmaxf(fmaxf(fmaxf(s_am[0], s_am[1]), fmaxf(s_am[2], s_am[3])) * (1.0f / 256.0f), 1e-6f);
            }
            __syncthreads();
            sc = s_Isc[0];
        }
        const float inv = 1.0f / sc;
        float acc = 0.0f;

        #pragma unroll 1
        for (int kt = 0; kt < N_KTILES; ++kt) {
            if (wid < HAD64_PER_KTILE) {
                const int hb = kt * HAD64_PER_KTILE + wid;
                float a = ld_cg_f32(pin + hb * 64 + lane);
                float b = ld_cg_f32(pin + hb * 64 + 32 + lane);
                had64_warp(a, b, lane);
                a *= inv;
                b *= inv;
                float ap = __shfl_xor_sync(0xffffffffu, a, 1);
                float bp = __shfl_xor_sync(0xffffffffu, b, 1);
                if ((lane & 1) == 0) {
                    s_I[0][wid * 32 + (lane >> 1)]      = __floats2half2_rn(a, ap);
                    s_I[0][wid * 32 + 16 + (lane >> 1)] = __floats2half2_rn(b, bp);
                }
            }
            __syncthreads();

            const int b_base = kt * N_BURSTS_KT;
            #pragma unroll 1
            for (int b_loc = 0; b_loc < N_BURSTS_KT; ++b_loc) {
                if (lane < BURST_U4) s_B[wid][lane] = pref_q;
                const int next_b = b_base + b_loc + 1;
                if (next_b < N_BURSTS_TOT && lane < BURST_U4) {
                    pref_q = ld_cs_u4(W2_q + static_cast<int64_t>(next_b) * BURST_U4 + lane);
                }
                __syncwarp();
                const int k16_0 = b_loc * 2;
                acc += qtip_dot_row16_f32_lut4<BITS_X2>(my_sB + tile_half * WORDS_TILE, r_in_tile, sLUT4, bank_q, &s_I[0][k16_0 * 8]);
                acc += qtip_dot_row16_f32_lut4<BITS_X2>(my_sB + (2 + tile_half) * WORDS_TILE, r_in_tile, sLUT4, bank_q, &s_I[0][(k16_0 + 1) * 8]);
                __syncwarp();
            }
            if (kt + 1 < N_KTILES) __syncthreads();
        }

        const int pair = ld_cg_i32(members + off_base);
        const float row_sc = __half2float(W2_rs[static_cast<int64_t>(e) * 2048 + h]);
        y_out[static_cast<int64_t>(pair) * 2048 + h] = acc * row_sc * sc;
        return;
    }

    // Tensor Core path (cnt in [2..M_TILE])
    const int nc = (cnt < M_TILE) ? cnt : M_TILE;
    const bool keep_l2 = (M_TILE >= 32 && nc == M_TILE);
    uint4 pref_q = make_uint4(0, 0, 0, 0);
    if (lane < BURST_U4) {
        pref_q = keep_l2 ? ld_ca_u4(W2_q + lane) : ld_cs_u4(W2_q + lane);
    }

    if (tid < nc) {
        s_pairs[tid] = ld_cg_i32(members + off_base + tid);
    }
    if (inter_amax) {
        if (tid < M_TILE) {
            s_Isc[tid] = (tid < nc) ? fmaxf(ld_cg_f32(inter_amax + off_base + tid) * (1.0f / 256.0f), 1e-6f) : 1.0f;
        }
    } else {
        for (int c = wid; c < nc; c += 4) {
            const float* pin = inter_in + static_cast<int64_t>(off_base + c) * I_R;
            float am = 0.0f;
            for (int i = lane; i < I_R; i += 32) am = fmaxf(am, fabsf(ld_cg_f32(pin + i)));
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
            if (lane == 0) s_Isc[c] = fmaxf(am * (1.0f / 256.0f), 1e-6f);
        }
        if (tid >= nc && tid < M_TILE) s_Isc[tid] = 1.0f;
    }

    const int pad_c = ((nc + 7) & ~7) < M_TILE ? ((nc + 7) & ~7) : M_TILE;
    if (nc < pad_c) {
        for (int c = nc + wid; c < pad_c; c += 4) {
            if (lane < K_TILE_H2 / 4) reinterpret_cast<uint4*>(s_I[c])[lane] = make_uint4(0, 0, 0, 0);
        }
    }
    __syncthreads();

    const int sw_l = (lane >> 2) & 1;
    const int ld_r = lane & 15;
    const int ld_c = ((lane >> 4) ^ ((ld_r >> 2) & 1)) * 4;
    const int xb_r = lane & 7;
    const int i_half_off = ((lane >> 3) & 1) * 4;

    constexpr int NG = M_TILE / 8;
    float acc0[NG][4];
    float acc1[NG][4];
    #pragma unroll
    for (int g = 0; g < NG; ++g) {
        acc0[g][0] = 0.0f; acc0[g][1] = 0.0f; acc0[g][2] = 0.0f; acc0[g][3] = 0.0f;
        acc1[g][0] = 0.0f; acc1[g][1] = 0.0f; acc1[g][2] = 0.0f; acc1[g][3] = 0.0f;
    }

    #pragma unroll 1
    for (int kt = 0; kt < N_KTILES; ++kt) {
        for (int c = wid; c < nc; c += 4) {
            const float inv = 1.0f / s_Isc[c];
            const float* pin = inter_in + static_cast<int64_t>(off_base + c) * I_R + kt * K_TILE_E;
            #pragma unroll 1
            for (int hb = 0; hb < HAD64_PER_KTILE; ++hb) {
                float a = ld_cg_f32(pin + hb * 64 + lane);
                float b = ld_cg_f32(pin + hb * 64 + 32 + lane);
                had64_warp(a, b, lane);
                a *= inv;
                b *= inv;
                float ap = __shfl_xor_sync(0xffffffffu, a, 1);
                float bp = __shfl_xor_sync(0xffffffffu, b, 1);
                if ((lane & 1) == 0) {
                    s_I[c][hb * 32 + (lane >> 1)]      = __floats2half2_rn(a, ap);
                    s_I[c][hb * 32 + 16 + (lane >> 1)] = __floats2half2_rn(b, bp);
                }
            }
        }
        __syncthreads();

        const int b_base = kt * N_BURSTS_KT;
        #pragma unroll 1
        for (int b_loc = 0; b_loc < N_BURSTS_KT; ++b_loc) {
            if (lane < BURST_U4) s_B[wid][lane] = pref_q;
            const int next_b = b_base + b_loc + 1;
            if (next_b < N_BURSTS_TOT && lane < BURST_U4) {
                pref_q = keep_l2 ? ld_ca_u4(W2_q + static_cast<int64_t>(next_b) * BURST_U4 + lane)
                                 : ld_cs_u4(W2_q + static_cast<int64_t>(next_b) * BURST_U4 + lane);
            }
            __syncwarp();

            // lk = 0
            qtip_store_row16_sW_lut4<BITS_X2>(my_sB + tile_half * WORDS_TILE, r_in_tile, sLUT4, bank_q, &s_W[wid][lane][0], sw_l);
            __syncwarp();
            {
                const int i_col0 = b_loc * 16 + i_half_off;
                uint32_t a0, a1, a2, a3, b0, b1;
                ldmatrix_x4(a0, a1, a2, a3, &s_W[wid][ld_r][ld_c]);
                #pragma unroll
                for (int g = 0; g < NG; ++g) {
                    if (g == 0 || nc > g * 8) {
                        ldmatrix_x2(b0, b1, &s_I[g * 8 + xb_r][i_col0]);
                        mma_m16n8k16_f32_f16(acc0[g][0], acc0[g][1], acc0[g][2], acc0[g][3], a0, a1, a2, a3, b0, b1);
                    }
                }
                ldmatrix_x4(a0, a1, a2, a3, &s_W[wid][16 + ld_r][ld_c]);
                #pragma unroll
                for (int g = 0; g < NG; ++g) {
                    if (g == 0 || nc > g * 8) {
                        ldmatrix_x2(b0, b1, &s_I[g * 8 + xb_r][i_col0]);
                        mma_m16n8k16_f32_f16(acc1[g][0], acc1[g][1], acc1[g][2], acc1[g][3], a0, a1, a2, a3, b0, b1);
                    }
                }
            }
            __syncwarp();

            // lk = 1
            qtip_store_row16_sW_lut4<BITS_X2>(my_sB + (2 + tile_half) * WORDS_TILE, r_in_tile, sLUT4, bank_q, &s_W[wid][lane][0], sw_l);
            __syncwarp();
            {
                const int i_col1 = b_loc * 16 + i_half_off + 8;
                uint32_t a0, a1, a2, a3, b0, b1;
                ldmatrix_x4(a0, a1, a2, a3, &s_W[wid][ld_r][ld_c]);
                #pragma unroll
                for (int g = 0; g < NG; ++g) {
                    if (g == 0 || nc > g * 8) {
                        ldmatrix_x2(b0, b1, &s_I[g * 8 + xb_r][i_col1]);
                        mma_m16n8k16_f32_f16(acc0[g][0], acc0[g][1], acc0[g][2], acc0[g][3], a0, a1, a2, a3, b0, b1);
                    }
                }
                ldmatrix_x4(a0, a1, a2, a3, &s_W[wid][16 + ld_r][ld_c]);
                #pragma unroll
                for (int g = 0; g < NG; ++g) {
                    if (g == 0 || nc > g * 8) {
                        ldmatrix_x2(b0, b1, &s_I[g * 8 + xb_r][i_col1]);
                        mma_m16n8k16_f32_f16(acc1[g][0], acc1[g][1], acc1[g][2], acc1[g][3], a0, a1, a2, a3, b0, b1);
                    }
                }
            }
            __syncwarp();
        }
        if (kt + 1 < N_KTILES) __syncthreads();
    }

    // Epilogue: UNWEIGHTED FP32 write to s.y [pair, 2048]
    float* s_out = reinterpret_cast<float*>(&s_W[wid][0][0]);
    const int gid = lane >> 2;
    const int t4 = lane & 3;
    const float row_sc = __half2float(W2_rs[static_cast<int64_t>(e) * 2048 + h]);

    auto flush_8 = [&](int m_off, int m_cnt,
                       float r0_0, float r0_1, float r0_2, float r0_3,
                       float r1_0, float r1_1, float r1_2, float r1_3) {
        __syncwarp();
        s_out[(t4 * 2 + 0) * 32 + gid]      = r0_0; s_out[(t4 * 2 + 1) * 32 + gid]      = r0_1;
        s_out[(t4 * 2 + 0) * 32 + gid + 8]  = r0_2; s_out[(t4 * 2 + 1) * 32 + gid + 8]  = r0_3;
        s_out[(t4 * 2 + 0) * 32 + 16 + gid] = r1_0; s_out[(t4 * 2 + 1) * 32 + 16 + gid] = r1_1;
        s_out[(t4 * 2 + 0) * 32 + 24 + gid] = r1_2; s_out[(t4 * 2 + 1) * 32 + 24 + gid] = r1_3;
        __syncwarp();
        for (int c = 0; c < m_cnt; ++c) {
            const int pair = s_pairs[m_off + c];
            const float val = s_out[c * 32 + lane] * row_sc * s_Isc[m_off + c];
            y_out[static_cast<int64_t>(pair) * 2048 + h] = val;
        }
    };

    #pragma unroll
    for (int g = 0; g < NG; ++g) {
        if (g == 0 || nc > g * 8) {
            const int rem = nc - g * 8;
            flush_8(g * 8, (rem < 8) ? rem : 8,
                    acc0[g][0], acc0[g][1], acc0[g][2], acc0[g][3],
                    acc1[g][0], acc1[g][1], acc1[g][2], acc1[g][3]);
        }
    }
}

}  // namespace tf_thor_qtip

// Overflow-proof Sylvester Had-64 pre-rotation for K=2048 + free zeroing of inter_amax [M * routed_k].
// Grid: dim3(M, 1, 1), Block: dim3(256, 1, 1).
extern "C" __global__ void __launch_bounds__(256)
tf_thor_qtip_had64_prerot(
    const __nv_bfloat16* __restrict__ X,   // [M, 2048]
    __half2* __restrict__ X_had64_h2,      // [M, 1024]
    float* __restrict__ X_sc,              // [M]
    float* __restrict__ inter_amax,        // nullable [M * routed_k] zeroed in-flight
    int32_t M,
    int32_t routed_k
) {
    const int m = static_cast<int>(blockIdx.x);
    if (m >= M) return;
    const int tid = static_cast<int>(threadIdx.x);  // 0..255 (8 warps)
    const int wid = tid >> 5;
    const int lane = tid & 31;

    if (inter_amax && wid == 0 && lane < routed_k) {
        inter_amax[m * routed_k + lane] = 0.0f;
    }

    const __nv_bfloat16* row = X + static_cast<int64_t>(m) * 2048;
    float hv[8];
    float am = 0.0f;
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        const int blk64 = wid * 4 + q;
        float a = __bfloat162float(row[blk64 * 64 + lane]);
        float b = __bfloat162float(row[blk64 * 64 + 32 + lane]);
        tf_thor_qtip::had64_warp(a, b, lane);
        hv[2 * q] = a;
        hv[2 * q + 1] = b;
        am = fmaxf(am, fmaxf(fabsf(a), fabsf(b)));
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));

    __shared__ float sw[8];
    if (lane == 0) sw[wid] = am;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? sw[lane] : 0.0f;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
        if (lane == 0) {
            float sc = fmaxf(v * (1.0f / 512.0f), 1e-6f);
            sw[0] = sc;
            if (X_sc) X_sc[m] = sc;
        }
    }
    __syncthreads();

    const float inv = X_sc ? (1.0f / sw[0]) : 1.0f;
    __half2* dst = X_had64_h2 + static_cast<int64_t>(m) * 1024;
    #pragma unroll
    for (int p = 0; p < 8; ++p) {
        int g = wid * 8 + p;
        float vs = hv[p] * inv;
        float partner = __shfl_xor_sync(0xffffffffu, vs, 1);
        if ((lane & 1) == 0) {
            dst[g * 16 + (lane >> 1)] = __floats2half2_rn(vs, partner);
        }
    }
}

#define DEFINE_QTIP_W13(B, MT, MINB) \
extern "C" __global__ void __launch_bounds__(128, MINB) \
tf_thor_qtip_w13_b##B##_m##MT( \
    const __half2* __restrict__ X_had_h2, \
    const float* __restrict__ X_sc, \
    const uint4* __restrict__ W13_q, \
    const __half* __restrict__ W13_rs, \
    const uint32_t* __restrict__ d_lut256, \
    const int32_t* __restrict__ items, \
    const int32_t* __restrict__ counts, \
    const int32_t* __restrict__ members, \
    float* __restrict__ inter_out, \
    float* __restrict__ inter_amax, \
    int32_t slots \
) { \
    tf_thor_qtip::moe_qtip_w13_impl<B, MT>( \
        X_had_h2, X_sc, W13_q, W13_rs, d_lut256, items, counts, members, inter_out, inter_amax, slots); \
}

#define DEFINE_QTIP_W2(B, MT, MINB) \
extern "C" __global__ void __launch_bounds__(128, MINB) \
tf_thor_qtip_w2_b##B##_m##MT( \
    const float* __restrict__ inter_in, \
    const float* __restrict__ inter_amax, \
    const uint4* __restrict__ W2_q, \
    const __half* __restrict__ W2_rs, \
    const uint32_t* __restrict__ d_lut256, \
    const int32_t* __restrict__ items, \
    const int32_t* __restrict__ counts, \
    const int32_t* __restrict__ members, \
    float* __restrict__ y_out \
) { \
    tf_thor_qtip::moe_qtip_w2_impl<B, MT>( \
        inter_in, inter_amax, W2_q, W2_rs, d_lut256, items, counts, members, y_out); \
}

// Instantiate all bitrates BITS_X2 in {4=2.0b, 5=2.5b, 6=3.0b, 7=3.5b} x M_TILE in {8, 16, 32}
DEFINE_QTIP_W13(4, 8, 8)
DEFINE_QTIP_W13(5, 8, 8)
DEFINE_QTIP_W13(6, 8, 8)
DEFINE_QTIP_W13(7, 8, 8)
DEFINE_QTIP_W13(4, 16, 8)
DEFINE_QTIP_W13(5, 16, 8)
DEFINE_QTIP_W13(6, 16, 8)
DEFINE_QTIP_W13(7, 16, 8)
DEFINE_QTIP_W13(4, 32, 4)
DEFINE_QTIP_W13(5, 32, 4)
DEFINE_QTIP_W13(6, 32, 4)
DEFINE_QTIP_W13(7, 32, 4)

DEFINE_QTIP_W2(4, 8, 6)
DEFINE_QTIP_W2(5, 8, 6)
DEFINE_QTIP_W2(6, 8, 6)
DEFINE_QTIP_W2(7, 8, 6)
DEFINE_QTIP_W2(4, 16, 6)
DEFINE_QTIP_W2(5, 16, 6)
DEFINE_QTIP_W2(6, 16, 6)
DEFINE_QTIP_W2(7, 16, 6)
DEFINE_QTIP_W2(4, 32, 4)
DEFINE_QTIP_W2(5, 32, 4)
DEFINE_QTIP_W2(6, 32, 4)
DEFINE_QTIP_W2(7, 32, 4)
