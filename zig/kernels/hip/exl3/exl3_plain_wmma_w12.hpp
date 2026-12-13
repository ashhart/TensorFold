#pragma once

// High-throughput gfx12 BK=64 XOR-swizzled FP16-weight WMMA GEMM kernels (128x128x64 wide & 64x64x64 narrow/pair) with 16-deep K reduction order.

#include "exl3/exl3_hc_w12.hpp"

namespace {

__device__ __forceinline__ u32x4 plain_w12_bf16_to_f16(u32x4 raw) {
    u32x4 out;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const uint32_t w = raw[k];
        const __half2 h2 = __float22half2_rn(float2{__uint_as_float(w << 16), __uint_as_float(w & 0xFFFF0000u)});
        out[k] = __builtin_bit_cast(uint32_t, h2);
    }
    return out;
}

__device__ __forceinline__ uint16_t plain_w12_pack1(float v, int y_kind) {
    if (y_kind == 1) return __half_as_ushort(__float2half_rn(v));
    const uint32_t u = __float_as_uint(v);
    const bool is_nan = (u & 0x7FFFFFFFu) > 0x7F800000u;
    const uint32_t r = (u + 0x7FFFu + ((u >> 16) & 1u)) >> 16;
    return static_cast<uint16_t>(is_nan ? 0x7FC0u : r);
}

template <int BN>
__device__ __forceinline__ int plain_out_off(int r, int col) {
    return r * BN + (col ^ (((r >> 3) & 1) << 4));
}

template <int BN>
__device__ __forceinline__ void plain_w12_store8(const Exl3PlainWmmaArgs& a, int m0, int n0, int n_total, int r, int c0,
                                                 u32x4 v) {
    const int gcol = n0 + c0;
    if (gcol >= n_total) return;
    if (gcol + 8 <= a.n1) {
        uint16_t* dst = static_cast<uint16_t*>(a.y1) + static_cast<long long>(m0 + r) * a.n1 + gcol;
        if ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u) {
            __builtin_nontemporal_store(v, reinterpret_cast<u32x4*>(dst));
            return;
        }
    } else if (a.w2 != nullptr && gcol >= a.n1 && gcol + 8 <= n_total) {
        uint16_t* dst = static_cast<uint16_t*>(a.y2) + static_cast<long long>(m0 + r) * a.n2 + (gcol - a.n1);
        if ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u) {
            __builtin_nontemporal_store(v, reinterpret_cast<u32x4*>(dst));
            return;
        }
    }
    uint16_t h[8];
    *reinterpret_cast<u32x4*>(h) = v;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        const int col = gcol + e;
        if (col >= n_total) break;
        const bool is2 = (a.w2 != nullptr && col >= a.n1);
        uint16_t* dst = static_cast<uint16_t*>(is2 ? a.y2 : a.y1);
        const int stride = is2 ? a.n2 : a.n1;
        const int dcol = is2 ? (col - a.n1) : col;
        dst[static_cast<long long>(m0 + r) * stride + dcol] = h[e];
    }
}

template <int BM, int BN, int THREADS, int TM, int TN, bool NT_X>
__device__ __forceinline__ void plain_w12_body(const Exl3PlainWmmaArgs& a) {
#if TF_DEVICE_WMMA_GFX12
    constexpr int BK = kHcW12BK;
    constexpr int kRowsPerLoad = THREADS / 8;
    constexpr int kLoadItersM = BM / kRowsPerLoad;
    constexpr int kLoadItersN = BN / kRowsPerLoad;
    constexpr int kColWaves = BN / (16 * TN);

    int bx, by;
    hc_band_tile(bx, by);
    const int n_total = a.n1 + (a.w2 != nullptr ? a.n2 : 0);
    const int n0 = bx * BN;
    const int m0 = a.m0 + by * BM;
    const int rows_end = min(a.M, a.m0 + a.m_count);
    const int cnt = min(BM, rows_end - m0);
    if (cnt <= 0 || n0 >= n_total) return;

    __shared__ __attribute__((aligned(16))) union {
        struct {
            uint16_t xs[BM * BK];
            uint16_t ws[BN * BK];
        } ab;
        uint16_t out[BM * BN];
    } smem;

    const int tid = threadIdx.x;
    const int wave = uniform_i32(tid >> 5);
    const int lane = tid & 31;
    const int wr = wave / kColWaves;
    const int wc = wave % kColWaves;
    const int r0 = tid >> 3;
    const int c8 = tid & 7;
    const int steps = a.K / BK;

    const uint8_t* x_tile = static_cast<const uint8_t*>(a.x) + static_cast<long long>(m0) * a.K * 2;
    uint32_t xoff[kLoadItersM];
#pragma unroll
    for (int q = 0; q < kLoadItersM; ++q) {
        const uint32_t rloc = static_cast<uint32_t>(min(r0 + kRowsPerLoad * q, cnt - 1));
        xoff[q] = (rloc * static_cast<uint32_t>(a.K) + static_cast<uint32_t>(c8 * 8)) * 2u;
    }
    const u32x4* wsrc[kLoadItersN];
#pragma unroll
    for (int q = 0; q < kLoadItersN; ++q) {
        const int cl = min(n0 + r0 + kRowsPerLoad * q, n_total - 1);
        const uint16_t* base = (a.w2 != nullptr && cl >= a.n1) ? (a.w2 + static_cast<long long>(cl - a.n1) * a.K)
                                                               : (a.w1 + static_cast<long long>(cl) * a.K);
        wsrc[q] = reinterpret_cast<const u32x4*>(base) + c8;
    }

    u32x4 rx[kLoadItersM];
    u32x4 rw[kLoadItersN];
    auto fetch = [&](int step) {
        const uint8_t* xcur = x_tile + static_cast<long long>(step) * (BK * 2);
        const int voff = step * 8;
#pragma unroll
        for (int q = 0; q < kLoadItersM; ++q) {
            const u32x4* xp = reinterpret_cast<const u32x4*>(xcur + xoff[q]);
            rx[q] = NT_X ? __builtin_nontemporal_load(xp) : *gl(xp);
        }
#pragma unroll
        for (int q = 0; q < kLoadItersN; ++q) rw[q] = *gl(wsrc[q] + voff);
    };
    auto stash = [&]() {
        if (a.x_kind == 1) {
#pragma unroll
            for (int q = 0; q < kLoadItersM; ++q) {
                *reinterpret_cast<u32x4*>(smem.ab.xs + hc_w12_off(r0 + kRowsPerLoad * q, c8)) = rx[q];
            }
        } else {
#pragma unroll
            for (int q = 0; q < kLoadItersM; ++q) {
                *reinterpret_cast<u32x4*>(smem.ab.xs + hc_w12_off(r0 + kRowsPerLoad * q, c8)) =
                    plain_w12_bf16_to_f16(rx[q]);
            }
        }
#pragma unroll
        for (int q = 0; q < kLoadItersN; ++q) {
            *reinterpret_cast<u32x4*>(smem.ab.ws + hc_w12_off(r0 + kRowsPerLoad * q, c8)) = rw[q];
        }
    };

    f32x8 acc[TM][TN];
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] = f32x8{};

    fetch(0);
    stash();
    hc_lds_sync();

    const int arow = wr * (16 * TM) + (lane & 15);
    const int bcol = wc * (16 * TN) + (lane & 15);
    const int kc_half = lane >> 4;
    for (int step = 0; step < steps; ++step) {
        if (step + 1 < steps) fetch(step + 1);
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            const int kc = kk * 2 + kc_half;
            f16x8 av[TM];
#pragma unroll
            for (int i = 0; i < TM; ++i) av[i] = *reinterpret_cast<const f16x8*>(smem.ab.xs + hc_w12_off(arow + 16 * i, kc));
            f16x8 bcur = *reinterpret_cast<const f16x8*>(smem.ab.ws + hc_w12_off(bcol, kc));
#pragma unroll
            for (int j = 0; j < TN; ++j) {
                f16x8 bnxt;
                if (j + 1 < TN) bnxt = *reinterpret_cast<const f16x8*>(smem.ab.ws + hc_w12_off(bcol + 16 * (j + 1), kc));
#pragma unroll
                for (int i = 0; i < TM; ++i) acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av[i], bcur, acc[i][j]);
                if (j + 1 < TN) bcur = bnxt;
            }
        }
        if (step + 1 < steps) {
            hc_lds_sync();
            stash();
            hc_lds_sync();
        }
    }

    const int h = lane >> 4, c = lane & 15;
    if (a.y_kind == 0) {
#pragma unroll
        for (int j = 0; j < TN; ++j) {
            const int col = n0 + wc * (16 * TN) + 16 * j + c;
            if (col >= n_total) continue;
            const bool is2 = (a.w2 != nullptr && col >= a.n1);
            float* dst = static_cast<float*>(is2 ? a.y2 : a.y1);
            const int stride = is2 ? a.n2 : a.n1;
            const int dcol = is2 ? (col - a.n1) : col;
#pragma unroll
            for (int i = 0; i < TM; ++i) {
                const int rbase = wr * (16 * TM) + 16 * i + 8 * h;
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int rloc = rbase + e;
                    if (rloc < cnt) dst[static_cast<long long>(m0 + rloc) * stride + dcol] = acc[i][j][e];
                }
            }
        }
        return;
    }

    hc_lds_sync();
#pragma unroll
    for (int i = 0; i < TM; ++i) {
        const int rbase = wr * (16 * TM) + 16 * i + 8 * h;
#pragma unroll
        for (int j = 0; j < TN; ++j) {
            const int cloc = wc * (16 * TN) + 16 * j + c;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                smem.out[plain_out_off<BN>(rbase + e, cloc)] = plain_w12_pack1(acc[i][j][e], a.y_kind);
            }
        }
    }
    hc_lds_sync();

    constexpr int kColBlks = BN / 8;
    constexpr int kRowsPerPass = THREADS / kColBlks;
    const int col_blk = tid & (kColBlks - 1);
    const int row_in = tid / kColBlks;
    const int c0 = col_blk * 8;
    const bool fast_y1 = (a.w2 == nullptr && n0 + BN <= a.n1 && (a.n1 & 7) == 0 &&
                          (reinterpret_cast<uintptr_t>(a.y1) & 15u) == 0u);
    if (fast_y1) {
        uint16_t* y_base = static_cast<uint16_t*>(a.y1) + static_cast<long long>(m0) * a.n1 + n0 + c0;
#pragma unroll
        for (int p = 0; p < BM / kRowsPerPass; ++p) {
            const int r = row_in + p * kRowsPerPass;
            if (r >= cnt) continue;
            const u32x4 v = *reinterpret_cast<const u32x4*>(smem.out + plain_out_off<BN>(r, c0));
            __builtin_nontemporal_store(v, reinterpret_cast<u32x4*>(y_base + static_cast<long long>(r) * a.n1));
        }
    } else {
#pragma nounroll
        for (int p = 0; p < BM / kRowsPerPass; ++p) {
            const int r = row_in + p * kRowsPerPass;
            if (r >= cnt) continue;
            const u32x4 v = *reinterpret_cast<const u32x4*>(smem.out + plain_out_off<BN>(r, c0));
            plain_w12_store8<BN>(a, m0, n0, n_total, r, c0, v);
        }
    }
#else
    (void)a;
    __builtin_trap();
#endif
}

}  // namespace

// 128x128x64 gfx12 FP16-weight WMMA GEMM (32 KiB LDS = 2 WGs/CU, 256T) for wide F16 linears (e.g. PLE model_proj).
extern "C" __global__ void __launch_bounds__(256)
tf_exl3_plain_w12_128(const Exl3PlainWmmaArgs a) {
    plain_w12_body<128, 128, 256, 2, 4, false>(a);
}

// 64x64x64 gfx12 FP16-weight WMMA GEMM (16 KiB LDS = 4 WGs/CU, 128T, NT x) for narrow/paired F16 linears (GDN a+b).
extern "C" __global__ void __launch_bounds__(128)
tf_exl3_plain_w12_64(const Exl3PlainWmmaArgs a) {
    plain_w12_body<64, 64, 128, 2, 2, true>(a);
}
