// 128x128 block-scaled MXFP8 x MXFP8 dense GEMM supporting 1-3 fused weight segments sharing quantized x.
#pragma once

#include "common/l2_policy.cuh"
#include "mma4_mxf8.cuh"

namespace tf_ck_mxf8_lane {

constexpr int BM = 128, BN = 128, TILE_K = 64, WM = 2, WN = 4, THREADS = 256, STAGES = 2;
constexpr int MT = BM / WM / 16, NT = BN / WN / 8;
constexpr int X_BYTES = BM * TILE_K;
constexpr int SX_BYTES = BM * 2;
constexpr int W_BYTES = BN * TILE_K;
constexpr int SW_BYTES = BN * 2;
constexpr int STAGE_BYTES = X_BYTES + SX_BYTES + W_BYTES + SW_BYTES;
constexpr int SMEM_BYTES = STAGES * STAGE_BYTES;

static_assert(STAGE_BYTES % 128 == 0, "MXFP8 lane stage stride must stay 128-byte aligned");

// Store two outputs to row `row` at `col, col + 1` in BF16 (alignment-safe) or FP32.
__device__ __forceinline__ void store_pair(void* out, int out_f32, int row, int col, int N, int ld, float v0,
                                           float v1) {
    if (out_f32) {
        float* dst = static_cast<float*>(out) + static_cast<size_t>(row) * ld + col;
        if (col + 1 < N && (reinterpret_cast<uintptr_t>(dst) & 7u) == 0u) {
            *reinterpret_cast<float2*>(dst) = make_float2(v0, v1);
        } else {
            if (col < N) dst[0] = v0;
            if (col + 1 < N) dst[1] = v1;
        }
        return;
    }
    __nv_bfloat16* dst = static_cast<__nv_bfloat16*>(out) + static_cast<size_t>(row) * ld + col;
    if (col + 1 < N && (reinterpret_cast<uintptr_t>(dst) & 3u) == 0u) {
        *reinterpret_cast<__nv_bfloat162*>(dst) = __floats2bfloat162_rn(v0, v1);
    } else {
        if (col < N) dst[0] = __float2bfloat16_rn(v0);
        if (col + 1 < N) dst[1] = __float2bfloat16_rn(v1);
    }
}

}  // namespace tf_ck_mxf8_lane

// 128x128 MXFP8 x MXFP8 dense GEMM over 1-3 fused segments sharing quantized x_codes/x_scales with PDL + L2 hints.
extern "C" __global__ void __launch_bounds__(256, 2)
    tf_ck_mxf8_128(const uint8_t* __restrict__ x_codes, const uint8_t* __restrict__ x_scales,
                   const uint8_t* __restrict__ w0, const uint8_t* __restrict__ ws0, void* __restrict__ out0,
                   int n0_seg, int ld0, float alpha0, const uint8_t* __restrict__ w1, const uint8_t* __restrict__ ws1,
                   void* __restrict__ out1, int n1_seg, int ld1, float alpha1, const uint8_t* __restrict__ w2,
                   const uint8_t* __restrict__ ws2, void* __restrict__ out2, int n2_seg, int ld2, float alpha2, int M,
                   int K, int group, int out_f32) {
    using namespace tf_ck_mxf8_lane;
    extern __shared__ __align__(128) unsigned char buf[];
    const int nt0 = (n0_seg + BN - 1) / BN;
    const int nt1 = n1_seg > 0 ? (n1_seg + BN - 1) / BN : 0;
    const int nt2 = n2_seg > 0 ? (n2_seg + BN - 1) / BN : 0;
    const int total_nt = nt0 + nt1 + nt2;
    const int rows_t = (M + BM - 1) / BM;
    if (total_nt <= 0 || static_cast<int>(blockIdx.x) >= rows_t * total_nt) {
        tf_common::pdl_launch();
        return;
    }
    const int2 at = qmm_frag::tile_of(blockIdx.x, M, total_nt * BN, BM, BN, group);
    const int m0 = at.x, gct = at.y / BN;
    const uint8_t* w = w0;
    const uint8_t* ws = ws0;
    void* out = out0;
    int N = n0_seg, ld = ld0, n0 = gct * BN;
    float alpha = alpha0;
    if (gct >= nt0 + nt1) {
        w = w2;
        ws = ws2;
        out = out2;
        N = n2_seg;
        ld = ld2;
        n0 = (gct - nt0 - nt1) * BN;
        alpha = alpha2;
    } else if (gct >= nt0) {
        w = w1;
        ws = ws1;
        out = out1;
        N = n1_seg;
        ld = ld1;
        n0 = (gct - nt0) * BN;
        alpha = alpha1;
    }
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
    const int r0 = (warp / WN) * (BM / WM), c0 = (warp % WN) * (BN / WN);
    const int tj_w = c0 >> 6, lc0 = c0 & 63;
    const int KG = K / TILE_K;
    const bool sx_in = tid < BM && (m0 + tid < M);
    const uint16_t* sx_row =
        sx_in ? reinterpret_cast<const uint16_t*>(x_scales + static_cast<size_t>(m0 + tid) * (K / 32)) : nullptr;
    auto stage_ptr = [&](int s) { return buf + s * STAGE_BYTES; };
    auto load_async = [&](int s, int kg) {
        unsigned char* p = stage_ptr(s);
        unsigned char* pw = p + X_BYTES + SX_BYTES;
        unsigned char* psw = pw + W_BYTES;
#pragma unroll
        for (int c = tid; c < BM * 4; c += THREADS) {
            const int r = c >> 2, ch = c & 3;
            const bool in = m0 + r < M;
            const size_t src_off = static_cast<size_t>(in ? m0 + r : 0) * K + kg * TILE_K + ch * 16;
            qmm_frag::cp16z(p + r * TILE_K + mma4::chunk<mma4::A8>(r, ch) * 16, x_codes + src_off, in);
        }
#pragma unroll
        for (int c = tid; c < W_BYTES / 16; c += THREADS) {
            const int tj = c >> 8, off = c & 255;
            const bool in = n0 + 64 * tj < N;
            const size_t from = (static_cast<size_t>(n0 / 64 + (in ? tj : 0)) * KG + kg) * 4096 + off * 16;
            qmm_frag::cp16z(pw + c * 16, w + from, in);
        }
        if (tid < 16) {
            const int tj = tid >> 3, off = tid & 7;
            const bool in = n0 + 64 * tj < N;
            const size_t from = (static_cast<size_t>(n0 / 64 + (in ? tj : 0)) * KG + kg) * 128 + off * 16;
            qmm_frag::cp16z(psw + tid * 16, ws + from, in);
        }
    };
    float acc[MT][NT][4];
#pragma unroll
    for (int i = 0; i < MT; ++i)
#pragma unroll
        for (int j = 0; j < NT; ++j) acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.0f;
    tf_common::pdl_wait();
#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        if (s < KG) {
            load_async(s, s);
            if (tid < BM) *reinterpret_cast<uint16_t*>(stage_ptr(s) + X_BYTES + tid * 2) = sx_in ? __ldg(sx_row + s) : 0u;
        }
        qmm_frag::commit();
    }
    const int q = lane >> 3, rr = lane & 7;
    const int live = min(MT, max(0, (M - m0 - r0 + 15) / 16));
    for (int it = 0; it < KG; ++it) {
        qmm_frag::wait<STAGES - 2>();
        __syncthreads();
        const int next = it + STAGES - 1;
        uint16_t next_sv = 0u;
        if (next < KG) {
            load_async(next % STAGES, next);
            if (sx_in) next_sv = __ldg(sx_row + next);
        }
        qmm_frag::commit();
        const unsigned char* p = stage_ptr(it % STAGES);
        const uint16_t* psx16 = reinterpret_cast<const uint16_t*>(p + X_BYTES);
        const uint2* pw = reinterpret_cast<const uint2*>(p + X_BYTES + SX_BYTES);
        const unsigned char* psw = reinterpret_cast<const unsigned char*>(pw) + W_BYTES;
        uint16_t sa2[MT];
#pragma unroll
        for (int i = 0; i < MT; ++i) sa2[i] = psx16[r0 + i * 16 + g + (t & 1) * 8];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            uint2 b[NT];
            uint32_t sb[NT];
#pragma unroll
            for (int j = 0; j < NT; ++j) {
                b[j] = pw[(tj_w * 2 + h) * 256 + (lc0 / 8 + j) * 32 + lane];
                sb[j] = static_cast<uint32_t>(psw[(tj_w * 2 + h) * 64 + lc0 + j * 8 + g]);
            }
            uint32_t a[2][4];
            if (live > 0) {
                const int r = r0 + rr + (q & 1) * 8;
                qmm_frag::ldmatrix4(a[0], p + r * TILE_K + mma4::chunk<mma4::A8>(r, 2 * h + (q >> 1)) * 16);
            }
#pragma unroll
            for (int i = 0; i < MT; ++i) {
                if (i >= live) break;
                if (i + 1 < live) {
                    const int rn = r0 + (i + 1) * 16 + rr + (q & 1) * 8;
                    qmm_frag::ldmatrix4(a[(i + 1) & 1],
                                        p + rn * TILE_K + mma4::chunk<mma4::A8>(rn, 2 * h + (q >> 1)) * 16);
                }
                const uint32_t sa = h ? static_cast<uint32_t>(sa2[i] >> 8) : static_cast<uint32_t>(sa2[i] & 0xFFu);
#pragma unroll
                for (int j = 0; j < NT; ++j) mma4::mma_mxf8_e4m3(acc[i][j], a[i & 1], b[j].x, b[j].y, sa, sb[j]);
            }
        }
        if (next < KG && tid < BM) *reinterpret_cast<uint16_t*>(stage_ptr(next % STAGES) + X_BYTES + tid * 2) = next_sv;
    }
    qmm_frag::wait<0>();
    tf_common::pdl_launch();
#pragma unroll
    for (int i = 0; i < MT; ++i)
#pragma unroll
        for (int j = 0; j < NT; ++j) {
            const int col = n0 + c0 + j * 8 + t * 2;
            if (col >= N) continue;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int row = m0 + r0 + i * 16 + g + h * 8;
                if (row >= M) continue;
                store_pair(out, out_f32, row, col, N, ld, acc[i][j][2 * h] * alpha, acc[i][j][2 * h + 1] * alpha);
            }
        }
}
