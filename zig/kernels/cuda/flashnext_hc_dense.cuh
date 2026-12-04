// Flash Next's dense hyper-connection normalize and mix, included in place by flashnext_hc.cu (one image).
#pragma once

// Dense HC uses the same stored stream sums and FP32 gamma before one BF16 normalization rounding.
extern "C" __global__ void fn_hc_normalize(const __nv_bfloat16* H, const float* PSS, const float* SCALE,
                                            __nv_bfloat16* OUT, float eps, int D, int SS) {
    __shared__ float rinv;
    const int r = blockIdx.x, stream = blockIdx.y, nc = D / 256;
    if (threadIdx.x == 0) {
        const float total = tf_common::sum_rn(nc, [&](int c) { return PSS[(static_cast<long long>(r) * nc + c) * SS + stream]; });
        rinv = tf_common::rms_scale(total, D, eps);
    }
    __syncthreads();
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        const int col = stream * D + d;
        const long long at = static_cast<long long>(r) * SS * D + col;
        OUT[at] = __float2bfloat16_rn(__fmul_rn(__fmul_rn(bf(H[at]), rinv), SCALE[col]));
    }
}

// fn_hc_normalize a block a (row, stream, 256-column slice): each block sums the stream the same way, so the same bits.
extern "C" __global__ void __launch_bounds__(256) fn_hc_normalize_cols(const __nv_bfloat16* H, const float* PSS, const float* SCALE,
                                                                       __nv_bfloat16* OUT, float eps, int D, int SS) {
    __shared__ float rinv;
    const int r = blockIdx.x, stream = blockIdx.y, nc = D / 256;
    if (threadIdx.x == 0) {
        const float total = tf_common::sum_rn(nc, [&](int c) { return PSS[(static_cast<long long>(r) * nc + c) * SS + stream]; });
        rinv = tf_common::rms_scale(total, D, eps);
    }
    __syncthreads();
    const int d = blockIdx.z * 256 + threadIdx.x;
    const int col = stream * D + d;
    const long long at = static_cast<long long>(r) * SS * D + col;
    OUT[at] = __float2bfloat16_rn(__fmul_rn(__fmul_rn(bf(H[at]), rinv), SCALE[col]));
}

// Dense up-projection values are already BF16: sigmoid, product and stream mean keep their original rounding seams.
extern "C" __global__ void fn_hc_dense_mix(const __nv_bfloat16* UP, const __nv_bfloat16* NORMED,
                                            __nv_bfloat16* MIXED, float* XSM, int D, int SS) {
    __shared__ float row[32];
    const int r = blockIdx.x, group = blockIdx.y, d = group * 32 + threadIdx.x;
    float total = 0.0f;
    for (int stream = 0; stream < SS; ++stream) {
        const long long at = (static_cast<long long>(r) * SS + stream) * D + d;
        const float value = rbf(__fmul_rn(bsig(bf(UP[at])), bf(NORMED[at])));
        total = __fadd_rn(total, value);
    }
    const float mixed = rbf(__fdiv_rn(total, static_cast<float>(SS)));
    MIXED[static_cast<long long>(r) * D + d] = __float2bfloat16_rn(mixed);
    row[threadIdx.x] = mixed;
    __syncthreads();
    if (threadIdx.x == 0) {
        float sum = 0.0f;
        for (int i = 0; i < 32; ++i) sum = __fadd_rn(sum, row[i]);
        XSM[static_cast<long long>(r) * (D / 32) + group] = sum;
    }
}

// fn_hc_dense_mix, a warp a 32-column group and eight a block: the same ops, lane 0 summing its group in order.
extern "C" __global__ void __launch_bounds__(256) fn_hc_dense_mix8(const __nv_bfloat16* UP, const __nv_bfloat16* NORMED,
                                                                   __nv_bfloat16* MIXED, float* XSM, int D, int SS) {
    __shared__ float row[8][32];
    const int r = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int group = blockIdx.y * 8 + warp, d = group * 32 + lane;
    if (group >= D / 32) return;
    float total = 0.0f;
    for (int stream = 0; stream < SS; ++stream) {
        const long long at = (static_cast<long long>(r) * SS + stream) * D + d;
        const float value = rbf(__fmul_rn(bsig(bf(UP[at])), bf(NORMED[at])));
        total = __fadd_rn(total, value);
    }
    const float mixed = rbf(__fdiv_rn(total, static_cast<float>(SS)));
    MIXED[static_cast<long long>(r) * D + d] = __float2bfloat16_rn(mixed);
    row[warp][lane] = mixed;
    __syncwarp();
    if (lane == 0) {
        float sum = 0.0f;
        for (int i = 0; i < 32; ++i) sum = __fadd_rn(sum, row[warp][i]);
        XSM[static_cast<long long>(r) * (D / 32) + group] = sum;
    }
}

// Vectorized 128-bit coalesced fn_hc_dense_mix8 (D % 512 == 0, SS == 4): 64 threads x 8 cols = 512 cols/block,
// 8x ILP on bsig/mul, exact * 0.25f == / 4.0f, exact 32-col ascending XSM order -> bit-identical to fn_hc_dense_mix8.
extern "C" __global__ void __launch_bounds__(64) fn_hc_dense_mix_vec(const __nv_bfloat16* __restrict__ UP,
                                                                     const __nv_bfloat16* __restrict__ NORMED,
                                                                     __nv_bfloat16* __restrict__ MIXED,
                                                                     float* __restrict__ XSM, int D, int SS) {
    __shared__ float ms[16][32];
    const int r = blockIdx.x, tid = threadIdx.x;
    const int d0 = blockIdx.y * 512 + tid * 8;
    const long long base = static_cast<long long>(r) * SS * D + d0;
    float m[8];
    if (SS == 4) {
        const uint4 u0 = *reinterpret_cast<const uint4*>(UP + base);
        const uint4 u1 = *reinterpret_cast<const uint4*>(UP + base + D);
        const uint4 u2 = *reinterpret_cast<const uint4*>(UP + base + 2 * D);
        const uint4 u3 = *reinterpret_cast<const uint4*>(UP + base + 3 * D);
        const uint4 n0 = *reinterpret_cast<const uint4*>(NORMED + base);
        const uint4 n1 = *reinterpret_cast<const uint4*>(NORMED + base + D);
        const uint4 n2 = *reinterpret_cast<const uint4*>(NORMED + base + 2 * D);
        const uint4 n3 = *reinterpret_cast<const uint4*>(NORMED + base + 3 * D);
        const __nv_bfloat16* up[4] = {
            reinterpret_cast<const __nv_bfloat16*>(&u0), reinterpret_cast<const __nv_bfloat16*>(&u1),
            reinterpret_cast<const __nv_bfloat16*>(&u2), reinterpret_cast<const __nv_bfloat16*>(&u3),
        };
        const __nv_bfloat16* nm[4] = {
            reinterpret_cast<const __nv_bfloat16*>(&n0), reinterpret_cast<const __nv_bfloat16*>(&n1),
            reinterpret_cast<const __nv_bfloat16*>(&n2), reinterpret_cast<const __nv_bfloat16*>(&n3),
        };
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            float total = 0.0f;
            total = __fadd_rn(total, rbf(__fmul_rn(bsig(bf(up[0][e])), bf(nm[0][e]))));
            total = __fadd_rn(total, rbf(__fmul_rn(bsig(bf(up[1][e])), bf(nm[1][e]))));
            total = __fadd_rn(total, rbf(__fmul_rn(bsig(bf(up[2][e])), bf(nm[2][e]))));
            total = __fadd_rn(total, rbf(__fmul_rn(bsig(bf(up[3][e])), bf(nm[3][e]))));
            m[e] = rbf(__fmul_rn(total, 0.25f));
        }
    } else {
        float tot[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (int s = 0; s < SS; ++s) {
            const uint4 uv = *reinterpret_cast<const uint4*>(UP + base + static_cast<long long>(s) * D);
            const uint4 nv = *reinterpret_cast<const uint4*>(NORMED + base + static_cast<long long>(s) * D);
            const __nv_bfloat16* up = reinterpret_cast<const __nv_bfloat16*>(&uv);
            const __nv_bfloat16* nm = reinterpret_cast<const __nv_bfloat16*>(&nv);
#pragma unroll
            for (int e = 0; e < 8; ++e) tot[e] = __fadd_rn(tot[e], rbf(__fmul_rn(bsig(bf(up[e])), bf(nm[e]))));
        }
#pragma unroll
        for (int e = 0; e < 8; ++e) m[e] = rbf(__fdiv_rn(tot[e], static_cast<float>(SS)));
    }
    const uint4 out = make_uint4(pack(m[0], m[1]), pack(m[2], m[3]), pack(m[4], m[5]), pack(m[6], m[7]));
    *reinterpret_cast<uint4*>(MIXED + static_cast<long long>(r) * D + d0) = out;
    const int grp = tid >> 2, sub = tid & 3;
#pragma unroll
    for (int e = 0; e < 8; ++e) ms[grp][sub * 8 + e] = m[e];
    __syncwarp();
    if (sub == 0) {
        float sum = 0.0f;
        for (int i = 0; i < 32; ++i) sum = __fadd_rn(sum, ms[grp][i]);
        XSM[static_cast<long long>(r) * (D / 32) + blockIdx.y * 16 + grp] = sum;
    }
}

// 2048-col (NC=8, S=4) fused writeback+normalize with load-before-store, optional V_Y16 bf16 routed slots,
// direct shared expert fp32 rows (no scatter), and zero-slice skip.
template <int MODE, bool Y16>
__device__ __forceinline__ void hc_wbn_d8_lean(const __nv_bfloat16* H, __nv_bfloat16* HOUT, float* __restrict__ PSS,
                                               const float* __restrict__ BR, const __nv_bfloat16* __restrict__ INJ,
                                               const float* __restrict__ Y, const float* __restrict__ WTS,
                                               const float* __restrict__ SCALE, __nv_bfloat16* __restrict__ NORM,
                                               long long RS, float eps, int TOPK, int SLOTS, int WORLD, int ZERO) {
    constexpr int NC = 8, S = 4, D = NC * 256;
    __shared__ float red[NC][8][S];
    __shared__ float rinv[S];
    const int r = blockIdx.x, warp = threadIdx.x >> 5;
    float injv[S];
#pragma unroll
    for (int s = 0; s < S; ++s) injv[s] = bf(INJ[r * S + s]);
    float hv[NC][S];
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        const int d = c * 256 + threadIdx.x;
        const long long at0 = static_cast<long long>(r) * S * D + d;
        float h0[S];
#pragma unroll
        for (int s = 0; s < S; ++s) h0[s] = bf(H[at0 + static_cast<long long>(s) * D]);
        float branch = 0.0f;
        if constexpr (MODE == 4) {
            float acc = BR[static_cast<long long>(r) * D + d];
            for (int k = 1; k < WORLD - ZERO; ++k) acc = __fadd_rn(acc, BR[k * RS + static_cast<long long>(r) * D + d]);
            if (ZERO) acc = __fadd_rn(acc, 0.0f);
            branch = rbf(acc);
        } else {
            float acc = 0.0f;
            for (int k = 0; k < TOPK; ++k) {
                const long long at = static_cast<long long>(r) * SLOTS + k;
                const float yv = Y16 ? bf(reinterpret_cast<const __nv_bfloat16*>(Y)[at * 2 * D + D + d]) : Y[at * D + d];
                acc = __fmaf_rn(yv, WTS[at], acc);
            }
            const long long at = static_cast<long long>(r) * SLOTS + TOPK;
            acc = __fmaf_rn(BR != nullptr ? BR[static_cast<long long>(r) * D + d] : Y[at * D + d], WTS[at], acc);
            branch = rbf(acc);
        }
#pragma unroll
        for (int s = 0; s < S; ++s) hv[c][s] = rbf(__fmaf_rn(branch, injv[s], h0[s]));
#pragma unroll
        for (int s = 0; s < S; ++s) HOUT[at0 + static_cast<long long>(s) * D] = __float2bfloat16_rn(hv[c][s]);
#pragma unroll
        for (int s = 0; s < S; ++s) {
            const float ss = warp_sum(__fmul_rn(hv[c][s], hv[c][s]));
            if ((threadIdx.x & 31) == 0) red[c][warp][s] = ss;
        }
    }
    __syncthreads();
    if (threadIdx.x < S) {
        float all = 0.0f;
        for (int c = 0; c < NC; ++c) {
            float total = 0.0f;
            for (int w = 0; w < 8; ++w) total = __fadd_rn(total, red[c][w][threadIdx.x]);
            PSS[(static_cast<long long>(r) * NC + c) * S + threadIdx.x] = total;
            all = __fadd_rn(all, total);
        }
        rinv[threadIdx.x] = tf_common::rms_scale(all, D, eps);
    }
    __syncthreads();
#pragma unroll
    for (int c = 0; c < NC; ++c)
#pragma unroll
        for (int s = 0; s < S; ++s) {
            const int col = s * D + c * 256 + threadIdx.x;
            NORM[static_cast<long long>(r) * S * D + col] =
                __float2bfloat16_rn(__fmul_rn(__fmul_rn(hv[c][s], rinv[s]), SCALE[col]));
        }
}

extern "C" __global__ void __launch_bounds__(256) fn_hc_writeback_norm_moe_d8_lean(
    const __nv_bfloat16* H, __nv_bfloat16* HOUT, float* PSS, const __nv_bfloat16* INJ, const float* Y,
    const float* WTS, const float* SH, const float* SCALE, __nv_bfloat16* NORM, float eps, int TOPK, int SLOTS) {
    hc_wbn_d8_lean<2, false>(H, HOUT, PSS, SH, INJ, Y, WTS, SCALE, NORM, 0, eps, TOPK, SLOTS, 1, 0);
}

extern "C" __global__ void __launch_bounds__(256) fn_hc_writeback_norm_moe16_d8(
    const __nv_bfloat16* H, __nv_bfloat16* HOUT, float* PSS, const __nv_bfloat16* INJ, const float* Y,
    const float* WTS, const float* SH, const float* SCALE, __nv_bfloat16* NORM, float eps, int TOPK, int SLOTS) {
    hc_wbn_d8_lean<2, true>(H, HOUT, PSS, SH, INJ, Y, WTS, SCALE, NORM, 0, eps, TOPK, SLOTS, 1, 0);
}

extern "C" __global__ void __launch_bounds__(256) fn_hc_writeback_norm_slices_d8_lean(
    const __nv_bfloat16* H, __nv_bfloat16* HOUT, float* PSS, const float* BR, const __nv_bfloat16* INJ, long long RS,
    const float* SCALE, __nv_bfloat16* NORM, float eps, int WORLD, int ZERO) {
    hc_wbn_d8_lean<4, false>(H, HOUT, PSS, BR, INJ, nullptr, nullptr, SCALE, NORM, RS, eps, 0, 1, WORLD, ZERO);
}

extern "C" __global__ void __launch_bounds__(256) fn_hc_y16_widen_d8(float* Y, int SLOTS) {
    constexpr int D = 2048, NC = 8;
    const long long at = static_cast<long long>(blockIdx.x) * SLOTS + blockIdx.y;
    const __nv_bfloat16* y16 = reinterpret_cast<const __nv_bfloat16*>(Y) + at * 2 * D + D;
    float v[NC];
#pragma unroll
    for (int j = 0; j < NC; ++j) v[j] = bf(y16[j * 256 + threadIdx.x]);
    __syncthreads();
#pragma unroll
    for (int j = 0; j < NC; ++j) Y[at * D + j * 256 + threadIdx.x] = v[j];
}
