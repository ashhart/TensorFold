// Fused lossless BF16 DFlash2 drafter kernels: 8-wave RMSNorm, dyn_conv + RMS/mask, fused QK RoPE.
#pragma once

namespace {

__device__ __forceinline__ float draft_rne_bf16_f(float f) {
    return bf16_to_float(float_to_bf16(f));
}

__device__ __forceinline__ uint32_t draft_pack2_bf16(float a, float b) {
    return static_cast<uint32_t>(float_to_bf16(a)) | (static_cast<uint32_t>(float_to_bf16(b)) << 16);
}

__device__ __forceinline__ float draft_bf_step(float acc, float a, float b) {
    return draft_rne_bf16_f(acc + draft_rne_bf16_f(a * b));
}

// Exact single-wave stride-32 FP32 sum of squares matching ops/act.hip's rms_kernel<hip_bfloat16> / add_rms_body.
__device__ __forceinline__ float draft_rms_inv(const uint16_t* row_h, int D, float eps, float* inv_s) {
    __syncthreads();
    if (threadIdx.x < 32) {
        constexpr int kLoads = 16;
        float sum = 0.0f;
        int i = threadIdx.x;
        for (; i + (kLoads - 1) * 32 < D; i += kLoads * 32) {
            float v[kLoads];
#pragma unroll
            for (int k = 0; k < kLoads; ++k) v[k] = bf16_to_float(row_h[i + 32 * k]);
#pragma unroll
            for (int k = 0; k < kLoads; ++k) sum += v[k] * v[k];
        }
        for (; i < D; i += 32) {
            const float v = bf16_to_float(row_h[i]);
            sum += v * v;
        }
        const float total = __shfl(wave_sum(sum), 0, 32);
        const float inv = rsqrtf(total / static_cast<float>(D) + eps);
        if (threadIdx.x == 0) *inv_s = inv;
    }
    __syncthreads();
    return *inv_s;
}

// Compute 8 BF16 elements of dyn_conv at row `t`, col `c`, returning 4 packed u32 BF16 pairs.
__device__ __forceinline__ void draft_dyn_conv8(const uint16_t* x16, const uint16_t* d16, const float* base0,
                                                const float* base1, const uint16_t* r16, long long row0, long long row1,
                                                long long dyn_row, int groups, int c, int g, bool has_l1,
                                                uint32_t (&out4)[4]) {
    const float dyn0 = bf16_to_float(d16[dyn_row + g]);
    const float dyn1 = has_l1 ? bf16_to_float(d16[dyn_row + groups + g]) : 0.0f;
    const uint4 x0v = *reinterpret_cast<const uint4*>(x16 + row0 + c);
    const uint4 x1v = has_l1 ? *reinterpret_cast<const uint4*>(x16 + row1 + c) : make_uint4(0, 0, 0, 0);
    const uint4 rv = r16 ? *reinterpret_cast<const uint4*>(r16 + row0 + c) : make_uint4(0, 0, 0, 0);
    const float4 b0a = *reinterpret_cast<const float4*>(base0 + c);
    const float4 b0b = *reinterpret_cast<const float4*>(base0 + c + 4);
    const float4 b1a = has_l1 ? *reinterpret_cast<const float4*>(base1 + c) : make_float4(0, 0, 0, 0);
    const float4 b1b = has_l1 ? *reinterpret_cast<const float4*>(base1 + c + 4) : make_float4(0, 0, 0, 0);
    const float b0[8] = {b0a.x, b0a.y, b0a.z, b0a.w, b0b.x, b0b.y, b0b.z, b0b.w};
    const float b1[8] = {b1a.x, b1a.y, b1a.z, b1a.w, b1b.x, b1b.y, b1b.z, b1b.w};
    const uint16_t* x0 = reinterpret_cast<const uint16_t*>(&x0v);
    const uint16_t* x1 = reinterpret_cast<const uint16_t*>(&x1v);
    const uint16_t* rp = reinterpret_cast<const uint16_t*>(&rv);
    float vf[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float xf0 = bf16_to_float(x0[j]);
        float tot = draft_bf_step(draft_bf_step(0.0f, b0[j], xf0), dyn0, xf0);
        if (has_l1) {
            const float xf1 = bf16_to_float(x1[j]);
            tot = draft_bf_step(draft_bf_step(tot, b1[j], xf1), dyn1, xf1);
        }
        if (r16 != nullptr) tot = draft_rne_bf16_f(tot + bf16_to_float(rp[j]));
        vf[j] = tot;
    }
    out4[0] = draft_pack2_bf16(vf[0], vf[1]);
    out4[1] = draft_pack2_bf16(vf[2], vf[3]);
    out4[2] = draft_pack2_bf16(vf[4], vf[5]);
    out4[3] = draft_pack2_bf16(vf[6], vf[7]);
}

}  // namespace

extern "C" {

// Vectorized BF16 RMSNorm preserving ops/act.hip's exact single-wave stride-32 FP32 sum of squares (D <= 8192, D % 8 == 0).
__global__ void __launch_bounds__(256)
tf_draft_rms(const uint16_t* X, const float* W, uint16_t* OUT, int D, float eps) {
#if defined(__gfx942__)
    (void)X; (void)W; (void)OUT; (void)D; (void)eps;
    __builtin_trap();
    return;
#endif
    alignas(16) __shared__ uint16_t row_h[8192];
    __shared__ float inv_s;
    const long long row = static_cast<long long>(blockIdx.x) * D;
    const uint16_t* xr = X + row;
    uint16_t* yr = OUT + row;
    const int n8 = D >> 3;
    uint32_t sv[4][4];
#pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int c8 = threadIdx.x + it * 256;
        if (c8 < n8) {
            const uint4 v = *reinterpret_cast<const uint4*>(xr + (c8 << 3));
            sv[it][0] = v.x;
            sv[it][1] = v.y;
            sv[it][2] = v.z;
            sv[it][3] = v.w;
            *reinterpret_cast<uint4*>(row_h + (c8 << 3)) = v;
        }
    }
    const float inv = draft_rms_inv(row_h, D, eps, &inv_s);
#pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int c8 = threadIdx.x + it * 256;
        if (c8 < n8) {
            const int c = c8 << 3;
            const float4 wa = *reinterpret_cast<const float4*>(W + c);
            const float4 wb = *reinterpret_cast<const float4*>(W + c + 4);
            const float ws[8] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w};
            const uint16_t* h = reinterpret_cast<const uint16_t*>(sv[it]);
            uint16_t ov[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) ov[j] = float_to_bf16(bf16_to_float(h[j]) * inv * ws[j]);
            *reinterpret_cast<uint4*>(yr + c) = *reinterpret_cast<const uint4*>(ov);
        }
    }
}

// Fused branch-1 BF16 dyn_conv (+ RES -> H_OUT) + exact stride-32 RMSNorm (-> X_OUT), D <= 8192. Grid (rows).
__global__ void __launch_bounds__(256)
tf_draft_dyn_conv_rms(const uint16_t* X, const uint16_t* DYN, const float* BASE, const uint16_t* RES, const float* W,
                      uint16_t* H_OUT, uint16_t* X_OUT, int D, int group, int block_rows, float eps) {
#if defined(__gfx942__)
    (void)X; (void)DYN; (void)BASE; (void)RES; (void)W; (void)H_OUT; (void)X_OUT; (void)D; (void)group; (void)block_rows; (void)eps;
    __builtin_trap();
    return;
#endif
    alignas(16) __shared__ uint16_t row_h[8192];
    __shared__ float inv_s;
    const int t = blockIdx.x;
    const bool pow2 = (group & (group - 1)) == 0;
    const int g_shift = __ffs(group) - 1;
    const int groups = pow2 ? (D >> g_shift) : (D / group);
    const bool has_l1 = (t % block_rows) > 0;
    const long long row0 = static_cast<long long>(t) * D, row1 = row0 - D;
    const long long dyn_row = static_cast<long long>(t) * (4 * groups) + 2 * groups;
    const float* base0 = BASE + 2 * D;
    const float* base1 = base0 + D;
    const int n8 = D >> 3;
    uint32_t sv[4][4];
#pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int c8 = threadIdx.x + it * 256;
        if (c8 < n8) {
            const int c = c8 << 3;
            const int g = pow2 ? (c >> g_shift) : (c / group);
            draft_dyn_conv8(X, DYN, base0, base1, RES, row0, row1, dyn_row, groups, c, g, has_l1, sv[it]);
            const uint4 packed = make_uint4(sv[it][0], sv[it][1], sv[it][2], sv[it][3]);
            *reinterpret_cast<uint4*>(H_OUT + row0 + c) = packed;
            *reinterpret_cast<uint4*>(row_h + c) = packed;
        }
    }
    const float inv = draft_rms_inv(row_h, D, eps, &inv_s);
    uint16_t* xr = X_OUT + row0;
#pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int c8 = threadIdx.x + it * 256;
        if (c8 < n8) {
            const int c = c8 << 3;
            const float4 wa = *reinterpret_cast<const float4*>(W + c);
            const float4 wb = *reinterpret_cast<const float4*>(W + c + 4);
            const uint16_t* h = reinterpret_cast<const uint16_t*>(sv[it]);
            *reinterpret_cast<uint4*>(xr + c) = make_uint4(
                draft_pack2_bf16(bf16_to_float(h[0]) * inv * wa.x, bf16_to_float(h[1]) * inv * wa.y),
                draft_pack2_bf16(bf16_to_float(h[2]) * inv * wa.z, bf16_to_float(h[3]) * inv * wa.w),
                draft_pack2_bf16(bf16_to_float(h[4]) * inv * wb.x, bf16_to_float(h[5]) * inv * wb.y),
                draft_pack2_bf16(bf16_to_float(h[6]) * inv * wb.z, bf16_to_float(h[7]) * inv * wb.w));
        }
    }
}

// Fused last-layer branch-1 dyn_conv + mask_rows + exact stride-32 final RMSNorm (-> X_OUT), D <= 8192.
__global__ void __launch_bounds__(256)
tf_draft_dyn_conv_mask_rms(const uint16_t* X, const uint16_t* DYN, const float* BASE, const uint16_t* RES,
                           const float* W, uint16_t* X_OUT, int D, int group, int block_rows, float eps) {
#if defined(__gfx942__)
    (void)X; (void)DYN; (void)BASE; (void)RES; (void)W; (void)X_OUT; (void)D; (void)group; (void)block_rows; (void)eps;
    __builtin_trap();
    return;
#endif
    alignas(16) __shared__ uint16_t row_h[8192];
    __shared__ float inv_s;
    const int out_r = blockIdx.x;
    const int t = (out_r / (block_rows - 1)) * block_rows + 1 + (out_r % (block_rows - 1));
    const bool pow2 = (group & (group - 1)) == 0;
    const int g_shift = __ffs(group) - 1;
    const int groups = pow2 ? (D >> g_shift) : (D / group);
    const long long row0 = static_cast<long long>(t) * D, row1 = row0 - D;
    const long long out_off = static_cast<long long>(out_r) * D;
    const long long dyn_row = static_cast<long long>(t) * (4 * groups) + 2 * groups;
    const float* base0 = BASE + 2 * D;
    const float* base1 = base0 + D;
    const int n8 = D >> 3;
    uint32_t sv[4][4];
#pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int c8 = threadIdx.x + it * 256;
        if (c8 < n8) {
            const int c = c8 << 3;
            const int g = pow2 ? (c >> g_shift) : (c / group);
            draft_dyn_conv8(X, DYN, base0, base1, RES, row0, row1, dyn_row, groups, c, g, true, sv[it]);
            *reinterpret_cast<uint4*>(row_h + c) = make_uint4(sv[it][0], sv[it][1], sv[it][2], sv[it][3]);
        }
    }
    const float inv = draft_rms_inv(row_h, D, eps, &inv_s);
    uint16_t* xr = X_OUT + out_off;
#pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int c8 = threadIdx.x + it * 256;
        if (c8 < n8) {
            const int c = c8 << 3;
            const float4 wa = *reinterpret_cast<const float4*>(W + c);
            const float4 wb = *reinterpret_cast<const float4*>(W + c + 4);
            const uint16_t* h = reinterpret_cast<const uint16_t*>(sv[it]);
            *reinterpret_cast<uint4*>(xr + c) = make_uint4(
                draft_pack2_bf16(bf16_to_float(h[0]) * inv * wa.x, bf16_to_float(h[1]) * inv * wa.y),
                draft_pack2_bf16(bf16_to_float(h[2]) * inv * wa.z, bf16_to_float(h[3]) * inv * wa.w),
                draft_pack2_bf16(bf16_to_float(h[4]) * inv * wb.x, bf16_to_float(h[5]) * inv * wb.y),
                draft_pack2_bf16(bf16_to_float(h[6]) * inv * wb.z, bf16_to_float(h[7]) * inv * wb.w));
        }
    }
}

// Fused Q + K head-128 RMSNorm + RoPE (BF16 -> FP32, 0 LDS, 0 barriers), preserving ops/rope.hpp's exact arithmetic.
__global__ void __launch_bounds__(256)
tf_draft_qk_rope(const uint16_t* Q, const uint16_t* K, const float* QW, const float* KW, float eps, int rows,
                 int q_heads, int kv_heads, float theta, const int* pos, float* Q_OUT, float* K_OUT) {
#if defined(__gfx942__)
    (void)Q; (void)K; (void)QW; (void)KW; (void)eps; (void)rows; (void)q_heads; (void)kv_heads; (void)theta; (void)pos; (void)Q_OUT; (void)K_OUT;
    __builtin_trap();
    return;
#endif
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    const int g = blockIdx.x * 8 + wave;
    const int q_total = rows * q_heads;
    const int total = q_total + rows * kv_heads;
    if (g >= total) return;
    const bool is_q = g < q_total;
    const int idx = is_q ? g : (g - q_total);
    const int heads = is_q ? q_heads : kv_heads;
    const int r = idx / heads;
    const uint16_t* src = (is_q ? Q : K) + static_cast<long long>(idx) * kHead;
    const float* w = is_q ? QW : KW;
    float* dst = (is_q ? Q_OUT : K_OUT) + static_cast<long long>(idx) * kHead;
    const float v0 = bf16_to_float(src[lane]);
    const float v1 = bf16_to_float(src[lane + 32]);
    const float v2 = bf16_to_float(src[lane + 64]);
    const float v3 = bf16_to_float(src[lane + 96]);
    const float sq = ((v0 * v0 + v1 * v1) + v2 * v2) + v3 * v3;
    const float inv = rsqrtf(__shfl(wave_sum(sq), 0, 32) / static_cast<float>(kHead) + eps);
    const float x0 = draft_rne_bf16_f(v0 * inv * w[lane]);
    const float x1 = draft_rne_bf16_f(v1 * inv * w[lane + 32]);
    const float x2 = draft_rne_bf16_f(v2 * inv * w[lane + 64]);
    const float x3 = draft_rne_bf16_f(v3 * inv * w[lane + 96]);
    const float p = static_cast<float>(pos[r]);
    const float ang0 = p * (1.0f / powf(theta, static_cast<float>(lane) / 64.0f));
    const float ang1 = p * (1.0f / powf(theta, static_cast<float>(lane + 32) / 64.0f));
    const float cs0 = cosf(ang0);
    const float sn0 = sinf(ang0);
    const float cs1 = cosf(ang1);
    const float sn1 = sinf(ang1);
    dst[lane] = draft_rne_bf16_f(x0 * cs0 - x2 * sn0);
    dst[lane + 64] = draft_rne_bf16_f(x0 * sn0 + x2 * cs0);
    dst[lane + 32] = draft_rne_bf16_f(x1 * cs1 - x3 * sn1);
    dst[lane + 96] = draft_rne_bf16_f(x1 * sn1 + x3 * cs1);
}

}  // extern "C"
