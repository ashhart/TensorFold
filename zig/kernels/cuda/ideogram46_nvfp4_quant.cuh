#pragma once
namespace tf_id46_fp4 {

typedef __nv_bfloat16 bf16;

__device__ __forceinline__ float bf(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
__device__ __forceinline__ float ld(const bf16* p) { return __bfloat162float(*p); }

using tf_common::warp_sum;

__device__ __forceinline__ float warp_max(float v) {
    for (int offset = 16; offset > 0; offset >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, offset));
    return v;
}

__device__ __forceinline__ uint8_t pack_e2m1x2(float even_v, float odd_v) {
    uint32_t out;
    asm("{\n\t"
        ".reg .b8 tmp;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 tmp, %2, %1;\n\t"
        "cvt.u32.u8 %0, tmp;\n\t"
        "}" : "=r"(out) : "f"(even_v), "f"(odd_v));
    return static_cast<uint8_t>(out);
}

__device__ __forceinline__ void emit_nvfp4_16(const float (&v)[16], float t_s, int r, int cb, int g, int n_cb,
                                              int K, uint8_t* q_out, uint8_t* s_out, float& bmax_out) {
    float bmax = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) bmax = fmaxf(bmax, fabsf(v[i]));
    bmax_out = bmax;

    const float scaled_bs = fminf(fmaxf(bmax * __frcp_rn(6.0f * t_s), 0.015625f), 448.0f);
    const __nv_fp8_storage_t bs_fp8 = __nv_cvt_float_to_fp8(scaled_bs, __NV_SATFINITE, __NV_E4M3);
    const float bs_f32 = __half2float(__half(__nv_cvt_fp8_to_halfraw(bs_fp8, __NV_E4M3)));
    const float recip = __frcp_rn(t_s * bs_f32);

    uint8_t packed_bytes[8];
#pragma unroll
    for (int p = 0; p < 8; ++p) {
        packed_bytes[p] = pack_e2m1x2(v[2 * p] * recip, v[2 * p + 1] * recip);
    }
    const int col_blk = cb * 4 + g;
    *reinterpret_cast<uint64_t*>(q_out + (size_t)r * (K / 2) + col_blk * 8) =
        *reinterpret_cast<const uint64_t*>(packed_bytes);

    const uint32_t lane_b = static_cast<uint32_t>(static_cast<uint8_t>(bs_fp8));
    const int lbase = (threadIdx.x & 31) & ~3;
    const uint32_t s0 = __shfl_sync(0xffffffffu, lane_b, lbase + 0);
    const uint32_t s1 = __shfl_sync(0xffffffffu, lane_b, lbase + 1);
    const uint32_t s2 = __shfl_sync(0xffffffffu, lane_b, lbase + 2);
    const uint32_t s3 = __shfl_sync(0xffffffffu, lane_b, lbase + 3);
    if (g == 0) {
        const int rb = r >> 7, r_hi = (r >> 5) & 3, r_lo = r & 31;
        const size_t s_base = ((size_t)rb * n_cb + cb) * 512 + (size_t)r_lo * 16 + r_hi * 4;
        *reinterpret_cast<uint32_t*>(s_out + s_base) = s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
    }
}

__device__ __forceinline__ void emit_zero_row(int r, int cb, int g, int n_cb, int K, uint8_t* q_out, uint8_t* s_out) {
    const int col_blk = cb * 4 + g;
    *reinterpret_cast<uint64_t*>(q_out + (size_t)r * (K / 2) + col_blk * 8) = 0ull;
    if (g == 0) {
        const int rb = r >> 7, r_hi = (r >> 5) & 3, r_lo = r & 31;
        const size_t s_base = ((size_t)rb * n_cb + cb) * 512 + (size_t)r_lo * 16 + r_hi * 4;
        *reinterpret_cast<uint32_t*>(s_out + s_base) = 0u;
    }
}

}  // namespace tf_id46_fp4

using namespace tf_id46_fp4;

// Vectorized absmax over BF16 tensor [count] -> atomicMax into zero-initialized amax_u32
extern "C" __global__ void __launch_bounds__(256)
tf_id46_absmax_bf16(const bf16* __restrict__ X, uint32_t* __restrict__ amax_u32, int64_t count) {
    __shared__ float smax[8];
    const int64_t tid = (int64_t)blockIdx.x * 256 + threadIdx.x;
    const int64_t stride = (int64_t)gridDim.x * 256;
    const int64_t n8 = count / 8;
    const uint4* xv = reinterpret_cast<const uint4*>(X);
    float vmax = 0.0f;
    for (int64_t i = tid; i < n8; i += stride) {
        const uint4 w = xv[i];
        const bf16* b = reinterpret_cast<const bf16*>(&w);
#pragma unroll
        for (int j = 0; j < 8; ++j) vmax = fmaxf(vmax, fabsf(__bfloat162float(b[j])));
    }
    if (blockIdx.x == 0) {
        for (int64_t i = n8 * 8 + threadIdx.x; i < count; i += 256) vmax = fmaxf(vmax, fabsf(ld(X + i)));
    }
    vmax = warp_max(vmax);
    if ((threadIdx.x & 31) == 0) smax[threadIdx.x >> 5] = vmax;
    __syncthreads();
    if (threadIdx.x < 8) {
        float m = smax[threadIdx.x];
        m = fmaxf(m, __shfl_xor_sync(0xffu, m, 4));
        m = fmaxf(m, __shfl_xor_sync(0xffu, m, 2));
        m = fmaxf(m, __shfl_xor_sync(0xffu, m, 1));
        if (threadIdx.x == 0 && m > 0.0f) atomicMax(amax_u32, __float_as_uint(m));
    }
}

// Generic BF16 -> NVFP4 + SWIZZLE_32_4_4 quantizer (identical layout for K=4608 or K=12288)
extern "C" __global__ void __launch_bounds__(128)
tf_id46_quant_nvfp4(const bf16* __restrict__ X, const uint32_t* __restrict__ amax_u32, const float* __restrict__ w_t_scale,
                    uint8_t* __restrict__ q_out, uint8_t* __restrict__ s_out, float* __restrict__ t_scale_out,
                    float* __restrict__ alpha_out, uint32_t* __restrict__ reset_amax_u32, int M, int K, int M_pad) {
    const float amax = __uint_as_float(*amax_u32);
    const float t_s = fmaxf(amax / (448.0f * 6.0f), 1e-12f);
    if (blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 0) {
        if (t_scale_out) *t_scale_out = t_s;
        if (alpha_out && w_t_scale) *alpha_out = t_s * (*w_t_scale);
        if (reset_amax_u32) *reset_amax_u32 = 0u;
    }

    const int n_cb = K / 64;
    const int rb = blockIdx.x >> 2;
    const int r_hi = blockIdx.x & 3;
    const int r_lo = threadIdx.x >> 2;
    const int g = threadIdx.x & 3;
    const int row = (int)blockIdx.x * 32 + r_lo;
    const int cb = blockIdx.y;
    const int col_base = cb * 64 + g * 16;

    float v[16];
    float bmax = 0.0f;
    if (row < M) {
        const uint4* xp = reinterpret_cast<const uint4*>(X + (size_t)row * K + col_base);
        const uint4 w0 = xp[0];
        const uint4 w1 = xp[1];
        const bf16* b0 = reinterpret_cast<const bf16*>(&w0);
        const bf16* b1 = reinterpret_cast<const bf16*>(&w1);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            v[i] = __bfloat162float(b0[i]);
            v[i + 8] = __bfloat162float(b1[i]);
            bmax = fmaxf(bmax, fmaxf(fabsf(v[i]), fabsf(v[i + 8])));
        }
    } else if (row < M_pad) {
#pragma unroll
        for (int i = 0; i < 16; ++i) v[i] = 0.0f;
    } else {
        return;
    }

    const float scaled_bs = fminf(fmaxf(bmax * __frcp_rn(6.0f * t_s), 0.015625f), 448.0f);
    const __nv_fp8_storage_t bs_fp8 = __nv_cvt_float_to_fp8(scaled_bs, __NV_SATFINITE, __NV_E4M3);
    const float bs_f32 = __half2float(__half(__nv_cvt_fp8_to_halfraw(bs_fp8, __NV_E4M3)));
    const float recip = __frcp_rn(t_s * bs_f32);

    uint8_t packed_bytes[8];
#pragma unroll
    for (int p = 0; p < 8; ++p) {
        packed_bytes[p] = pack_e2m1x2(v[2 * p] * recip, v[2 * p + 1] * recip);
    }
    *reinterpret_cast<uint64_t*>(q_out + (size_t)row * (K / 2) + (size_t)(cb * 4 + g) * 8) =
        *reinterpret_cast<const uint64_t*>(packed_bytes);

    const uint32_t lane_b = static_cast<uint32_t>(static_cast<uint8_t>(bs_fp8));
    const int lbase = threadIdx.x & ~3;
    const uint32_t s0 = __shfl_sync(0xffffffffu, lane_b, lbase + 0);
    const uint32_t s1 = __shfl_sync(0xffffffffu, lane_b, lbase + 1);
    const uint32_t s2 = __shfl_sync(0xffffffffu, lane_b, lbase + 2);
    const uint32_t s3 = __shfl_sync(0xffffffffu, lane_b, lbase + 3);
    if (g == 0) {
        const size_t s_base = ((size_t)rb * n_cb + cb) * 512 + (size_t)r_lo * 16 + r_hi * 4;
        *reinterpret_cast<uint32_t*>(s_out + s_base) = s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
    }
}

// 1-pass Pre-Attn mod-RMSNorm directly to NVFP4 (width=4608, 288 threads) using delayed amax.
extern "C" __global__ void __launch_bounds__(288)
tf_id46_mod_rmsnorm_nvfp4(const bf16* __restrict__ X, const bf16* __restrict__ W, const bf16* __restrict__ S,
                          const uint32_t* __restrict__ prev_amax_u32, const float* __restrict__ w_t_scale,
                          uint8_t* __restrict__ q_out, uint8_t* __restrict__ s_out, float* __restrict__ alpha_out,
                          uint32_t* __restrict__ next_amax_u32, int M, float eps) {
    const float prev_amax = __uint_as_float(*prev_amax_u32);
    const float t_s = fmaxf((1.25f * prev_amax) / (448.0f * 6.0f), 1e-12f);
    const int r = blockIdx.x;
    const int cb = threadIdx.x >> 2;
    const int g = threadIdx.x & 3;
    const int n_cb = 4608 / 64; // 72
    if (r == 0 && threadIdx.x == 0 && alpha_out && w_t_scale) {
        *alpha_out = t_s * (*w_t_scale);
    }
    if (r >= M) {
        emit_zero_row(r, cb, g, n_cb, 4608, q_out, s_out);
        return;
    }

    __shared__ float part[9];
    const int base = threadIdx.x * 16;
    const bf16* x = X + (size_t)r * 4608 + base;
    const uint4 xw0 = *reinterpret_cast<const uint4*>(x);
    const uint4 xw1 = *reinterpret_cast<const uint4*>(x + 8);
    const bf16* xb0 = reinterpret_cast<const bf16*>(&xw0);
    const bf16* xb1 = reinterpret_cast<const bf16*>(&xw1);
    float xs[16], ss = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        xs[i] = __bfloat162float(xb0[i]);
        xs[i + 8] = __bfloat162float(xb1[i]);
        ss += xs[i] * xs[i] + xs[i + 8] * xs[i + 8];
    }
    ss = warp_sum(ss);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = ss;
    __syncthreads();
    float tot = 0.0f;
#pragma unroll
    for (int w = 0; w < 9; ++w) tot += part[w];
    const float inv = rsqrtf(tot / 4608.0f + eps);

    const uint4 ww0 = *reinterpret_cast<const uint4*>(W + base);
    const uint4 ww1 = *reinterpret_cast<const uint4*>(W + base + 8);
    const uint4 sw0 = *reinterpret_cast<const uint4*>(S + base);
    const uint4 sw1 = *reinterpret_cast<const uint4*>(S + base + 8);
    const bf16* wb0 = reinterpret_cast<const bf16*>(&ww0);
    const bf16* wb1 = reinterpret_cast<const bf16*>(&ww1);
    const bf16* sb0 = reinterpret_cast<const bf16*>(&sw0);
    const bf16* sb1 = reinterpret_cast<const bf16*>(&sw1);
    float v[16];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float n0 = bf(xs[i] * inv) * __bfloat162float(wb0[i]);
        const float n1 = bf(xs[i + 8] * inv) * __bfloat162float(wb1[i]);
        v[i] = bf(bf(n0) * (1.0f + __bfloat162float(sb0[i])));
        v[i + 8] = bf(bf(n1) * (1.0f + __bfloat162float(sb1[i])));
    }

    float bmax = 0.0f;
    emit_nvfp4_16(v, t_s, r, cb, g, n_cb, 4608, q_out, s_out, bmax);
    float rmax = warp_max(bmax);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = rmax;
    __syncthreads();
    if (threadIdx.x == 0) {
        float m = 0.0f;
#pragma unroll
        for (int w = 0; w < 9; ++w) m = fmaxf(m, part[w]);
        if (m > 0.0f) atomicMax(next_amax_u32, __float_as_uint(m));
    }
}

// 1-pass Sandwich Post-Op + Next Mod-RMSNorm directly to NVFP4 q_out/s_out (width=4608).
extern "C" __global__ void __launch_bounds__(288)
tf_id46_sandwich_add_mod_rmsnorm_nvfp4(bf16* __restrict__ X, const bf16* __restrict__ Y, const bf16* __restrict__ W2,
                                       const bf16* __restrict__ G, const bf16* __restrict__ Wnext,
                                       const bf16* __restrict__ Snext, const uint32_t* __restrict__ prev_amax_u32,
                                       const float* __restrict__ w_t_scale, uint8_t* __restrict__ q_out,
                                       uint8_t* __restrict__ s_out, float* __restrict__ alpha_out,
                                       uint32_t* __restrict__ next_amax_u32, int M, float eps) {
    const float prev_amax = __uint_as_float(*prev_amax_u32);
    const float t_s = fmaxf((1.25f * prev_amax) / (448.0f * 6.0f), 1e-12f);
    const int r = blockIdx.x;
    const int cb = threadIdx.x >> 2;
    const int g = threadIdx.x & 3;
    const int n_cb = 72;
    if (r == 0 && threadIdx.x == 0 && alpha_out && w_t_scale) {
        *alpha_out = t_s * (*w_t_scale);
    }
    if (r >= M) {
        emit_zero_row(r, cb, g, n_cb, 4608, q_out, s_out);
        return;
    }

    __shared__ float part[9];
    const int base = threadIdx.x * 16;
    bf16* xp = X + (size_t)r * 4608 + base;
    const bf16* yp = Y + (size_t)r * 4608 + base;

    const uint4 yw0 = *reinterpret_cast<const uint4*>(yp);
    const uint4 yw1 = *reinterpret_cast<const uint4*>(yp + 8);
    const bf16* yb0 = reinterpret_cast<const bf16*>(&yw0);
    const bf16* yb1 = reinterpret_cast<const bf16*>(&yw1);
    float ys[16], yss = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        ys[i] = __bfloat162float(yb0[i]);
        ys[i + 8] = __bfloat162float(yb1[i]);
        yss += ys[i] * ys[i] + ys[i + 8] * ys[i + 8];
    }
    yss = warp_sum(yss);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = yss;
    __syncthreads();
    float ytot = 0.0f;
#pragma unroll
    for (int w = 0; w < 9; ++w) ytot += part[w];
    const float yinv = rsqrtf(ytot / 4608.0f + eps);

    const uint4 xw0 = *reinterpret_cast<const uint4*>(xp);
    const uint4 xw1 = *reinterpret_cast<const uint4*>(xp + 8);
    const uint4 w2w0 = *reinterpret_cast<const uint4*>(W2 + base);
    const uint4 w2w1 = *reinterpret_cast<const uint4*>(W2 + base + 8);
    const uint4 gw0 = *reinterpret_cast<const uint4*>(G + base);
    const uint4 gw1 = *reinterpret_cast<const uint4*>(G + base + 8);
    const bf16* xb0 = reinterpret_cast<const bf16*>(&xw0);
    const bf16* xb1 = reinterpret_cast<const bf16*>(&xw1);
    const bf16* w2b0 = reinterpret_cast<const bf16*>(&w2w0);
    const bf16* w2b1 = reinterpret_cast<const bf16*>(&w2w1);
    const bf16* gb0 = reinterpret_cast<const bf16*>(&gw0);
    const bf16* gb1 = reinterpret_cast<const bf16*>(&gw1);

    float xs[16], xss = 0.0f;
    uint4 out_xw0, out_xw1;
    bf16* oxb0 = reinterpret_cast<bf16*>(&out_xw0);
    bf16* oxb1 = reinterpret_cast<bf16*>(&out_xw1);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float n0 = bf(bf(ys[i] * yinv) * __bfloat162float(w2b0[i]));
        const float n1 = bf(bf(ys[i + 8] * yinv) * __bfloat162float(w2b1[i]));
        const float xv0 = bf(__bfloat162float(xb0[i]) + bf(__bfloat162float(gb0[i]) * n0));
        const float xv1 = bf(__bfloat162float(xb1[i]) + bf(__bfloat162float(gb1[i]) * n1));
        xs[i] = xv0;
        xs[i + 8] = xv1;
        xss += xv0 * xv0 + xv1 * xv1;
        oxb0[i] = __float2bfloat16_rn(xv0);
        oxb1[i] = __float2bfloat16_rn(xv1);
    }
    *reinterpret_cast<uint4*>(xp) = out_xw0;
    *reinterpret_cast<uint4*>(xp + 8) = out_xw1;

    __syncthreads();
    xss = warp_sum(xss);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = xss;
    __syncthreads();
    float xtot = 0.0f;
#pragma unroll
    for (int w = 0; w < 9; ++w) xtot += part[w];
    const float xinv = rsqrtf(xtot / 4608.0f + eps);

    const uint4 wnw0 = *reinterpret_cast<const uint4*>(Wnext + base);
    const uint4 wnw1 = *reinterpret_cast<const uint4*>(Wnext + base + 8);
    const uint4 snw0 = *reinterpret_cast<const uint4*>(Snext + base);
    const uint4 snw1 = *reinterpret_cast<const uint4*>(Snext + base + 8);
    const bf16* wnb0 = reinterpret_cast<const bf16*>(&wnw0);
    const bf16* wnb1 = reinterpret_cast<const bf16*>(&wnw1);
    const bf16* snb0 = reinterpret_cast<const bf16*>(&snw0);
    const bf16* snb1 = reinterpret_cast<const bf16*>(&snw1);
    float v[16];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float nn0 = bf(xs[i] * xinv) * __bfloat162float(wnb0[i]);
        const float nn1 = bf(xs[i + 8] * xinv) * __bfloat162float(wnb1[i]);
        v[i] = bf(bf(nn0) * (1.0f + __bfloat162float(snb0[i])));
        v[i + 8] = bf(bf(nn1) * (1.0f + __bfloat162float(snb1[i])));
    }

    float bmax = 0.0f;
    emit_nvfp4_16(v, t_s, r, cb, g, n_cb, 4608, q_out, s_out, bmax);
    float rmax = warp_max(bmax);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = rmax;
    __syncthreads();
    if (threadIdx.x == 0) {
        float m = 0.0f;
#pragma unroll
        for (int w = 0; w < 9; ++w) m = fmaxf(m, part[w]);
        if (m > 0.0f) atomicMax(next_amax_u32, __float_as_uint(m));
    }
}

// 1-pass SwiGLU (silu(w1) * w3) -> Direct NVFP4 (width=12288, Grid=(M_pad, 3), Block=256).
extern "C" __global__ void __launch_bounds__(256)
tf_id46_swiglu_nvfp4(const bf16* __restrict__ W13, const uint32_t* __restrict__ prev_amax_u32,
                     const float* __restrict__ w_t_scale, uint8_t* __restrict__ q_out, uint8_t* __restrict__ s_out,
                     float* __restrict__ alpha_out, uint32_t* __restrict__ next_amax_u32, int M, int width) {
    const float prev_amax = __uint_as_float(*prev_amax_u32);
    const float t_s = fmaxf((1.25f * prev_amax) / (448.0f * 6.0f), 1e-12f);
    const int r = blockIdx.x;
    const int tid = blockIdx.y * 256 + threadIdx.x;
    const int c = tid * 16;
    const int cb = tid >> 2;
    const int g = tid & 3;
    const int n_cb = width / 64;
    if (r == 0 && blockIdx.y == 0 && threadIdx.x == 0 && alpha_out && w_t_scale) {
        *alpha_out = t_s * (*w_t_scale);
    }
    if (c >= width) return;
    if (r >= M) {
        emit_zero_row(r, cb, g, n_cb, width, q_out, s_out);
        return;
    }

    const size_t row_off = (size_t)r * 2 * width + c;
    const uint4 gw0 = *reinterpret_cast<const uint4*>(W13 + row_off);
    const uint4 gw1 = *reinterpret_cast<const uint4*>(W13 + row_off + 8);
    const uint4 uw0 = *reinterpret_cast<const uint4*>(W13 + row_off + width);
    const uint4 uw1 = *reinterpret_cast<const uint4*>(W13 + row_off + width + 8);
    const bf16* gb0 = reinterpret_cast<const bf16*>(&gw0);
    const bf16* gb1 = reinterpret_cast<const bf16*>(&gw1);
    const bf16* ub0 = reinterpret_cast<const bf16*>(&uw0);
    const bf16* ub1 = reinterpret_cast<const bf16*>(&uw1);

    float v[16];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float g0 = __bfloat162float(gb0[i]);
        const float u0 = __bfloat162float(ub0[i]);
        v[i] = bf(bf(__fdividef(g0, 1.0f + __expf(-g0))) * u0);
        const float g1 = __bfloat162float(gb1[i]);
        const float u1 = __bfloat162float(ub1[i]);
        v[i + 8] = bf(bf(__fdividef(g1, 1.0f + __expf(-g1))) * u1);
    }

    float bmax = 0.0f;
    emit_nvfp4_16(v, t_s, r, cb, g, n_cb, width, q_out, s_out, bmax);

    __shared__ float smax[8];
    float rmax = warp_max(bmax);
    if ((threadIdx.x & 31) == 0) smax[threadIdx.x >> 5] = rmax;
    __syncthreads();
    if (threadIdx.x < 8) {
        float m = smax[threadIdx.x];
        m = fmaxf(m, __shfl_xor_sync(0xffu, m, 4));
        m = fmaxf(m, __shfl_xor_sync(0xffu, m, 2));
        m = fmaxf(m, __shfl_xor_sync(0xffu, m, 1));
        if (threadIdx.x == 0 && m > 0.0f) atomicMax(next_amax_u32, __float_as_uint(m));
    }
}
