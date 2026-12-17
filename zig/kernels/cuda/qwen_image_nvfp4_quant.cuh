#pragma once
namespace tf_qi_fp4 {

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

}  // namespace tf_qi_fp4

using namespace tf_qi_fp4;

// Vectorized global absmax(X) on BF16 tensor [count] -> atomicMax into zero-initialized uint32_t *amax_u32.
extern "C" __global__ void __launch_bounds__(256)
tf_qi_absmax_bf16(const bf16* __restrict__ X, uint32_t* __restrict__ amax_u32, int64_t count) {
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
        const int64_t base = n8 * 8;
        for (int64_t i = base + threadIdx.x; i < count; i += 256) vmax = fmaxf(vmax, fabsf(ld(X + i)));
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

// Quantize BF16 [M, K] to NVFP4 e2m1 + SWIZZLE_32_4_4 UE4M3 scales and update alpha; grid ((M_pad/32), (K/64)).
extern "C" __global__ void __launch_bounds__(128)
tf_qi_quant_nvfp4(const bf16* __restrict__ X, const uint32_t* __restrict__ amax_u32, const float* __restrict__ w_t_scale,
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
            bmax = fmaxf(bmax, fabsf(v[i]));
            bmax = fmaxf(bmax, fabsf(v[i + 8]));
        }
    } else {
#pragma unroll
        for (int i = 0; i < 16; ++i) v[i] = 0.0f;
    }

    const float scaled_bs = fminf(fmaxf(bmax * __frcp_rn(6.0f * t_s), 0.015625f), 448.0f);
    const __nv_fp8_storage_t bs_fp8 = __nv_cvt_float_to_fp8(scaled_bs, __NV_SATFINITE, __NV_E4M3);
    const float bs_f32 = __half2float(__half(__nv_cvt_fp8_to_halfraw(bs_fp8, __NV_E4M3)));
    const float recip = __frcp_rn(t_s * bs_f32);

    uint8_t packed_bytes[8];
#pragma unroll
    for (int p = 0; p < 8; ++p) {
        packed_bytes[p] = (row < M) ? pack_e2m1x2(v[2 * p] * recip, v[2 * p + 1] * recip) : 0u;
    }

    const size_t q_off = (size_t)row * (K / 2) + cb * 32 + g * 8;
    *reinterpret_cast<uint64_t*>(q_out + q_off) = *reinterpret_cast<const uint64_t*>(packed_bytes);

    const uint32_t lane_b = static_cast<uint32_t>(static_cast<uint8_t>(bs_fp8));
    const int lbase = (threadIdx.x & 31) & ~3;
    const uint32_t s0 = __shfl_sync(0xffffffffu, lane_b, lbase + 0);
    const uint32_t s1 = __shfl_sync(0xffffffffu, lane_b, lbase + 1);
    const uint32_t s2 = __shfl_sync(0xffffffffu, lane_b, lbase + 2);
    const uint32_t s3 = __shfl_sync(0xffffffffu, lane_b, lbase + 3);
    if (g == 0) {
        const size_t s_idx_base = ((size_t)rb * n_cb + cb) * 512 + (size_t)r_lo * 16 + r_hi * 4;
        *reinterpret_cast<uint32_t*>(s_out + s_idx_base) = s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
    }
}

// Fused Modulated LayerNorm + global absmax tracking (uint4 vectorized for width==4096).
extern "C" __global__ void __launch_bounds__(256)
tf_qi_mod_norm_absmax(const bf16* __restrict__ X, const bf16* __restrict__ S, bf16* __restrict__ Y,
                      uint32_t* __restrict__ amax_u32, int width, int batch_rows, int mod_stride, float eps) {
    __shared__ float part_sum[8];
    __shared__ float part_sq[8];
    const int r = blockIdx.x;
    const int b = (batch_rows > 0) ? (r / batch_rows) : 0;
    const bf16* x = X + (size_t)r * width;
    const bf16* s = S + (size_t)b * mod_stride;
    bf16* y = Y + (size_t)r * width;
    float xs[16];
    float sum = 0.0f;
    if (width == 4096) {
        const int base = threadIdx.x * 16;
        const uint4 xw0 = *reinterpret_cast<const uint4*>(x + base);
        const uint4 xw1 = *reinterpret_cast<const uint4*>(x + base + 8);
        const bf16* xb0 = reinterpret_cast<const bf16*>(&xw0);
        const bf16* xb1 = reinterpret_cast<const bf16*>(&xw1);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            xs[i] = __bfloat162float(xb0[i]);
            xs[i + 8] = __bfloat162float(xb1[i]);
            sum += xs[i] + xs[i + 8];
        }
    } else {
        int nloc = 0;
        for (int i = threadIdx.x; i < width; i += 256) {
            const float v = ld(x + i);
            xs[nloc++] = v;
            sum += v;
        }
    }
    sum = warp_sum(sum);
    if ((threadIdx.x & 31) == 0) part_sum[threadIdx.x >> 5] = sum;
    __syncthreads();
    float tot_sum = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) tot_sum += part_sum[w];
    const float mean = tot_sum / (float)width;
    float vsum = 0.0f;
    if (width == 4096) {
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const float d = xs[i] - mean;
            vsum += d * d;
        }
    } else {
        int nloc = 0;
        for (int i = threadIdx.x; i < width; i += 256) {
            const float d = xs[nloc++] - mean;
            vsum += d * d;
        }
    }
    vsum = warp_sum(vsum);
    if ((threadIdx.x & 31) == 0) part_sq[threadIdx.x >> 5] = vsum;
    __syncthreads();
    float tot_var = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) tot_var += part_sq[w];
    const float inv = rsqrtf(tot_var / (float)width + eps);
    float rmax = 0.0f;
    if (width == 4096) {
        const int base = threadIdx.x * 16;
        const uint4 sw0 = *reinterpret_cast<const uint4*>(s + base);
        const uint4 sw1 = *reinterpret_cast<const uint4*>(s + base + 8);
        const bf16* sb0 = reinterpret_cast<const bf16*>(&sw0);
        const bf16* sb1 = reinterpret_cast<const bf16*>(&sw1);
        uint4 yw0, yw1;
        bf16* yb0 = reinterpret_cast<bf16*>(&yw0);
        bf16* yb1 = reinterpret_cast<bf16*>(&yw1);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float n0 = bf((xs[i] - mean) * inv);
            const float n1 = bf((xs[i + 8] - mean) * inv);
            const bf16 o0 = __float2bfloat16_rn(n0 * (1.0f + __bfloat162float(sb0[i])));
            const bf16 o1 = __float2bfloat16_rn(n1 * (1.0f + __bfloat162float(sb1[i])));
            yb0[i] = o0;
            yb1[i] = o1;
            rmax = fmaxf(rmax, fmaxf(fabsf(__bfloat162float(o0)), fabsf(__bfloat162float(o1))));
        }
        *reinterpret_cast<uint4*>(y + base) = yw0;
        *reinterpret_cast<uint4*>(y + base + 8) = yw1;
    } else {
        int nloc = 0;
        for (int i = threadIdx.x; i < width; i += 256) {
            const float sc = 1.0f + ld(s + i);
            const float norm_v = bf((xs[nloc++] - mean) * inv);
            const bf16 out_b = __float2bfloat16_rn(norm_v * sc);
            y[i] = out_b;
            rmax = fmaxf(rmax, fabsf(__bfloat162float(out_b)));
        }
    }
    rmax = warp_max(rmax);
    if ((threadIdx.x & 31) == 0) part_sum[threadIdx.x >> 5] = rmax;
    __syncthreads();
    if (threadIdx.x < 8) {
        float m = part_sum[threadIdx.x];
        m = fmaxf(m, __shfl_xor_sync(0xffu, m, 4));
        m = fmaxf(m, __shfl_xor_sync(0xffu, m, 2));
        m = fmaxf(m, __shfl_xor_sync(0xffu, m, 1));
        if (threadIdx.x == 0 && m > 0.0f) atomicMax(amax_u32, __float_as_uint(m));
    }
}

// Fused gate_add + mod_norm + global absmax tracking into zero-initialized uint32_t *amax_u32.
extern "C" __global__ void __launch_bounds__(256)
tf_qi_gate_add_mod_norm_absmax(bf16* __restrict__ X, const bf16* __restrict__ Y, const bf16* __restrict__ G,
                                const bf16* __restrict__ S, bf16* __restrict__ Out, uint32_t* __restrict__ amax_u32,
                                int width, int batch_rows, int mod_stride, float eps) {
    __shared__ float part_sum[8];
    __shared__ float part_sq[8];
    const int r = blockIdx.x;
    const int b = (batch_rows > 0) ? (r / batch_rows) : 0;
    bf16* x = X + (size_t)r * width;
    const bf16* y = Y + (size_t)r * width;
    const bf16* g = G + (size_t)b * mod_stride;
    const bf16* s = S + (size_t)b * mod_stride;
    bf16* out = Out + (size_t)r * width;
    float xs[16];
    float sum = 0.0f;
    if (width == 4096) {
        const int base = threadIdx.x * 16;
        const uint4 xw0 = *reinterpret_cast<const uint4*>(x + base);
        const uint4 xw1 = *reinterpret_cast<const uint4*>(x + base + 8);
        const uint4 yw0 = *reinterpret_cast<const uint4*>(y + base);
        const uint4 yw1 = *reinterpret_cast<const uint4*>(y + base + 8);
        const uint4 gw0 = *reinterpret_cast<const uint4*>(g + base);
        const uint4 gw1 = *reinterpret_cast<const uint4*>(g + base + 8);
        const bf16* xb0 = reinterpret_cast<const bf16*>(&xw0);
        const bf16* xb1 = reinterpret_cast<const bf16*>(&xw1);
        const bf16* yb0 = reinterpret_cast<const bf16*>(&yw0);
        const bf16* yb1 = reinterpret_cast<const bf16*>(&yw1);
        const bf16* gb0 = reinterpret_cast<const bf16*>(&gw0);
        const bf16* gb1 = reinterpret_cast<const bf16*>(&gw1);
        uint4 hw0, hw1;
        bf16* hb0 = reinterpret_cast<bf16*>(&hw0);
        bf16* hb1 = reinterpret_cast<bf16*>(&hw1);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float v0 = bf(__bfloat162float(xb0[i]) + __bfloat162float(yb0[i]) * __bfloat162float(gb0[i]));
            const float v1 = bf(__bfloat162float(xb1[i]) + __bfloat162float(yb1[i]) * __bfloat162float(gb1[i]));
            xs[i] = v0;
            xs[i + 8] = v1;
            sum += v0 + v1;
            hb0[i] = __float2bfloat16_rn(v0);
            hb1[i] = __float2bfloat16_rn(v1);
        }
        *reinterpret_cast<uint4*>(x + base) = hw0;
        *reinterpret_cast<uint4*>(x + base + 8) = hw1;
    } else {
        int nloc = 0;
        for (int i = threadIdx.x; i < width; i += 256) {
            const float v = bf(ld(x + i) + ld(y + i) * ld(g + i));
            x[i] = __float2bfloat16_rn(v);
            xs[nloc++] = v;
            sum += v;
        }
    }
    sum = warp_sum(sum);
    if ((threadIdx.x & 31) == 0) part_sum[threadIdx.x >> 5] = sum;
    __syncthreads();
    float tot_sum = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) tot_sum += part_sum[w];
    const float mean = tot_sum / (float)width;
    float vsum = 0.0f;
    if (width == 4096) {
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const float d = xs[i] - mean;
            vsum += d * d;
        }
    } else {
        int nloc = 0;
        for (int i = threadIdx.x; i < width; i += 256) {
            const float d = xs[nloc++] - mean;
            vsum += d * d;
        }
    }
    vsum = warp_sum(vsum);
    if ((threadIdx.x & 31) == 0) part_sq[threadIdx.x >> 5] = vsum;
    __syncthreads();
    float tot_var = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) tot_var += part_sq[w];
    const float inv = rsqrtf(tot_var / (float)width + eps);
    float rmax = 0.0f;
    if (width == 4096) {
        const int base = threadIdx.x * 16;
        const uint4 sw0 = *reinterpret_cast<const uint4*>(s + base);
        const uint4 sw1 = *reinterpret_cast<const uint4*>(s + base + 8);
        const bf16* sb0 = reinterpret_cast<const bf16*>(&sw0);
        const bf16* sb1 = reinterpret_cast<const bf16*>(&sw1);
        uint4 yw0, yw1;
        bf16* yb0 = reinterpret_cast<bf16*>(&yw0);
        bf16* yb1 = reinterpret_cast<bf16*>(&yw1);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float n0 = bf((xs[i] - mean) * inv);
            const float n1 = bf((xs[i + 8] - mean) * inv);
            const bf16 o0 = __float2bfloat16_rn(n0 * (1.0f + __bfloat162float(sb0[i])));
            const bf16 o1 = __float2bfloat16_rn(n1 * (1.0f + __bfloat162float(sb1[i])));
            yb0[i] = o0;
            yb1[i] = o1;
            rmax = fmaxf(rmax, fmaxf(fabsf(__bfloat162float(o0)), fabsf(__bfloat162float(o1))));
        }
        *reinterpret_cast<uint4*>(out + base) = yw0;
        *reinterpret_cast<uint4*>(out + base + 8) = yw1;
    } else {
        int nloc = 0;
        for (int i = threadIdx.x; i < width; i += 256) {
            const float sc = 1.0f + ld(s + i);
            const float norm_v = bf((xs[nloc++] - mean) * inv);
            const bf16 out_b = __float2bfloat16_rn(norm_v * sc);
            out[i] = out_b;
            rmax = fmaxf(rmax, fabsf(__bfloat162float(out_b)));
        }
    }
    rmax = warp_max(rmax);
    if ((threadIdx.x & 31) == 0) part_sum[threadIdx.x >> 5] = rmax;
    __syncthreads();
    if (threadIdx.x < 8) {
        float m = part_sum[threadIdx.x];
        m = fmaxf(m, __shfl_xor_sync(0xffu, m, 4));
        m = fmaxf(m, __shfl_xor_sync(0xffu, m, 2));
        m = fmaxf(m, __shfl_xor_sync(0xffu, m, 1));
        if (threadIdx.x == 0 && m > 0.0f) atomicMax(amax_u32, __float_as_uint(m));
    }
}

// Fused SwiGLU + global absmax tracking into zero-initialized uint32_t *amax_u32.
extern "C" __global__ void __launch_bounds__(256)
tf_qi_swiglu_absmax(const bf16* __restrict__ GU, bf16* __restrict__ O, uint32_t* __restrict__ amax_u32, int width,
                    int rows) {
    __shared__ float smax[8];
    const int c = (blockIdx.y * 256 + threadIdx.x) * 8;
    const int r = blockIdx.x;
    float v = 0.0f;
    if (c < width && r < rows) {
        const size_t row_off = (size_t)r * 2 * width + c;
        const uint4 gw = *reinterpret_cast<const uint4*>(GU + row_off);
        const uint4 uw = *reinterpret_cast<const uint4*>(GU + row_off + width);
        const bf16* gb = reinterpret_cast<const bf16*>(&gw);
        const bf16* ub = reinterpret_cast<const bf16*>(&uw);
        uint4 ow;
        bf16* ob = reinterpret_cast<bf16*>(&ow);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float g = __bfloat162float(gb[i]);
            const float u = __bfloat162float(ub[i]);
            const float sg = bf(__fdividef(g, 1.0f + __expf(-g)));
            const bf16 val = __float2bfloat16_rn(sg * u);
            ob[i] = val;
            v = fmaxf(v, fabsf(__bfloat162float(val)));
        }
        *reinterpret_cast<uint4*>(O + (size_t)r * width + c) = ow;
    }
    v = warp_max(v);
    if ((threadIdx.x & 31) == 0) smax[threadIdx.x >> 5] = v;
    __syncthreads();
    if (threadIdx.x < 8) {
        float m = smax[threadIdx.x];
        m = fmaxf(m, __shfl_xor_sync(0xffu, m, 4));
        m = fmaxf(m, __shfl_xor_sync(0xffu, m, 2));
        m = fmaxf(m, __shfl_xor_sync(0xffu, m, 1));
        if (threadIdx.x == 0 && m > 0.0f) atomicMax(amax_u32, __float_as_uint(m));
    }
}
