#pragma once
// 1-pass fused Direct-to-NVFP4 kernels using delayed previous-step amax while recording current amax.
namespace tf_qi_fused_fp4 {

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

}  // namespace tf_qi_fused_fp4

extern "C" __global__ void __launch_bounds__(256)
tf_qi_mod_norm_nvfp4(const bf16* __restrict__ X, const bf16* __restrict__ S, const uint32_t* __restrict__ prev_amax_u32,
                     const float* __restrict__ w_t_scale, uint8_t* __restrict__ q_out, uint8_t* __restrict__ s_out,
                     float* __restrict__ alpha_out, uint32_t* __restrict__ next_amax_u32, int M, int width,
                     int batch_rows, int mod_stride, float eps) {
    const float prev_amax = __uint_as_float(*prev_amax_u32);
    const float t_s = fmaxf((1.25f * prev_amax) / (448.0f * 6.0f), 1e-12f);
    const int r = blockIdx.x;
    const int cb = threadIdx.x >> 2;
    const int g = threadIdx.x & 3;
    const int n_cb = width / 64;
    if (r == 0 && threadIdx.x == 0 && alpha_out && w_t_scale) {
        *alpha_out = t_s * (*w_t_scale);
    }
    if (r >= M) {
        tf_qi_fused_fp4::emit_zero_row(r, cb, g, n_cb, width, q_out, s_out);
        return;
    }

    __shared__ float part_sum[8];
    __shared__ float part_sq[8];
    const int b = (batch_rows > 0) ? (r / batch_rows) : 0;
    const bf16* x = X + (size_t)r * width;
    const bf16* s = S + (size_t)b * mod_stride;
    const int base = threadIdx.x * 16;

    float xs[16];
    float sum = 0.0f;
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
    sum = warp_sum(sum);
    if ((threadIdx.x & 31) == 0) part_sum[threadIdx.x >> 5] = sum;
    __syncthreads();
    float tot_sum = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) tot_sum += part_sum[w];
    const float mean = tot_sum / (float)width;

    float vsum = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const float d = xs[i] - mean;
        vsum += d * d;
    }
    vsum = warp_sum(vsum);
    if ((threadIdx.x & 31) == 0) part_sq[threadIdx.x >> 5] = vsum;
    __syncthreads();
    float tot_var = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) tot_var += part_sq[w];
    const float inv = rsqrtf(tot_var / (float)width + eps);

    const uint4 sw0 = *reinterpret_cast<const uint4*>(s + base);
    const uint4 sw1 = *reinterpret_cast<const uint4*>(s + base + 8);
    const bf16* sb0 = reinterpret_cast<const bf16*>(&sw0);
    const bf16* sb1 = reinterpret_cast<const bf16*>(&sw1);
    float v[16];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        v[i] = bf(bf((xs[i] - mean) * inv) * (1.0f + __bfloat162float(sb0[i])));
        v[i + 8] = bf(bf((xs[i + 8] - mean) * inv) * (1.0f + __bfloat162float(sb1[i])));
    }

    float bmax = 0.0f;
    tf_qi_fused_fp4::emit_nvfp4_16(v, t_s, r, cb, g, n_cb, width, q_out, s_out, bmax);
    float rmax = warp_max(bmax);
    if ((threadIdx.x & 31) == 0) part_sum[threadIdx.x >> 5] = rmax;
    __syncthreads();
    if (threadIdx.x < 8) {
        float m = part_sum[threadIdx.x];
        m = fmaxf(m, __shfl_xor_sync(0xffu, m, 4));
        m = fmaxf(m, __shfl_xor_sync(0xffu, m, 2));
        m = fmaxf(m, __shfl_xor_sync(0xffu, m, 1));
        if (threadIdx.x == 0 && m > 0.0f) atomicMax(next_amax_u32, __float_as_uint(m));
    }
}

extern "C" __global__ void __launch_bounds__(256)
tf_qi_gate_add_mod_norm_nvfp4(bf16* __restrict__ X, const bf16* __restrict__ Y, const bf16* __restrict__ G,
                              const bf16* __restrict__ S, const uint32_t* __restrict__ prev_amax_u32,
                              const float* __restrict__ w_t_scale, uint8_t* __restrict__ q_out,
                              uint8_t* __restrict__ s_out, float* __restrict__ alpha_out,
                              uint32_t* __restrict__ next_amax_u32, int M, int width, int batch_rows,
                              int mod_stride, float eps) {
    const float prev_amax = __uint_as_float(*prev_amax_u32);
    const float t_s = fmaxf((1.25f * prev_amax) / (448.0f * 6.0f), 1e-12f);
    const int r = blockIdx.x;
    const int cb = threadIdx.x >> 2;
    const int g = threadIdx.x & 3;
    const int n_cb = width / 64;
    if (r == 0 && threadIdx.x == 0 && alpha_out && w_t_scale) {
        *alpha_out = t_s * (*w_t_scale);
    }
    if (r >= M) {
        tf_qi_fused_fp4::emit_zero_row(r, cb, g, n_cb, width, q_out, s_out);
        return;
    }

    __shared__ float part_sum[8];
    __shared__ float part_sq[8];
    const int b = (batch_rows > 0) ? (r / batch_rows) : 0;
    bf16* x = X + (size_t)r * width;
    const bf16* y = Y + (size_t)r * width;
    const bf16* gptr = G + (size_t)b * mod_stride;
    const bf16* s = S + (size_t)b * mod_stride;
    const int base = threadIdx.x * 16;

    float xs[16];
    float sum = 0.0f;
    const uint4 xw0 = *reinterpret_cast<const uint4*>(x + base);
    const uint4 xw1 = *reinterpret_cast<const uint4*>(x + base + 8);
    const uint4 yw0 = *reinterpret_cast<const uint4*>(y + base);
    const uint4 yw1 = *reinterpret_cast<const uint4*>(y + base + 8);
    const uint4 gw0 = *reinterpret_cast<const uint4*>(gptr + base);
    const uint4 gw1 = *reinterpret_cast<const uint4*>(gptr + base + 8);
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

    sum = warp_sum(sum);
    if ((threadIdx.x & 31) == 0) part_sum[threadIdx.x >> 5] = sum;
    __syncthreads();
    float tot_sum = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) tot_sum += part_sum[w];
    const float mean = tot_sum / (float)width;

    float vsum = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const float d = xs[i] - mean;
        vsum += d * d;
    }
    vsum = warp_sum(vsum);
    if ((threadIdx.x & 31) == 0) part_sq[threadIdx.x >> 5] = vsum;
    __syncthreads();
    float tot_var = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) tot_var += part_sq[w];
    const float inv = rsqrtf(tot_var / (float)width + eps);

    const uint4 sw0 = *reinterpret_cast<const uint4*>(s + base);
    const uint4 sw1 = *reinterpret_cast<const uint4*>(s + base + 8);
    const bf16* sb0 = reinterpret_cast<const bf16*>(&sw0);
    const bf16* sb1 = reinterpret_cast<const bf16*>(&sw1);
    float v[16];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        v[i] = bf(bf((xs[i] - mean) * inv) * (1.0f + __bfloat162float(sb0[i])));
        v[i + 8] = bf(bf((xs[i + 8] - mean) * inv) * (1.0f + __bfloat162float(sb1[i])));
    }

    float bmax = 0.0f;
    tf_qi_fused_fp4::emit_nvfp4_16(v, t_s, r, cb, g, n_cb, width, q_out, s_out, bmax);
    float rmax = warp_max(bmax);
    if ((threadIdx.x & 31) == 0) part_sum[threadIdx.x >> 5] = rmax;
    __syncthreads();
    if (threadIdx.x < 8) {
        float m = part_sum[threadIdx.x];
        m = fmaxf(m, __shfl_xor_sync(0xffu, m, 4));
        m = fmaxf(m, __shfl_xor_sync(0xffu, m, 2));
        m = fmaxf(m, __shfl_xor_sync(0xffu, m, 1));
        if (threadIdx.x == 0 && m > 0.0f) atomicMax(next_amax_u32, __float_as_uint(m));
    }
}

extern "C" __global__ void __launch_bounds__(128)
tf_qi_swiglu_nvfp4(const bf16* __restrict__ GU, const uint32_t* __restrict__ prev_amax_u32,
                   const float* __restrict__ w_t_scale, uint8_t* __restrict__ q_out, uint8_t* __restrict__ s_out,
                   float* __restrict__ alpha_out, uint32_t* __restrict__ next_amax_u32, int M, int width) {
    const float prev_amax = __uint_as_float(*prev_amax_u32);
    const float t_s = fmaxf((1.25f * prev_amax) / (448.0f * 6.0f), 1e-12f);
    const int r = blockIdx.x;
    const int tid = blockIdx.y * 128 + threadIdx.x;
    const int c = tid * 16;
    const int cb = tid >> 2;
    const int g = tid & 3;
    const int n_cb = width / 64;
    if (r == 0 && blockIdx.y == 0 && threadIdx.x == 0 && alpha_out && w_t_scale) {
        *alpha_out = t_s * (*w_t_scale);
    }
    if (c >= width) return;
    if (r >= M) {
        tf_qi_fused_fp4::emit_zero_row(r, cb, g, n_cb, width, q_out, s_out);
        return;
    }

    const size_t row_off = (size_t)r * 2 * width + c;
    const uint4 gw0 = *reinterpret_cast<const uint4*>(GU + row_off);
    const uint4 gw1 = *reinterpret_cast<const uint4*>(GU + row_off + 8);
    const uint4 uw0 = *reinterpret_cast<const uint4*>(GU + row_off + width);
    const uint4 uw1 = *reinterpret_cast<const uint4*>(GU + row_off + width + 8);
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
    tf_qi_fused_fp4::emit_nvfp4_16(v, t_s, r, cb, g, n_cb, width, q_out, s_out, bmax);

    __shared__ float smax[4];
    float rmax = warp_max(bmax);
    if ((threadIdx.x & 31) == 0) smax[threadIdx.x >> 5] = rmax;
    __syncthreads();
    if (threadIdx.x < 4) {
        float m = smax[threadIdx.x];
        m = fmaxf(m, __shfl_xor_sync(0xfu, m, 2));
        m = fmaxf(m, __shfl_xor_sync(0xfu, m, 1));
        if (threadIdx.x == 0 && m > 0.0f) atomicMax(next_amax_u32, __float_as_uint(m));
    }
}
