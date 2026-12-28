// Fast 4-warp Q4X (rot_2048) and 8-warp 2xQ4X (rot_4096) inline activation producers.
#pragma once

namespace tf_fitq {

// 4-warp warp-shuffle rot_128 for K_DIM in {512, 2048, 4096} (zero float SMEM; r_mx[4], r_sum[4] scratch).
template <int K_DIM>
__device__ __noinline__ void rot_128_4w_one(
    const uint16_t* __restrict__ row_in, const uint32_t* __restrict__ isign,
    int8_t* __restrict__ dst_xq, float* __restrict__ dst_amax, int* __restrict__ dst_sum,
    float* __restrict__ r_mx, int* __restrict__ r_sum)
{
    static_assert(K_DIM == 512 || K_DIM == 2048 || K_DIM == 4096, "rot_128_4w_one requires K_DIM=512/2048/4096");
    constexpr int E = K_DIM / 128;
    const int tid = int(threadIdx.x), lane = tid & 31, w = tid >> 5, base = tid * E;
    float x[E];
    if constexpr (E == 4) {
        const uint2 u = __ldg(reinterpret_cast<const uint2*>(row_in + base));
        x[0] = bf2f_bits(uint16_t(u.x)); x[1] = u2f(u.x & 0xFFFF0000u);
        x[2] = bf2f_bits(uint16_t(u.y)); x[3] = u2f(u.y & 0xFFFF0000u);
    } else {
        const uint4* src = reinterpret_cast<const uint4*>(row_in + base);
#pragma unroll
        for (int k = 0; k < E / 8; ++k) {
            const uint4 u = __ldg(src + k);
            const uint32_t ww[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                x[8 * k + 2 * i] = bf2f_bits(uint16_t(ww[i]));
                x[8 * k + 2 * i + 1] = u2f(ww[i] & 0xFFFF0000u);
            }
        }
    }
    if (isign) {
        const uint32_t sw = __ldg(isign + (base >> 5)) >> (base & 31);
#pragma unroll
        for (int j = 0; j < E; ++j) x[j] = fneg_if(x[j], (sw >> j) & 1u);
    }
#pragma unroll
    for (int h = 1; h < E; h <<= 1)
#pragma unroll
        for (int j = 0; j < E; ++j)
            if (!(j & h)) {
                const float a = x[j], b = x[j + h];
                x[j] = fadd(a, b);
                x[j + h] = fsub(a, b);
            }
#pragma unroll
    for (int dl = 1; dl < (128 / E); dl <<= 1) {
        const uint32_t up = (lane & dl) ? 1u : 0u;
#pragma unroll
        for (int j = 0; j < E; ++j) {
            const float y = __shfl_xor_sync(0xffffffffu, x[j], dl);
            x[j] = fadd(y, fneg_if(x[j], up));
        }
    }
    float m = 0.f;
#pragma unroll
    for (int j = 0; j < E; ++j) {
        const float a = fabsf(x[j]);
        m = fmaxf(m, a == a ? a : __int_as_float(0x7F800000));
    }
    m = warp_max(m);
    if (lane == 0) r_mx[w] = m;
    __syncthreads();
    const float amax = fmaxf(fmaxf(r_mx[0], r_mx[1]), fmaxf(r_mx[2], r_mx[3]));
    const bool bad = amax == __int_as_float(0x7F800000);
    const float s = (amax > 0.f && !bad) ? fdiv(127.f, amax) : 0.f;
    int sum = 0;
    uint32_t* dst = reinterpret_cast<uint32_t*>(dst_xq + base);
#pragma unroll
    for (int k = 0; k < E / 4; ++k) {
        uint32_t q[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            q[i] = f2u(fadd(fmul(bad ? 0.f : x[4 * k + i], s), 12582912.f));
            sum += int(int8_t(q[i] & 255u));
        }
        dst[k] = __byte_perm(__byte_perm(q[0], q[1], 0x0040), __byte_perm(q[2], q[3], 0x0040), 0x5410);
    }
    sum = warp_isum(sum);
    if (lane == 0) r_sum[w] = sum;
    __syncthreads();
    if (tid == 0) {
        *dst_amax = bad ? __int_as_float(0x7FFFFFFF) : amax;
        *dst_sum = r_sum[0] + r_sum[1] + r_sum[2] + r_sum[3];
    }
}

// 4-warp Q4X rot_2048 for K_DIM in {2048, 4096} (tmp >= 2048 floats; r_mx[4], r_sum[4] scratch).
template <int K_DIM>
__device__ __noinline__ void rot_2048_4w_one(
    const uint16_t* __restrict__ row_in, const uint32_t* __restrict__ isign,
    int8_t* __restrict__ dst_xq, float* __restrict__ dst_amax, int* __restrict__ dst_sum,
    float* __restrict__ tmp, float* __restrict__ r_mx, int* __restrict__ r_sum)
{
    static_assert(K_DIM == 2048 || K_DIM == 4096, "rot_2048_4w_one requires K_DIM=2048 or 4096");
    const int tid = int(threadIdx.x), lane = tid & 31, w = tid >> 5;
    float4* bsm4 = reinterpret_cast<float4*>(tmp);
    auto run_blk = [&](int blk_off, float (&x)[16]) {
        const int base = blk_off + tid * 16;
        const uint4* src = reinterpret_cast<const uint4*>(row_in + base);
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const uint4 u = src[k];
            const uint32_t ww[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                x[8 * k + 2 * i] = bf2f_bits(uint16_t(ww[i]));
                x[8 * k + 2 * i + 1] = u2f(ww[i] & 0xFFFF0000u);
            }
        }
        if (isign) {
            const uint32_t sw = isign[base >> 5] >> (base & 31);
#pragma unroll
            for (int j = 0; j < 16; ++j) x[j] = fneg_if(x[j], (sw >> j) & 1u);
        }
        fwht_cta<16, 512>(x, tid, 128, lane, tmp);
#pragma unroll
        for (int c = 0; c < 4; ++c)
            bsm4[(w * 4 + c) * 32 + lane] = make_float4(x[4 * c], x[4 * c + 1], x[4 * c + 2], x[4 * c + 3]);
        __syncthreads();
        const float4 v0 = bsm4[(0 * 4 + w) * 32 + lane];
        const float4 v1 = bsm4[(1 * 4 + w) * 32 + lane];
        const float4 v2 = bsm4[(2 * 4 + w) * 32 + lane];
        const float4 v3 = bsm4[(3 * 4 + w) * 32 + lane];
        const float a0[4] = {v0.x, v0.y, v0.z, v0.w};
        const float a1[4] = {v1.x, v1.y, v1.z, v1.w};
        const float a2[4] = {v2.x, v2.y, v2.z, v2.w};
        const float a3[4] = {v3.x, v3.y, v3.z, v3.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float t0 = fadd(a0[i], a1[i]);
            const float t1 = fsub(a0[i], a1[i]);
            const float t2 = fadd(a2[i], a3[i]);
            const float t3 = fsub(a2[i], a3[i]);
            x[0 + i] = fadd(t0, t2);
            x[4 + i] = fadd(t1, t3);
            x[8 + i] = fsub(t0, t2);
            x[12 + i] = fsub(t1, t3);
        }
    };
    float x0[16], x1[16];
    run_blk(0, x0);
    float m = 0.f;
#pragma unroll
    for (int j = 0; j < 16; ++j) { const float a = fabsf(x0[j]); m = fmaxf(m, a == a ? a : __int_as_float(0x7F800000)); }
    if constexpr (K_DIM == 4096) {
        __syncthreads();
        run_blk(2048, x1);
#pragma unroll
        for (int j = 0; j < 16; ++j) { const float a = fabsf(x1[j]); m = fmaxf(m, a == a ? a : __int_as_float(0x7F800000)); }
    }
    m = warp_max(m);
    if (lane == 0) r_mx[w] = m;
    __syncthreads();
    const float amax = fmaxf(fmaxf(r_mx[0], r_mx[1]), fmaxf(r_mx[2], r_mx[3]));
    const bool bad = amax == __int_as_float(0x7F800000);
    const float s = (amax > 0.f && !bad) ? fdiv(127.f, amax) : 0.f;
    int sum = 0;
    const int out_base = lane * 16 + w * 4;
    uint32_t* dst0 = reinterpret_cast<uint32_t*>(dst_xq + out_base);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        uint32_t q[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) { q[i] = f2u(fadd(fmul(bad ? 0.f : x0[4 * k + i], s), 12582912.f)); sum += int(int8_t(q[i] & 255u)); }
        dst0[k * 128] = __byte_perm(__byte_perm(q[0], q[1], 0x0040), __byte_perm(q[2], q[3], 0x0040), 0x5410);
    }
    if constexpr (K_DIM == 4096) {
        uint32_t* dst1 = reinterpret_cast<uint32_t*>(dst_xq + 2048 + out_base);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            uint32_t q[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) { q[i] = f2u(fadd(fmul(bad ? 0.f : x1[4 * k + i], s), 12582912.f)); sum += int(int8_t(q[i] & 255u)); }
            dst1[k * 128] = __byte_perm(__byte_perm(q[0], q[1], 0x0040), __byte_perm(q[2], q[3], 0x0040), 0x5410);
        }
    }
    sum = warp_isum(sum);
    if (lane == 0) r_sum[w] = sum;
    __syncthreads();
    if (tid == 0) {
        *dst_amax = bad ? __int_as_float(0x7FFFFFFF) : amax;
        *dst_sum = r_sum[0] + r_sum[1] + r_sum[2] + r_sum[3];
    }
}

// 8-warp parallel 2xQ4X rot_2048 for K=4096 (tmp >= 4096 floats; r_mx[8], r_sum[8] scratch).
__device__ __noinline__ void rot_4096_8w_one(
    const uint16_t* __restrict__ row_in, const uint32_t* __restrict__ isign,
    int8_t* __restrict__ dst_xq, float* __restrict__ dst_amax, int* __restrict__ dst_sum,
    float* __restrict__ tmp, float* __restrict__ r_mx, int* __restrict__ r_sum)
{
    const int tid = int(threadIdx.x), lane = tid & 31, w = tid >> 5;
    const int blk = tid >> 7, lw = w & 3;
    const int base = tid * 16;
    float x[16];
    const uint4* src = reinterpret_cast<const uint4*>(row_in + base);
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        const uint4 u = src[k];
        const uint32_t ww[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            x[8 * k + 2 * i] = bf2f_bits(uint16_t(ww[i]));
            x[8 * k + 2 * i + 1] = u2f(ww[i] & 0xFFFF0000u);
        }
    }
    if (isign) {
        const uint32_t sw = isign[base >> 5] >> (base & 31);
#pragma unroll
        for (int j = 0; j < 16; ++j) x[j] = fneg_if(x[j], (sw >> j) & 1u);
    }
    fwht_cta<16, 512>(x, tid, 256, lane, tmp);
    float4* bsm4 = reinterpret_cast<float4*>(tmp + blk * 2048);
#pragma unroll
    for (int c = 0; c < 4; ++c)
        bsm4[(lw * 4 + c) * 32 + lane] = make_float4(x[4 * c], x[4 * c + 1], x[4 * c + 2], x[4 * c + 3]);
    __syncthreads();
    const float4 v0 = bsm4[(0 * 4 + lw) * 32 + lane];
    const float4 v1 = bsm4[(1 * 4 + lw) * 32 + lane];
    const float4 v2 = bsm4[(2 * 4 + lw) * 32 + lane];
    const float4 v3 = bsm4[(3 * 4 + lw) * 32 + lane];
    const float a0[4] = {v0.x, v0.y, v0.z, v0.w};
    const float a1[4] = {v1.x, v1.y, v1.z, v1.w};
    const float a2[4] = {v2.x, v2.y, v2.z, v2.w};
    const float a3[4] = {v3.x, v3.y, v3.z, v3.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float t0 = fadd(a0[i], a1[i]);
        const float t1 = fsub(a0[i], a1[i]);
        const float t2 = fadd(a2[i], a3[i]);
        const float t3 = fsub(a2[i], a3[i]);
        x[0 + i] = fadd(t0, t2);
        x[4 + i] = fadd(t1, t3);
        x[8 + i] = fsub(t0, t2);
        x[12 + i] = fsub(t1, t3);
    }
    float m = 0.f;
#pragma unroll
    for (int j = 0; j < 16; ++j) { const float a = fabsf(x[j]); m = fmaxf(m, a == a ? a : __int_as_float(0x7F800000)); }
    m = warp_max(m);
    if (lane == 0) r_mx[w] = m;
    __syncthreads();
    float amax = fmaxf(fmaxf(r_mx[0], r_mx[1]), fmaxf(r_mx[2], r_mx[3]));
    amax = fmaxf(amax, fmaxf(fmaxf(r_mx[4], r_mx[5]), fmaxf(r_mx[6], r_mx[7])));
    const bool bad = amax == __int_as_float(0x7F800000);
    const float s = (amax > 0.f && !bad) ? fdiv(127.f, amax) : 0.f;
    int sum = 0;
    const int out_base = blk * 2048 + lane * 16 + lw * 4;
    uint32_t* dst = reinterpret_cast<uint32_t*>(dst_xq + out_base);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        uint32_t q[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) { q[i] = f2u(fadd(fmul(bad ? 0.f : x[4 * k + i], s), 12582912.f)); sum += int(int8_t(q[i] & 255u)); }
        dst[k * 128] = __byte_perm(__byte_perm(q[0], q[1], 0x0040), __byte_perm(q[2], q[3], 0x0040), 0x5410);
    }
    sum = warp_isum(sum);
    if (lane == 0) r_sum[w] = sum;
    __syncthreads();
    if (tid == 0) {
        *dst_amax = bad ? __int_as_float(0x7FFFFFFF) : amax;
        *dst_sum = (r_sum[0] + r_sum[1] + r_sum[2] + r_sum[3]) + (r_sum[4] + r_sum[5] + r_sum[6] + r_sum[7]);
    }
}

}  // namespace tf_fitq
