// FITQ activation producer instances (fitq_rot.cuh): tf_fitq_rot_<rot_in>_<E>, E values a thread.
#include "common/l2_policy.cuh"
#include "fitq_rot.cuh"

// Threads a block at most: E 8 serves D <= 8192, E 16 D <= 16384 (one block of 2048 on 128 threads), E 64 (blocks of
#define TF_FITQ_ROT(BS, E, MAXT)                                                                                        \
    extern "C" __global__ void __launch_bounds__(MAXT) tf_fitq_rot_##BS##_##E(const uint16_t* in, int ldi, int d,         \
            const uint32_t* isign, const int* sidx, int sstride, int8_t* xq, int ldq, float* xamax, int* xsum) {         \
        tf_common::pdl_launch();                                                                                         \
        tf_common::pdl_wait();                                                                                           \
        tf_fitq::rot_row<E, BS>(blockIdx.x, threadIdx.x, blockDim.x, in, ldi, d, isign, sidx, sstride, xq, ldq, xamax, xsum);   \
    }
#define TF_FITQ_ROT_NARROW(BS) TF_FITQ_ROT(BS, 8, 1024) TF_FITQ_ROT(BS, 16, 1024) TF_FITQ_ROT(BS, 128, 256)
TF_FITQ_ROT_NARROW(1) TF_FITQ_ROT_NARROW(2) TF_FITQ_ROT_NARROW(4) TF_FITQ_ROT_NARROW(8) TF_FITQ_ROT_NARROW(16)
TF_FITQ_ROT_NARROW(32) TF_FITQ_ROT_NARROW(64) TF_FITQ_ROT_NARROW(128) TF_FITQ_ROT_NARROW(256) TF_FITQ_ROT_NARROW(512)
TF_FITQ_ROT_NARROW(1024)
TF_FITQ_ROT(2048, 8, 1024) TF_FITQ_ROT(2048, 64, 256) TF_FITQ_ROT(2048, 128, 256)
extern "C" __global__ void __launch_bounds__(128) tf_fitq_rot_2048_16(const uint16_t* in, int ldi, int d,
        const uint32_t* isign, const int* sidx, int sstride, int8_t* xq, int ldq, float* xamax, int* xsum) {
    tf_common::pdl_launch();
    tf_common::pdl_wait();
    if (d == 2048 && sidx == nullptr && ldq >= 2048) {
        extern __shared__ float4 rot_sm4[];
        __shared__ float r_mx[4];
        __shared__ int r_sum[4];
        const size_t row = blockIdx.x;
        const int tid = int(threadIdx.x), lane = tid & 31, w = tid >> 5;
        const int base = tid * 16;
        float x[16];
        const uint4* src = reinterpret_cast<const uint4*>(in + row * ldi + base);
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const uint4 u = src[k];
            const uint32_t ww[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                x[8 * k + 2 * i] = tf_fitq::bf2f_bits(uint16_t(ww[i]));
                x[8 * k + 2 * i + 1] = tf_fitq::u2f(ww[i] & 0xFFFF0000u);
            }
        }
        if (isign) {
            const uint32_t sw = isign[base >> 5] >> (base & 31);
#pragma unroll
            for (int j = 0; j < 16; ++j) x[j] = tf_fitq::fneg_if(x[j], (sw >> j) & 1u);
        }
        tf_fitq::fwht_cta<16, 512>(x, tid, 128, lane, reinterpret_cast<float*>(rot_sm4));
#pragma unroll
        for (int c = 0; c < 4; ++c)
            rot_sm4[(w * 4 + c) * 32 + lane] = make_float4(x[4 * c], x[4 * c + 1], x[4 * c + 2], x[4 * c + 3]);
        __syncthreads();
        const float4 v0 = rot_sm4[(0 * 4 + w) * 32 + lane];
        const float4 v1 = rot_sm4[(1 * 4 + w) * 32 + lane];
        const float4 v2 = rot_sm4[(2 * 4 + w) * 32 + lane];
        const float4 v3 = rot_sm4[(3 * 4 + w) * 32 + lane];
        const float a0[4] = {v0.x, v0.y, v0.z, v0.w}, a1[4] = {v1.x, v1.y, v1.z, v1.w};
        const float a2[4] = {v2.x, v2.y, v2.z, v2.w}, a3[4] = {v3.x, v3.y, v3.z, v3.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float t0 = tf_fitq::fadd(a0[i], a1[i]), t1 = tf_fitq::fsub(a0[i], a1[i]);
            const float t2 = tf_fitq::fadd(a2[i], a3[i]), t3 = tf_fitq::fsub(a2[i], a3[i]);
            x[0 + i] = tf_fitq::fadd(t0, t2); x[4 + i] = tf_fitq::fadd(t1, t3);
            x[8 + i] = tf_fitq::fsub(t0, t2); x[12 + i] = tf_fitq::fsub(t1, t3);
        }
        float m = 0.f;
#pragma unroll
        for (int j = 0; j < 16; ++j) { const float a = fabsf(x[j]); m = fmaxf(m, a == a ? a : __int_as_float(0x7F800000)); }
        m = tf_fitq::warp_max(m);
        if (lane == 0) r_mx[w] = m;
        __syncthreads();
        const float amax = fmaxf(fmaxf(r_mx[0], r_mx[1]), fmaxf(r_mx[2], r_mx[3]));
        const bool bad = amax == __int_as_float(0x7F800000);
        const float s = (amax > 0.f && !bad) ? tf_fitq::fdiv(127.f, amax) : 0.f;
        int sum = 0;
        uint32_t* dst = reinterpret_cast<uint32_t*>(xq + row * ldq + lane * 16 + w * 4);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            uint32_t r[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) { r[i] = tf_fitq::f2u(tf_fitq::fadd(tf_fitq::fmul(bad ? 0.f : x[4 * k + i], s), 12582912.f)); sum += int(int8_t(r[i] & 255u)); }
            dst[k * 128] = __byte_perm(__byte_perm(r[0], r[1], 0x0040), __byte_perm(r[2], r[3], 0x0040), 0x5410);
        }
        sum = tf_fitq::warp_isum(sum);
        if (lane == 0) r_sum[w] = sum;
        __syncthreads();
        if (tid == 0) {
            xamax[row] = bad ? __int_as_float(0x7FFFFFFF) : amax;
            xsum[row] = r_sum[0] + r_sum[1] + r_sum[2] + r_sum[3];
        }
        return;
    }
    tf_fitq::rot_row<16, 2048>(blockIdx.x, threadIdx.x, blockDim.x, in, ldi, d, isign, sidx, sstride, xq, ldq, xamax, xsum);
}
TF_FITQ_ROT(4096, 32, 128) TF_FITQ_ROT(4096, 128, 256)
TF_FITQ_ROT(8192, 16, 512)

// Spread producer (1-16 rows across Hadamard blocks): pdl_wait at entry, pdl_launch only after inter-CTA reset.
#define TF_FITQ_ROT_SPREAD(BS, E)                                                                                     \
    extern "C" __global__ void __launch_bounds__(BS / E) tf_fitq_rot_spread_##BS##_##E(const uint16_t* in, int ldi, int nb, \
            const uint32_t* isign, int8_t* xq, int ldq, float* xamax, int* xsum, unsigned* scr) {                     \
        tf_common::pdl_wait();                                                                                        \
        tf_fitq::rot_spread<E, BS>(blockIdx.x / nb, blockIdx.x % nb, nb, threadIdx.x, in, ldi, isign, xq, ldq, xamax, xsum, scr); \
        tf_common::pdl_launch();                                                                                      \
    }
TF_FITQ_ROT_SPREAD(512, 8) TF_FITQ_ROT_SPREAD(2048, 8)

struct RotMulti256 {
    const uint16_t* in[4];
    const uint32_t* isign[4];
    int8_t* xq[4];
    float* xamax[4];
    int* xsum[4];
    int n, ldi, d, ldq;
};

// Multi-input/multi-sign rot_256_8 producer: blockIdx.y selects slot [0..m.n), blockIdx.x selects row.
extern "C" __global__ void __launch_bounds__(1024) tf_fitq_rot_multi_256_8(const __grid_constant__ RotMulti256 m) {
    tf_common::pdl_launch();
    tf_common::pdl_wait();
    const int k = blockIdx.y;
    if (k >= m.n) return;
    tf_fitq::rot_row<8, 256>(blockIdx.x, threadIdx.x, blockDim.x, m.in[k], m.ldi, m.d, m.isign[k], nullptr, 0, m.xq[k], m.ldq, m.xamax[k], m.xsum[k]);
}

// Multi-input/multi-sign rot_512_8 producer: blockIdx.y selects slot [0..m.n), blockIdx.x selects row.
extern "C" __global__ void __launch_bounds__(1024) tf_fitq_rot_multi_512_8(const __grid_constant__ RotMulti256 m) {
    tf_common::pdl_launch();
    tf_common::pdl_wait();
    const int k = blockIdx.y;
    if (k >= m.n) return;
    tf_fitq::rot_row<8, 512>(blockIdx.x, threadIdx.x, blockDim.x, m.in[k], m.ldi, m.d, m.isign[k], nullptr, 0, m.xq[k], m.ldq, m.xamax[k], m.xsum[k]);
}

// Fast 256-thread (2xQ4X) rot_2048 producer for D=4096 (1.26x faster than 512-thread HX rot_2048_8).
extern "C" __global__ void __launch_bounds__(256) tf_fitq_rot_2048_16_4k(
        const uint16_t* in, int ldi, int d, const uint32_t* isign, const int* sidx, int sstride,
        int8_t* xq, int ldq, float* xamax, int* xsum) {
    tf_common::pdl_launch();
    tf_common::pdl_wait();
    if (d == 4096 && sidx == nullptr && ldq >= 4096) {
        extern __shared__ float4 rot_sm4[];
        __shared__ float r_mx[8];
        __shared__ int r_sum[8];
        const size_t row = blockIdx.x;
        tf_fitq::rot_4096_8w_one(in + row * ldi, isign, xq + row * ldq, xamax + row, xsum + row, reinterpret_cast<float*>(rot_sm4), r_mx, r_sum);
        return;
    }
    tf_fitq::rot_row<16, 2048>(blockIdx.x, threadIdx.x, blockDim.x, in, ldi, d, isign, sidx, sstride, xq, ldq, xamax, xsum);
}
