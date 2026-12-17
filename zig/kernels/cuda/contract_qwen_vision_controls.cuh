// Planted controls for opt-in Qwen vision TensorCore attention (Gate 3 tail drop and Gate 4 BF16 sum rounding).
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
#include "common/qmm_frag.cuh"

static __device__ __forceinline__ uint32_t qv_ctl_pack_bf2(__nv_bfloat16 a, __nv_bfloat16 b) {
    __nv_bfloat162 p = __halves2bfloat162(a, b);
    return *reinterpret_cast<const uint32_t*>(&p);
}

static __device__ __forceinline__ uint32_t qv_ctl_pack_f2_bf2(float a, float b) {
    __nv_bfloat162 p = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&p);
}

template <bool ROUND_ACC_BF16, bool DROP_TAIL>
static __device__ void qv_attention64_tc_ctl_impl(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    __nv_bfloat16* __restrict__ out,
    int n,
    int heads,
    int s0,
    int len,
    float scale) {
    constexpr int HD = 64;
    constexpr int BN = 64;
    constexpr int PAD = 72;
    const int block_q = blockIdx.x * 64;
    const int h = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (block_q >= len) return;
    const int eff_len = DROP_TAIL ? (len & ~63) : len;
    const int grp = lane >> 2;
    const int t4 = lane & 3;
    const int qr0 = block_q + warp * 16 + grp;
    const int qr1 = qr0 + 8;
    const __nv_bfloat16* qh = q + ((size_t)h * (size_t)n + (size_t)s0) * HD;
    const __nv_bfloat16* kh = k + ((size_t)h * (size_t)n + (size_t)s0) * HD;
    const __nv_bfloat16* vh = v + ((size_t)h * (size_t)n + (size_t)s0) * HD;
    uint32_t q_frag[4][4];
    #pragma unroll
    for (int kc = 0; kc < 4; ++kc) {
        int col = kc * 16 + t4 * 2;
        q_frag[kc][0] = (qr0 < len) ? *reinterpret_cast<const uint32_t*>(qh + (size_t)qr0 * HD + col) : 0u;
        q_frag[kc][2] = (qr0 < len) ? *reinterpret_cast<const uint32_t*>(qh + (size_t)qr0 * HD + col + 8) : 0u;
        q_frag[kc][1] = (qr1 < len) ? *reinterpret_cast<const uint32_t*>(qh + (size_t)qr1 * HD + col) : 0u;
        q_frag[kc][3] = (qr1 < len) ? *reinterpret_cast<const uint32_t*>(qh + (size_t)qr1 * HD + col + 8) : 0u;
    }
    __shared__ __align__(16) __nv_bfloat16 ks[BN][PAD];
    __shared__ __align__(16) __nv_bfloat16 vs[BN][PAD];
    float m0 = -1e30f, m1 = -1e30f, l0 = 0.0f, l1 = 0.0f;
    float acc[8][4] = {};
    const int load_r = tid >> 3, load_c = (tid & 7) * 8;
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
    for (int t0 = 0; t0 < eff_len; t0 += BN) {
        #pragma unroll
        for (int pass = 0; pass < 4; ++pass) {
            int r = load_r + pass * 16;
            int gpos = t0 + r;
            *reinterpret_cast<uint4*>(&ks[r][load_c]) = (gpos < eff_len) ? *reinterpret_cast<const uint4*>(kh + (size_t)gpos * HD + load_c) : zero4;
            *reinterpret_cast<uint4*>(&vs[r][load_c]) = (gpos < eff_len) ? *reinterpret_cast<const uint4*>(vh + (size_t)gpos * HD + load_c) : zero4;
        }
        __syncthreads();
        float s[8][4];
        #pragma unroll
        for (int nb = 0; nb < 8; ++nb) {
            float d[4];
            int krow = nb * 8 + grp;
            #pragma unroll
            for (int kc = 0; kc < 4; ++kc) {
                int col = kc * 16 + t4 * 2;
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(&ks[krow][col]);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(&ks[krow][col + 8]);
                if (kc == 0) qmm_frag::mma0(d, q_frag[kc][0], q_frag[kc][1], q_frag[kc][2], q_frag[kc][3], b0, b1);
                else qmm_frag::mma(d, q_frag[kc][0], q_frag[kc][1], q_frag[kc][2], q_frag[kc][3], b0, b1);
            }
            int kc0 = t0 + nb * 8 + t4 * 2;
            s[nb][0] = (kc0 < eff_len) ? (d[0] * scale) : -1e30f;
            s[nb][1] = (kc0 + 1 < eff_len) ? (d[1] * scale) : -1e30f;
            s[nb][2] = (kc0 < eff_len) ? (d[2] * scale) : -1e30f;
            s[nb][3] = (kc0 + 1 < eff_len) ? (d[3] * scale) : -1e30f;
        }
        float rm0 = -1e30f, rm1 = -1e30f;
        #pragma unroll
        for (int nb = 0; nb < 8; ++nb) {
            rm0 = fmaxf(rm0, fmaxf(s[nb][0], s[nb][1]));
            rm1 = fmaxf(rm1, fmaxf(s[nb][2], s[nb][3]));
        }
        rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 1));
        rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 2));
        rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 1));
        rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 2));
        float nm0 = fmaxf(m0, rm0), nm1 = fmaxf(m1, rm1);
        float a0_s = expf(m0 - nm0), a1_s = expf(m1 - nm1);
        #pragma unroll
        for (int nb = 0; nb < 8; ++nb) {
            acc[nb][0] *= a0_s; acc[nb][1] *= a0_s; acc[nb][2] *= a1_s; acc[nb][3] *= a1_s;
        }
        l0 = l0 * a0_s; l1 = l1 * a1_s; m0 = nm0; m1 = nm1;
        float rs0 = 0.0f, rs1 = 0.0f;
        uint32_t p_frag[4][4];
        #pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            int n0 = kt * 2, n1 = n0 + 1;
            float p00 = expf(s[n0][0] - m0), p01 = expf(s[n0][1] - m0);
            float p02 = expf(s[n0][2] - m1), p03 = expf(s[n0][3] - m1);
            float p10 = expf(s[n1][0] - m0), p11 = expf(s[n1][1] - m0);
            float p12 = expf(s[n1][2] - m1), p13 = expf(s[n1][3] - m1);
            rs0 += (p00 + p01) + (p10 + p11);
            rs1 += (p02 + p03) + (p12 + p13);
            p_frag[kt][0] = qv_ctl_pack_f2_bf2(p00, p01);
            p_frag[kt][1] = qv_ctl_pack_f2_bf2(p02, p03);
            p_frag[kt][2] = qv_ctl_pack_f2_bf2(p10, p11);
            p_frag[kt][3] = qv_ctl_pack_f2_bf2(p12, p13);
        }
        rs0 += __shfl_xor_sync(0xffffffffu, rs0, 1); rs0 += __shfl_xor_sync(0xffffffffu, rs0, 2);
        rs1 += __shfl_xor_sync(0xffffffffu, rs1, 1); rs1 += __shfl_xor_sync(0xffffffffu, rs1, 2);
        l0 += rs0; l1 += rs1;
        #pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            int vr0 = kt * 16 + t4 * 2, vr1 = vr0 + 8;
            uint32_t a0 = p_frag[kt][0], a1 = p_frag[kt][1], a2 = p_frag[kt][2], a3 = p_frag[kt][3];
            #pragma unroll
            for (int nb = 0; nb < 8; ++nb) {
                int dcol = nb * 8 + grp;
                uint32_t b0 = qv_ctl_pack_bf2(vs[vr0][dcol], vs[vr0 + 1][dcol]);
                uint32_t b1 = qv_ctl_pack_bf2(vs[vr1][dcol], vs[vr1 + 1][dcol]);
                qmm_frag::mma(acc[nb], a0, a1, a2, a3, b0, b1);
                if (ROUND_ACC_BF16) {
                    acc[nb][0] = __bfloat162float(__float2bfloat16_rn(acc[nb][0]));
                    acc[nb][1] = __bfloat162float(__float2bfloat16_rn(acc[nb][1]));
                    acc[nb][2] = __bfloat162float(__float2bfloat16_rn(acc[nb][2]));
                    acc[nb][3] = __bfloat162float(__float2bfloat16_rn(acc[nb][3]));
                }
            }
        }
        __syncthreads();
    }
    float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f, inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    #pragma unroll
    for (int nb = 0; nb < 8; ++nb) {
        int col = nb * 8 + t4 * 2;
        if (qr0 < len) {
            __nv_bfloat162 o2 = __floats2bfloat162_rn(acc[nb][0] * inv0, acc[nb][1] * inv0);
            *reinterpret_cast<uint32_t*>(out + ((size_t)(s0 + qr0) * (size_t)heads + (size_t)h) * HD + col) = *reinterpret_cast<const uint32_t*>(&o2);
        }
        if (qr1 < len) {
            __nv_bfloat162 o2 = __floats2bfloat162_rn(acc[nb][2] * inv1, acc[nb][3] * inv1);
            *reinterpret_cast<uint32_t*>(out + ((size_t)(s0 + qr1) * (size_t)heads + (size_t)h) * HD + col) = *reinterpret_cast<const uint32_t*>(&o2);
        }
    }
}

extern "C" __global__ void __launch_bounds__(128, 2) tf_ctl_qv_attention64_tc_bf16_sum(
    const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ k, const __nv_bfloat16* __restrict__ v,
    __nv_bfloat16* __restrict__ out, int n, int heads, int s0, int len, float scale) {
    qv_attention64_tc_ctl_impl<true, false>(q, k, v, out, n, heads, s0, len, scale);
}

extern "C" __global__ void __launch_bounds__(128, 2) tf_ctl_qv_attention64_tc_drop_tail(
    const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ k, const __nv_bfloat16* __restrict__ v,
    __nv_bfloat16* __restrict__ out, int n, int heads, int s0, int len, float scale) {
    qv_attention64_tc_ctl_impl<false, true>(q, k, v, out, n, heads, s0, len, scale);
}
#endif
