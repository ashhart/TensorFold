#pragma once
// Pre-packed 2-kernel Blackwell sm_121a MXFP8 FlashAttention-2 (tf_qi_pack_kv_mxfp8 + tf_qi_fa2_mxfp8_prepacked_w8).
namespace tf_qi_fa2_fp8 {

using qmm_frag::commit;
using qmm_frag::cp16;
using qmm_frag::cp16z;
using qmm_frag::ldmatrix4;
using tf_common::cp_wait;
using tf_common::mma_mx_e4m3;

constexpr int D = 128;
constexpr int C16 = D / 8;    // 16 uint4s per BF16 row
constexpr int C8 = D / 16;    // 8 uint4s per FP8 row
constexpr int BN = 64;        // keys per tile
constexpr int SLOT_DATA_U4 = 512; // 64 * 8 uint4 = 8 KiB
constexpr int SLOT_SC_U4 = 16;    // 256 uint8 = 16 uint4
constexpr int SLOT_STRIDE_U4 = SLOT_DATA_U4 + SLOT_SC_U4; // 528 uint4 = 8448 B
constexpr float LOG2E = 1.4426950408889634f;

__device__ __forceinline__ float ex2_approx(float x) {
    float y;
    asm("ex2.approx.f32 %0, %1;\n" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ int fp8_exp(float amax) {
    const float p = fmaxf(amax, 1e-4f) * (1.0f / 448.0f);
    const uint32_t b = __float_as_uint(p);
    int e = (int)((b >> 23) & 0xffu) - 127 + ((b & 0x7fffffu) != 0u ? 1 : 0);
    if (e < -120) e = -120;
    if (e > 120) e = 120;
    return e;
}

__device__ __forceinline__ float pow2_f32(int e) {
    return __uint_as_float((uint32_t)(e + 127) << 23);
}

__device__ __forceinline__ uint32_t pack_e4m3x4(float v0, float v1, float v2, float v3) {
    const __nv_fp8x2_storage_t p0 = __nv_cvt_float2_to_fp8x2(make_float2(v0, v1), __NV_SATFINITE, __NV_E4M3);
    const __nv_fp8x2_storage_t p1 = __nv_cvt_float2_to_fp8x2(make_float2(v2, v3), __NV_SATFINITE, __NV_E4M3);
    return (uint32_t)p0 | ((uint32_t)p1 << 16);
}

__device__ __forceinline__ int sw16(int r, int c) { return r * C16 + (c ^ (r & 7)); }
__device__ __forceinline__ int sw8(int r, int c) { return r * C8 + (c ^ (r & 7)); }

}  // namespace tf_qi_fa2_fp8

extern "C" __global__ void __launch_bounds__(256)
tf_qi_pack_kv_mxfp8(const __nv_bfloat16* __restrict__ kc, const __nv_bfloat16* __restrict__ vc,
                    uint4* __restrict__ k_fp8, uint8_t* __restrict__ k_sc, uint4* __restrict__ v_fp8,
                    uint8_t* __restrict__ v_sc, int limit, int H, int tiles) {
    using namespace tf_qi_fa2_fp8;
    constexpr int BF16_SLOT_U4 = BN * C16; // 1024 uint4 = 16 KiB
    extern __shared__ uint4 v_smem[];

    const int tile = blockIdx.x;
    const int hd = blockIdx.y;
    const int key0 = tile * BN;
    const size_t tile_idx = (size_t)hd * tiles + tile;

    // Step 1: async stage V tile into 16 KiB SMEM
    for (int i = threadIdx.x; i < BF16_SLOT_U4; i += 256) {
        const int r = i / C16;
        const int c = i % C16;
        const int key = key0 + r;
        const bool in = key < limit;
        const int safe_key = in ? key : 0;
        cp16z(v_smem + sw16(r, c), vc + ((int64_t)safe_key * H + hd) * D + c * 8, in);
    }
    commit();

    // Step 2: overlap with global K -> MXFP8 direct quantization (zero SMEM)
    uint4* k_dst = k_fp8 + tile_idx * SLOT_DATA_U4;
    uint8_t* ks_dst = k_sc + tile_idx * 256;
    {
        const int kr = threadIdx.x >> 2;
        const int kg = threadIdx.x & 3;
        const int key = key0 + kr;
        if (key < limit) {
            const __nv_bfloat16* kp = kc + ((int64_t)key * H + hd) * D + kg * 32;
            float kf[32];
            float kmx = 0.0f;
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const uint4 w = *reinterpret_cast<const uint4*>(kp + c * 8);
                const __nv_bfloat16* kb = reinterpret_cast<const __nv_bfloat16*>(&w);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float fv = __bfloat162float(kb[i]);
                    kf[c * 8 + i] = fv;
                    kmx = fmaxf(kmx, fabsf(fv));
                }
            }
            const int ek = fp8_exp(kmx);
            const float invk = pow2_f32(-ek);
            uint4 u0, u1;
            uint32_t* p0_u = reinterpret_cast<uint32_t*>(&u0);
            uint32_t* p1_u = reinterpret_cast<uint32_t*>(&u1);
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                p0_u[c] = pack_e4m3x4(kf[4 * c + 0] * invk, kf[4 * c + 1] * invk,
                                      kf[4 * c + 2] * invk, kf[4 * c + 3] * invk);
                p1_u[c] = pack_e4m3x4(kf[16 + 4 * c + 0] * invk, kf[16 + 4 * c + 1] * invk,
                                      kf[16 + 4 * c + 2] * invk, kf[16 + 4 * c + 3] * invk);
            }
            k_dst[sw8(kr, 2 * kg + 0)] = u0;
            k_dst[sw8(kr, 2 * kg + 1)] = u1;
            ks_dst[kr * 4 + kg] = (uint8_t)(ek + 127);
        } else {
            k_dst[sw8(kr, 2 * kg + 0)] = make_uint4(0u, 0u, 0u, 0u);
            k_dst[sw8(kr, 2 * kg + 1)] = make_uint4(0u, 0u, 0u, 0u);
            ks_dst[kr * 4 + kg] = 127u;
        }
    }

    // Step 3: wait for V SMEM stage
    cp_wait<0>();
    __syncthreads();

    // Step 4: quantize + transpose + key-permute V from v_smem
    uint4* v_dst = v_fp8 + tile_idx * SLOT_DATA_U4;
    uint8_t* vs_dst = v_sc + tile_idx * 256;
    {
        const int kg = threadIdx.x >> 7;
        const int d = threadIdx.x & 127;
        const int d8 = d >> 3;
        const int dr = d & 7;
        float vf[32];
        float vmx = 0.0f;
#pragma unroll
        for (int r = 0; r < 32; ++r) {
            const __nv_bfloat16* vp = reinterpret_cast<const __nv_bfloat16*>(v_smem + sw16(32 * kg + r, d8));
            const float fv = __bfloat162float(vp[dr]);
            vf[r] = fv;
            vmx = fmaxf(vmx, fabsf(fv));
        }
        const int ev = fp8_exp(vmx);
        const float invv = pow2_f32(-ev);
        uint4 u0, u1;
        uint32_t* w0 = reinterpret_cast<uint32_t*>(&u0);
        uint32_t* w1 = reinterpret_cast<uint32_t*>(&u1);
        w0[0] = pack_e4m3x4(vf[0] * invv, vf[1] * invv, vf[8] * invv, vf[9] * invv);
        w0[1] = pack_e4m3x4(vf[2] * invv, vf[3] * invv, vf[10] * invv, vf[11] * invv);
        w0[2] = pack_e4m3x4(vf[4] * invv, vf[5] * invv, vf[12] * invv, vf[13] * invv);
        w0[3] = pack_e4m3x4(vf[6] * invv, vf[7] * invv, vf[14] * invv, vf[15] * invv);
        w1[0] = pack_e4m3x4(vf[16] * invv, vf[17] * invv, vf[24] * invv, vf[25] * invv);
        w1[1] = pack_e4m3x4(vf[18] * invv, vf[19] * invv, vf[26] * invv, vf[27] * invv);
        w1[2] = pack_e4m3x4(vf[20] * invv, vf[21] * invv, vf[28] * invv, vf[29] * invv);
        w1[3] = pack_e4m3x4(vf[22] * invv, vf[23] * invv, vf[30] * invv, vf[31] * invv);

        __syncthreads();
        const int r_v = d & 63;
        const int c_base = (d >> 6) * 4 + kg * 2;
        v_smem[sw8(r_v, c_base + 0)] = u0;
        v_smem[sw8(r_v, c_base + 1)] = u1;
        vs_dst[kg * 128 + d] = (uint8_t)(ev + 127);
        __syncthreads();
        v_dst[threadIdx.x] = v_smem[threadIdx.x];
        v_dst[threadIdx.x + 256] = v_smem[threadIdx.x + 256];
    }
}

extern "C" __global__ void __launch_bounds__(256, 1)
tf_qi_fa2_mxfp8_prepacked_w8(const __nv_bfloat16* __restrict__ q, const uint4* __restrict__ k_fp8,
                             const uint8_t* __restrict__ k_sc, const uint4* __restrict__ v_fp8,
                             const uint8_t* __restrict__ v_sc, __nv_bfloat16* __restrict__ out,
                             uint32_t* __restrict__ amax_u32, int p0, int W, int H, int tiles, float scale) {
    using namespace tf_qi_fa2_fp8;
    constexpr int WARPS = 8;

    extern __shared__ uint4 smem[];
    auto slot_data = [&](int s) -> uint4* { return smem + s * SLOT_STRIDE_U4; };
    auto slot_sc = [&](int s) -> const uint8_t* { return reinterpret_cast<const uint8_t*>(smem + s * SLOT_STRIDE_U4 + SLOT_DATA_U4); };

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int tq = lane & 3;
    const int mt = lane >> 3;
    const int hd = blockIdx.y;
    const int row0 = blockIdx.x * 16 * WARPS;
    const int wrow = row0 + warp * 16;
    if (row0 >= W) return;

    const int limit = p0 + W;
    const int full_tiles = limit / BN;
    const float scale_l2 = scale * LOG2E;
    const size_t hd_base = (size_t)hd * tiles;

    auto stage_packed = [&](int s, const uint4* src_d, const uint8_t* src_s, int t_idx) {
        const size_t tidx = hd_base + t_idx;
        const uint4* sd = src_d + tidx * SLOT_DATA_U4;
        const uint4* ss = reinterpret_cast<const uint4*>(src_s + tidx * 256);
        uint4* dst = slot_data(s);
        cp16(dst + threadIdx.x, sd + threadIdx.x);
        cp16(dst + threadIdx.x + 256, sd + threadIdx.x + 256);
        if (threadIdx.x < 16) cp16(dst + SLOT_DATA_U4 + threadIdx.x, ss + threadIdx.x);
    };

    // Prologue: launch K0 -> slot 0, V0 -> slot 1, overlap with register Q MXFP8 quant
    stage_packed(0, k_fp8, k_sc, 0);
    commit();
    stage_packed(1, v_fp8, v_sc, 0);
    commit();

    uint32_t qa[4][4];
    uint32_t q_sa[4];
    const int r0 = wrow + g;
    const int r1 = r0 + 8;
    const __nv_bfloat16* q0_ptr = q + ((int64_t)min(r0, W - 1) * H + hd) * D;
    const __nv_bfloat16* q1_ptr = q + ((int64_t)min(r1, W - 1) * H + hd) * D;
#pragma unroll
    for (int k32 = 0; k32 < 4; ++k32) {
        float a0[8] = {0}, a1[8] = {0};
        float mx0 = 0.0f, mx1 = 0.0f;
        if (r0 < W) {
            const uint2 u_lo = *reinterpret_cast<const uint2*>(q0_ptr + k32 * 32 + tq * 4);
            const uint2 u_hi = *reinterpret_cast<const uint2*>(q0_ptr + k32 * 32 + 16 + tq * 4);
            const __nv_bfloat16* b_lo = reinterpret_cast<const __nv_bfloat16*>(&u_lo);
            const __nv_bfloat16* b_hi = reinterpret_cast<const __nv_bfloat16*>(&u_hi);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                a0[i] = __bfloat162float(b_lo[i]);
                a0[i + 4] = __bfloat162float(b_hi[i]);
                mx0 = fmaxf(mx0, fmaxf(fabsf(a0[i]), fabsf(a0[i + 4])));
            }
        }
        if (r1 < W) {
            const uint2 u_lo = *reinterpret_cast<const uint2*>(q1_ptr + k32 * 32 + tq * 4);
            const uint2 u_hi = *reinterpret_cast<const uint2*>(q1_ptr + k32 * 32 + 16 + tq * 4);
            const __nv_bfloat16* b_lo = reinterpret_cast<const __nv_bfloat16*>(&u_lo);
            const __nv_bfloat16* b_hi = reinterpret_cast<const __nv_bfloat16*>(&u_hi);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                a1[i] = __bfloat162float(b_lo[i]);
                a1[i + 4] = __bfloat162float(b_hi[i]);
                mx1 = fmaxf(mx1, fmaxf(fabsf(a1[i]), fabsf(a1[i + 4])));
            }
        }
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
        const int e0 = fp8_exp(mx0);
        const int e1 = fp8_exp(mx1);
        const float inv0 = pow2_f32(-e0);
        const float inv1 = pow2_f32(-e1);
        qa[k32][0] = pack_e4m3x4(a0[0] * inv0, a0[1] * inv0, a0[2] * inv0, a0[3] * inv0);
        qa[k32][1] = pack_e4m3x4(a1[0] * inv1, a1[1] * inv1, a1[2] * inv1, a1[3] * inv1);
        qa[k32][2] = pack_e4m3x4(a0[4] * inv0, a0[5] * inv0, a0[6] * inv0, a0[7] * inv0);
        qa[k32][3] = pack_e4m3x4(a1[4] * inv1, a1[5] * inv1, a1[6] * inv1, a1[7] * inv1);
        q_sa[k32] = ((tq & 1) == 0) ? (uint32_t)(e0 + 127) : (uint32_t)(e1 + 127);
    }

    float o[16][4];
#pragma unroll
    for (int i = 0; i < 16; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.0f;
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.0f, l1 = 0.0f;

    for (int t = 0; t < tiles; ++t) {
        const int sk = (2 * t) % 3;
        const int sv = (2 * t + 1) % 3;
        const int sfree = (2 * t + 2) % 3;

        cp_wait<1>();
        __syncthreads();
        const uint4* kd = slot_data(sk);
        const uint8_t* ks = slot_sc(sk);

        float sc[8][4];
#pragma unroll
        for (int n = 0; n < 8; ++n) sc[n][0] = sc[n][1] = sc[n][2] = sc[n][3] = 0.0f;
#pragma unroll
        for (int k32 = 0; k32 < 4; ++k32) {
#pragma unroll
            for (int n = 0; n < 8; n += 2) {
                uint32_t b[4];
                ldmatrix4(b, kd + sw8(8 * (n + mt / 2) + lane % 8, 2 * k32 + mt % 2));
                const uint32_t sb0 = ks[(8 * n + g) * 4 + k32];
                const uint32_t sb1 = ks[(8 * (n + 1) + g) * 4 + k32];
                const uint32_t b_lo[2] = {b[0], b[1]};
                const uint32_t b_hi[2] = {b[2], b[3]};
                mma_mx_e4m3(sc[n], qa[k32], b_lo, q_sa[k32], sb0);
                mma_mx_e4m3(sc[n + 1], qa[k32], b_hi, q_sa[k32], sb1);
            }
        }

        uint32_t pa[2][4];
        if (t < full_tiles) {
            float tm0 = -INFINITY, tm1 = -INFINITY;
#pragma unroll
            for (int n = 0; n < 8; ++n) {
                tm0 = fmaxf(tm0, fmaxf(sc[n][0], sc[n][1]));
                tm1 = fmaxf(tm1, fmaxf(sc[n][2], sc[n][3]));
            }
            tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 1));
            tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 2));
            tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 1));
            tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 2));

            const float n0 = fmaxf(m0, tm0);
            const float n1 = fmaxf(m1, tm1);
            const bool chg0 = (t > 0) && __any_sync(0xffffffffu, n0 > m0);
            const bool chg1 = (t > 0) && __any_sync(0xffffffffu, n1 > m1);
            const float a0 = chg0 ? ex2_approx((m0 - n0) * scale_l2) : 1.0f;
            const float a1 = chg1 ? ex2_approx((m1 - n1) * scale_l2) : 1.0f;
            const float neg_n0_s8 = -n0 * scale_l2 + 8.0f;
            const float neg_n1_s8 = -n1 * scale_l2 + 8.0f;

            float c0 = 0.0f, c1 = 0.0f;
#pragma unroll
            for (int n = 0; n < 8; ++n) {
                sc[n][0] = ex2_approx(fmaf(sc[n][0], scale_l2, neg_n0_s8));
                sc[n][1] = ex2_approx(fmaf(sc[n][1], scale_l2, neg_n0_s8));
                sc[n][2] = ex2_approx(fmaf(sc[n][2], scale_l2, neg_n1_s8));
                sc[n][3] = ex2_approx(fmaf(sc[n][3], scale_l2, neg_n1_s8));
                c0 += sc[n][0] + sc[n][1];
                c1 += sc[n][2] + sc[n][3];
            }
            c0 += __shfl_xor_sync(0xffffffffu, c0, 1);
            c0 += __shfl_xor_sync(0xffffffffu, c0, 2);
            c1 += __shfl_xor_sync(0xffffffffu, c1, 1);
            c1 += __shfl_xor_sync(0xffffffffu, c1, 2);

            if (t == 0) {
                l0 = c0;
                l1 = c1;
            } else {
                l0 = chg0 ? fmaf(l0, a0, c0) : (l0 + c0);
                l1 = chg1 ? fmaf(l1, a1, c1) : (l1 + c1);
                if (chg0) {
#pragma unroll
                    for (int i = 0; i < 16; ++i) { o[i][0] *= a0; o[i][1] *= a0; }
                }
                if (chg1) {
#pragma unroll
                    for (int i = 0; i < 16; ++i) { o[i][2] *= a1; o[i][3] *= a1; }
                }
            }
            m0 = n0;
            m1 = n1;
        } else {
            const int kb = t * BN + 2 * tq;
            float tm0 = -INFINITY, tm1 = -INFINITY;
#pragma unroll
            for (int n = 0; n < 8; ++n) {
                const int c = kb + 8 * n;
                if (c >= limit) sc[n][0] = -INFINITY, sc[n][2] = -INFINITY;
                if (c + 1 >= limit) sc[n][1] = -INFINITY, sc[n][3] = -INFINITY;
                tm0 = fmaxf(tm0, fmaxf(sc[n][0], sc[n][1]));
                tm1 = fmaxf(tm1, fmaxf(sc[n][2], sc[n][3]));
            }
            tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 1));
            tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 2));
            tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 1));
            tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 2));

            const float n0 = fmaxf(m0, tm0);
            const float n1 = fmaxf(m1, tm1);
            const bool chg0 = (t > 0) && __any_sync(0xffffffffu, n0 > m0);
            const bool chg1 = (t > 0) && __any_sync(0xffffffffu, n1 > m1);
            const float a0 = chg0 ? ex2_approx((m0 - n0) * scale_l2) : 1.0f;
            const float a1 = chg1 ? ex2_approx((m1 - n1) * scale_l2) : 1.0f;
            const float neg_n0_s8 = -n0 * scale_l2 + 8.0f;
            const float neg_n1_s8 = -n1 * scale_l2 + 8.0f;

            float c0 = 0.0f, c1 = 0.0f;
#pragma unroll
            for (int n = 0; n < 8; ++n) {
                const int c = kb + 8 * n;
                sc[n][0] = (c < limit) ? ex2_approx(fmaf(sc[n][0], scale_l2, neg_n0_s8)) : 0.0f;
                sc[n][1] = (c + 1 < limit) ? ex2_approx(fmaf(sc[n][1], scale_l2, neg_n0_s8)) : 0.0f;
                sc[n][2] = (c < limit) ? ex2_approx(fmaf(sc[n][2], scale_l2, neg_n1_s8)) : 0.0f;
                sc[n][3] = (c + 1 < limit) ? ex2_approx(fmaf(sc[n][3], scale_l2, neg_n1_s8)) : 0.0f;
                c0 += sc[n][0] + sc[n][1];
                c1 += sc[n][2] + sc[n][3];
            }
            c0 += __shfl_xor_sync(0xffffffffu, c0, 1);
            c0 += __shfl_xor_sync(0xffffffffu, c0, 2);
            c1 += __shfl_xor_sync(0xffffffffu, c1, 1);
            c1 += __shfl_xor_sync(0xffffffffu, c1, 2);

            if (t == 0) {
                l0 = c0;
                l1 = c1;
            } else {
                l0 = chg0 ? fmaf(l0, a0, c0) : (l0 + c0);
                l1 = chg1 ? fmaf(l1, a1, c1) : (l1 + c1);
                if (chg0) {
#pragma unroll
                    for (int i = 0; i < 16; ++i) { o[i][0] *= a0; o[i][1] *= a0; }
                }
                if (chg1) {
#pragma unroll
                    for (int i = 0; i < 16; ++i) { o[i][2] *= a1; o[i][3] *= a1; }
                }
            }
            m0 = n0;
            m1 = n1;
        }

#pragma unroll
        for (int kg = 0; kg < 2; ++kg) {
            const int b = 4 * kg;
            pa[kg][0] = pack_e4m3x4(sc[b + 0][0], sc[b + 0][1], sc[b + 1][0], sc[b + 1][1]);
            pa[kg][1] = pack_e4m3x4(sc[b + 0][2], sc[b + 0][3], sc[b + 1][2], sc[b + 1][3]);
            pa[kg][2] = pack_e4m3x4(sc[b + 2][0], sc[b + 2][1], sc[b + 3][0], sc[b + 3][1]);
            pa[kg][3] = pack_e4m3x4(sc[b + 2][2], sc[b + 2][3], sc[b + 3][2], sc[b + 3][3]);
        }

        if (t + 1 < tiles) stage_packed(sfree, k_fp8, k_sc, t + 1);
        commit();

        cp_wait<1>();
        __syncthreads();
        const uint4* vd = slot_data(sv);
        const uint8_t* vs = slot_sc(sv);

#pragma unroll
        for (int kg = 0; kg < 2; ++kg) {
#pragma unroll
            for (int i = 0; i < 16; i += 2) {
                const int d_lo = 8 * i;
                const int half_d = d_lo >> 6;
                const int r_base = d_lo & 63;
                uint32_t b[4];
                ldmatrix4(b, vd + sw8(r_base + 8 * (mt / 2) + lane % 8, half_d * 4 + kg * 2 + mt % 2));
                const uint32_t sb0 = vs[kg * 128 + d_lo + g];
                const uint32_t sb1 = vs[kg * 128 + d_lo + 8 + g];
                const uint32_t b_lo[2] = {b[0], b[1]};
                const uint32_t b_hi[2] = {b[2], b[3]};
                mma_mx_e4m3(o[i], pa[kg], b_lo, 119u, sb0);
                mma_mx_e4m3(o[i + 1], pa[kg], b_hi, 119u, sb1);
            }
        }

        if (t + 1 < tiles) stage_packed(sk, v_fp8, v_sc, t + 1);
        commit();
    }

    cp_wait<0>();
    const float inv0 = (l0 > 0.0f) ? (256.0f * __frcp_rn(l0)) : 0.0f;
    const float inv1 = (l1 > 0.0f) ? (256.0f * __frcp_rn(l1)) : 0.0f;
    float rmax = 0.0f;
#pragma unroll
    for (int i = 0; i < C16; ++i) {
        const int d = 8 * i + 2 * tq;
        if (r0 < W) {
            const float x0 = o[i][0] * inv0;
            const float x1 = o[i][1] * inv0;
            const __nv_bfloat162 pv = __floats2bfloat162_rn(x0, x1);
            *reinterpret_cast<uint32_t*>(out + ((int64_t)r0 * H + hd) * D + d) = *reinterpret_cast<const uint32_t*>(&pv);
            if (amax_u32) {
                const float2 pf = __bfloat1622float2(pv);
                rmax = fmaxf(rmax, fmaxf(fabsf(pf.x), fabsf(pf.y)));
            }
        }
        if (r1 < W) {
            const float x2 = o[i][2] * inv1;
            const float x3 = o[i][3] * inv1;
            const __nv_bfloat162 pv = __floats2bfloat162_rn(x2, x3);
            *reinterpret_cast<uint32_t*>(out + ((int64_t)r1 * H + hd) * D + d) = *reinterpret_cast<const uint32_t*>(&pv);
            if (amax_u32) {
                const float2 pf = __bfloat1622float2(pv);
                rmax = fmaxf(rmax, fmaxf(fabsf(pf.x), fabsf(pf.y)));
            }
        }
    }

    if (amax_u32) {
        __shared__ float smax[WARPS];
        rmax = warp_max(rmax);
        if (lane == 0) smax[warp] = rmax;
        __syncthreads();
        if (threadIdx.x < WARPS) {
            float m = smax[threadIdx.x];
            m = fmaxf(m, __shfl_xor_sync(0xffu, m, 4));
            m = fmaxf(m, __shfl_xor_sync(0xffu, m, 2));
            m = fmaxf(m, __shfl_xor_sync(0xffu, m, 1));
            if (threadIdx.x == 0 && m > 0.0f) atomicMax(amax_u32, __float_as_uint(m));
        }
    }
}
