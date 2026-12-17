#pragma once
// Fused Q/K RMSNorm (D=256) + split-half MRoPE -> BF16 Qout + packed MXFP8 K_fp8/K_sc & V_fp8/V_sc directly from QKV!
extern "C" __global__ void __launch_bounds__(256)
tf_id46_qk_mrope_pack_mxfp8_d256(const __nv_bfloat16* __restrict__ QKV,
                                 const __nv_bfloat16* __restrict__ NQ, const __nv_bfloat16* __restrict__ NK,
                                 const float* __restrict__ CS, const float* __restrict__ SN,
                                 __nv_bfloat16* __restrict__ Qout,
                                 uint4* __restrict__ k_fp8, uint8_t* __restrict__ k_sc,
                                 uint4* __restrict__ v_fp8, uint8_t* __restrict__ v_sc,
                                 int L, int H, int tiles, float eps) {
    using namespace tf_id46_fa2_fp8;
    constexpr int BF16_SLOT_U4 = BN * C32; // 2048 uint4 = 32 KiB
    extern __shared__ uint4 v_smem[];

    const int tile = blockIdx.x;
    const int hd = blockIdx.y;
    const int key0 = tile * BN;
    const int hidden = H * D;
    const size_t tile_idx = (size_t)hd * tiles + tile;

    // 1. Async stage V tile straight from QKV + 2*hidden into 32 KiB SMEM
    for (int i = threadIdx.x; i < BF16_SLOT_U4; i += 256) {
        const int r = i / C32;
        const int c = i % C32;
        const int key = key0 + r;
        const bool in = key < L;
        const int safe_key = in ? key : 0;
        cp16z(v_smem + sw32(r, c), QKV + ((int64_t)safe_key * 3 * hidden + 2 * hidden + hd * D) + c * 8, in);
    }
    commit();

    // 2. Overlap V copy with 8 warps processing Q/K RMSNorm + MRoPE across 64 rows -> BF16 Qout + MXFP8 k_fp8/k_sc
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int lane_g = lane & 3;
    const int kg = lane >> 2;
    const float sign = (lane < 16) ? -1.0f : 1.0f;
    const int j_base = (lane & 15) * 8;

    const uint4 nqr = *reinterpret_cast<const uint4*>(NQ + lane * 8);
    const uint4 nkr = *reinterpret_cast<const uint4*>(NK + lane * 8);
    const __nv_bfloat16* nqb = reinterpret_cast<const __nv_bfloat16*>(&nqr);
    const __nv_bfloat16* nkb = reinterpret_cast<const __nv_bfloat16*>(&nkr);
    float nqf[8], nkf[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        nqf[i] = __bfloat162float(nqb[i]);
        nkf[i] = __bfloat162float(nkb[i]);
    }

    uint4* k_dst = k_fp8 + tile_idx * SLOT_DATA_U4;
    uint8_t* ks_dst = k_sc + tile_idx * 512;

#pragma unroll 1
    for (int step = 0; step < 8; ++step) {
        const int kr = warp + step * 8;
        const int r = key0 + kr;
        if (r < L) {
            const size_t in_off = ((size_t)r * 3 * hidden + hd * D) + lane * 8;
            const uint4 qraw = *reinterpret_cast<const uint4*>(QKV + in_off);
            const uint4 kraw = *reinterpret_cast<const uint4*>(QKV + in_off + hidden);
            const __nv_bfloat16* qb = reinterpret_cast<const __nv_bfloat16*>(&qraw);
            const __nv_bfloat16* kb = reinterpret_cast<const __nv_bfloat16*>(&kraw);

            float q[8], k[8], qss = 0.0f, kss = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                q[i] = __bfloat162float(qb[i]);
                k[i] = __bfloat162float(kb[i]);
                qss += q[i] * q[i];
                kss += k[i] * k[i];
            }
            qss = warp_sum(qss);
            kss = warp_sum(kss);
            const float qinv = rsqrtf(qss / 256.0f + eps);
            const float kinv = rsqrtf(kss / 256.0f + eps);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                q[i] = bf(q[i] * qinv) * nqf[i];
                k[i] = bf(k[i] * kinv) * nkf[i];
            }

            const float* cs_row = CS + (size_t)r * 128 + j_base;
            const float* sn_row = SN + (size_t)r * 128 + j_base;
            uint4 qo_w;
            __nv_bfloat16* qob = reinterpret_cast<__nv_bfloat16*>(&qo_w);
            float ko[8];
            float kmx = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float qp = sign * __shfl_xor_sync(0xffffffffu, q[i], 16);
                const float kp = sign * __shfl_xor_sync(0xffffffffu, k[i], 16);
                const float c = cs_row[i];
                const float s = sn_row[i];
                qob[i] = __float2bfloat16_rn(q[i] * c + qp * s);
                ko[i] = bf(k[i] * c + kp * s);
                kmx = fmaxf(kmx, fabsf(ko[i]));
            }
            *reinterpret_cast<uint4*>(Qout + ((size_t)r * hidden + hd * D) + lane * 8) = qo_w;

            // Reduce 4 lanes (32 elements per MXFP8 K-block)
            kmx = fmaxf(kmx, __shfl_xor_sync(0xffffffffu, kmx, 1));
            kmx = fmaxf(kmx, __shfl_xor_sync(0xffffffffu, kmx, 2));
            const int ek = fp8_exp(kmx);
            const float invk = pow2_f32(-ek);
            const uint32_t p0 = pack_e4m3x4(ko[0] * invk, ko[1] * invk, ko[2] * invk, ko[3] * invk);
            const uint32_t p1 = pack_e4m3x4(ko[4] * invk, ko[5] * invk, ko[6] * invk, ko[7] * invk);
            *reinterpret_cast<uint2*>(reinterpret_cast<uint64_t*>(k_dst + sw16(kr, 2 * kg + (lane_g >> 1))) + (lane_g & 1)) =
                make_uint2(p0, p1);
            if (lane_g == 0) ks_dst[kr * 8 + kg] = (uint8_t)(ek + 127);
        } else {
            *reinterpret_cast<uint2*>(reinterpret_cast<uint64_t*>(k_dst + sw16(kr, 2 * kg + (lane_g >> 1))) + (lane_g & 1)) =
                make_uint2(0u, 0u);
            if (lane_g == 0) ks_dst[kr * 8 + kg] = 127u;
        }
    }

    cp_wait<0>();
    __syncthreads();

    // 3. Quantize + transpose + permute V across two kg=0..1 halves of 32 keys each
    uint4* v_dst = v_fp8 + tile_idx * SLOT_DATA_U4;
    uint8_t* vs_dst = v_sc + tile_idx * 512;
    const int d = threadIdx.x;
    const int d8 = d >> 3;
    const int dr = d & 7;
    uint4 u_kg[2][2];
    int ev_kg[2];
#pragma unroll
    for (int kv = 0; kv < 2; ++kv) {
        float vf[32], vmx = 0.0f;
#pragma unroll
        for (int r = 0; r < 32; ++r) {
            const __nv_bfloat16* vp = reinterpret_cast<const __nv_bfloat16*>(v_smem + sw32(32 * kv + r, d8));
            const float fv = __bfloat162float(vp[dr]);
            vf[r] = fv;
            vmx = fmaxf(vmx, fabsf(fv));
        }
        const int ev = fp8_exp(vmx);
        const float invv = pow2_f32(-ev);
        ev_kg[kv] = ev;
        uint32_t* w0 = reinterpret_cast<uint32_t*>(&u_kg[kv][0]);
        uint32_t* w1 = reinterpret_cast<uint32_t*>(&u_kg[kv][1]);
        w0[0] = pack_e4m3x4(vf[0] * invv, vf[1] * invv, vf[8] * invv, vf[9] * invv);
        w0[1] = pack_e4m3x4(vf[2] * invv, vf[3] * invv, vf[10] * invv, vf[11] * invv);
        w0[2] = pack_e4m3x4(vf[4] * invv, vf[5] * invv, vf[12] * invv, vf[13] * invv);
        w0[3] = pack_e4m3x4(vf[6] * invv, vf[7] * invv, vf[14] * invv, vf[15] * invv);
        w1[0] = pack_e4m3x4(vf[16] * invv, vf[17] * invv, vf[24] * invv, vf[25] * invv);
        w1[1] = pack_e4m3x4(vf[18] * invv, vf[19] * invv, vf[26] * invv, vf[27] * invv);
        w1[2] = pack_e4m3x4(vf[20] * invv, vf[21] * invv, vf[28] * invv, vf[29] * invv);
        w1[3] = pack_e4m3x4(vf[22] * invv, vf[23] * invv, vf[30] * invv, vf[31] * invv);
    }

    __syncthreads();
    const int r_v = d & 63;
    const int q_d = d >> 6;
    v_smem[sw16(r_v, q_d * 4 + 0)] = u_kg[0][0];
    v_smem[sw16(r_v, q_d * 4 + 1)] = u_kg[0][1];
    v_smem[sw16(r_v, q_d * 4 + 2)] = u_kg[1][0];
    v_smem[sw16(r_v, q_d * 4 + 3)] = u_kg[1][1];
    vs_dst[0 * 256 + d] = (uint8_t)(ev_kg[0] + 127);
    vs_dst[1 * 256 + d] = (uint8_t)(ev_kg[1] + 127);
    __syncthreads();
    for (int j = 0; j < 4; ++j) {
        v_dst[threadIdx.x + j * 256] = v_smem[threadIdx.x + j * 256];
    }
}

// Fused D=256 MXFP8 FlashAttention-2 + Direct-to-NVFP4 epilogue for o_proj
extern "C" __global__ void __launch_bounds__(256, 1)
tf_id46_fa2_mxfp8_prepacked_d256_w8_nvfp4(
    const __nv_bfloat16* __restrict__ q, const uint4* __restrict__ k_fp8,
    const uint8_t* __restrict__ k_sc, const uint4* __restrict__ v_fp8,
    const uint8_t* __restrict__ v_sc,
    const uint32_t* __restrict__ prev_amax_u32, const float* __restrict__ w_t_scale,
    uint8_t* __restrict__ fp4_q, uint8_t* __restrict__ fp4_s, float* __restrict__ alpha_out,
    uint32_t* __restrict__ next_amax_u32, int L, int H, int tiles, float scale) {
    using namespace tf_id46_fa2_fp8;
    constexpr int WARPS = 8;

    extern __shared__ uint4 smem[];
    auto slot_data = [&](int s) -> uint4* { return smem + s * SLOT_STRIDE_U4; };
    auto slot_sc = [&](int s) -> const uint8_t* {
        return reinterpret_cast<const uint8_t*>(smem + s * SLOT_STRIDE_U4 + SLOT_DATA_U4);
    };

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int tq = lane & 3;
    const int mt = lane >> 3;
    const int hd = blockIdx.y;
    const int row0 = blockIdx.x * 16 * WARPS;
    const int wrow = row0 + warp * 16;
    if (row0 >= L) return;

    const float prev_amax = __uint_as_float(*prev_amax_u32);
    const float t_s = fmaxf((1.25f * prev_amax) / (448.0f * 6.0f), 1e-12f);
    if (blockIdx.x == 0 && hd == 0 && threadIdx.x == 0 && alpha_out && w_t_scale) {
        *alpha_out = t_s * (*w_t_scale);
    }

    const int full_tiles = L / BN;
    const float scale_l2 = scale * LOG2E;
    const size_t hd_base = (size_t)hd * tiles;

    auto stage_packed = [&](int s, const uint4* src_d, const uint8_t* src_s, int t_idx) {
        const size_t tidx = hd_base + t_idx;
        const uint4* sd = src_d + tidx * SLOT_DATA_U4;
        const uint4* ss = reinterpret_cast<const uint4*>(src_s + tidx * 512);
        uint4* dst = slot_data(s);
#pragma unroll
        for (int j = 0; j < 4; ++j) cp16(dst + threadIdx.x + j * 256, sd + threadIdx.x + j * 256);
        if (threadIdx.x < 32) cp16(dst + SLOT_DATA_U4 + threadIdx.x, ss + threadIdx.x);
    };

    stage_packed(0, k_fp8, k_sc, 0);
    commit();
    stage_packed(1, v_fp8, v_sc, 0);
    commit();

    uint32_t qa[8][4];
    uint32_t q_sa[8];
    const int r0 = wrow + g;
    const int r1 = r0 + 8;
    const __nv_bfloat16* q0_ptr = q + ((int64_t)min(r0, L - 1) * H + hd) * D;
    const __nv_bfloat16* q1_ptr = q + ((int64_t)min(r1, L - 1) * H + hd) * D;
#pragma unroll
    for (int k32 = 0; k32 < 8; ++k32) {
        float a0[8] = {0}, a1[8] = {0};
        float mx0 = 0.0f, mx1 = 0.0f;
        if (r0 < L) {
            const uint2 u_lo = *reinterpret_cast<const uint2*>(q0_ptr + k32 * 32 + tq * 4);
            const uint2 u_hi = *reinterpret_cast<const uint2*>(q0_ptr + k32 * 32 + 16 + tq * 4);
            const __nv_bfloat16* b_lo = reinterpret_cast<const __nv_bfloat16*>(&u_lo);
            const __nv_bfloat16* b_hi = reinterpret_cast<const __nv_bfloat16*>(&u_hi);
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                a0[c] = __bfloat162float(b_lo[c]);
                a0[c + 4] = __bfloat162float(b_hi[c]);
                mx0 = fmaxf(mx0, fmaxf(fabsf(a0[c]), fabsf(a0[c + 4])));
            }
        }
        if (r1 < L) {
            const uint2 u_lo = *reinterpret_cast<const uint2*>(q1_ptr + k32 * 32 + tq * 4);
            const uint2 u_hi = *reinterpret_cast<const uint2*>(q1_ptr + k32 * 32 + 16 + tq * 4);
            const __nv_bfloat16* b_lo = reinterpret_cast<const __nv_bfloat16*>(&u_lo);
            const __nv_bfloat16* b_hi = reinterpret_cast<const __nv_bfloat16*>(&u_hi);
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                a1[c] = __bfloat162float(b_lo[c]);
                a1[c + 4] = __bfloat162float(b_hi[c]);
                mx1 = fmaxf(mx1, fmaxf(fabsf(a1[c]), fabsf(a1[c + 4])));
            }
        }
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
        const int e0 = fp8_exp(mx0);
        const int e1 = fp8_exp(mx1);
        const float inv_s0 = pow2_f32(-e0);
        const float inv_s1 = pow2_f32(-e1);
        qa[k32][0] = pack_e4m3x4(a0[0] * inv_s0, a0[1] * inv_s0, a0[2] * inv_s0, a0[3] * inv_s0);
        qa[k32][1] = pack_e4m3x4(a1[0] * inv_s1, a1[1] * inv_s1, a1[2] * inv_s1, a1[3] * inv_s1);
        qa[k32][2] = pack_e4m3x4(a0[4] * inv_s0, a0[5] * inv_s0, a0[6] * inv_s0, a0[7] * inv_s0);
        qa[k32][3] = pack_e4m3x4(a1[4] * inv_s1, a1[5] * inv_s1, a1[6] * inv_s1, a1[7] * inv_s1);
        q_sa[k32] = ((tq & 1) == 0) ? (uint32_t)(e0 + 127) : (uint32_t)(e1 + 127);
    }

    float o[32][4];
#pragma unroll
    for (int i = 0; i < 32; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.0f;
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
        for (int k32 = 0; k32 < 8; ++k32) {
#pragma unroll
            for (int n = 0; n < 8; n += 2) {
                uint32_t b[4];
                ldmatrix4(b, kd + sw16(8 * (n + mt / 2) + lane % 8, 2 * k32 + mt % 2));
                const uint32_t sb0 = ks[(8 * n + g) * 8 + k32];
                const uint32_t sb1 = ks[(8 * (n + 1) + g) * 8 + k32];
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
                    for (int i = 0; i < 32; ++i) { o[i][0] *= a0; o[i][1] *= a0; }
                }
                if (chg1) {
#pragma unroll
                    for (int i = 0; i < 32; ++i) { o[i][2] *= a1; o[i][3] *= a1; }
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
                if (c >= L) sc[n][0] = -INFINITY, sc[n][2] = -INFINITY;
                if (c + 1 >= L) sc[n][1] = -INFINITY, sc[n][3] = -INFINITY;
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
                sc[n][0] = (c < L) ? ex2_approx(fmaf(sc[n][0], scale_l2, neg_n0_s8)) : 0.0f;
                sc[n][1] = (c + 1 < L) ? ex2_approx(fmaf(sc[n][1], scale_l2, neg_n0_s8)) : 0.0f;
                sc[n][2] = (c < L) ? ex2_approx(fmaf(sc[n][2], scale_l2, neg_n1_s8)) : 0.0f;
                sc[n][3] = (c + 1 < L) ? ex2_approx(fmaf(sc[n][3], scale_l2, neg_n1_s8)) : 0.0f;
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
                    for (int i = 0; i < 32; ++i) { o[i][0] *= a0; o[i][1] *= a0; }
                }
                if (chg1) {
#pragma unroll
                    for (int i = 0; i < 32; ++i) { o[i][2] *= a1; o[i][3] *= a1; }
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
            for (int i = 0; i < 32; i += 2) {
                const int d_lo = 8 * i;
                const int q_d = d_lo >> 6;
                const int r_base = d_lo & 63;
                uint32_t b[4];
                ldmatrix4(b, vd + sw16(r_base + 8 * (mt / 2) + lane % 8, q_d * 4 + kg * 2 + mt % 2));
                const uint32_t sb0 = vs[kg * 256 + d_lo + g];
                const uint32_t sb1 = vs[kg * 256 + d_lo + 8 + g];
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
    __syncthreads();

    // Epilogue: reuse SMEM (`50688 B` >= `18432 B`) for coalesced direct-to-NVFP4 writeout
    uint64_t* q_s64 = reinterpret_cast<uint64_t*>(smem);            // [128][16] = 16384 B
    uint8_t* s_s8 = reinterpret_cast<uint8_t*>(smem) + 16384;       // [128][16] = 2048 B
    float* smax_blk = reinterpret_cast<float*>(s_s8 + 2048);        // [8] = 32 B

    const float inv0 = (l0 > 0.0f) ? (256.0f * __frcp_rn(l0)) : 0.0f;
    const float inv1 = (l1 > 0.0f) ? (256.0f * __frcp_rn(l1)) : 0.0f;
    const int lbase = (threadIdx.x & 31) & ~3;
    float rmax = 0.0f;

    auto quant_pair = [&](int j, float v0, float v1, float v2, float v3, bool valid, int lr) {
        if (!valid) { v0 = 0.0f; v1 = 0.0f; v2 = 0.0f; v3 = 0.0f; }
        float bmax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
        bmax = fmaxf(bmax, __shfl_xor_sync(0xffffffffu, bmax, 1));
        bmax = fmaxf(bmax, __shfl_xor_sync(0xffffffffu, bmax, 2));
        if (valid) rmax = fmaxf(rmax, bmax);

        const float scaled_bs = fminf(fmaxf(bmax * __frcp_rn(6.0f * t_s), 0.015625f), 448.0f);
        const __nv_fp8_storage_t bs_fp8 = __nv_cvt_float_to_fp8(scaled_bs, __NV_SATFINITE, __NV_E4M3);
        const float bs_f32 = __half2float(__half(__nv_cvt_fp8_to_halfraw(bs_fp8, __NV_E4M3)));
        const float recip = __frcp_rn(t_s * bs_f32);

        const uint32_t blo = (uint32_t)pack_e2m1x2(v0 * recip, v1 * recip);
        const uint32_t bhi = (uint32_t)pack_e2m1x2(v2 * recip, v3 * recip);

        const uint32_t b0 = __shfl_sync(0xffffffffu, blo, lbase + 0);
        const uint32_t b1 = __shfl_sync(0xffffffffu, blo, lbase + 1);
        const uint32_t b2 = __shfl_sync(0xffffffffu, blo, lbase + 2);
        const uint32_t b3 = __shfl_sync(0xffffffffu, blo, lbase + 3);
        const uint32_t b4 = __shfl_sync(0xffffffffu, bhi, lbase + 0);
        const uint32_t b5 = __shfl_sync(0xffffffffu, bhi, lbase + 1);
        const uint32_t b6 = __shfl_sync(0xffffffffu, bhi, lbase + 2);
        const uint32_t b7 = __shfl_sync(0xffffffffu, bhi, lbase + 3);
        if (tq == 0) {
            const uint32_t lo32 = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
            const uint32_t hi32 = b4 | (b5 << 8) | (b6 << 16) | (b7 << 24);
            q_s64[lr * 16 + j] = valid ? ((uint64_t)lo32 | ((uint64_t)hi32 << 32)) : 0ull;
            s_s8[lr * 16 + j] = valid ? static_cast<uint8_t>(bs_fp8) : 0u;
        }
    };

#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const int i0 = 2 * j;
        const int i1 = i0 + 1;
        quant_pair(j, o[i0][0] * inv0, o[i0][1] * inv0, o[i1][0] * inv0, o[i1][1] * inv0, r0 < L, warp * 16 + g);
        quant_pair(j, o[i0][2] * inv1, o[i0][3] * inv1, o[i1][2] * inv1, o[i1][3] * inv1, r1 < L, warp * 16 + 8 + g);
    }

    rmax = warp_max(rmax);
    if (lane == 0) smax_blk[warp] = rmax;
    __syncthreads();
    if (threadIdx.x < 8) {
        float m = smax_blk[threadIdx.x];
        m = fmaxf(m, __shfl_xor_sync(0xffu, m, 4));
        m = fmaxf(m, __shfl_xor_sync(0xffu, m, 2));
        m = fmaxf(m, __shfl_xor_sync(0xffu, m, 1));
        if (threadIdx.x == 0 && m > 0.0f) atomicMax(next_amax_u32, __float_as_uint(m));
    }

    const int K_total = H * D;
    const int n_cb = K_total / 64;
    const uint4* q_s128 = reinterpret_cast<const uint4*>(q_s64);
#pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int idx = it * 256 + threadIdx.x;
        const int lr = idx >> 3;
        const int lc = idx & 7;
        const int gr = row0 + lr;
        *reinterpret_cast<uint4*>(fp4_q + (size_t)gr * (K_total / 2) + hd * 128 + lc * 16) = q_s128[idx];
    }

    const uint32_t* s_s32 = reinterpret_cast<const uint32_t*>(s_s8);
#pragma unroll
    for (int it = 0; it < 2; ++it) {
        const int idx = it * 256 + threadIdx.x;
        const int lr = idx >> 2;
        const int cb_off = idx & 3;
        const int cb = hd * 4 + cb_off;
        const int r_hi = lr >> 5;
        const int r_lo = lr & 31;
        const size_t s_base = ((size_t)blockIdx.x * n_cb + cb) * 512 + (size_t)r_lo * 16 + r_hi * 4;
        *reinterpret_cast<uint32_t*>(fp4_s + s_base) = s_s32[idx];
    }
}
