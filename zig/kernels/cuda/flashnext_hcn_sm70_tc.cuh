// Volta (sm_70) opt-in FP16 Tensor Core (mma.m8n8k4) paths for flashnext_hcn.cuh (TF_CUDA_VOLTA_FP16=1).
#pragma once

#include "common/volta_tc_mma.cuh"

namespace hcn {

template <int MT, int STAGES, bool RZ>
__device__ __forceinline__ void down_body_vtc(const __nv_bfloat16* __restrict__ H, const float* __restrict__ PSS,
                                              const float* __restrict__ SCALE, const uint2* __restrict__ W,
                                              float* __restrict__ PART, int M, int N, int K, int SK, int D, int NC,
                                              int SS, float eps) {
    using namespace tf_volta_tc;
    using S = DnShape<MT, STAGES>;
    constexpr int BM = S::BM;
    constexpr int XSTRIDE = 72;
    constexpr int X_BYTES = BM * XSTRIDE * 2;
    constexpr int STAGE_TC = ((X_BYTES + BM * 4 + 127) / 128) * 128;
    static_assert(2 * STAGE_TC <= STAGES * S::STAGE, "Volta TC hcn down double-buffered X fits in S::STAGE");
    (void)SK;
    extern __shared__ __align__(128) unsigned char buf[];
    float* rinv_s = reinterpret_cast<float*>(buf + STAGES * S::STAGE);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int KG = K / 64;
    const int ct = blockIdx.x & 1, m0 = (blockIdx.x >> 1) * BM;
    const int q = (lane >> 2) & 3, qm = q >> 1, qk = q & 1;
    const int idx = (lane & 3) + (lane >= 16 ? 4 : 0);
    const int row0_in_8 = (lane & 1) + (lane >= 16 ? 4 : 0);

    for (int i = tid; i < BM * SS; i += DN_THREADS)
        rinv_s[(i / SS) * DN_SS + i % SS] = rinv_of(PSS, min(m0 + i / SS, M - 1), i % SS, NC, SS, D, eps);
    __syncthreads();

    const uint2* wp_tc[3];
    bool valid[3];
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int n8 = ct * DN_SPLIT + warp * 3 + j;
        valid[j] = n8 * 8 < N && (ct == 1 || n8 < DN_SPLIT);
        wp_tc[j] = W + static_cast<size_t>(n8 >> 3) * KG * 1024 + (n8 & 7) * 128 + 4 * idx + qk * 2;
    }

    auto x_buf = [&](int st) { return reinterpret_cast<__half*>(buf + st * STAGE_TC); };
    auto s_buf = [&](int st) { return reinterpret_cast<float*>(buf + st * STAGE_TC + X_BYTES); };
    auto load_x = [&](int st, int it) {
        __half* xs = x_buf(st);
        float* rs = s_buf(st);
        const int rg = tid >> 3, rc = tid & 7, s_id = (it * 64) / D;
        const float4 sa = __ldg(reinterpret_cast<const float4*>(SCALE + it * 64 + rc * 8));
        const float4 sb = __ldg(reinterpret_cast<const float4*>(SCALE + it * 64 + rc * 8 + 4));
        const float sv8[8] = {sa.x, sa.y, sa.z, sa.w, sb.x, sb.y, sb.z, sb.w};
        for (int r = rg; r < BM; r += 28) {
            const int grow = m0 + r;
            const uint4 raw = grow < M ? __ldg(reinterpret_cast<const uint4*>(H + static_cast<size_t>(grow) * K + it * 64 + rc * 8))
                                       : make_uint4(0u, 0u, 0u, 0u);
            const __nv_bfloat16* hv = reinterpret_cast<const __nv_bfloat16*>(&raw);
            const float rv = rinv_s[r * DN_SS + s_id];
            float fv[8];
            float amax = 0.0f;
            bool bad = false;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float v = rbf(__fmul_rn(__fmul_rn(bf(hv[e]), rv), sv8[e]));
                fv[e] = v;
                bad = bad || !isfinite(v);
                amax = fmaxf(amax, fabsf(v));
            }
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
            int bad_i = bad ? 1 : 0;
            bad_i |= __shfl_xor_sync(0xffffffffu, bad_i, 1);
            bad_i |= __shfl_xor_sync(0xffffffffu, bad_i, 2);
            bad_i |= __shfl_xor_sync(0xffffffffu, bad_i, 4);
            const int er = row_exp_safe(amax, bad_i != 0);
            const float inv_s = pow2f(-er);
            const __half2 h0 = __floats2half2_rn(fv[0] * inv_s, fv[1] * inv_s);
            const __half2 h1 = __floats2half2_rn(fv[2] * inv_s, fv[3] * inv_s);
            const __half2 h2 = __floats2half2_rn(fv[4] * inv_s, fv[5] * inv_s);
            const __half2 h3 = __floats2half2_rn(fv[6] * inv_s, fv[7] * inv_s);
            *reinterpret_cast<uint4*>(xs + r * XSTRIDE + rc * 8) = make_uint4(
                *reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1),
                *reinterpret_cast<const uint32_t*>(&h2), *reinterpret_cast<const uint32_t*>(&h3));
            if (rc == 0) rs[r] = pow2f(er);
        }
    };

    float acc[MT][3][8];
#pragma unroll
    for (int i = 0; i < MT; ++i)
#pragma unroll
        for (int j = 0; j < 3; ++j)
#pragma unroll
            for (int e = 0; e < 8; ++e) acc[i][j][e] = 0.0f;

    if (KG > 0) load_x(0, 0);
    __syncthreads();

    for (int it = 0; it < KG; ++it) {
        const int cur = it & 1;
        if (it + 1 < KG) load_x(cur ^ 1, it + 1);
        const __half* xs = x_buf(cur);
        const float* rs = s_buf(cur);
        float rsv[MT][2];
#pragma unroll
        for (int i = 0; i < MT; ++i) {
            const int r0 = i * 16 + qm * 8 + row0_in_8;
            rsv[i][0] = rs[r0];
            rsv[i][1] = rs[r0 + 2];
        }
#pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            const int kb = kt * 16 + qk * 4;
#pragma unroll
            for (int j = 0; j < 3; ++j) {
                if (!valid[j]) continue;
                const uint4 w01 = __ldg(reinterpret_cast<const uint4*>(wp_tc[j] + static_cast<size_t>(it) * 1024 + kt * 32));
                uint32_t wu = bf2_umax(w01.x, bf2_umax(w01.y, bf2_umax(w01.z, bf2_umax(w01.w, 0u))));
                wu = max(wu, __shfl_xor_sync(0xffffffffu, wu, 4));
                const bool need_ws = __ballot_sync(0xffffffffu, umax_needs_scale(wu)) != 0u;
                uint32_t b00, b01, b10, b11;
                float sv[4] = {1.0f, 1.0f, 1.0f, 1.0f};
                if (!need_ws) {
                    b00 = bf2_to_h2_id(w01.x); b01 = bf2_to_h2_id(w01.z);
                    b10 = bf2_to_h2_id(w01.y); b11 = bf2_to_h2_id(w01.w);
                } else {
                    const int we = row_exp_bf16_u(wu);
                    const float winv = pow2f(-we);
                    b00 = bf2_to_h2_mul(w01.x, winv); b01 = bf2_to_h2_mul(w01.z, winv);
                    b10 = bf2_to_h2_mul(w01.y, winv); b11 = bf2_to_h2_mul(w01.w, winv);
                    quadpair_s(pow2f(we), lane, sv);
                }
#pragma unroll
                for (int i = 0; i < MT; ++i) {
                    const __half* xr = xs + (i * 16 + qm * 8 + idx) * XSTRIDE + kb;
                    const uint2 a0 = *reinterpret_cast<const uint2*>(xr);
                    const uint2 a2 = *reinterpret_cast<const uint2*>(xr + 8);
                    float d[8] = {};
                    mma884(d, a0.x, a0.y, b00, b01);
                    mma884(d, a2.x, a2.y, b10, b11);
                    if (need_ws) {
#pragma unroll
                        for (int e = 0; e < 8; ++e) {
                            const int rb = (e >> 1) & 1;
                            const int ci = (e & 1) | ((e >> 1) & 2);
                            acc[i][j][e] = fmaf(d[e] * rsv[i][rb], sv[ci], acc[i][j][e]);
                        }
                    } else {
#pragma unroll
                        for (int e = 0; e < 8; ++e) acc[i][j][e] = fmaf(d[e], rsv[i][(e >> 1) & 1], acc[i][j][e]);
                    }
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int i = 0; i < MT; ++i)
#pragma unroll
        for (int j = 0; j < 3; ++j)
#pragma unroll
            for (int e = 0; e < 8; ++e) acc[i][j][e] += __shfl_xor_sync(0xffffffffu, acc[i][j][e], 4);
    if (qk != 0) return;

    const int pair_col = 2 * ((lane >> 1) & 1);
#pragma unroll
    for (int i = 0; i < MT; ++i)
#pragma unroll
        for (int j = 0; j < 3; ++j) {
            if (!valid[j]) continue;
            const int cbase = (ct * DN_SPLIT + warp * 3 + j) * 8 + pair_col;
            const int rbase = m0 + i * 16 + qm * 8 + row0_in_8;
#pragma unroll
            for (int ip = 0; ip < 8; ip += 2) {
                const int row = rbase + 2 * ((ip >> 1) & 1);
                const int col = cbase + 4 * (ip >> 2);
                if (row >= M) continue;
                float* dst = PART + static_cast<size_t>(row) * N + col;
                if (col + 1 < N) {
                    if ((N & 1) == 0) *reinterpret_cast<float2*>(dst) = make_float2(acc[i][j][ip], acc[i][j][ip + 1]);
                    else {
                        dst[0] = acc[i][j][ip];
                        dst[1] = acc[i][j][ip + 1];
                    }
                } else if (col < N) dst[0] = acc[i][j][ip];
            }
        }
}

template <int MT, int KG, bool RAW>
__device__ __forceinline__ void upmix_body_vtc(const __nv_bfloat16* __restrict__ ACT, const uint2* __restrict__ W,
                                               const __nv_bfloat16* __restrict__ H, const float* __restrict__ PSS,
                                               const float* __restrict__ SCALE, __nv_bfloat16* __restrict__ MIXED,
                                               float* __restrict__ XSM, int M, int D, int NC, float eps) {
    using namespace tf_volta_tc;
    using S = UpShape<MT, KG>;
    constexpr int BM = S::BM, K = S::K, SS = 4;
    extern __shared__ __align__(128) unsigned char buf[];
    __shared__ float rsc[BM][KG];
    unsigned char* As = buf;
    constexpr int ABYTES = S::A > S::PARTS ? S::A : S::PARTS;
    __nv_bfloat16* Hs = reinterpret_cast<__nv_bfloat16*>(buf + ABYTES);
    float* rinv_s = reinterpret_cast<float*>(buf + ABYTES + S::HS);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int dt = D / 32;
    const int m0 = (blockIdx.x / dt) * BM, d0 = (blockIdx.x % dt) * 32;
    const int sw = warp >> 1, q0 = (warp & 1) * 2;
    const int q = (lane >> 2) & 3, qm = q >> 1, qn = q & 1;
    const int idx = (lane & 3) + (lane >= 16 ? 4 : 0);
    const int row0_in_8 = (lane & 1) + (lane >= 16 ? 4 : 0);

    {
        const int rg = tid >> 3, rc = tid & 7;
        for (int u = rg; u < BM * KG; u += 32) {
            const int r = u / KG, g = u - r * KG, grow = m0 + r;
            const __nv_bfloat16* src = ACT + static_cast<size_t>(grow < M ? grow : 0) * K + g * 64;
            load_row64_fp16(src, grow < M, true, rc,
                            reinterpret_cast<uint4*>(As + r * (K * 2) + g * 128 + swz<8>(r, rc) * 16), &rsc[r][g]);
        }
    }
    for (int c = tid; c < BM * SS * 4; c += 256) {
        const int r = c / (SS * 4), s = (c >> 2) % SS, qc = c & 3, row = min(m0 + r, M - 1);
        *reinterpret_cast<uint4*>(reinterpret_cast<unsigned char*>(Hs) + ((r * SS + s) * 32 + qc * 8) * 2) =
            m0 + r < M ? __ldg(reinterpret_cast<const uint4*>(H + static_cast<size_t>(row) * (SS * D) + s * D + d0 + qc * 8))
                       : make_uint4(0u, 0u, 0u, 0u);
    }
    for (int i = tid; i < BM * SS; i += 256) rinv_s[i] = rinv_of(PSS, min(m0 + i / SS, M - 1), i % SS, NC, SS, D, eps);
    __syncthreads();

    const int c8 = sw * D + d0 + (q0 + qn) * 8;
    const uint2* wp_tc = W + static_cast<size_t>(c8 >> 6) * KG * 1024 + ((c8 >> 3) & 7) * 128 + 4 * idx;
    float acc[MT][8];
#pragma unroll
    for (int i = 0; i < MT; ++i)
#pragma unroll
        for (int e = 0; e < 8; ++e) acc[i][e] = 0.0f;

#pragma unroll
    for (int g = 0; g < KG; ++g) {
        float rsv[MT][2];
#pragma unroll
        for (int i = 0; i < MT; ++i) {
            const int r0 = i * 16 + qm * 8 + row0_in_8;
            rsv[i][0] = rsc[r0][g];
            rsv[i][1] = rsc[r0 + 2][g];
        }
#pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            const uint4 w01 = __ldg(reinterpret_cast<const uint4*>(wp_tc + g * 1024 + kt * 32));
            const uint4 w23 = __ldg(reinterpret_cast<const uint4*>(wp_tc + g * 1024 + kt * 32 + 2));
            uint32_t wu = bf2_umax(w01.x, bf2_umax(w01.y, bf2_umax(w01.z, bf2_umax(w01.w, 0u))));
            wu = bf2_umax(w23.x, bf2_umax(w23.y, bf2_umax(w23.z, bf2_umax(w23.w, wu))));
            const bool need_ws = __ballot_sync(0xffffffffu, umax_needs_scale(wu)) != 0u;
            uint32_t b00, b01, b10, b11, b20, b21, b30, b31;
            float sv[4] = {1.0f, 1.0f, 1.0f, 1.0f};
            if (!need_ws) {
                b00 = bf2_to_h2_id(w01.x); b01 = bf2_to_h2_id(w01.z);
                b10 = bf2_to_h2_id(w01.y); b11 = bf2_to_h2_id(w01.w);
                b20 = bf2_to_h2_id(w23.x); b21 = bf2_to_h2_id(w23.z);
                b30 = bf2_to_h2_id(w23.y); b31 = bf2_to_h2_id(w23.w);
            } else {
                const int we = row_exp_bf16_u(wu);
                const float winv = pow2f(-we);
                b00 = bf2_to_h2_mul(w01.x, winv); b01 = bf2_to_h2_mul(w01.z, winv);
                b10 = bf2_to_h2_mul(w01.y, winv); b11 = bf2_to_h2_mul(w01.w, winv);
                b20 = bf2_to_h2_mul(w23.x, winv); b21 = bf2_to_h2_mul(w23.z, winv);
                b30 = bf2_to_h2_mul(w23.y, winv); b31 = bf2_to_h2_mul(w23.w, winv);
                quadpair_s(pow2f(we), lane, sv);
            }
#pragma unroll
            for (int i = 0; i < MT; ++i) {
                const int r = i * 16 + qm * 8 + idx;
                const uint4 v0 = *reinterpret_cast<const uint4*>(As + r * (K * 2) + g * 128 + swz<8>(r, kt * 2) * 16);
                const uint4 v1 = *reinterpret_cast<const uint4*>(As + r * (K * 2) + g * 128 + swz<8>(r, kt * 2 + 1) * 16);
                float d0[8] = {}, d1[8] = {};
                mma884(d0, v0.x, v0.y, b00, b01);
                mma884(d0, v1.x, v1.y, b10, b11);
                mma884(d1, v0.z, v0.w, b20, b21);
                mma884(d1, v1.z, v1.w, b30, b31);
                if (need_ws) {
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        const int rb = (e >> 1) & 1;
                        const int ci = (e & 1) | ((e >> 1) & 2);
                        acc[i][e] = fmaf((d0[e] + d1[e]) * rsv[i][rb], sv[ci], acc[i][e]);
                    }
                } else {
#pragma unroll
                    for (int e = 0; e < 8; ++e) acc[i][e] = fmaf(d0[e] + d1[e], rsv[i][(e >> 1) & 1], acc[i][e]);
                }
            }
        }
    }
    __syncthreads();
    float* part = reinterpret_cast<float*>(As);
    float* mixed_s = part + BM * 4 * 32;
    const int d_base = (q0 + qn) * 8 + 2 * ((lane >> 1) & 1);
#pragma unroll
    for (int i = 0; i < MT; ++i) {
        const int rbase = i * 16 + qm * 8 + row0_in_8;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int rr = rbase + 2 * ((e >> 1) & 1);
            const int dd = d_base + (e & 1) + 4 * (e >> 2);
            const float nv = rbf(__fmul_rn(__fmul_rn(bf(Hs[(rr * SS + sw) * 32 + dd]), rinv_s[rr * SS + sw]), SCALE[sw * D + d0 + dd]));
            const float up = RAW ? acc[i][e] : rbf(acc[i][e]);
            part[(sw * BM + rr) * 32 + dd] = tf_glue::hc_mix_term(up, nv);
        }
    }
    __syncthreads();
    for (int e = tid; e < BM * 32; e += 256) {
        const int rr = e >> 5, dd = e & 31;
        float total = 0.0f;
#pragma unroll
        for (int s = 0; s < SS; ++s) total = __fadd_rn(total, part[(s * BM + rr) * 32 + dd]);
        const float m = rbf(__fdiv_rn(total, static_cast<float>(SS)));
        mixed_s[e] = m;
        if (m0 + rr < M) MIXED[static_cast<size_t>(m0 + rr) * D + d0 + dd] = __float2bfloat16_rn(m);
    }
    __syncthreads();
    if (tid < BM && m0 + tid < M) {
        float sum = 0.0f;
        for (int k = 0; k < 32; ++k) sum = __fadd_rn(sum, mixed_s[tid * 32 + k]);
        XSM[static_cast<size_t>(m0 + tid) * dt + d0 / 32] = sum;
    }
}

}  // namespace hcn
