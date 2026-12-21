#pragma once
// SiOQ v0.9.8 HSQ4_GAUSS_G16 WMMA routed MoE HIP kernels.
extern "C" __global__ void __launch_bounds__(256, 1) tf_hip_sioq_hsq4_g16_moe_gu_silu_wmma(
    const int8_t* __restrict__ x_i8,
    const float* __restrict__ x_scale,
    const uint8_t* __restrict__ gu_codes,
    const uint8_t* __restrict__ gu_scales,
    const int32_t* __restrict__ items,
    const int32_t* __restrict__ members,
    float* __restrict__ act_out,
    uint32_t num_experts,
    uint32_t slots,
    uint32_t width,
    uint32_t dims) {
#if defined(__gfx942__)
    __builtin_trap();
    return;
#endif
    #pragma clang fp contract(off)
    using tf_hip_sioq_v098::d_hi6_lut64_f16_to_f32;
    using tf_hip_sioq_v098::i32x4;
    using tf_hip_sioq_v098::i32x8;

    const uint32_t it = blockIdx.y;
    const int32_t eid_i = items[static_cast<size_t>(it) * 3u];
    const int32_t first = items[static_cast<size_t>(it) * 3u + 1u];
    const int32_t nrows_i = items[static_cast<size_t>(it) * 3u + 2u];
    if (nrows_i <= 0) return;
    if (eid_i < 0 || static_cast<uint32_t>(eid_i) >= num_experts) {
        const uint32_t c0 = blockIdx.x * 64u;
        for (uint32_t i = threadIdx.x; i < 64u; i += 256u) {
            if (c0 + i < width) {
                for (int32_t r = 0; r < nrows_i; ++r) {
                    act_out[static_cast<size_t>(members[first + r]) * width + c0 + i] = 0.0f;
                }
            }
        }
        return;
    }

    constexpr int BM = 64, BN = 64, BK = 64, LDS_STRIDE = 80;
    const uint32_t bn = blockIdx.x * BN;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave_id = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t lane16 = lane & 15u;
    const uint32_t half_w = lane >> 4u;
    const uint32_t wave_m = (wave_id >> 1u) * 16u;
    const uint32_t wave_n = (wave_id & 1u) * 32u;

    __shared__ uint8_t sm_tab[256];
    __shared__ int8_t smA[2][BM][LDS_STRIDE];
    __shared__ int8_t smWg[2][BN][LDS_STRIDE];
    __shared__ int8_t smWu[2][BN][LDS_STRIDE];
    __shared__ int32_t sm_tok[BM];
    __shared__ int32_t sm_pair[BM];
    sm_tab[tid] = static_cast<uint8_t>(tf_hip_hsq4_g16::k_hsq4_g16_tab[tid]);

    const uint32_t eid = static_cast<uint32_t>(eid_i);
    const uint32_t rpe = width * 2u;
    const size_t total_rows = static_cast<size_t>(num_experts) * rpe;
    const size_t code_stride = static_cast<size_t>(dims >> 1u);
    const size_t sub_stride = static_cast<size_t>(dims >> 5u);
    const uint8_t* exp_codes = gu_codes + static_cast<size_t>(eid) * rpe * code_stride;
    const uint16_t* exp_super = reinterpret_cast<const uint16_t*>(gu_scales) + static_cast<size_t>(eid) * rpe;
    const uint8_t* exp_sub = gu_scales + total_rows * 2u + static_cast<size_t>(eid) * rpe * sub_stride;

    const uint32_t r64 = tid >> 2u;           // 0..63
    const uint32_t c16 = (tid & 3u) * 16u;    // 0,16,32,48
    const uint32_t w_is_up = tid >> 7u;       // 0 = gate, 1 = up
    const uint32_t w_row = (tid & 127u) >> 1u;// 0..63
    const uint32_t w_half = tid & 1u;         // 0..1 (32 weights each)
    const uint32_t n_stages = dims >> 6u;
    const bool valid_w = (bn + w_row < width);
    const uint32_t w_idx = (w_is_up ? width : 0u) + bn + w_row;

    auto store_w_slot = [&](uint32_t st, uint4 gpk, uint8_t gsb) {
        int8_t (*dst)[LDS_STRIDE] = w_is_up ? smWu[st] : smWg[st];
        if (valid_w) {
            const uint32_t b0 = static_cast<uint32_t>(gsb & 0x0Fu) << 4u;
            const uint32_t b1 = static_cast<uint32_t>(gsb >> 4u) << 4u;
            *reinterpret_cast<uint4*>(&dst[w_row][w_half * 32u]) = make_uint4(
                tf_hip_hsq4_g16::unpack4(sm_tab, b0, gpk.x & 0xFFFFu),
                tf_hip_hsq4_g16::unpack4(sm_tab, b0, gpk.x >> 16u),
                tf_hip_hsq4_g16::unpack4(sm_tab, b0, gpk.y & 0xFFFFu),
                tf_hip_hsq4_g16::unpack4(sm_tab, b0, gpk.y >> 16u));
            *reinterpret_cast<uint4*>(&dst[w_row][w_half * 32u + 16u]) = make_uint4(
                tf_hip_hsq4_g16::unpack4(sm_tab, b1, gpk.z & 0xFFFFu),
                tf_hip_hsq4_g16::unpack4(sm_tab, b1, gpk.z >> 16u),
                tf_hip_hsq4_g16::unpack4(sm_tab, b1, gpk.w & 0xFFFFu),
                tf_hip_hsq4_g16::unpack4(sm_tab, b1, gpk.w >> 16u));
        } else {
            *reinterpret_cast<uint4*>(&dst[w_row][w_half * 32u]) = make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(&dst[w_row][w_half * 32u + 16u]) = make_uint4(0, 0, 0, 0);
        }
    };

    for (int32_t m0 = 0; m0 < nrows_i; m0 += BM) {
        const uint32_t M = static_cast<uint32_t>(min(BM, nrows_i - m0));
        if (tid < BM) {
            if (tid < M) {
                const int32_t p = members[first + m0 + static_cast<int32_t>(tid)];
                sm_pair[tid] = p;
                sm_tok[tid] = static_cast<int32_t>(static_cast<uint32_t>(p) / slots);
            } else {
                sm_pair[tid] = -1;
                sm_tok[tid] = 0;
            }
        }
        __syncthreads();

        i32x8 gacc[2], uacc[2];
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            gacc[ni] = {0, 0, 0, 0, 0, 0, 0, 0};
            uacc[ni] = {0, 0, 0, 0, 0, 0, 0, 0};
        }

        *reinterpret_cast<uint4*>(&smA[0][r64][c16]) = (r64 < M) ? *reinterpret_cast<const uint4*>(x_i8 + static_cast<size_t>(sm_tok[r64]) * dims + c16) : make_uint4(0, 0, 0, 0);
        {
            uint4 gpk0 = valid_w ? *reinterpret_cast<const uint4*>(exp_codes + static_cast<size_t>(w_idx) * code_stride + w_half * 16u) : make_uint4(0, 0, 0, 0);
            uint8_t gsb0 = valid_w ? exp_sub[static_cast<size_t>(w_idx) * sub_stride + w_half] : 0u;
            store_w_slot(0u, gpk0, gsb0);
        }
        __syncthreads();

        for (uint32_t s = 0u; s < n_stages; ++s) {
            const uint32_t cur = s & 1u;
            const uint32_t nxt = cur ^ 1u;
            uint4 ga = make_uint4(0, 0, 0, 0), gpk = make_uint4(0, 0, 0, 0);
            uint8_t gsb = 0u;
            if (s + 1u < n_stages) {
                const uint32_t kn = (s + 1u) << 6u;
                if (r64 < M) ga = *reinterpret_cast<const uint4*>(x_i8 + static_cast<size_t>(sm_tok[r64]) * dims + kn + c16);
                if (valid_w) {
                    gpk = *reinterpret_cast<const uint4*>(exp_codes + static_cast<size_t>(w_idx) * code_stride + (kn >> 1u) + w_half * 16u);
                    gsb = exp_sub[static_cast<size_t>(w_idx) * sub_stride + (kn >> 5u) + w_half];
                }
            }
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const uint32_t k_sub = ks * 16u;
                const uint4 av = *reinterpret_cast<const uint4*>(&smA[cur][wave_m + lane16][k_sub]);
                const i32x4 af = {(int)av.x, (int)av.y, (int)av.z, (int)av.w};
#pragma unroll
                for (int ni = 0; ni < 2; ++ni) {
                    const uint4 gv = *reinterpret_cast<const uint4*>(&smWg[cur][wave_n + ni * 16u + lane16][k_sub]);
                    const uint4 uv = *reinterpret_cast<const uint4*>(&smWu[cur][wave_n + ni * 16u + lane16][k_sub]);
                    const i32x4 gf = {(int)gv.x, (int)gv.y, (int)gv.z, (int)gv.w};
                    const i32x4 uf = {(int)uv.x, (int)uv.y, (int)uv.z, (int)uv.w};
                    gacc[ni] = tf_hip_sioq_v098::d_wmma_iu8_w32(af, gf, gacc[ni]);
                    uacc[ni] = tf_hip_sioq_v098::d_wmma_iu8_w32(af, uf, uacc[ni]);
                }
            }
            if (s + 1u < n_stages) {
                *reinterpret_cast<uint4*>(&smA[nxt][r64][c16]) = ga;
                store_w_slot(nxt, gpk, gsb);
                __syncthreads();
            }
        }
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            const uint32_t col = bn + wave_n + ni * 16u + lane16;
            if (col >= width) continue;
            const float g_ws = d_hi6_lut64_f16_to_f32(exp_super[col]);
            const float u_ws = d_hi6_lut64_f16_to_f32(exp_super[width + col]);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t row = wave_m + static_cast<uint32_t>(2 * i) + half_w;
                if (row < M) {
                    const float xs = x_scale[sm_tok[row]];
                    const float g = (static_cast<float>(gacc[ni][i]) * xs) * g_ws;
                    const float u = (static_cast<float>(uacc[ni][i]) * xs) * u_ws;
                    act_out[static_cast<size_t>(sm_pair[row]) * width + col] = tf_hip_sioq_util::silu_f32(g) * u;
                }
            }
        }
        __syncthreads();
    }
}

// Fast WMMA iu8 Routed MoE Down for prefill (BM=64, BN=128)
extern "C" __global__ void __launch_bounds__(256, 1) tf_hip_sioq_hsq4_g16_moe_down_wmma(
    const int8_t* __restrict__ act_i8,
    const float* __restrict__ act_scale,
    const uint8_t* __restrict__ dn_codes,
    const uint8_t* __restrict__ dn_scales,
    const int32_t* __restrict__ items,
    const int32_t* __restrict__ members,
    float* __restrict__ y_out,
    uint32_t num_experts,
    uint32_t dims,
    uint32_t width) {
#if defined(__gfx942__)
    __builtin_trap();
    return;
#endif
    #pragma clang fp contract(off)
    using tf_hip_sioq_v098::d_hi6_lut64_f16_to_f32;
    using tf_hip_sioq_v098::i32x4;
    using tf_hip_sioq_v098::i32x8;

    const uint32_t it = blockIdx.y;
    const int32_t eid_i = items[static_cast<size_t>(it) * 3u];
    const int32_t first = items[static_cast<size_t>(it) * 3u + 1u];
    const int32_t nrows_i = items[static_cast<size_t>(it) * 3u + 2u];
    if (nrows_i <= 0) return;
    if (eid_i < 0 || static_cast<uint32_t>(eid_i) >= num_experts) {
        const uint32_t d0 = blockIdx.x * 128u;
        for (uint32_t i = threadIdx.x; i < 128u; i += 256u) {
            if (d0 + i < dims) {
                for (int32_t r = 0; r < nrows_i; ++r) {
                    y_out[static_cast<size_t>(members[first + r]) * dims + d0 + i] = 0.0f;
                }
            }
        }
        return;
    }

    constexpr int BM = 64, BN = 128, BK = 64, LDS_STRIDE = 80;
    const uint32_t bn = blockIdx.x * BN;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave_id = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t lane16 = lane & 15u;
    const uint32_t half_w = lane >> 4u;
    const uint32_t wave_m = (wave_id >> 1u) * 16u;
    const uint32_t wave_n = (wave_id & 1u) * 64u;

    __shared__ uint8_t sm_tab[256];
    __shared__ int8_t smA[2][BM][LDS_STRIDE];
    __shared__ int8_t smW[2][BN][LDS_STRIDE];
    __shared__ int32_t sm_pair[BM];
    sm_tab[tid] = static_cast<uint8_t>(tf_hip_hsq4_g16::k_hsq4_g16_tab[tid]);

    const uint32_t eid = static_cast<uint32_t>(eid_i);
    const size_t total_rows = static_cast<size_t>(num_experts) * dims;
    const size_t code_stride = static_cast<size_t>(width >> 1u);
    const size_t sub_stride = static_cast<size_t>(width >> 5u);
    const uint8_t* exp_codes = dn_codes + static_cast<size_t>(eid) * dims * code_stride;
    const uint16_t* exp_super = reinterpret_cast<const uint16_t*>(dn_scales) + static_cast<size_t>(eid) * dims;
    const uint8_t* exp_sub = dn_scales + total_rows * 2u + static_cast<size_t>(eid) * dims * sub_stride;

    const uint32_t r64 = tid >> 2u;          // 0..63
    const uint32_t c16 = (tid & 3u) * 16u;   // 0,16,32,48
    const uint32_t w_row = tid >> 1u;        // 0..127
    const uint32_t w_half = tid & 1u;        // 0..1
    const uint32_t n_stages = width >> 6u;
    const bool valid_w = (bn + w_row < dims);

    auto store_w = [&](uint32_t st, uint4 gpk, uint8_t gsb) {
        if (valid_w) {
            const uint32_t b0 = static_cast<uint32_t>(gsb & 0x0Fu) << 4u;
            const uint32_t b1 = static_cast<uint32_t>(gsb >> 4u) << 4u;
            *reinterpret_cast<uint4*>(&smW[st][w_row][w_half * 32u]) = make_uint4(
                tf_hip_hsq4_g16::unpack4(sm_tab, b0, gpk.x & 0xFFFFu),
                tf_hip_hsq4_g16::unpack4(sm_tab, b0, gpk.x >> 16u),
                tf_hip_hsq4_g16::unpack4(sm_tab, b0, gpk.y & 0xFFFFu),
                tf_hip_hsq4_g16::unpack4(sm_tab, b0, gpk.y >> 16u));
            *reinterpret_cast<uint4*>(&smW[st][w_row][w_half * 32u + 16u]) = make_uint4(
                tf_hip_hsq4_g16::unpack4(sm_tab, b1, gpk.z & 0xFFFFu),
                tf_hip_hsq4_g16::unpack4(sm_tab, b1, gpk.z >> 16u),
                tf_hip_hsq4_g16::unpack4(sm_tab, b1, gpk.w & 0xFFFFu),
                tf_hip_hsq4_g16::unpack4(sm_tab, b1, gpk.w >> 16u));
        } else {
            *reinterpret_cast<uint4*>(&smW[st][w_row][w_half * 32u]) = make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(&smW[st][w_row][w_half * 32u + 16u]) = make_uint4(0, 0, 0, 0);
        }
    };

    for (int32_t m0 = 0; m0 < nrows_i; m0 += BM) {
        const uint32_t M = static_cast<uint32_t>(min(BM, nrows_i - m0));
        if (tid < BM) sm_pair[tid] = (tid < M) ? members[first + m0 + static_cast<int32_t>(tid)] : 0;
        __syncthreads();

        i32x8 iacc[4];
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) iacc[ni] = {0, 0, 0, 0, 0, 0, 0, 0};

        *reinterpret_cast<uint4*>(&smA[0][r64][c16]) = (r64 < M) ? *reinterpret_cast<const uint4*>(act_i8 + static_cast<size_t>(sm_pair[r64]) * width + c16) : make_uint4(0, 0, 0, 0);
        {
            uint4 gpk0 = valid_w ? *reinterpret_cast<const uint4*>(exp_codes + static_cast<size_t>(bn + w_row) * code_stride + w_half * 16u) : make_uint4(0, 0, 0, 0);
            uint8_t gsb0 = valid_w ? exp_sub[static_cast<size_t>(bn + w_row) * sub_stride + w_half] : 0u;
            store_w(0u, gpk0, gsb0);
        }
        __syncthreads();

        for (uint32_t s = 0u; s < n_stages; ++s) {
            const uint32_t cur = s & 1u;
            const uint32_t nxt = cur ^ 1u;
            uint4 ga = make_uint4(0, 0, 0, 0), gpk = make_uint4(0, 0, 0, 0);
            uint8_t gsb = 0u;
            if (s + 1u < n_stages) {
                const uint32_t kn = (s + 1u) << 6u;
                if (r64 < M) ga = *reinterpret_cast<const uint4*>(act_i8 + static_cast<size_t>(sm_pair[r64]) * width + kn + c16);
                if (valid_w) {
                    gpk = *reinterpret_cast<const uint4*>(exp_codes + static_cast<size_t>(bn + w_row) * code_stride + (kn >> 1u) + w_half * 16u);
                    gsb = exp_sub[static_cast<size_t>(bn + w_row) * sub_stride + (kn >> 5u) + w_half];
                }
            }
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const uint32_t k_sub = ks * 16u;
                const uint4 av = *reinterpret_cast<const uint4*>(&smA[cur][wave_m + lane16][k_sub]);
                const i32x4 af = {(int)av.x, (int)av.y, (int)av.z, (int)av.w};
#pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    const uint4 bv = *reinterpret_cast<const uint4*>(&smW[cur][wave_n + ni * 16u + lane16][k_sub]);
                    const i32x4 bf = {(int)bv.x, (int)bv.y, (int)bv.z, (int)bv.w};
                    iacc[ni] = tf_hip_sioq_v098::d_wmma_iu8_w32(af, bf, iacc[ni]);
                }
            }
            if (s + 1u < n_stages) {
                *reinterpret_cast<uint4*>(&smA[nxt][r64][c16]) = ga;
                store_w(nxt, gpk, gsb);
                __syncthreads();
            }
        }

#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const uint32_t col = bn + wave_n + ni * 16u + lane16;
            if (col >= dims) continue;
            const float ws = d_hi6_lut64_f16_to_f32(exp_super[col]);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t row = wave_m + static_cast<uint32_t>(2 * i) + half_w;
                if (row < M) {
                    const int32_t p = sm_pair[row];
                    y_out[static_cast<size_t>(p) * dims + col] = (static_cast<float>(iacc[ni][i]) * act_scale[p]) * ws;
                }
            }
        }
        __syncthreads();
    }
}
