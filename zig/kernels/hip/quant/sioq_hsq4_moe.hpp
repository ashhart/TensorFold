#pragma once
// SiOQ v0.9.8 HSQ4_GAUSS_G16 prefill and scalar routed MoE HIP kernels.
extern "C" __global__ void __launch_bounds__(256, 1) tf_hip_sioq_hsq4_g16_prefill(
    const int8_t* __restrict__ act_i8,
    const float* __restrict__ act_scale,
    const uint8_t* __restrict__ w_codes,
    const uint8_t* __restrict__ hsq4_scales,
    float* __restrict__ out_C,
    uint32_t M, uint32_t N, uint32_t K) {
#if defined(__gfx942__)
    __builtin_trap();
    return;
#endif
    #pragma clang fp contract(off)
    using tf_hip_sioq_v098::d_hi6_lut64_f16_to_f32;
    using tf_hip_sioq_v098::i32x4;
    using tf_hip_sioq_v098::i32x8;
    constexpr int BM = 128, BN = 128, BK = 64, LDS_STRIDE = 80, GM = 8;
    const uint32_t grid_n = (N + BN - 1u) / BN;
    const uint32_t grid_m = (M + BM - 1u) / BM;
    const uint32_t pid = blockIdx.x;
    const uint32_t num_pid_in_group = GM * grid_n;
    const uint32_t group_id = pid / num_pid_in_group;
    const uint32_t first_pid_m = group_id * GM;
    const uint32_t group_size_m = min(static_cast<uint32_t>(GM), grid_m - first_pid_m);
    const uint32_t pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m);
    const uint32_t pid_n = (pid % num_pid_in_group) / group_size_m;
    const uint32_t bm = pid_m * BM;
    const uint32_t bn = pid_n * BN;

    const uint32_t tid = threadIdx.x;
    const uint32_t wave_id = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t lane16 = lane & 15u;
    const uint32_t half_w = lane >> 4u;
    const uint32_t wave_m = (wave_id >> 1u) * 32u;
    const uint32_t wave_n = (wave_id & 1u) * 64u;

    __shared__ uint8_t sm_tab[256];
    __shared__ int8_t smA[2][BM][LDS_STRIDE];
    __shared__ int8_t smW[2][BN][LDS_STRIDE];
    sm_tab[tid] = static_cast<uint8_t>(tf_hip_hsq4_g16::k_hsq4_g16_tab[tid]);

    i32x8 iacc[2][4];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
        for (int ni = 0; ni < 4; ++ni)
            iacc[mi][ni] = {0, 0, 0, 0, 0, 0, 0, 0};

    const uint16_t* super_f16 = reinterpret_cast<const uint16_t*>(hsq4_scales);
    const uint8_t* sub_u4 = hsq4_scales + static_cast<size_t>(N) * 2u;
    const uint32_t r64 = tid >> 2u;
    const uint32_t c16 = (tid & 3u) * 16u;
    const uint32_t w_row = tid >> 1u;
    const uint32_t w_half = tid & 1u;
    const uint32_t n_stages = K >> 6u;

    __syncthreads();
    auto store_w = [&](uint32_t st, uint4 gpk, uint8_t gsb) {
        if (bn + w_row < N) {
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

    *reinterpret_cast<uint4*>(&smA[0][r64][c16]) = (bm + r64 < M) ? *reinterpret_cast<const uint4*>(act_i8 + static_cast<size_t>(bm + r64) * K + c16) : make_uint4(0, 0, 0, 0);
    *reinterpret_cast<uint4*>(&smA[0][r64 + 64u][c16]) = (bm + r64 + 64u < M) ? *reinterpret_cast<const uint4*>(act_i8 + static_cast<size_t>(bm + r64 + 64u) * K + c16) : make_uint4(0, 0, 0, 0);
    {
        uint4 gpk0 = (bn + w_row < N) ? *reinterpret_cast<const uint4*>(w_codes + static_cast<size_t>(bn + w_row) * (K >> 1u) + w_half * 16u) : make_uint4(0, 0, 0, 0);
        uint8_t gsb0 = (bn + w_row < N) ? sub_u4[static_cast<size_t>(bn + w_row) * (K >> 5u) + w_half] : 0u;
        store_w(0u, gpk0, gsb0);
    }
    __syncthreads();

    for (uint32_t s = 0u; s < n_stages; ++s) {
        const uint32_t cur = s & 1u;
        const uint32_t nxt = cur ^ 1u;
        uint4 ga0 = make_uint4(0, 0, 0, 0), ga1 = make_uint4(0, 0, 0, 0), gpk = make_uint4(0, 0, 0, 0);
        uint8_t gsb = 0u;
        if (s + 1u < n_stages) {
            const uint32_t kn = (s + 1u) << 6u;
            if (bm + r64 < M) ga0 = *reinterpret_cast<const uint4*>(act_i8 + static_cast<size_t>(bm + r64) * K + kn + c16);
            if (bm + r64 + 64u < M) ga1 = *reinterpret_cast<const uint4*>(act_i8 + static_cast<size_t>(bm + r64 + 64u) * K + kn + c16);
            if (bn + w_row < N) {
                gpk = *reinterpret_cast<const uint4*>(w_codes + static_cast<size_t>(bn + w_row) * (K >> 1u) + (kn >> 1u) + w_half * 16u);
                gsb = sub_u4[static_cast<size_t>(bn + w_row) * (K >> 5u) + (kn >> 5u) + w_half];
            }
        }
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const uint32_t k_sub = ks * 16u;
            i32x4 a_frag[2], b_frag[4];
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const uint4 v = *reinterpret_cast<const uint4*>(&smA[cur][wave_m + mi * 16u + lane16][k_sub]);
                a_frag[mi] = {(int)v.x, (int)v.y, (int)v.z, (int)v.w};
            }
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const uint4 v = *reinterpret_cast<const uint4*>(&smW[cur][wave_n + ni * 16u + lane16][k_sub]);
                b_frag[ni] = {(int)v.x, (int)v.y, (int)v.z, (int)v.w};
            }
#pragma unroll
            for (int mi = 0; mi < 2; ++mi)
#pragma unroll
                for (int ni = 0; ni < 4; ++ni)
                    iacc[mi][ni] = tf_hip_sioq_v098::d_wmma_iu8_w32(a_frag[mi], b_frag[ni], iacc[mi][ni]);
        }
        if (s + 1u < n_stages) {
            *reinterpret_cast<uint4*>(&smA[nxt][r64][c16]) = ga0;
            *reinterpret_cast<uint4*>(&smA[nxt][r64 + 64u][c16]) = ga1;
            store_w(nxt, gpk, gsb);
            __syncthreads();
        }
    }

#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        const uint32_t col = bn + wave_n + ni * 16u + lane16;
        if (col >= N) continue;
        const float w_sc = d_hi6_lut64_f16_to_f32(super_f16[col]);
#pragma unroll
        for (int mi = 0; mi < 2; ++mi)
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t row = bm + wave_m + mi * 16u + static_cast<uint32_t>(2 * i) + half_w;
                if (row < M) {
                    out_C[static_cast<size_t>(row) * N + col] = (static_cast<float>(iacc[mi][ni][i]) * act_scale[row]) * w_sc;
                }
            }
    }
}

// Routed MoE Gate+Up+SwiGLU (decode: 4 pairs/block, up to 8 tokens/item, fused silu(g)*u)
extern "C" __global__ void __launch_bounds__(128) tf_hip_sioq_hsq4_g16_moe_gu_silu(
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
    const uint32_t it = blockIdx.y;
    const int32_t eid_i = items[static_cast<size_t>(it) * 3u];
    const int32_t first = items[static_cast<size_t>(it) * 3u + 1u];
    const int32_t nrows_i = items[static_cast<size_t>(it) * 3u + 2u];
    if (nrows_i <= 0) return;
    if (eid_i < 0 || static_cast<uint32_t>(eid_i) >= num_experts) {
        const uint32_t wave = threadIdx.x >> 5u;
        const uint32_t lane = threadIdx.x & 31u;
        const uint32_t c = blockIdx.x * 4u + wave;
        if (lane == 0u && c < width) {
            for (int32_t r = 0; r < nrows_i; ++r) {
                act_out[static_cast<size_t>(members[first + r]) * width + c] = 0.0f;
            }
        }
        return;
    }

    __shared__ uint8_t sm_tab[256];
    const uint32_t tid = threadIdx.x;
    for (uint32_t i = tid; i < 256u; i += 128u) {
        sm_tab[i] = static_cast<uint8_t>(tf_hip_hsq4_g16::k_hsq4_g16_tab[i]);
    }
    __syncthreads();

    const uint32_t wave = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t c = blockIdx.x * 4u + wave;
    if (c >= width) return;

    const uint32_t eid = static_cast<uint32_t>(eid_i);
    const uint32_t rpe = width * 2u;
    const size_t total_rows = static_cast<size_t>(num_experts) * rpe;
    const size_t code_stride = static_cast<size_t>(dims >> 1u);
    const size_t sub_stride = static_cast<size_t>(dims >> 5u);

    const uint8_t* exp_codes = gu_codes + static_cast<size_t>(eid) * rpe * code_stride;
    const uint16_t* exp_super = reinterpret_cast<const uint16_t*>(gu_scales) + static_cast<size_t>(eid) * rpe;
    const uint8_t* exp_sub = gu_scales + total_rows * 2u + static_cast<size_t>(eid) * rpe * sub_stride;

    const uint8_t* g_codes = exp_codes + static_cast<size_t>(c) * code_stride;
    const uint8_t* u_codes = exp_codes + static_cast<size_t>(width + c) * code_stride;
    const uint8_t* g_subs = exp_sub + static_cast<size_t>(c) * sub_stride;
    const uint8_t* u_subs = exp_sub + static_cast<size_t>(width + c) * sub_stride;
    const float g_ws = tf_hip_sioq_v098::d_hi6_lut64_f16_to_f32(exp_super[c]);
    const float u_ws = tf_hip_sioq_v098::d_hi6_lut64_f16_to_f32(exp_super[width + c]);

    for (int32_t r0 = 0; r0 < nrows_i; r0 += 8) {
        const int32_t batch = min(8, nrows_i - r0);
        int32_t gacc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        int32_t uacc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        uint32_t toks[8];
        int32_t pairs[8];
        for (int m = 0; m < batch; ++m) {
            const int32_t p = members[first + r0 + m];
            pairs[m] = p;
            toks[m] = static_cast<uint32_t>(p) / slots;
        }
        const uint32_t q_off = lane << 4u;
        for (uint32_t k0 = 0u; k0 < dims; k0 += 512u) {
            const uint32_t k_idx = k0 + q_off;
            if (k_idx < dims) {
                const uint2 gc8 = *reinterpret_cast<const uint2*>(g_codes + (k_idx >> 1u));
                const uint8_t gsb = g_subs[k_idx >> 5u];
                const uint32_t gb16 = static_cast<uint32_t>(((k_idx >> 4u) & 1u) ? (gsb >> 4u) : (gsb & 0x0Fu)) << 4u;
                const uint32_t gw0 = tf_hip_hsq4_g16::unpack4(sm_tab, gb16, gc8.x & 0xFFFFu);
                const uint32_t gw1 = tf_hip_hsq4_g16::unpack4(sm_tab, gb16, gc8.x >> 16u);
                const uint32_t gw2 = tf_hip_hsq4_g16::unpack4(sm_tab, gb16, gc8.y & 0xFFFFu);
                const uint32_t gw3 = tf_hip_hsq4_g16::unpack4(sm_tab, gb16, gc8.y >> 16u);

                const uint2 uc8 = *reinterpret_cast<const uint2*>(u_codes + (k_idx >> 1u));
                const uint8_t usb = u_subs[k_idx >> 5u];
                const uint32_t ub16 = static_cast<uint32_t>(((k_idx >> 4u) & 1u) ? (usb >> 4u) : (usb & 0x0Fu)) << 4u;
                const uint32_t uw0 = tf_hip_hsq4_g16::unpack4(sm_tab, ub16, uc8.x & 0xFFFFu);
                const uint32_t uw1 = tf_hip_hsq4_g16::unpack4(sm_tab, ub16, uc8.x >> 16u);
                const uint32_t uw2 = tf_hip_hsq4_g16::unpack4(sm_tab, ub16, uc8.y & 0xFFFFu);
                const uint32_t uw3 = tf_hip_hsq4_g16::unpack4(sm_tab, ub16, uc8.y >> 16u);

                for (int m = 0; m < batch; ++m) {
                    const uint4 a16 = *reinterpret_cast<const uint4*>(x_i8 + static_cast<size_t>(toks[m]) * dims + k_idx);
                    gacc[m] = tf_hip_sioq_v098::d_sdot4(a16.x, gw0, gacc[m]);
                    gacc[m] = tf_hip_sioq_v098::d_sdot4(a16.y, gw1, gacc[m]);
                    gacc[m] = tf_hip_sioq_v098::d_sdot4(a16.z, gw2, gacc[m]);
                    gacc[m] = tf_hip_sioq_v098::d_sdot4(a16.w, gw3, gacc[m]);
                    uacc[m] = tf_hip_sioq_v098::d_sdot4(a16.x, uw0, uacc[m]);
                    uacc[m] = tf_hip_sioq_v098::d_sdot4(a16.y, uw1, uacc[m]);
                    uacc[m] = tf_hip_sioq_v098::d_sdot4(a16.z, uw2, uacc[m]);
                    uacc[m] = tf_hip_sioq_v098::d_sdot4(a16.w, uw3, uacc[m]);
                }
            }
        }
        for (int m = 0; m < batch; ++m) {
            int32_t sg = gacc[m], su = uacc[m];
            sg += __shfl_xor(sg, 16, 32); sg += __shfl_xor(sg, 8, 32);
            sg += __shfl_xor(sg, 4, 32);  sg += __shfl_xor(sg, 2, 32);
            sg += __shfl_xor(sg, 1, 32);
            su += __shfl_xor(su, 16, 32); su += __shfl_xor(su, 8, 32);
            su += __shfl_xor(su, 4, 32);  su += __shfl_xor(su, 2, 32);
            su += __shfl_xor(su, 1, 32);
            if (lane == 0u) {
                const float xs = x_scale[toks[m]];
                const float g = (static_cast<float>(sg) * xs) * g_ws;
                const float u = (static_cast<float>(su) * xs) * u_ws;
                act_out[static_cast<size_t>(pairs[m]) * width + c] = tf_hip_sioq_util::silu_f32(g) * u;
            }
        }
    }
}

// Routed MoE Down (decode: 4 out rows/block, up to 8 tokens/item batch)
extern "C" __global__ void __launch_bounds__(128) tf_hip_sioq_hsq4_g16_moe_down(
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
    const uint32_t it = blockIdx.y;
    const int32_t eid_i = items[static_cast<size_t>(it) * 3u];
    const int32_t first = items[static_cast<size_t>(it) * 3u + 1u];
    const int32_t nrows_i = items[static_cast<size_t>(it) * 3u + 2u];
    if (nrows_i <= 0) return;
    if (eid_i < 0 || static_cast<uint32_t>(eid_i) >= num_experts) {
        const uint32_t wave = threadIdx.x >> 5u;
        const uint32_t lane = threadIdx.x & 31u;
        const uint32_t d = blockIdx.x * 4u + wave;
        if (lane == 0u && d < dims) {
            for (int32_t r = 0; r < nrows_i; ++r) {
                y_out[static_cast<size_t>(members[first + r]) * dims + d] = 0.0f;
            }
        }
        return;
    }

    __shared__ uint8_t sm_tab[256];
    const uint32_t tid = threadIdx.x;
    for (uint32_t i = tid; i < 256u; i += 128u) {
        sm_tab[i] = static_cast<uint8_t>(tf_hip_hsq4_g16::k_hsq4_g16_tab[i]);
    }
    __syncthreads();

    const uint32_t wave = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t d = blockIdx.x * 4u + wave;
    if (d >= dims) return;

    const uint32_t eid = static_cast<uint32_t>(eid_i);
    const size_t total_rows = static_cast<size_t>(num_experts) * dims;
    const size_t code_stride = static_cast<size_t>(width >> 1u);
    const size_t sub_stride = static_cast<size_t>(width >> 5u);

    const uint8_t* row_codes = dn_codes + (static_cast<size_t>(eid) * dims + d) * code_stride;
    const uint16_t* exp_super = reinterpret_cast<const uint16_t*>(dn_scales) + static_cast<size_t>(eid) * dims;
    const uint8_t* row_subs = dn_scales + total_rows * 2u + (static_cast<size_t>(eid) * dims + d) * sub_stride;
    const float ws = tf_hip_sioq_v098::d_hi6_lut64_f16_to_f32(exp_super[d]);

    for (int32_t r0 = 0; r0 < nrows_i; r0 += 8) {
        const int32_t batch = min(8, nrows_i - r0);
        int32_t acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        int32_t pairs[8];
        for (int m = 0; m < batch; ++m) pairs[m] = members[first + r0 + m];
        const uint32_t q_off = lane << 4u;
        for (uint32_t k0 = 0u; k0 < width; k0 += 512u) {
            const uint32_t k_idx = k0 + q_off;
            if (k_idx < width) {
                const uint2 c8 = *reinterpret_cast<const uint2*>(row_codes + (k_idx >> 1u));
                const uint8_t sb = row_subs[k_idx >> 5u];
                const uint32_t b16 = static_cast<uint32_t>(((k_idx >> 4u) & 1u) ? (sb >> 4u) : (sb & 0x0Fu)) << 4u;
                const uint32_t w0 = tf_hip_hsq4_g16::unpack4(sm_tab, b16, c8.x & 0xFFFFu);
                const uint32_t w1 = tf_hip_hsq4_g16::unpack4(sm_tab, b16, c8.x >> 16u);
                const uint32_t w2 = tf_hip_hsq4_g16::unpack4(sm_tab, b16, c8.y & 0xFFFFu);
                const uint32_t w3 = tf_hip_hsq4_g16::unpack4(sm_tab, b16, c8.y >> 16u);
                for (int m = 0; m < batch; ++m) {
                    const uint4 a16 = *reinterpret_cast<const uint4*>(act_i8 + static_cast<size_t>(pairs[m]) * width + k_idx);
                    acc[m] = tf_hip_sioq_v098::d_sdot4(a16.x, w0, acc[m]);
                    acc[m] = tf_hip_sioq_v098::d_sdot4(a16.y, w1, acc[m]);
                    acc[m] = tf_hip_sioq_v098::d_sdot4(a16.z, w2, acc[m]);
                    acc[m] = tf_hip_sioq_v098::d_sdot4(a16.w, w3, acc[m]);
                }
            }
        }
        for (int m = 0; m < batch; ++m) {
            int32_t s = acc[m];
            s += __shfl_xor(s, 16, 32); s += __shfl_xor(s, 8, 32);
            s += __shfl_xor(s, 4, 32);  s += __shfl_xor(s, 2, 32);
            s += __shfl_xor(s, 1, 32);
            if (lane == 0u) {
                y_out[static_cast<size_t>(pairs[m]) * dims + d] = (static_cast<float>(s) * act_scale[pairs[m]]) * ws;
            }
        }
    }
}

// Fast WMMA iu8 Routed MoE Gate+Up+SwiGLU for prefill (BM=64, BN=64 pairs -> 128 weight rows)
