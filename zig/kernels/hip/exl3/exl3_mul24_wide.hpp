// Prepacked N-block-major signed INT8 WMMA 256x256 BK=64 & 256x128 BK=32 + FP16 prepack for mul24 (gfx1201).

#pragma once

// Decodes 1..4 stored mul24 [K/16, N/16] trellises into N-block-major [N/128, K/32, 8, 32, 4] signed i8 B fragments.
template <int K2>
__device__ __forceinline__ void m24_prepack_nb_group_body(const Exl3W4A8PrepackGroupArgs a) {
#if TF_DEVICE_WMMA_GFX12
    constexpr int TW = 4 * K2;
    __shared__ __attribute__((aligned(16))) uint32_t ws[8][2][TW];
    const int k32 = static_cast<int>(blockIdx.x);
    int nb = static_cast<int>(blockIdx.y);
    if (k32 >= a.n_k32) return;
    int sel = -1;
#pragma unroll
    for (int m = 0; m < kW8MaxGroup; ++m) {
        if (m < a.count) {
            if (sel < 0 && nb < a.n_nb[m]) sel = m;
            else if (sel < 0) nb -= a.n_nb[m];
        }
    }
    if (sel < 0) return;
    const uint32_t* t_ptr = (sel == 0) ? a.t[0] : (sel == 1) ? a.t[1] : (sel == 2) ? a.t[2] : a.t[3];
    uint32_t* q_ptr = (sel == 0) ? a.q[0] : (sel == 1) ? a.q[1] : (sel == 2) ? a.q[2] : a.q[3];
    const long long sk = (sel == 0) ? a.stride_k[0] : (sel == 1) ? a.stride_k[1]
                       : (sel == 2) ? a.stride_k[2] : a.stride_k[3];
    const int wave = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const long long snb = (sk == 8 * TW) ? static_cast<long long>(2 * a.n_k32) * sk : static_cast<long long>(8 * TW);
    const int ks_l = lane >> 4;
    const int q4 = lane & 15;
    if (q4 < K2) {
        const uint32_t* src = t_ptr + static_cast<long long>(2 * k32 + ks_l) * sk +
                              static_cast<long long>(nb) * snb + wave * TW + q4 * 4;
        *reinterpret_cast<u32x4*>(ws[wave][ks_l] + q4 * 4) =
            __builtin_nontemporal_load(gl(reinterpret_cast<const u32x4*>(src)));
    }
    __builtin_amdgcn_wave_barrier();
    const i32x2 b0 = decode_mul24_i8<K2>(ws[wave][0], lane);
    const i32x2 b1 = decode_mul24_i8<K2>(ws[wave][1], lane);
    const long long dst_off = ((static_cast<long long>(nb) * a.n_k32 + k32) * 8 + wave) * 128 + lane * 4;
    *reinterpret_cast<u32x4*>(q_ptr + dst_off) = u32x4{
        static_cast<uint32_t>(b0[0]), static_cast<uint32_t>(b0[1]),
        static_cast<uint32_t>(b1[0]), static_cast<uint32_t>(b1[1]),
    };
#else
    (void)a;
    __builtin_trap();
#endif
}

// Decodes 1..4 stored mul24 trellises into N-block-major [N/128, K/16, 8, 32] f16x8 B fragments for F16 wide.
template <int K2>
__device__ __forceinline__ void m24_prepack_f16_nb_group_body(const Exl3F16PrepackGroupArgs a) {
#if TF_DEVICE_WMMA_GFX12
    constexpr int TW = 4 * K2;
    __shared__ __attribute__((aligned(16))) uint32_t ws[8][TW];
    const int k16 = static_cast<int>(blockIdx.x);
    int nb = static_cast<int>(blockIdx.y);
    if (k16 >= a.n_k16) return;
    int sel = -1;
#pragma unroll
    for (int m = 0; m < kW8MaxGroup; ++m) {
        if (m < a.count) {
            if (sel < 0 && nb < a.n_nb[m]) sel = m;
            else if (sel < 0) nb -= a.n_nb[m];
        }
    }
    if (sel < 0) return;
    const uint32_t* t_ptr = (sel == 0) ? a.t[0] : (sel == 1) ? a.t[1] : (sel == 2) ? a.t[2] : a.t[3];
    uint32_t* b_ptr = (sel == 0) ? a.b[0] : (sel == 1) ? a.b[1] : (sel == 2) ? a.b[2] : a.b[3];
    const long long sk = (sel == 0) ? a.stride_k[0] : (sel == 1) ? a.stride_k[1]
                       : (sel == 2) ? a.stride_k[2] : a.stride_k[3];
    const int wave = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const long long snb = (sk == 8 * TW) ? static_cast<long long>(a.n_k16) * sk : static_cast<long long>(8 * TW);
    if (lane < K2) {
        const uint32_t* src = t_ptr + static_cast<long long>(k16) * sk +
                              static_cast<long long>(nb) * snb + wave * TW + lane * 4;
        *reinterpret_cast<u32x4*>(ws[wave] + lane * 4) =
            __builtin_nontemporal_load(gl(reinterpret_cast<const u32x4*>(src)));
    }
    __builtin_amdgcn_wave_barrier();
    const f16x8 b = decode_mul24_f16<K2>(ws[wave], lane);
    const long long dst_off = ((static_cast<long long>(nb) * a.n_k16 + k16) * 8 + wave) * 32 + lane;
    reinterpret_cast<u32x4*>(b_ptr)[dst_off] = __builtin_bit_cast(u32x4, b);
#else
    (void)a;
    __builtin_trap();
#endif
}

// 256M x 256N x 64K double-buffered signed x signed INT8 WMMA core (512T = 4x4 waves of 64x64, zero bias).
template <typename EmitFn>
__device__ __forceinline__ void m24_i8wide_tile_256x256_bk64(const int8_t* xq, const float* x_scale,
                                                             const uint32_t* B, const __half* svh,
                                                             int row0, int cnt, int nb0, int nb1, bool has_nb1, int K,
                                                             EmitFn&& emit) {
#if TF_DEVICE_WMMA_GFX12
    union StageMem {
        struct {
            int8_t xs[2][2][256 * 32];
            uint32_t ws[2][2][2][1024];
        } k;
        struct {
            float epi[2][32][kW8LDE];
            float sc[256];
        } e;
    };
    __shared__ __attribute__((aligned(16))) StageMem sm;

    const int tid = static_cast<int>(threadIdx.x);
    const int wave = uniform_i32(tid >> 5);
    const int lane = tid & 31, h = lane >> 4, l15 = lane & 15;
    const int wm = wave >> 2, wn = wave & 3;
    const int n_k32 = K >> 5;

    const int a_row = tid >> 1, a_half = tid & 1;
    const int8_t* x_tile = uniform_ptr(xq + static_cast<long long>(row0) * K);
    const uint32_t xoff = static_cast<uint32_t>(min(a_row, cnt - 1)) * static_cast<uint32_t>(K) +
                          static_cast<uint32_t>(a_half * 16);
    const int b_nb_sel = tid >> 8, b_t = tid & 255;
    const uint32_t* w_base = uniform_ptr(B + static_cast<long long>(b_nb_sel ? nb1 : nb0) * n_k32 * 1024) +
                             b_t * 4;

    u32x4 rx, rw;
    auto fetch32 = [&](int k32) {
        rx = *gl(reinterpret_cast<const u32x4*>(x_tile + xoff + static_cast<long long>(k32) * 32));
        rw = *gl(reinterpret_cast<const u32x4*>(w_base + static_cast<long long>(k32) * 1024));
    };
    auto stash32 = [&](int buf, int s) {
        *reinterpret_cast<u32x2*>(sm.k.xs[buf][s] + i8c_a_off(a_row, 0) + a_half * 8) = u32x2{rx[0], rx[1]};
        *reinterpret_cast<u32x2*>(sm.k.xs[buf][s] + i8c_a_off(a_row, 1) + a_half * 8) = u32x2{rx[2], rx[3]};
        *reinterpret_cast<u32x4*>(sm.k.ws[buf][s][b_nb_sel] + b_t * 4) = rw;
    };

    i32x8 acc[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = i32x8{};

    const int a_lane = i8c_a_off(wm * 64 + l15, h);
    const int b_nb_w = wn >> 1;
    const int b_lane = (((wn & 1) * 4) * 32 + lane) * 4;
    auto compute_sub = [&](int buf, int s) {
        const int8_t* xa = sm.k.xs[buf][s] + a_lane;
        const uint32_t* wb = sm.k.ws[buf][s][b_nb_w] + b_lane;
        u32x4 a_reg[4], b_reg[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) a_reg[i] = *reinterpret_cast<const u32x4*>(xa + i * 512);
#pragma unroll
        for (int j = 0; j < 4; ++j) b_reg[j] = *reinterpret_cast<const u32x4*>(wb + j * 128);
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const i32x2 bk = {static_cast<int>(b_reg[j][2 * ks]), static_cast<int>(b_reg[j][2 * ks + 1])};
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const i32x2 ak = {static_cast<int>(a_reg[i][2 * ks]), static_cast<int>(a_reg[i][2 * ks + 1])};
                    acc[i][j] = WmmaI8Mul24::mma(ak, bk, acc[i][j]);
                }
            }
        }
    };

    fetch32(0);
    stash32(0, 0);
    fetch32(1);
    stash32(0, 1);
    lds_barrier();
    for (int k32 = 0; k32 < n_k32; k32 += 4) {
        if (k32 + 2 < n_k32) fetch32(k32 + 2);
        compute_sub(0, 0);
        if (k32 + 2 < n_k32) {
            stash32(1, 0);
            fetch32(k32 + 3);
        }
        compute_sub(0, 1);
        if (k32 + 2 < n_k32) {
            stash32(1, 1);
            lds_barrier();
            if (k32 + 4 < n_k32) fetch32(k32 + 4);
            compute_sub(1, 0);
            if (k32 + 4 < n_k32) {
                stash32(0, 0);
                fetch32(k32 + 5);
            }
            compute_sub(1, 1);
            if (k32 + 4 < n_k32) {
                stash32(0, 1);
                lds_barrier();
            }
        }
    }
    lds_barrier();

    if (tid < 256) sm.e.sc[tid] = tid < cnt ? (kW8Scale * x_scale[row0 + tid]) : 0.f;
    lds_barrier();

    const int e_nb_sel = wave >> 3;
    const int e_w8 = wave & 7;
    const int col_base = (e_nb_sel ? nb1 : nb0) * 128 + 4 * lane;
    float sv[4];
    load4_f16(svh, col_base, sv);
#pragma unroll
    for (int half_wm = 0; half_wm < 2; ++half_wm) {
        if (half_wm * 128 >= cnt) break;
#pragma unroll
        for (int ti = 0; ti < 4; ++ti) {
            if (half_wm * 128 + 16 * ti >= cnt) break;
            if (half_wm > 0 || ti > 0) lds_barrier();
            if ((wm >> 1) == half_wm) {
                const int rbase = (wm & 1) * 16 + 8 * h;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int col = (wn & 1) * 64 + j * 16 + l15;
#pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        const int rr = wm * 64 + 16 * ti + 8 * h + r;
                        sm.e.epi[b_nb_w][rbase + r][col] = sm.e.sc[rr] * static_cast<float>(acc[ti][j][r]);
                    }
                }
            }
            lds_barrier();
            if (e_nb_sel == 0 || has_nb1) {
#pragma clang loop unroll(disable)
                for (int p = 0; p < 4; ++p) {
                    const int rloc = e_w8 + 8 * p;
                    const int row = (half_wm * 2 + (rloc >> 4)) * 64 + 16 * ti + (rloc & 15);
                    if (row < cnt) {
                        const f32x4 u4 = *reinterpret_cast<const f32x4*>(&sm.e.epi[e_nb_sel][rloc][4 * lane]);
                        float v[4] = {u4[0], u4[1], u4[2], u4[3]};
                        fwht128(v, lane);
                        float o4[4] = {v[0] * kHadScale * sv[0], v[1] * kHadScale * sv[1],
                                       v[2] * kHadScale * sv[2], v[3] * kHadScale * sv[3]};
                        emit(static_cast<long long>(row0 + row), col_base, o4, lane);
                    }
                }
            }
        }
    }
#else
    (void)xq, (void)x_scale, (void)B, (void)svh, (void)row0, (void)cnt, (void)nb0, (void)nb1, (void)has_nb1, (void)K,
        (void)emit;
    __builtin_trap();
#endif
}

// 256M x 128N x 32K double-buffered signed x signed INT8 WMMA core (256T = 4x2 waves of 64x64, 2 WGs/CU).
__device__ __forceinline__ void m24_i8core_256x128_bk32(const Exl3W4A8DenseMat& mat, int row0, int cnt, int nb, int K) {
#if TF_DEVICE_WMMA_GFX12
    union StageMem {
        struct {
            int8_t xs[2][256 * 32];
            uint32_t ws[2][1024];
        } k;
        struct {
            float epi[32][kW8LDE];
            float sc[256];
        } e;
    };
    __shared__ __attribute__((aligned(16))) StageMem sm;

    const int tid = static_cast<int>(threadIdx.x);
    const int wave = uniform_i32(tid >> 5);
    const int lane = tid & 31, h = lane >> 4, l15 = lane & 15;
    const int wm = wave >> 1, wn = wave & 1;
    const int n_k32 = K >> 5;

    const int8_t* x_tile = uniform_ptr(mat.xq + static_cast<long long>(row0) * K);
    const uint32_t xoff = static_cast<uint32_t>(min(tid, cnt - 1)) * static_cast<uint32_t>(K);
    const uint32_t* w_base = uniform_ptr(mat.T + static_cast<long long>(nb) * n_k32 * 1024) + tid * 4;

    u32x4 rx0, rx1, rw;
    auto fetch_step = [&](int k32) {
        const int8_t* xc = x_tile + xoff + static_cast<long long>(k32) * 32;
        rx0 = *gl(reinterpret_cast<const u32x4*>(xc));
        rx1 = *gl(reinterpret_cast<const u32x4*>(xc + 16));
        rw = *gl(reinterpret_cast<const u32x4*>(w_base + static_cast<long long>(k32) * 1024));
    };
    auto stash_step = [&](int buf) {
        *reinterpret_cast<u32x4*>(sm.k.xs[buf] + i8c_a_off(tid, 0)) = u32x4{rx0[0], rx0[1], rx1[0], rx1[1]};
        *reinterpret_cast<u32x4*>(sm.k.xs[buf] + i8c_a_off(tid, 1)) = u32x4{rx0[2], rx0[3], rx1[2], rx1[3]};
        *reinterpret_cast<u32x4*>(sm.k.ws[buf] + tid * 4) = rw;
    };

    i32x8 acc[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = i32x8{};

    const int a_lane = i8c_a_off(wm * 64 + l15, h);
    const int b_lane = ((wn * 4) * 32 + lane) * 4;
    auto compute_buf = [&](int buf) {
        const int8_t* xa = sm.k.xs[buf] + a_lane;
        const uint32_t* wb = sm.k.ws[buf] + b_lane;
        u32x4 a_reg[4], b_reg[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) a_reg[i] = *reinterpret_cast<const u32x4*>(xa + i * 512);
#pragma unroll
        for (int j = 0; j < 4; ++j) b_reg[j] = *reinterpret_cast<const u32x4*>(wb + j * 128);
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const i32x2 bk = {static_cast<int>(b_reg[j][2 * ks]), static_cast<int>(b_reg[j][2 * ks + 1])};
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const i32x2 ak = {static_cast<int>(a_reg[i][2 * ks]), static_cast<int>(a_reg[i][2 * ks + 1])};
                    acc[i][j] = WmmaI8Mul24::mma(ak, bk, acc[i][j]);
                }
            }
        }
    };

    fetch_step(0);
    stash_step(0);
    lds_barrier();
    for (int k32 = 0; k32 < n_k32; k32 += 2) {
        fetch_step(k32 + 1);
        compute_buf(0);
        stash_step(1);
        lds_barrier();
        if (k32 + 2 < n_k32) fetch_step(k32 + 2);
        compute_buf(1);
        if (k32 + 2 < n_k32) {
            stash_step(0);
            lds_barrier();
        }
    }
    lds_barrier();

    sm.e.sc[tid] = tid < cnt ? (kW8Scale * mat.x_scale[row0 + tid]) : 0.f;
    lds_barrier();

    const int col_base = nb * 128 + 4 * lane;
    float sv[4];
    load4_f16(mat.svh, col_base, sv);
#pragma unroll
    for (int half_wm = 0; half_wm < 2; ++half_wm) {
        if (half_wm * 128 >= cnt) break;
#pragma unroll
        for (int ti = 0; ti < 4; ++ti) {
            if (half_wm * 128 + 16 * ti >= cnt) break;
            if (half_wm > 0 || ti > 0) lds_barrier();
            if ((wm >> 1) == half_wm) {
                const int rbase = (wm & 1) * 16 + 8 * h;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int col = wn * 64 + j * 16 + l15;
#pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        const int rr = wm * 64 + 16 * ti + 8 * h + r;
                        sm.e.epi[rbase + r][col] = sm.e.sc[rr] * static_cast<float>(acc[ti][j][r]);
                    }
                }
            }
            lds_barrier();
#pragma clang loop unroll(disable)
            for (int p = 0; p < 4; ++p) {
                const int rloc = wave + 8 * p;
                const int row = (half_wm * 2 + (rloc >> 4)) * 64 + 16 * ti + (rloc & 15);
                if (row < cnt) {
                    const f32x4 u4 = *reinterpret_cast<const f32x4*>(&sm.e.epi[rloc][4 * lane]);
                    float v[4] = {u4[0], u4[1], u4[2], u4[3]};
                    fwht128(v, lane);
                    float o4[4] = {v[0] * kHadScale * sv[0], v[1] * kHadScale * sv[1],
                                   v[2] * kHadScale * sv[2], v[3] * kHadScale * sv[3]};
                    ptw1_store4_nt(mat.y, mat.y_kind, static_cast<long long>(row0 + row) * mat.N + col_base, o4);
                }
            }
        }
    }
#else
    (void)mat, (void)row0, (void)cnt, (void)nb, (void)K;
    __builtin_trap();
#endif
}

__device__ __forceinline__ float m24_bf16_round(float v) {
    return __uint_as_float(static_cast<uint32_t>(bf16_bits(v)) << 16);
}

__device__ __forceinline__ float m24_wave_sum32(float sum) {
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) sum += __shfl_xor(sum, mask, 32);
    return sum;
}

__device__ __forceinline__ void m24_hc_emit(const Exl3W4A8DenseHcArgs& a, int nb_n, int h_rs, long long h_ss,
                                            long long g_row, int col_base, const float (&o4)[4], int lane) {
    const int nb = col_base >> 7;
    const bool fast_bf16 = (uniform_i32(a.kind) == 2 && uniform_i32(a.streams) == 4);
    if (fast_bf16) {
        float b4[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) b4[j] = m24_bf16_round(o4[j]);
        const u32x2 inj_raw = *gl(reinterpret_cast<const u32x2*>(
            static_cast<const uint16_t*>(a.inject) + g_row * 4));
        uint16_t* hb = static_cast<uint16_t*>(a.h) + g_row * h_rs + col_base;
        const u32x2 h0 = __builtin_nontemporal_load(gl(reinterpret_cast<const u32x2*>(hb)));
        const u32x2 h1 = __builtin_nontemporal_load(gl(reinterpret_cast<const u32x2*>(hb + h_ss)));
        const u32x2 h2 = __builtin_nontemporal_load(gl(reinterpret_cast<const u32x2*>(hb + 2 * h_ss)));
        const u32x2 h3 = __builtin_nontemporal_load(gl(reinterpret_cast<const u32x2*>(hb + 3 * h_ss)));
#pragma clang loop unroll(disable)
        for (int s = 0; s < 4; ++s) {
            const u32x2 hr = (s == 0) ? h0 : (s == 1) ? h1 : (s == 2) ? h2 : h3;
            const uint32_t iw = (s < 2) ? inj_raw[0] : inj_raw[1];
            const float injs = __uint_as_float((s & 1) ? (iw & 0xffff0000u) : (iw << 16));
            const float h4[4] = {
                __uint_as_float((hr[0] & 0xffffu) << 16),
                __uint_as_float(hr[0] & 0xffff0000u),
                __uint_as_float((hr[1] & 0xffffu) << 16),
                __uint_as_float(hr[1] & 0xffff0000u),
            };
            uint32_t ob[4];
            float sq = 0.f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float add = m24_bf16_round(b4[j] * injs);
                ob[j] = bf16_bits(h4[j] + add);
                const float hn = __uint_as_float(ob[j] << 16);
                sq += hn * hn;
            }
            __builtin_nontemporal_store(
                u32x2{ob[0] | (ob[1] << 16), ob[2] | (ob[3] << 16)},
                reinterpret_cast<u32x2*>(hb + s * h_ss));
            const float tot = m24_wave_sum32(sq);
            if (lane == 0) a.part_sq[(g_row * 4 + s) * nb_n + nb] = tot;
        }
    } else {
        float b4[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) b4[j] = (a.kind == 2) ? m24_bf16_round(o4[j]) : __half2float(__float2half_rn(o4[j]));
        for (int s = 0; s < a.streams; ++s) {
            const uint16_t raw_inj = static_cast<const uint16_t*>(a.inject)[g_row * a.streams + s];
            const float injs = (a.kind == 2) ? __uint_as_float(static_cast<uint32_t>(raw_inj) << 16) : __half2float(__builtin_bit_cast(__half, raw_inj));
            const long long hoff = g_row * h_rs + s * h_ss + col_base;
            float h4[4];
            load4(a.h, a.kind, hoff, h4);
            float out4[4];
            float sq = 0.f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float add = (a.kind == 2) ? m24_bf16_round(b4[j] * injs) : __half2float(__float2half_rn(b4[j] * injs));
                out4[j] = (a.kind == 2) ? m24_bf16_round(h4[j] + add) : __half2float(__float2half_rn(h4[j] + add));
                sq += out4[j] * out4[j];
            }
            store4_out(a.h, a.kind, hoff, out4);
            const float tot = m24_wave_sum32(sq);
            if (lane == 0) a.part_sq[(g_row * a.streams + s) * nb_n + nb] = tot;
        }
    }
}

__device__ __forceinline__ void m24_dense_wide_body(const Exl3W4A8DenseArgs a) {
#if !TF_DEVICE_WMMA_GFX12
    (void)a;
    __builtin_trap();
#else
    int bx, by;
    ptw1_band_tile(bx, by);
    const int nb_n = a.mat.N >> 7;
    const int nb0 = (a.nb0 + bx) * 2;
    if (nb0 >= nb_n) return;
    const int nb1 = min(nb0 + 1, nb_n - 1);
    const bool has_nb1 = (nb0 + 1) < nb_n;
    const int row0 = a.m0 + by * 256;
    const int cnt = min(256, min(a.M, a.m0 + a.m_count) - row0);
    if (cnt <= 0) return;
    m24_i8wide_tile_256x256_bk64(a.mat.xq, a.mat.x_scale, a.mat.T, a.mat.svh, row0, cnt, nb0, nb1, has_nb1, a.K,
                                 [&](long long g_row, int col_base, const float (&o4)[4], int) {
                                     ptw1_store4_nt(a.mat.y, a.mat.y_kind, g_row * a.mat.N + col_base, o4);
                                 });
#endif
}

__device__ __forceinline__ void m24_dense_group_wide_body(const Exl3W4A8DenseGroupArgs a) {
#if !TF_DEVICE_WMMA_GFX12
    (void)a;
    __builtin_trap();
#else
    int bx, by;
    ptw1_band_tile(bx, by);
    int pair = a.nb0 + bx;
    int sel = -1;
    for (int m = 0; m < kW8MaxGroup; ++m) {
        if (m >= a.count) break;
        const int pairs_m = ((a.mats[m].N >> 7) + 1) >> 1;
        if (sel < 0 && pair < pairs_m) sel = m;
        else if (sel < 0) pair -= pairs_m;
    }
    if (sel < 0) return;
    Exl3W4A8DenseMat mat = a.mats[0];
    if (sel == 1) mat = a.mats[1];
    else if (sel == 2) mat = a.mats[2];
    else if (sel == 3) mat = a.mats[3];
    const int nb_m = mat.N >> 7;
    const int nb0 = pair * 2;
    const int nb1 = min(nb0 + 1, nb_m - 1);
    const bool has_nb1 = (nb0 + 1) < nb_m;
    const int row0 = a.m0 + by * 256;
    const int cnt = min(256, min(a.M, a.m0 + a.m_count) - row0);
    if (cnt <= 0) return;
    m24_i8wide_tile_256x256_bk64(mat.xq, mat.x_scale, mat.T, mat.svh, row0, cnt, nb0, nb1, has_nb1, a.K,
                                 [&](long long g_row, int col_base, const float (&o4)[4], int) {
                                     ptw1_store4_nt(mat.y, mat.y_kind, g_row * mat.N + col_base, o4);
                                 });
#endif
}

__device__ __forceinline__ void m24_dense_hc_wide_body(const Exl3W4A8DenseHcArgs a) {
#if !TF_DEVICE_WMMA_GFX12
    (void)a;
    __builtin_trap();
#else
    int bx, by;
    ptw1_band_tile(bx, by);
    const int nb_n = a.N >> 7;
    const int nb0 = (a.nb0 + bx) * 2;
    if (nb0 >= nb_n) return;
    const int nb1 = min(nb0 + 1, nb_n - 1);
    const bool has_nb1 = (nb0 + 1) < nb_n;
    const int row0 = a.m0 + by * 256;
    const int cnt = min(256, min(a.M, a.m0 + a.m_count) - row0);
    if (cnt <= 0) return;
    const int h_rs = a.h_row_stride ? a.h_row_stride : a.streams * a.N;
    const long long h_ss = a.h_stream_stride ? static_cast<long long>(a.h_stream_stride) : static_cast<long long>(a.N);
    m24_i8wide_tile_256x256_bk64(a.xq, a.x_scale, a.T, a.svh, row0, cnt, nb0, nb1, has_nb1, a.K,
                                 [&](long long g_row, int col_base, const float (&o4)[4], int ln) {
                                     m24_hc_emit(a, nb_n, h_rs, h_ss, g_row, col_base, o4, ln);
                                 });
#endif
}

__device__ __forceinline__ void m24_dense_nb128_body(const Exl3W4A8DenseArgs a) {
#if !TF_DEVICE_WMMA_GFX12
    (void)a;
    __builtin_trap();
#else
    int bx, by;
    ptw1_band_tile(bx, by);
    const int nb = a.nb0 + bx;
    if (nb >= (a.mat.N >> 7)) return;
    const int row0 = a.m0 + by * 256;
    const int cnt = min(256, min(a.M, a.m0 + a.m_count) - row0);
    if (cnt <= 0) return;
    m24_i8core_256x128_bk32(a.mat, row0, cnt, nb, a.K);
#endif
}

__device__ __forceinline__ void m24_dense_group_nb128_body(const Exl3W4A8DenseGroupArgs a) {
#if !TF_DEVICE_WMMA_GFX12
    (void)a;
    __builtin_trap();
#else
    int bx, by;
    ptw1_band_tile(bx, by);
    int nb = a.nb0 + bx;
    int sel = -1;
    for (int m = 0; m < kW8MaxGroup; ++m) {
        if (m >= a.count) break;
        const int blocks = a.mats[m].N >> 7;
        if (sel < 0 && nb < blocks) sel = m;
        else if (sel < 0) nb -= blocks;
    }
    if (sel < 0) return;
    Exl3W4A8DenseMat mat = a.mats[0];
    if (sel == 1) mat = a.mats[1];
    else if (sel == 2) mat = a.mats[2];
    else if (sel == 3) mat = a.mats[3];
    const int row0 = a.m0 + by * 256;
    const int cnt = min(256, min(a.M, a.m0 + a.m_count) - row0);
    if (cnt <= 0) return;
    m24_i8core_256x128_bk32(mat, row0, cnt, nb, a.K);
#endif
}
