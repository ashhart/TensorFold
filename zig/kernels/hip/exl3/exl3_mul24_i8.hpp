// Prefill hardware i8a8 WMMA Dense & Grouped MoE for mul24 (signed x signed, zero bias).

struct WmmaI8Mul24 {
    using AFrag = i32x2;
    using BFrag = i32x2;
    using Acc = i32x8;

    static __device__ __forceinline__ AFrag load_a32(const int8_t* xs, int row0, int ks, int lane) {
        return *reinterpret_cast<const i32x2*>(xs + x8_off32(row0 + (lane & 15), 2 * ks + (lane >> 4)));
    }

    template <int K2>
    static __device__ __forceinline__ BFrag decode_b(const uint32_t* wt, int lane) {
        return decode_mul24_i8<K2>(wt, lane);
    }

#if TF_DEVICE_WMMA_GFX12
    static __device__ __forceinline__ Acc mma(AFrag a, BFrag b, Acc c) {
        return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, true, b, c, false);
    }
#endif
};

template <int K2>
__device__ __forceinline__ void m24_dense_i8_body(const Exl3W4A8DenseArgs& a) {
#if TF_DEVICE_WMMA_GFX12
    constexpr int TW = 4 * K2;
    constexpr int kW16Words = 8 * TW;
    constexpr int kW32Words = 2 * kW16Words;
    constexpr int kW32Vec4 = kW32Words / 4;
    int bx, by;
    w8_band_tile(bx, by);
    const int nb = a.nb0 + bx;
    const int row0 = a.m0 + by * kW8BM;
    const int rows_end = min(a.M, a.m0 + a.m_count);
    const int cnt = min(kW8BM, rows_end - row0);
    if (cnt <= 0 || nb * 128 >= a.mat.N) return;

    union StageMem {
        struct { int8_t xs[2][kW8BM * 32]; uint32_t ws[2][kW32Words]; } k;
        struct { float epi[2][kW8EpiRows][kW8LDE]; float sc[kW8BM]; } e;
    };
    __shared__ __attribute__((aligned(16))) StageMem sm;

    const int tid = threadIdx.x;
    const int wave = uniform_i32(tid >> 5);
    const int lane = tid & 31;
    const int xc = tid & 1, xr_base = tid >> 1;
    const int8_t* x0_p = a.mat.xq + static_cast<long long>(row0 + min(xr_base, cnt - 1)) * a.K + xc * 16;
    const int8_t* x1_p = a.mat.xq + static_cast<long long>(row0 + min(xr_base + 128, cnt - 1)) * a.K + xc * 16;
    const uint32_t* t_base = a.mat.T + static_cast<long long>(nb) * a.mat.stride_nb;
    const bool w_ok = tid < kW32Vec4;
    const int w_idx = min(tid, kW32Vec4 - 1);
    const int wk_t = w_idx / (2 * TW);
    const int wo_t = (w_idx - wk_t * (2 * TW)) * 4;
    const uint32_t* w_p = t_base + static_cast<long long>(wk_t) * a.mat.stride_k + wo_t;
    const int n_k32 = a.K >> 5;

    u32x4 rx0, rx1, rw;
    auto fetch_step = [&](int k32) {
        const long long k_off = static_cast<long long>(k32) * 32;
        rx0 = *gl(reinterpret_cast<const u32x4*>(x0_p + k_off));
        rx1 = *gl(reinterpret_cast<const u32x4*>(x1_p + k_off));
        rw = __builtin_nontemporal_load(gl(reinterpret_cast<const u32x4*>(
            w_p + static_cast<long long>(k32) * (2 * a.mat.stride_k))));
    };
    auto stash_step = [&](int buf) {
        store_x32_swiz(sm.k.xs[buf], xr_base, xc, rx0);
        store_x32_swiz(sm.k.xs[buf], xr_base + 128, xc, rx1);
        if constexpr (kW32Vec4 == 256) *reinterpret_cast<u32x4*>(sm.k.ws[buf] + tid * 4) = rw;
        else if (w_ok) *reinterpret_cast<u32x4*>(sm.k.ws[buf] + tid * 4) = rw;
    };

    i32x8 dot[kW8MT];
#pragma unroll
    for (int i = 0; i < kW8MT; ++i) dot[i] = i32x8{};

    auto step32 = [&](int buf, int ks) {
        const i32x2 b0 = decode_mul24_i8<K2>(sm.k.ws[buf] + ks * kW16Words + wave * TW, lane);
        i32x2 a_cur = WmmaI8Mul24::load_a32(sm.k.xs[buf], 0, ks, lane);
#pragma unroll
        for (int i = 0; i + 1 < kW8MT; ++i) {
            const i32x2 a_nxt = WmmaI8Mul24::load_a32(sm.k.xs[buf], 16 * (i + 1), ks, lane);
            dot[i] = WmmaI8Mul24::mma(a_cur, b0, dot[i]);
            a_cur = a_nxt;
        }
        dot[kW8MT - 1] = WmmaI8Mul24::mma(a_cur, b0, dot[kW8MT - 1]);
    };

    fetch_step(0);
    stash_step(0);
    lds_barrier();
    for (int k32 = 0; k32 < n_k32; k32 += 2) {
        fetch_step(k32 + 1);
        step32(0, 0);
        step32(0, 1);
        stash_step(1);
        lds_barrier();
        if (k32 + 2 < n_k32) fetch_step(k32 + 2);
        step32(1, 0);
        step32(1, 1);
        if (k32 + 2 < n_k32) { stash_step(0); lds_barrier(); }
    }
    lds_barrier();

    sm.e.sc[tid] = tid < cnt ? (kW8Scale * a.mat.x_scale[row0 + tid]) : 0.f;
    lds_barrier();
    const int h = lane >> 4, col = wave * 16 + (lane & 15), col_base = nb * 128 + 4 * lane;
    float sv[4];
    load4_f16(a.mat.svh, col_base, sv);
#pragma unroll
    for (int i = 0; i < kW8MT; ++i) {
        if (16 * i >= cnt) break;
        const int eb = i & 1;
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int rr = 16 * i + 8 * h + r;
            sm.e.epi[eb][8 * h + r][col] = sm.e.sc[rr] * static_cast<float>(dot[i][r]);
        }
        lds_barrier();
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int rloc = wave + 8 * p, row = 16 * i + rloc;
            if (row < cnt) {
                const f32x4 u4 = *reinterpret_cast<const f32x4*>(&sm.e.epi[eb][rloc][4 * lane]);
                float v[4] = {u4[0], u4[1], u4[2], u4[3]};
                fwht128(v, lane);
                float o4[4] = {v[0] * kHadScale * sv[0], v[1] * kHadScale * sv[1],
                               v[2] * kHadScale * sv[2], v[3] * kHadScale * sv[3]};
                store4_out(a.mat.y, a.mat.y_kind, static_cast<long long>(row0 + row) * a.mat.N + col_base, o4);
            }
        }
    }
#else
    (void)a;
    __builtin_trap();
#endif
}

template <int K2>
__device__ __forceinline__ void m24_moe_gu_i8_body(const Exl3W4A8MoeGateUpArgs& a) {
#if TF_DEVICE_WMMA_GFX12
    constexpr int TW = 4 * K2;
    constexpr int kW16Words = 8 * TW;
    constexpr int kW32Words = 2 * kW16Words;
    const int nb = blockIdx.x, item = a.item_start + static_cast<int>(blockIdx.y);
    if (item >= uniform_i32(a.item_count[0])) return;
    const int e = uniform_i32(a.items[3 * item]), first = uniform_i32(a.items[3 * item + 1]);
    const int cnt = min(kW8MoeBM, uniform_i32(a.items[3 * item + 2]));
    if (cnt <= 0) return;

    union StageMem {
        struct { int8_t xs[2][2][kW8MoeBM * 32]; uint32_t ws[2][2][kW32Words]; } k;
        struct { float epi[2][kW8EpiRows][128]; float scg[kW8MoeBM]; float scu[kW8MoeBM]; } e;
    };
    __shared__ __attribute__((aligned(16))) StageMem sm;

    const int tid = threadIdx.x;
    const int wave = uniform_i32(tid >> 5);
    const int lane = tid & 31;
    const int mat = wave >> 3;
    const int wn = wave & 7;
    const int h = lane >> 4, c = lane & 15;
    const bool shared_x = (a.xu_q == nullptr);
    const int xmat = shared_x ? 0 : mat;

    const uint32_t* tg = uniform_ptr((a.tg_ptrs ? reinterpret_cast<const uint32_t*>(a.tg_ptrs[e])
                                                : a.tg_base + static_cast<long long>(e) * a.stride_e) + nb * a.stride_nb);
    const uint32_t* tu = uniform_ptr((a.tu_ptrs ? reinterpret_cast<const uint32_t*>(a.tu_ptrs[e])
                                                : a.tu_base + static_cast<long long>(e) * a.stride_e) + nb * a.stride_nb);
    const int8_t* xgb = uniform_ptr(a.xg_q + static_cast<long long>(first) * a.K);
    const int8_t* xub = shared_x ? xgb : uniform_ptr(a.xu_q + static_cast<long long>(first) * a.K);
    const int xc = tid & 1, xr = tid >> 1;
    const int r_s = min(xr, cnt - 1);
    const int n_k32 = a.K >> 5;
    const int active_mt = uniform_i32((cnt + 15) >> 4);
    constexpr int kWVec4 = (2 * kW32Words) / 4;
    const bool w_ok = tid < kWVec4;
    const int w_idx = min(tid, kWVec4 - 1);
    const int w_mat = w_idx / (kW32Words / 4);
    const int w_loc = w_idx - w_mat * (kW32Words / 4);
    const int w_ks = w_loc / (kW16Words / 4);
    const int w_off = (w_loc - w_ks * (kW16Words / 4)) * 4;
    const uint32_t* w_src = w_mat ? tu : tg;

    u32x4 rg = {}, ru = {}, rw = {};
    auto fetch = [&](int k32) {
        const long long off = static_cast<long long>(r_s) * a.K + k32 * 32 + xc * 16;
        rg = *gl(reinterpret_cast<const u32x4*>(xgb + off));
        if (!shared_x) ru = *gl(reinterpret_cast<const u32x4*>(xub + off));
        if (w_ok) {
            const long long woff = static_cast<long long>(k32 * 2 + w_ks) * a.stride_k + w_off;
            rw = __builtin_nontemporal_load(gl(reinterpret_cast<const u32x4*>(w_src + woff)));
        }
    };
    auto stash = [&](int buf) {
        store_x32_swiz(sm.k.xs[buf][0], xr, xc, rg);
        if (!shared_x) store_x32_swiz(sm.k.xs[buf][1], xr, xc, ru);
        if (w_ok) *reinterpret_cast<u32x4*>(sm.k.ws[buf][w_mat] + w_loc * 4) = rw;
    };

    i32x8 dot[kW8MoeMT];
#pragma unroll
    for (int i = 0; i < kW8MoeMT; ++i) dot[i] = i32x8{};

    auto step32 = [&](int buf, int ks) {
        const i32x2 b0 = decode_mul24_i8<K2>(sm.k.ws[buf][mat] + ks * kW16Words + wn * TW, lane);
#pragma unroll
        for (int i = 0; i < kW8MoeMT; ++i) {
            if (i < active_mt) {
                const i32x2 av = WmmaI8Mul24::load_a32(sm.k.xs[buf][xmat], 16 * i, ks, lane);
                dot[i] = WmmaI8Mul24::mma(av, b0, dot[i]);
            }
        }
    };

    fetch(0);
    stash(0);
    lds_barrier();
    for (int k32 = 0; k32 < n_k32; k32 += 2) {
        fetch(k32 + 1);
        step32(0, 0);
        step32(0, 1);
        stash(1);
        lds_barrier();
        if (k32 + 2 < n_k32) fetch(k32 + 2);
        step32(1, 0);
        step32(1, 1);
        if (k32 + 2 < n_k32) { stash(0); lds_barrier(); }
    }
    lds_barrier();

    if (tid < cnt) {
        sm.e.scg[tid] = kW8Scale * a.xg_scale[first + tid];
        sm.e.scu[tid] = kW8Scale * (shared_x ? a.xg_scale[first + tid] : a.xu_scale[first + tid]);
    }
    lds_barrier();

    const int col_base = nb * 128 + 4 * lane;
    float svg[4], svu[4], sud[4];
    load4_f16(a.svh_g, static_cast<long long>(e) * a.N + col_base, svg);
    load4_f16(a.svh_u, static_cast<long long>(e) * a.N + col_base, svu);
    load4_f16(a.suh_d, static_cast<long long>(e) * a.N + col_base, sud);
    const int col = wn * 16 + c;
    static_for<0, kW8MoeMT>([&]<int i>() {
        if (i < active_mt) {
            const float* sc_arr = mat ? sm.e.scu : sm.e.scg;
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int rr = 16 * i + 8 * h + r;
                sm.e.epi[mat][8 * h + r][col] = sc_arr[rr] * static_cast<float>(dot[i][r]);
            }
            lds_barrier();
            const int rloc = wave;
            const int row = i * 16 + rloc;
            if (row < cnt) {
                const f32x4 ug = *reinterpret_cast<const f32x4*>(&sm.e.epi[0][rloc][4 * lane]);
                const f32x4 uu = *reinterpret_cast<const f32x4*>(&sm.e.epi[1][rloc][4 * lane]);
                float vg[4] = {ug[0], ug[1], ug[2], ug[3]};
                float vu[4] = {uu[0], uu[1], uu[2], uu[3]};
                fwht128(vg, lane);
                fwht128(vu, lane);
                float vd[4];
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    vd[j] = swiglu_act(vg[j] * kHadScale * svg[j], vu[j] * kHadScale * svu[j], a.limit, a.act_mode) * sud[j];
                fwht128(vd, lane);
                float o4[4] = {vd[0] * kHadScale, vd[1] * kHadScale, vd[2] * kHadScale, vd[3] * kHadScale};
                store4_out(a.xd, 2, static_cast<long long>(first + row) * a.N + col_base, o4);
            }
            lds_barrier();
        }
    });
#else
    (void)a;
    __builtin_trap();
#endif
}

template <int K2>
__device__ __forceinline__ void m24_moe_dn_i8_body(const Exl3W4A8MoeDownArgs& a) {
#if TF_DEVICE_WMMA_GFX12
    constexpr int TW = 4 * K2;
    constexpr int kW16Words = 8 * TW;
    constexpr int kW32Words = 2 * kW16Words;
    const int nb = blockIdx.x, item = a.item_start + static_cast<int>(blockIdx.y);
    if (item >= uniform_i32(a.item_count[0])) return;
    const int e = uniform_i32(a.items[3 * item]), first = uniform_i32(a.items[3 * item + 1]);
    const int cnt = min(kW8MoeBM, uniform_i32(a.items[3 * item + 2]));
    if (cnt <= 0) return;

    union StageMem {
        struct { int8_t xs[2][kW8MoeBM * 32]; uint32_t ws[2][kW32Words]; } k;
        struct { float epi[2][kW8EpiRows][128]; float sc[kW8MoeBM]; int mem[kW8MoeBM]; } e;
    };
    __shared__ __attribute__((aligned(16))) StageMem sm;

    const int tid = threadIdx.x;
    const int wave = uniform_i32(tid >> 5);
    const int lane = tid & 31;
    const int h = lane >> 4, c = lane & 15;
    const uint32_t* td = uniform_ptr((a.td_ptrs ? reinterpret_cast<const uint32_t*>(a.td_ptrs[e])
                                                : a.td_base + static_cast<long long>(e) * a.stride_e) + nb * a.stride_nb);
    const int8_t* xb = uniform_ptr(a.xd_q + static_cast<long long>(first) * a.K);
    const int xc = tid & 1, xr = tid >> 1;
    const int r0_s = min(xr, cnt - 1), r1_s = min(xr + 128, cnt - 1);
    const int n_k32 = a.K >> 5;
    const int active_mt = uniform_i32((cnt + 15) >> 4);
    constexpr int kWVec4 = kW32Words / 4;
    const bool w_ok = tid < kWVec4;
    const int w_idx = min(tid, kWVec4 - 1);
    const int w_ks = w_idx / (kW16Words / 4);
    const int w_off = (w_idx - w_ks * (kW16Words / 4)) * 4;

    u32x4 rx0, rx1, rw = {};
    auto fetch = [&](int k32) {
        rx0 = *gl(reinterpret_cast<const u32x4*>(xb + static_cast<long long>(r0_s) * a.K + k32 * 32 + xc * 16));
        rx1 = *gl(reinterpret_cast<const u32x4*>(xb + static_cast<long long>(r1_s) * a.K + k32 * 32 + xc * 16));
        if (w_ok) {
            rw = __builtin_nontemporal_load(gl(reinterpret_cast<const u32x4*>(
                td + static_cast<long long>(k32 * 2 + w_ks) * a.stride_k + w_off)));
        }
    };
    auto stash = [&](int buf) {
        store_x32_swiz(sm.k.xs[buf], xr, xc, rx0);
        store_x32_swiz(sm.k.xs[buf], xr + 128, xc, rx1);
        if (w_ok) *reinterpret_cast<u32x4*>(sm.k.ws[buf] + w_idx * 4) = rw;
    };

    i32x8 dot[kW8MoeMT];
#pragma unroll
    for (int i = 0; i < kW8MoeMT; ++i) dot[i] = i32x8{};

    auto step32 = [&](int buf, int ks) {
        const i32x2 b0 = decode_mul24_i8<K2>(sm.k.ws[buf] + ks * kW16Words + wave * TW, lane);
#pragma unroll
        for (int i = 0; i < kW8MoeMT; ++i) {
            if (i < active_mt) {
                const i32x2 av = WmmaI8Mul24::load_a32(sm.k.xs[buf], 16 * i, ks, lane);
                dot[i] = WmmaI8Mul24::mma(av, b0, dot[i]);
            }
        }
    };

    fetch(0);
    stash(0);
    lds_barrier();
    for (int k32 = 0; k32 < n_k32; k32 += 2) {
        fetch(k32 + 1);
        step32(0, 0);
        step32(0, 1);
        stash(1);
        lds_barrier();
        if (k32 + 2 < n_k32) fetch(k32 + 2);
        step32(1, 0);
        step32(1, 1);
        if (k32 + 2 < n_k32) { stash(0); lds_barrier(); }
    }
    lds_barrier();

    if (tid < cnt) {
        sm.e.sc[tid] = kW8Scale * a.xd_scale[first + tid];
        sm.e.mem[tid] = a.members[first + tid];
    }
    lds_barrier();

    const int col = wave * 16 + c, col_base = nb * 128 + 4 * lane;
    float sv[4];
    load4_f16(a.svh_d, static_cast<long long>(e) * a.D + col_base, sv);
    static_for<0, kW8MoeMT>([&]<int i>() {
        if (i < active_mt) {
            constexpr int eb = i & 1;
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int rr = 16 * i + 8 * h + r;
                sm.e.epi[eb][8 * h + r][col] = sm.e.sc[rr] * static_cast<float>(dot[i][r]);
            }
            lds_barrier();
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int rloc = wave + p * 8;
                const int row = i * 16 + rloc;
                if (row < cnt) {
                    const f32x4 u4 = *reinterpret_cast<const f32x4*>(&sm.e.epi[eb][rloc][4 * lane]);
                    float v[4] = {u4[0], u4[1], u4[2], u4[3]};
                    fwht128(v, lane);
                    float o4[4] = {v[0] * kHadScale * sv[0], v[1] * kHadScale * sv[1],
                                   v[2] * kHadScale * sv[2], v[3] * kHadScale * sv[3]};
                    store4_out(a.y, a.y_kind, static_cast<long long>(sm.e.mem[row]) * a.D + col_base, o4);
                }
            }
        }
    });
#else
    (void)a;
    __builtin_trap();
#endif
}
