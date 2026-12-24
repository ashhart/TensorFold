// Prefill FP16 WMMA Dense & Grouped MoE for mul24 (exact FP16 activations for KL & fallback).

struct Exl3M24DenseF16Args {
    const __half* xh;
    const uint32_t* T;
    long long stride_k;
    long long stride_nb;
    const __half* svh;
    void* y;
    int y_kind;
    int M;
    int K;
    int N;
    int m0;
    int m_count;
    int nb0;
};

template <int K2>
__device__ __forceinline__ void m24_dense_f16_body(const Exl3M24DenseF16Args& a) {
#if TF_DEVICE_WMMA_GFX12
    constexpr int TW = 4 * K2;
    constexpr int kTileWVec4 = K2;
    constexpr int kEpiRows = 32;
    int bx, by;
    band_tile(bx, by);
    const int nb = a.nb0 + bx;
    const int block_row0 = a.m0 + by * kDenBM;
    const int rows_end = min(a.M, a.m0 + a.m_count);
    const int block_cnt = min(kDenBM, rows_end - block_row0);
    if (block_cnt <= 0 || nb * 128 >= a.N) return;

    union StageMem {
        struct {
            u32x4 sa[2][kDenBM][2];
            u32x4 sw[2][8][32];
            uint32_t ws[8][TW];
        } k;
        float epi[kEpiRows][kDenLDE];
    };
    __shared__ __attribute__((aligned(16))) StageMem sm;

    const int tid = threadIdx.x;
    const int wave = uniform_i32(tid >> 5);
    const int lane = tid & 31;
    const uint32_t* t_base = uniform_ptr(a.T + static_cast<long long>(nb) * a.stride_nb);
    const int col_base = nb * 128 + 4 * lane;
    const int steps = a.K >> 4;
    const int wa = uniform_i32(wave >> 1);
    const int ww = uniform_i32(wave & 1);
    const int khalf = lane >> 4, l15 = lane & 15;
    const bool w_ok = lane < kTileWVec4;
    const int wl = w_ok ? lane : 0;
    const uint32_t* w_base = t_base + wave * TW + wl * 4;

    const _Float16* x_base = reinterpret_cast<const _Float16*>(a.xh) + static_cast<long long>(block_row0) * a.K;
    const int xr0 = tid >> 1, xc = tid & 1;
    const int xr1 = xr0 + 128;
    const int s_col = xc ^ ((xr0 >> 2) & 1);
    const int a_col = khalf ^ ((l15 >> 2) & 1);
    const u32x4* xsrc0 = reinterpret_cast<const u32x4*>(x_base + static_cast<long long>(min(xr0, block_cnt - 1)) * a.K) + xc;
    const u32x4* xsrc1 = reinterpret_cast<const u32x4*>(x_base + static_cast<long long>(min(xr1, block_cnt - 1)) * a.K) + xc;
    const int arow0 = wa * 64 + l15;

    u32x4 rx0, rx1, rw;
    auto fetch = [&](int s) {
        rx0 = *gl(xsrc0 + s * 2);
        rx1 = *gl(xsrc1 + s * 2);
        if (w_ok) rw = *gl(reinterpret_cast<const u32x4*>(w_base + static_cast<long long>(s) * a.stride_k));
    };
    auto stash = [&](int buf) {
        sm.k.sa[buf][xr0][s_col] = rx0;
        sm.k.sa[buf][xr1][s_col] = rx1;
        uint32_t* wlane = sm.k.ws[wave];
        if (w_ok) *reinterpret_cast<u32x4*>(wlane + lane * 4) = rw;
        __builtin_amdgcn_wave_barrier();
        sm.k.sw[buf][wave][lane] = __builtin_bit_cast(u32x4, decode_mul24_f16<K2>(wlane, lane));
    };

    f32x8 acc[4][4];
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int t = 0; t < 4; ++t) acc[j][t] = f32x8{};

    auto mma_buf = [&](int buf) {
        f16x8 bw[4];
#pragma unroll
        for (int t = 0; t < 4; ++t) bw[t] = __builtin_bit_cast(f16x8, sm.k.sw[buf][ww * 4 + t][lane]);
        f16x8 vx0 = __builtin_bit_cast(f16x8, sm.k.sa[buf][arow0 + 0][a_col]);
        f16x8 vx1 = __builtin_bit_cast(f16x8, sm.k.sa[buf][arow0 + 16][a_col]);
#pragma unroll
        for (int t = 0; t < 4; ++t) acc[0][t] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(vx0, bw[t], acc[0][t]);
        vx0 = __builtin_bit_cast(f16x8, sm.k.sa[buf][arow0 + 32][a_col]);
#pragma unroll
        for (int t = 0; t < 4; ++t) acc[1][t] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(vx1, bw[t], acc[1][t]);
        vx1 = __builtin_bit_cast(f16x8, sm.k.sa[buf][arow0 + 48][a_col]);
#pragma unroll
        for (int t = 0; t < 4; ++t) acc[2][t] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(vx0, bw[t], acc[2][t]);
#pragma unroll
        for (int t = 0; t < 4; ++t) acc[3][t] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(vx1, bw[t], acc[3][t]);
    };

    fetch(0);
    stash(0);
    lds_barrier();
    for (int s = 0; s + 1 < steps; ++s) {
        const int buf = s & 1;
        const int nbuf = buf ^ 1;
        fetch(s + 1);
        mma_buf(buf);
        stash(nbuf);
        lds_barrier();
    }
    mma_buf((steps - 1) & 1);
    lds_barrier();

    float sv[4];
    load4_f16(a.svh, col_base, sv);
    const int epi_col = ww * 64 + l15;
    static_for<0, 8>([&]<int p>() {
        const int r0 = p * kEpiRows;
        if (r0 < block_cnt) {
            constexpr int p_wa = p >> 1;
            constexpr int p_j0 = (p & 1) * 2;
            if (wa == p_wa) {
#pragma unroll
                for (int dj = 0; dj < 2; ++dj) {
#pragma unroll
                    for (int t = 0; t < 4; ++t) {
#pragma unroll
                        for (int r = 0; r < 8; ++r)
                            sm.epi[dj * 16 + khalf * 8 + r][epi_col + t * 16] = acc[p_j0 + dj][t][r];
                    }
                }
            }
            lds_barrier();
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int rloc = wave + s * 8;
                const int row = r0 + rloc;
                if (row < block_cnt) {
                    const f32x4 u4 = *reinterpret_cast<const f32x4*>(&sm.epi[rloc][4 * lane]);
                    float v[4] = {u4[0], u4[1], u4[2], u4[3]};
                    fwht128(v, lane);
                    float o4[4] = {v[0] * kHadScale * sv[0], v[1] * kHadScale * sv[1],
                                   v[2] * kHadScale * sv[2], v[3] * kHadScale * sv[3]};
                    store4_out(a.y, a.y_kind, static_cast<long long>(block_row0 + row) * a.N + col_base, o4);
                }
            }
            lds_barrier();
        }
    });
#else
    (void)a;
    __builtin_trap();
#endif
}

struct Exl3M24MoeGuF16Args {
    const __half* xg;
    const __half* xu;
    const uint32_t* tg_base;
    const uint32_t* tu_base;
    const uint64_t* tg_ptrs;
    const uint64_t* tu_ptrs;
    long long stride_e;
    long long stride_k;
    long long stride_nb;
    const int* items;
    const int* item_count;
    const __half* svh_g;
    const __half* svh_u;
    const __half* suh_d;
    __half* xd;
    int K;
    int N;
    float limit;
    int act_mode;
    int item_start;
};

struct Exl3M24MoeDnF16Args {
    const __half* xd;
    const uint32_t* td_base;
    const uint64_t* td_ptrs;
    long long stride_e;
    long long stride_k;
    long long stride_nb;
    const int* items;
    const int* item_count;
    const int* members;
    const __half* svh_d;
    void* y;
    int y_kind;
    int K;
    int D;
    int item_start;
};

template <int K2>
__device__ __forceinline__ void m24_moe_gu_f16_body(const Exl3M24MoeGuF16Args& a) {
#if TF_DEVICE_WMMA_GFX12
    constexpr int TW = 4 * K2;
    constexpr int kBM = 128;
    constexpr int kMT = 8;
    constexpr int kLDA = 24;
    constexpr int kLDE = 132;
    const int nb = blockIdx.x;
    const int item = a.item_start + static_cast<int>(blockIdx.y);
    if (item >= uniform_i32(a.item_count[0])) return;
    const int e = uniform_i32(a.items[3 * item]);
    const int first = uniform_i32(a.items[3 * item + 1]);
    const int cnt = min(kBM, uniform_i32(a.items[3 * item + 2]));
    if (cnt <= 0) return;

    union StageMem {
        struct { _Float16 xs[2][2][kBM * kLDA]; uint32_t ws[2][16 * TW]; } k;
        float epi[2][16][kLDE];
    };
    __shared__ __attribute__((aligned(16))) StageMem sm;

    const int tid = threadIdx.x;
    const int wave = uniform_i32(tid >> 5);
    const int lane = tid & 31;
    const int mat = wave >> 2;
    const int wn = wave & 3;
    const bool shared_x = (a.xu == nullptr);
    const int xmat = shared_x ? 0 : mat;

    const uint32_t* tg = uniform_ptr((a.tg_ptrs ? reinterpret_cast<const uint32_t*>(a.tg_ptrs[e])
                                                : a.tg_base + static_cast<long long>(e) * a.stride_e) + nb * a.stride_nb);
    const uint32_t* tu = uniform_ptr((a.tu_ptrs ? reinterpret_cast<const uint32_t*>(a.tu_ptrs[e])
                                                : a.tu_base + static_cast<long long>(e) * a.stride_e) + nb * a.stride_nb);
    const int col_base = nb * 128 + 4 * lane;
    const int h = lane >> 4, c = lane & 15;
    const int steps = a.K >> 4;
    const int m_tiles = (cnt + 15) >> 4;

    const _Float16* xg_ptr = reinterpret_cast<const _Float16*>(a.xg) + static_cast<long long>(first) * a.K;
    const _Float16* xu_ptr = shared_x ? xg_ptr : (reinterpret_cast<const _Float16*>(a.xu) + static_cast<long long>(first) * a.K);
    const int xr = tid >> 1, xc = tid & 1;
    const bool x_ok = (xr < cnt);
    const u32x4* xg_src = reinterpret_cast<const u32x4*>(xg_ptr + static_cast<long long>(x_ok ? xr : 0) * a.K) + xc;
    const u32x4* xu_src = reinterpret_cast<const u32x4*>(xu_ptr + static_cast<long long>(x_ok ? xr : 0) * a.K) + xc;
    constexpr int kW16Vec4 = (8 * TW) / 4;
    const bool w_ok = tid < 2 * kW16Vec4;
    const int wm_t = (tid >= kW16Vec4) ? 1 : 0;
    const int woff_t = (tid - wm_t * kW16Vec4) * 4;
    const uint32_t* w_base = wm_t ? tu : tg;

    u32x4 rxg = {}, rxu = {}, rw = {};
    auto fetch = [&](int s) {
        const u32x4 z = {};
        rxg = x_ok ? *gl(xg_src + s * 2) : z;
        if (!shared_x) rxu = x_ok ? *gl(xu_src + s * 2) : z;
        if (w_ok) rw = *gl(reinterpret_cast<const u32x4*>(w_base + static_cast<long long>(s) * a.stride_k + woff_t));
    };
    auto stash = [&](int buf) {
        *reinterpret_cast<u32x4*>(sm.k.xs[buf][0] + xr * kLDA + xc * 8) = rxg;
        if (!shared_x) *reinterpret_cast<u32x4*>(sm.k.xs[buf][1] + xr * kLDA + xc * 8) = rxu;
        if (w_ok) *reinterpret_cast<u32x4*>(sm.k.ws[buf] + tid * 4) = rw;
    };

    f32x8 acc[kMT][2];
#pragma unroll
    for (int i = 0; i < kMT; ++i) { acc[i][0] = f32x8{}; acc[i][1] = f32x8{}; }

    fetch(0);
    stash(0);
    lds_barrier();
    for (int s = 0; s < steps; ++s) {
        const int buf = s & 1;
        if (s + 1 < steps) fetch(s + 1);
        const f16x8 b0 = decode_mul24_f16<K2>(sm.k.ws[buf] + (mat * 8 + wn * 2) * TW, lane);
        const f16x8 b1 = decode_mul24_f16<K2>(sm.k.ws[buf] + (mat * 8 + wn * 2 + 1) * TW, lane);
        const _Float16* xa = sm.k.xs[buf][xmat] + c * kLDA + 8 * h;
#pragma unroll
        for (int i = 0; i < kMT; ++i) {
            if (i < m_tiles) {
                const f16x8 av = *reinterpret_cast<const f16x8*>(xa + i * 16 * kLDA);
                acc[i][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av, b0, acc[i][0]);
                acc[i][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av, b1, acc[i][1]);
            }
        }
        if (s + 1 < steps) {
            stash(buf ^ 1);
            lds_barrier();
        }
    }
    lds_barrier();

    float svg[4], svu[4], sud[4];
    load4_f16(a.svh_g, static_cast<long long>(e) * a.N + col_base, svg);
    load4_f16(a.svh_u, static_cast<long long>(e) * a.N + col_base, svu);
    load4_f16(a.suh_d, static_cast<long long>(e) * a.N + col_base, sud);
    static_for<0, kMT>([&]<int i>() {
        if (i < m_tiles) {
#pragma unroll
            for (int t = 0; t < 2; ++t) {
                const int col = wn * 32 + t * 16 + c;
#pragma unroll
                for (int r = 0; r < 8; ++r) sm.epi[mat][8 * h + r][col] = acc[i][t][r];
            }
            lds_barrier();
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int rloc = wave + p * 8;
                const int row = i * 16 + rloc;
                if (row < cnt) {
                    const f32x4 ug = *reinterpret_cast<const f32x4*>(&sm.epi[0][rloc][4 * lane]);
                    const f32x4 uu = *reinterpret_cast<const f32x4*>(&sm.epi[1][rloc][4 * lane]);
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
                    store4_f16(a.xd, static_cast<long long>(first + row) * a.N + col_base, o4);
                }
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
__device__ __forceinline__ void m24_moe_dn_f16_body(const Exl3M24MoeDnF16Args& a) {
#if TF_DEVICE_WMMA_GFX12
    constexpr int TW = 4 * K2;
    constexpr int kBM = 128;
    constexpr int kMT = 8;
    constexpr int kLDA = 24;
    constexpr int kLDE = 132;
    const int nb = blockIdx.x;
    const int item = a.item_start + static_cast<int>(blockIdx.y);
    if (item >= uniform_i32(a.item_count[0])) return;
    const int e = uniform_i32(a.items[3 * item]);
    const int first = uniform_i32(a.items[3 * item + 1]);
    const int cnt = min(kBM, uniform_i32(a.items[3 * item + 2]));
    if (cnt <= 0) return;

    union StageMem {
        struct { _Float16 xs[2][kBM * kLDA]; uint32_t ws[2][8 * TW]; } k;
        struct { float epi[16][kLDE]; int mem[kBM]; } e;
    };
    __shared__ __attribute__((aligned(16))) StageMem sm;

    const int tid = threadIdx.x;
    const int wave = uniform_i32(tid >> 5);
    const int lane = tid & 31;
    const int h = lane >> 4, c = lane & 15;
    const uint32_t* td = uniform_ptr((a.td_ptrs ? reinterpret_cast<const uint32_t*>(a.td_ptrs[e])
                                                : a.td_base + static_cast<long long>(e) * a.stride_e) + nb * a.stride_nb);
    const int col_base = nb * 128 + 4 * lane;
    const int steps = a.K >> 4;
    const int m_tiles = (cnt + 15) >> 4;

    const _Float16* xd_ptr = reinterpret_cast<const _Float16*>(a.xd) + static_cast<long long>(first) * a.K;
    const int xr = tid >> 1, xc = tid & 1;
    const bool x_ok = (xr < cnt);
    const u32x4* xd_src = reinterpret_cast<const u32x4*>(xd_ptr + static_cast<long long>(x_ok ? xr : 0) * a.K) + xc;
    const bool w_ok = tid < (8 * TW) / 4;

    u32x4 rxd = {}, rw = {};
    auto fetch = [&](int s) {
        const u32x4 z = {};
        rxd = x_ok ? *gl(xd_src + s * 2) : z;
        if (w_ok) rw = *gl(reinterpret_cast<const u32x4*>(td + static_cast<long long>(s) * a.stride_k + tid * 4));
    };
    auto stash = [&](int buf) {
        *reinterpret_cast<u32x4*>(sm.k.xs[buf] + xr * kLDA + xc * 8) = rxd;
        if (w_ok) *reinterpret_cast<u32x4*>(sm.k.ws[buf] + tid * 4) = rw;
    };

    f32x8 acc[kMT];
#pragma unroll
    for (int i = 0; i < kMT; ++i) acc[i] = f32x8{};

    fetch(0);
    stash(0);
    lds_barrier();
    for (int s = 0; s < steps; ++s) {
        const int buf = s & 1;
        if (s + 1 < steps) fetch(s + 1);
        const f16x8 bw = decode_mul24_f16<K2>(sm.k.ws[buf] + wave * TW, lane);
        const _Float16* xa = sm.k.xs[buf] + c * kLDA + 8 * h;
#pragma unroll
        for (int i = 0; i < kMT; ++i) {
            if (i < m_tiles) {
                const f16x8 av = *reinterpret_cast<const f16x8*>(xa + i * 16 * kLDA);
                acc[i] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(av, bw, acc[i]);
            }
        }
        if (s + 1 < steps) {
            stash(buf ^ 1);
            lds_barrier();
        }
    }
    lds_barrier();

    if (tid < cnt) sm.e.mem[tid] = a.members[first + tid];
    lds_barrier();
    float sv[4];
    load4_f16(a.svh_d, static_cast<long long>(e) * a.D + col_base, sv);
    const int col = wave * 16 + c;
    static_for<0, kMT>([&]<int i>() {
        if (i < m_tiles) {
#pragma unroll
            for (int r = 0; r < 8; ++r) sm.e.epi[8 * h + r][col] = acc[i][r];
            lds_barrier();
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int rloc = wave + p * 8;
                const int row = i * 16 + rloc;
                if (row < cnt) {
                    const f32x4 u4 = *reinterpret_cast<const f32x4*>(&sm.e.epi[rloc][4 * lane]);
                    float v[4] = {u4[0], u4[1], u4[2], u4[3]};
                    fwht128(v, lane);
                    float o4[4] = {v[0] * kHadScale * sv[0], v[1] * kHadScale * sv[1],
                                   v[2] * kHadScale * sv[2], v[3] * kHadScale * sv[3]};
                    store4_out(a.y, a.y_kind, static_cast<long long>(sm.e.mem[row]) * a.D + col_base, o4);
                }
            }
            lds_barrier();
        }
    });
#else
    (void)a;
    __builtin_trap();
#endif
}
