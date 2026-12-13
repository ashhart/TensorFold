// Fused 128M x 256N x 32K Gate+Up fallback for EXL3-INT8 (mul24) large-context MoE prefill.

#pragma once

// Fused 128M x 256N x 32K Gate+Up INT8 WMMA for mul24 K2==8 (512T = 8 Gate + 8 Up waves, 48 KiB LDS, bx = nb_pair*2 + m_half).
__device__ __forceinline__ void m24_moe_gu_fused_i8_k8_body(const Exl3W4A8MoeGateUpArgs& a) {
#if TF_DEVICE_WMMA_GFX12
    const int bx = static_cast<int>(blockIdx.x);
    const int nb_pair = bx >> 1;
    const int m_half = bx & 1;
    const int n_nb = a.N >> 7;
    const int nb0 = nb_pair * 2;
    if (nb0 >= n_nb) return;
    const int nb1 = min(nb0 + 1, n_nb - 1);
    const bool has_nb1 = (nb0 + 1) < n_nb;

    const int item = a.item_start + static_cast<int>(blockIdx.y);
    if (item >= uniform_i32(a.item_count[0])) return;
    const int e = uniform_i32(a.items[3 * item]);
    const int item_first = uniform_i32(a.items[3 * item + 1]);
    const int item_cnt = min(kW8MoeBM, uniform_i32(a.items[3 * item + 2]));
    const int m_off = m_half * 128;
    const int cnt = min(128, item_cnt - m_off);
    if (cnt <= 0) return;
    const int first = item_first + m_off;

    union StageMem {
        struct { int8_t xs[2][2][128 * 32]; uint32_t ws[2][2][2][1024]; } k;
        struct { float epi[2][2][16][kW8LDE]; float sc[2][128]; } e;
    };
    __shared__ __attribute__((aligned(16))) StageMem sm;

    const int tid = static_cast<int>(threadIdx.x);
    const int wave = uniform_i32(tid >> 5);
    const int lane = tid & 31, h = lane >> 4, l15 = lane & 15;
    const int mat = wave >> 3;        // 0 = Gate (waves 0..7), 1 = Up (waves 8..15)
    const int w8 = wave & 7;          // 0..7 within mat
    const int wm = w8 >> 2;           // 0..1 (2 x 64M = 128M)
    const int wn = w8 & 3;            // 0..3 (4 x 64N = 256N = 2 N-blocks)
    const int b_nb_w = wn >> 1;       // 0..1 N-block within pair
    const int n_k32 = a.K >> 5;

    const bool use_u = (mat != 0) && (a.xu_q != nullptr);
    const int8_t* xq_m = uniform_ptr((use_u ? a.xu_q : a.xg_q) + static_cast<long long>(first) * a.K);
    const int t256 = tid & 255;
    const int a_row = t256 >> 1, a_half = t256 & 1;
    const uint32_t xoff = static_cast<uint32_t>(min(a_row, cnt - 1)) * static_cast<uint32_t>(a.K) +
                          static_cast<uint32_t>(a_half * 16);

    const uint64_t* t_ptrs = mat ? a.tu_ptrs : a.tg_ptrs;
    const uint32_t* t_base = mat ? a.tu_base : a.tg_base;
    const uint32_t* t_exp = uniform_ptr(t_ptrs ? reinterpret_cast<const uint32_t*>(t_ptrs[e])
                                               : t_base + static_cast<long long>(e) * a.stride_e);
    const uint32_t* t_w0 = uniform_ptr(t_exp + static_cast<long long>(nb0) * a.stride_nb + w8 * 32);
    const uint32_t* t_w1 = uniform_ptr(t_exp + static_cast<long long>(nb1) * a.stride_nb + w8 * 32);

    i32x8 acc[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = i32x8{};

    u32x4 rx;
    uint32_t e0, o0, e1, o1;
    auto fetch = [&](int k32) {
        rx = *gl(reinterpret_cast<const u32x4*>(xq_m + xoff + static_cast<long long>(k32) * 32));
        const long long k_off = static_cast<long long>(2 * k32) * a.stride_k;
        e0 = __builtin_nontemporal_load(gl(t_w0 + k_off + lane));
        o0 = __builtin_nontemporal_load(gl(t_w0 + k_off + a.stride_k + lane));
        e1 = __builtin_nontemporal_load(gl(t_w1 + k_off + lane));
        o1 = __builtin_nontemporal_load(gl(t_w1 + k_off + a.stride_k + lane));
    };
    auto stash = [&](int buf) {
        *reinterpret_cast<u32x2*>(sm.k.xs[buf][mat] + i8c_a_off(a_row, 0) + a_half * 8) = u32x2{rx[0], rx[1]};
        *reinterpret_cast<u32x2*>(sm.k.xs[buf][mat] + i8c_a_off(a_row, 1) + a_half * 8) = u32x2{rx[2], rx[3]};
        const i32x2 b00 = decode_mul24_i8_k8_words(__shfl(e0, (lane - 1) & 31, 32), e0);
        const i32x2 b01 = decode_mul24_i8_k8_words(__shfl(o0, (lane - 1) & 31, 32), o0);
        *reinterpret_cast<u32x4*>(sm.k.ws[buf][mat][0] + (w8 * 32 + lane) * 4) = u32x4{
            static_cast<uint32_t>(b00[0]), static_cast<uint32_t>(b00[1]),
            static_cast<uint32_t>(b01[0]), static_cast<uint32_t>(b01[1]),
        };
        const i32x2 b10 = decode_mul24_i8_k8_words(__shfl(e1, (lane - 1) & 31, 32), e1);
        const i32x2 b11 = decode_mul24_i8_k8_words(__shfl(o1, (lane - 1) & 31, 32), o1);
        *reinterpret_cast<u32x4*>(sm.k.ws[buf][mat][1] + (w8 * 32 + lane) * 4) = u32x4{
            static_cast<uint32_t>(b10[0]), static_cast<uint32_t>(b10[1]),
            static_cast<uint32_t>(b11[0]), static_cast<uint32_t>(b11[1]),
        };
    };

    const int a_lane = i8c_a_off(wm * 64 + l15, h);
    const int b_lane = (((wn & 1) * 4) * 32 + lane) * 4;
    auto compute_buf = [&](int buf) {
        const int8_t* xa = sm.k.xs[buf][mat] + a_lane;
        const uint32_t* wb = sm.k.ws[buf][mat][b_nb_w] + b_lane;
        u32x4 a_reg[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) a_reg[i] = *reinterpret_cast<const u32x4*>(xa + i * 512);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const u32x4 b = *reinterpret_cast<const u32x4*>(wb + j * 128);
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const i32x2 bk = {static_cast<int>(b[2 * ks]), static_cast<int>(b[2 * ks + 1])};
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const i32x2 ak = {static_cast<int>(a_reg[i][2 * ks]), static_cast<int>(a_reg[i][2 * ks + 1])};
                    acc[i][j] = WmmaI8Mul24::mma(ak, bk, acc[i][j]);
                }
            }
        }
    };

    fetch(0);
    stash(0);
    lds_barrier();
    for (int k32 = 0; k32 < n_k32; k32 += 2) {
        if (k32 + 1 < n_k32) fetch(k32 + 1);
        compute_buf(0);
        if (k32 + 1 < n_k32) {
            stash(1);
            lds_barrier();
            if (k32 + 2 < n_k32) fetch(k32 + 2);
            compute_buf(1);
            if (k32 + 2 < n_k32) {
                stash(0);
                lds_barrier();
            }
        }
    }
    lds_barrier();

    if (t256 < 128) {
        const float* xsc = use_u ? a.xu_scale : a.xg_scale;
        sm.e.sc[mat][t256] = (t256 < cnt) ? (kW8Scale * xsc[first + t256]) : 0.f;
    }
    const int e_nb_sel = wave >> 3;
    const int e_w8 = wave & 7;
    const int col_base = (e_nb_sel ? nb1 : nb0) * 128 + 4 * lane;
    const long long eoff = static_cast<long long>(e) * a.N + col_base;
    const h4 svg_h = *gl(reinterpret_cast<const h4*>(a.svh_g + eoff));
    const h4 svu_h = *gl(reinterpret_cast<const h4*>(a.svh_u + eoff));
    const h4 sud_h = *gl(reinterpret_cast<const h4*>(a.suh_d + eoff));
    const float svg[4] = {static_cast<float>(svg_h[0]), static_cast<float>(svg_h[1]),
                          static_cast<float>(svg_h[2]), static_cast<float>(svg_h[3])};
    const float svu[4] = {static_cast<float>(svu_h[0]), static_cast<float>(svu_h[1]),
                          static_cast<float>(svu_h[2]), static_cast<float>(svu_h[3])};
    const float sud[4] = {static_cast<float>(sud_h[0]), static_cast<float>(sud_h[1]),
                          static_cast<float>(sud_h[2]), static_cast<float>(sud_h[3])};
    uint16_t* xd_bf16 = static_cast<uint16_t*>(a.xd);
    lds_barrier();

#pragma unroll
    for (int g = 0; g < 2; ++g) {
        if (64 * g >= cnt) break;
#pragma unroll
        for (int ti = 0; ti < 4; ++ti) {
            const int row0 = 64 * g + 16 * ti;
            if (row0 >= cnt) break;
            if (g > 0 || ti > 0) lds_barrier();
            if (wm == g) {
                const int rbase = row0 + 8 * h;
                const f32x4 sc0 = *reinterpret_cast<const f32x4*>(sm.e.sc[mat] + rbase);
                const f32x4 sc1 = *reinterpret_cast<const f32x4*>(sm.e.sc[mat] + rbase + 4);
                const float scv[8] = {sc0[0], sc0[1], sc0[2], sc0[3], sc1[0], sc1[1], sc1[2], sc1[3]};
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int col = (wn & 1) * 64 + j * 16 + l15;
#pragma unroll
                    for (int r = 0; r < 8; ++r)
                        sm.e.epi[b_nb_w][mat][8 * h + r][col] = scv[r] * static_cast<float>(acc[ti][j][r]);
                }
            }
            lds_barrier();
            if (e_nb_sel == 0 || has_nb1) {
#pragma clang loop unroll(disable)
                for (int p = 0; p < 2; ++p) {
                    const int rloc = e_w8 + 8 * p;
                    const int row = row0 + rloc;
                    if (row < cnt) {
                        const f32x4 ug = *reinterpret_cast<const f32x4*>(&sm.e.epi[e_nb_sel][0][rloc][4 * lane]);
                        const f32x4 uu = *reinterpret_cast<const f32x4*>(&sm.e.epi[e_nb_sel][1][rloc][4 * lane]);
                        float vg[4] = {ug[0], ug[1], ug[2], ug[3]};
                        float vu[4] = {uu[0], uu[1], uu[2], uu[3]};
                        fwht128(vg, lane);
                        fwht128(vu, lane);
                        float vd[4];
#pragma unroll
                        for (int j = 0; j < 4; ++j)
                            vd[j] = swiglu_act(vg[j] * kHadScale * svg[j], vu[j] * kHadScale * svu[j], a.limit, a.act_mode) * sud[j];
                        fwht128(vd, lane);
                        const uint32_t lo = static_cast<uint32_t>(bf16_bits(vd[0] * kHadScale)) |
                                            (static_cast<uint32_t>(bf16_bits(vd[1] * kHadScale)) << 16);
                        const uint32_t hi = static_cast<uint32_t>(bf16_bits(vd[2] * kHadScale)) |
                                            (static_cast<uint32_t>(bf16_bits(vd[3] * kHadScale)) << 16);
                        __builtin_nontemporal_store(
                            u32x2{lo, hi},
                            reinterpret_cast<u32x2*>(xd_bf16 + static_cast<long long>(first + row) * a.N + col_base));
                    }
                }
            }
        }
    }
#else
    (void)a;
    __builtin_trap();
#endif
}
