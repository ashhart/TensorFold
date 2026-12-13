// Grouped MoE prefill for EXL3-INT8 (mul24): 256x256x64 wide core (512T, 64 KiB LDS) for K2 in {8, 12}, plus BF16 silu+rot_in and token-outer rot_in.

#pragma once

#if TF_DEVICE_WMMA_GFX12

// 256M x 256N x 64K double-buffered signed x signed INT8 WMMA core for mul24 K2 in {8, 12} (raw or N-block-major layout, 512T).
template <int K2, bool SkipTail = true, typename KMem>
__device__ __forceinline__ void m24_moe_256x256_bk64(
    KMem& km, const int8_t* xq, const uint32_t* t_nb0, const uint32_t* t_nb1, long long stride_k,
    int first, int cnt, int K, i32x8 (&acc)[4][4], int tid, int wave, int lane) {
    constexpr int TW = 4 * K2;
    const int h = lane >> 4, l15 = lane & 15;
    const int wm = wave >> 2, wn = wave & 3;
    const int n_k32 = K >> 5;

    const int a_row = tid >> 1, a_half = tid & 1;
    const int8_t* x_tile = uniform_ptr(xq + static_cast<long long>(first) * K);
    const uint32_t xoff = static_cast<uint32_t>(min(a_row, cnt - 1)) * static_cast<uint32_t>(K) +
                          static_cast<uint32_t>(a_half * 16);

    const int w_nb_sel = wave >> 3, w_tile = wave & 7;
    const uint32_t* t_w = uniform_ptr((w_nb_sel ? t_nb1 : t_nb0) + w_tile * TW);
    const uint32_t lhi_off = static_cast<uint32_t>(32 + (lane & 15));

    u32x4 rx;
    uint32_t we0, wo0, we1 = 0u, wo1 = 0u;
    auto fetch32 = [&](int k32) {
        const int8_t* x_base = uniform_ptr(x_tile + static_cast<long long>(k32) * 32);
        rx = *gl(reinterpret_cast<const u32x4*>(x_base + xoff));
        const uint32_t* w0 = uniform_ptr(t_w + static_cast<long long>(2 * k32) * stride_k);
        const uint32_t* w1 = uniform_ptr(w0 + stride_k);
        we0 = __builtin_nontemporal_load(gl(w0 + static_cast<uint32_t>(lane)));
        wo0 = __builtin_nontemporal_load(gl(w1 + static_cast<uint32_t>(lane)));
        if constexpr (K2 == 12) {
            we1 = __builtin_nontemporal_load(gl(w0 + lhi_off));
            wo1 = __builtin_nontemporal_load(gl(w1 + lhi_off));
        }
    };
    auto stash32 = [&](int buf, int s) {
        *reinterpret_cast<u32x2*>(km.xs[buf][s] + i8c_a_off(a_row, 0) + a_half * 8) = u32x2{rx[0], rx[1]};
        *reinterpret_cast<u32x2*>(km.xs[buf][s] + i8c_a_off(a_row, 1) + a_half * 8) = u32x2{rx[2], rx[3]};
        if constexpr (K2 == 8) {
            const i32x2 b0 = decode_mul24_i8_k8_words(__shfl(we0, (lane - 1) & 31, 32), we0);
            const i32x2 b1 = decode_mul24_i8_k8_words(__shfl(wo0, (lane - 1) & 31, 32), wo0);
            *reinterpret_cast<u32x4*>(km.ws[buf][s][w_nb_sel] + (w_tile * 32 + lane) * 4) = u32x4{
                static_cast<uint32_t>(b0[0]), static_cast<uint32_t>(b0[1]),
                static_cast<uint32_t>(b1[0]), static_cast<uint32_t>(b1[1]),
            };
        } else {
            int l_k12 = lane;
            asm volatile("" : "+v"(l_k12));
            uint32_t* wdst = km.ws[buf][s][w_nb_sel] + (w_tile * 32 + l_k12) * 4;
            const i32x2 b0 = decode_mul24_i8_k12_words(we0, we1, l_k12);
            *reinterpret_cast<u32x2*>(wdst) = u32x2{static_cast<uint32_t>(b0[0]), static_cast<uint32_t>(b0[1])};
            const i32x2 b1 = decode_mul24_i8_k12_words(wo0, wo1, l_k12);
            *reinterpret_cast<u32x2*>(wdst + 2) = u32x2{static_cast<uint32_t>(b1[0]), static_cast<uint32_t>(b1[1])};
        }
    };

    const int a_lane = i8c_a_off(wm * 64 + l15, h);
    const int b_nb_w = wn >> 1;
    const int b_lane = (((wn & 1) * 4) * 32 + lane) * 4;
    const int active_i = SkipTail ? uniform_i32((wm * 64 >= cnt) ? 0 : min(4, (cnt - wm * 64 + 15) >> 4)) : 4;
    auto compute_sub = [&](int buf, int s) {
        if constexpr (SkipTail) {
            if (active_i == 0) return;
        }
        const int8_t* xa = km.xs[buf][s] + a_lane;
        const uint32_t* wb = km.ws[buf][s][b_nb_w] + b_lane;
        u32x4 a_reg[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (!SkipTail || i < active_i) a_reg[i] = *reinterpret_cast<const u32x4*>(xa + i * 512);
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const u32x4 b = *reinterpret_cast<const u32x4*>(wb + j * 128);
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const i32x2 bk = {static_cast<int>(b[2 * ks]), static_cast<int>(b[2 * ks + 1])};
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    if (!SkipTail || i < active_i) {
                        const i32x2 ak = {static_cast<int>(a_reg[i][2 * ks]), static_cast<int>(a_reg[i][2 * ks + 1])};
                        acc[i][j] = WmmaI8Mul24::mma(ak, bk, acc[i][j]);
                    }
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
}
#endif  // TF_DEVICE_WMMA_GFX12

// Split MoE Gate/Up (writes FP32 g_out/u_out for zero overflow): 256x256x64 wide for both K2==8 and K2==12.
template <int K2>
__device__ __forceinline__ void m24_moe_gu_split_i8_body(const Exl3W4A8MoeGateUpSplitArgs& a) {
#if TF_DEVICE_WMMA_GFX12
    const int n_nb = a.N >> 7;
    const int bx = static_cast<int>(blockIdx.x);
    const int item = a.item_start + static_cast<int>(blockIdx.y);
    if (item >= uniform_i32(a.item_count[0])) return;
    const int e = uniform_i32(a.items[3 * item]);
    const int first = uniform_i32(a.items[3 * item + 1]);
    const int cnt = min(kW8MoeBM, uniform_i32(a.items[3 * item + 2]));
    if (cnt <= 0) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int wave = uniform_i32(tid >> 5);
    const int lane = tid & 31, h = lane >> 4, c = lane & 15;

    const int pairs_nb = (n_nb + 1) >> 1;
    const int mat = uniform_i32((bx >= pairs_nb) ? 1 : 0);
    const int pair = mat ? (bx - pairs_nb) : bx;
    const int nb0 = pair * 2;
    if (nb0 >= n_nb) return;
    const int nb1 = min(nb0 + 1, n_nb - 1);
    const bool has_nb1 = (nb0 + 1) < n_nb;

    union StageMem {
        struct { int8_t xs[2][2][256 * 32]; uint32_t ws[2][2][2][1024]; } k;
        struct { float epi[2][32][kW8LDE]; float sc[256]; } e;
    };
    __shared__ __attribute__((aligned(16))) StageMem sm;

    const bool use_u = (mat != 0) && (a.xu_q != nullptr);
    const int8_t* xq = use_u ? a.xu_q : a.xg_q;
    const uint64_t* t_ptrs = mat ? a.tu_ptrs : a.tg_ptrs;
    const uint32_t* t_base = mat ? a.tu_base : a.tg_base;
    const uint32_t* t_exp = uniform_ptr(t_ptrs ? reinterpret_cast<const uint32_t*>(t_ptrs[e])
                                               : t_base + static_cast<long long>(e) * a.stride_e);
    const uint32_t* t_nb0 = t_exp + static_cast<long long>(nb0) * a.stride_nb;
    const uint32_t* t_nb1 = t_exp + static_cast<long long>(nb1) * a.stride_nb;

    i32x8 acc[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = i32x8{};

    m24_moe_256x256_bk64<K2>(sm.k, xq, t_nb0, t_nb1, a.stride_k, first, cnt, a.K, acc, tid, wave, lane);
    lds_barrier();

    const float* xsc = ((mat != 0) && (a.xu_q != nullptr)) ? a.xu_scale : a.xg_scale;
    const __half* svh = mat ? a.svh_u : a.svh_g;
    if (tid < 256) sm.e.sc[tid] = (tid < cnt) ? (kW8Scale * xsc[first + tid]) : 0.f;
    lds_barrier();

    const int wm = wave >> 2, wn = wave & 3, b_nb_w = wn >> 1;
    const int e_nb_sel = wave >> 3, e_w8 = wave & 7;
    const int col_base = (e_nb_sel ? nb1 : nb0) * 128 + 4 * lane;
    const h4 sv_h = *gl(reinterpret_cast<const h4*>(svh + static_cast<long long>(e) * a.N + col_base));
    const float sv[4] = {static_cast<float>(sv_h[0]), static_cast<float>(sv_h[1]),
                         static_cast<float>(sv_h[2]), static_cast<float>(sv_h[3])};
    void* dst_base = mat ? a.u_out : a.g_out;
    const long long dst_stride = static_cast<long long>(a.N);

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
                    const int col = (wn & 1) * 64 + j * 16 + c;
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
                        __builtin_nontemporal_store(f32x4{o4[0], o4[1], o4[2], o4[3]}, reinterpret_cast<f32x4*>(static_cast<float*>(dst_base) + static_cast<long long>(first + row) * dst_stride + col_base));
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

// Zero-overflow BF16 SwiGLU + suh_d + FWHT + per-row INT8 quantizer for split MoE Gate/Up -> Down.
__device__ __forceinline__ void m24_moe_silu_rot_in_bf16_body(const Exl3W4A8MoeSiluRotArgs& a) {
#if TF_DEVICE_WMMA_GFX12
    __shared__ __attribute__((aligned(16))) __half s_suh[512];
    const int item = a.item_start + static_cast<int>(blockIdx.y);
    if (item >= uniform_i32(a.item_count[0])) return;
    const int e = uniform_i32(a.items[3 * item]);
    const int first = uniform_i32(a.items[3 * item + 1]);
    const int cnt = uniform_i32(a.items[3 * item + 2]);
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    const int chunks = a.N >> 7;
    const long long eoff = static_cast<long long>(e) * a.N;
    if (chunks <= 4) {
        const int n_v4 = a.N >> 3;
        if (tid < n_v4) *reinterpret_cast<u32x4*>(s_suh + tid * 8) = *gl(reinterpret_cast<const u32x4*>(a.suh_d + eoff) + tid);
        lds_barrier();
    }
    const int r = static_cast<int>(blockIdx.x) * 8 + wave;
    if (r >= cnt) return;
    const long long base = static_cast<long long>(first + r) * a.N;
    float reg[4][4], amax = 0.f;
    if (chunks <= 4) {
        f32x4 rg[4], ru[4];
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            if (c < chunks) {
                const int col = c * 128 + 4 * lane;
                rg[c] = __builtin_nontemporal_load(gl(reinterpret_cast<const f32x4*>(static_cast<const float*>(a.g_in) + base + col)));
                ru[c] = __builtin_nontemporal_load(gl(reinterpret_cast<const f32x4*>(static_cast<const float*>(a.u_in) + base + col)));
            }
        }
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            if (c < chunks) {
                const int col = c * 128 + 4 * lane;
                float gv[4] = {rg[c][0], rg[c][1], rg[c][2], rg[c][3]};
                float uv[4] = {ru[c][0], ru[c][1], ru[c][2], ru[c][3]};
                float sv[4], v[4];
                const h4 sh = *reinterpret_cast<const h4*>(s_suh + col);
                sv[0] = static_cast<float>(sh[0]); sv[1] = static_cast<float>(sh[1]);
                sv[2] = static_cast<float>(sh[2]); sv[3] = static_cast<float>(sh[3]);
#pragma unroll
                for (int j = 0; j < 4; ++j) v[j] = swiglu_act(gv[j], uv[j], a.limit, a.act_mode) * sv[j];
                fwht128(v, lane);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    reg[c][j] = bf16r(v[j] * kHadScale);
                    amax = fmaxf(amax, fabsf(reg[c][j]));
                }
            }
        }
    } else {
        for (int c = 0; c < chunks; ++c) {
            const int col = c * 128 + 4 * lane;
            float gv[4], uv[4], sv[4], v[4];
            load4(a.g_in, 0, base + col, gv);
            load4(a.u_in, 0, base + col, uv);
            load4_f16(a.suh_d, eoff + col, sv);
#pragma unroll
            for (int j = 0; j < 4; ++j) v[j] = swiglu_act(gv[j], uv[j], a.limit, a.act_mode) * sv[j];
            fwht128(v, lane);
#pragma unroll
            for (int j = 0; j < 4; ++j) amax = fmaxf(amax, fabsf(bf16r(v[j] * kHadScale)));
        }
    }
    amax = wave_max_f32(amax);
    const float sc = amax > 0.f ? (amax * (1.f / 127.f)) : 0.f;
    const float inv = amax > 0.f ? (127.f / amax) : 0.f;
    int qs = 0;
    if (chunks <= 4) {
#pragma unroll
        for (int c = 0; c < 4; ++c)
            if (c < chunks) *reinterpret_cast<uint32_t*>(a.dst_q + base + c * 128 + 4 * lane) = quant4_i8(reg[c], inv, qs);
    } else {
        for (int c = 0; c < chunks; ++c) {
            const int col = c * 128 + 4 * lane;
            float gv[4], uv[4], sv[4], v[4];
            load4(a.g_in, 0, base + col, gv);
            load4(a.u_in, 0, base + col, uv);
            load4_f16(a.suh_d, eoff + col, sv);
#pragma unroll
            for (int j = 0; j < 4; ++j) v[j] = swiglu_act(gv[j], uv[j], a.limit, a.act_mode) * sv[j];
            fwht128(v, lane);
            float o4[4] = {bf16r(v[0] * kHadScale), bf16r(v[1] * kHadScale), bf16r(v[2] * kHadScale), bf16r(v[3] * kHadScale)};
            *reinterpret_cast<uint32_t*>(a.dst_q + base + col) = quant4_i8(o4, inv, qs);
        }
    }
    if (lane == 0) {
        a.dst_scale[first + r] = sc;
        a.dst_sum[first + r] = 0.f;
    }
#else
    (void)a;
    __builtin_trap();
#endif
}

// MoE Down with split int32/int64 atomic accumulation (512T K2==8, 256T K2==12) and 4-wave (128T) token-outer MoE rot_in.
__device__ __forceinline__ void m24_moe_rot_in_tok_body(const Exl3W4A8MoeRotInTokArgs& a) {
    __shared__ float s_max[2][2][4];
    const int tok = a.m0 + static_cast<int>(blockIdx.x);
    if (tok >= a.M) return;
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int n_kb = a.K >> 7;
    const uint16_t* xb = static_cast<const uint16_t*>(a.x) + static_cast<long long>(tok) * a.K;
    const bool has_u = (a.xu_q != nullptr);

    u32x2 rx[4];
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int kb = wave + 4 * p;
        if (kb < n_kb) rx[p] = *gl(reinterpret_cast<const u32x2*>(xb + kb * 128 + 4 * lane));
    }

    auto emit_one = [&](const __half* suh, long long e_off, int8_t* xq, float* xsc, int dst_r, int sb, int m_idx) {
        const long long dst = static_cast<long long>(dst_r) * a.K;
        float reg[4][4], mg = 0.f;
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int kb = wave + 4 * p;
            if (kb < n_kb) {
                const int col = kb * 128 + 4 * lane;
                float sv[4];
                load4_f16(suh, e_off + col, sv);
                float v[4] = {
                    __uint_as_float((rx[p][0] & 0xffffu) << 16) * sv[0],
                    __uint_as_float(rx[p][0] & 0xffff0000u) * sv[1],
                    __uint_as_float((rx[p][1] & 0xffffu) << 16) * sv[2],
                    __uint_as_float(rx[p][1] & 0xffff0000u) * sv[3],
                };
                fwht128(v, lane);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    reg[p][j] = v[j] * kHadScale;
                    mg = fmaxf(mg, fabsf(reg[p][j]));
                }
            }
        }
        mg = wave_max_f32(mg);
        if (lane == 0) s_max[sb][m_idx][wave] = mg;
        lds_barrier();
        const float am = fmaxf(fmaxf(s_max[sb][m_idx][0], s_max[sb][m_idx][1]),
                               fmaxf(s_max[sb][m_idx][2], s_max[sb][m_idx][3]));
        const float sc = am > 0.f ? (am * (1.f / 127.f)) : 0.f;
        const float inv = am > 0.f ? (127.f / am) : 0.f;
        int dummy = 0;
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int kb = wave + 4 * p;
            if (kb < n_kb) {
                const long long col = static_cast<long long>(kb) * 128 + 4 * lane;
                __builtin_nontemporal_store(quant4_i8(reg[p], inv, dummy), reinterpret_cast<uint32_t*>(xq + dst + col));
            }
        }
        if (wave == 0 && lane == 0) xsc[dst_r] = sc;
    };

    int iter = 0;
    for (int s = 0; s < a.top_k; ++s) {
        const long long p_idx = static_cast<long long>(tok) * a.pick_stride + s;
        const int dst_r = uniform_i32(a.inv_pos[p_idx]);
        if (dst_r < 0) continue;
        const int e = uniform_i32(a.pick[p_idx]);
        if (static_cast<unsigned>(e) >= static_cast<unsigned>(a.experts)) continue;
        const int sb = (iter++) & 1;
        const long long e_off = static_cast<long long>(e) * a.K;
        emit_one(a.suh_g, e_off, a.xg_q, a.xg_scale, dst_r, sb, 0);
        if (has_u) emit_one(a.suh_u, e_off, a.xu_q, a.xu_scale, dst_r, sb, 1);
    }
}
