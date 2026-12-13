#pragma once

// Fused per-expert EXL3-INT8 MoE Gate+Up (SK=4) + Down + Last-Slot Combine in one persistent <=12-slot x 256T work-stealing launch (M=1..16, K=2048, N=512).

struct Exl3M24MoeDecGuDnArgs {
    const void* x;
    const __half* suh_g;
    const __half* suh_u;
    const uint64_t* tp_g;
    const uint64_t* tp_u;
    const __half* svh_g;
    const __half* svh_u;
    const __half* suh_d;
    const uint64_t* tp_d;
    const __half* svh_d;
    const int* uids;
    const int* ucount;
    const int* members;
    const int* k2_g;
    const int* k2_d;
    int8_t* xd_q;
    float* xd_sc;
    float* z_gu;
    void* y_dn;
    const float* wts;
    void* out;
    unsigned int* flags;
    int x_kind;
    int y_kind;
    int out_kind;
    int K;
    int N;
    int maxm;
    int slots;
    int n_slots;
    int packed_nb;
    float limit;
};

#if TF_DEVICE_WMMA_GFX12

union M24MoeDecGuDnSm {
    struct {
        __attribute__((aligned(16))) int8_t xs[2][32 * 128];
        __attribute__((aligned(16))) float xsc[2][32];
    } gu_k;
    __attribute__((aligned(16))) float gu_epi[2][8][128];
    M24MoeDecDnSm dn;
    int flag_tmp;
};

template <int K2>
__device__ __forceinline__ void m24_moe_dec_gudn_gu_kloop(
    const Exl3M24MoeDecGuDnArgs& a, M24MoeDecGuDnSm& sm, const int* s_mem,
    int e, int nb_gu, int split, int mat, int wn, int m, int h, int lane, int cnt, f32x8 (&acc)[2]) {
    constexpr int TW = 4 * K2;
    const uint32_t* t_mat = uniform_ptr(reinterpret_cast<const uint32_t*>((mat ? a.tp_u : a.tp_g)[e]));
    const __half* suh_m = mat ? a.suh_u : a.suh_g;
    const long long stride_k = a.packed_nb ? static_cast<long long>(8 * TW) : static_cast<long long>(a.N >> 4) * TW;
    const long long stride_nb = a.packed_nb ? static_cast<long long>(a.K >> 4) * (8 * TW) : static_cast<long long>(8 * TW);
    const int kslice = a.K >> 2;
    const int k0 = split * kslice;
    const int n_kb = kslice >> 7;
    const int mr = (m < cnt) ? m : 0;
    const int max_kb = 32 / cnt;
    const uint32_t* t_nb = t_mat + static_cast<long long>(nb_gu) * stride_nb;

    for (int kb0 = 0; kb0 < n_kb; kb0 += max_kb) {
        const int cur_kb = min(max_kb, n_kb - kb0);
        const int jobs = cur_kb * cnt;
        uint32_t pre0 = 0u, pre1 = 0u, pre2 = 0u, pre3 = 0u;
        const uint32_t* wp0 = t_nb + static_cast<long long>((((k0 >> 7) + kb0) << 3)) * stride_k + wn * 2 * TW;
        m24_prefetch_w0<K2>(wp0, lane, pre0, pre1, pre2, pre3);
        if (kb0 > 0) lds_barrier();
        for (int j = wn; j < jobs; j += 4) {
            const int lkb = j / cnt;
            const int r = j - lkb * cnt;
            const int kbase = k0 + (kb0 + lkb) * 128;
            const int tok = s_mem[r] / a.slots;
            const long long x_at = static_cast<long long>(tok) * a.K + kbase + 4 * lane;
            const long long s_at = static_cast<long long>(e) * a.K + kbase + 4 * lane;
            float vx[4], vs[4];
            load4(a.x, a.x_kind, x_at, vx);
            load4_f16(suh_m, s_at, vs);
            float v[4] = {vx[0] * vs[0], vx[1] * vs[1], vx[2] * vs[2], vx[3] * vs[3]};
            fwht128(v, lane);
            v[0] *= kHadScale; v[1] *= kHadScale; v[2] *= kHadScale; v[3] *= kHadScale;
            float am = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
            am = wave_max_f32(am);
            const float sc = am > 0.f ? (am * (1.f / 127.f)) : 0.f;
            const float inv = am > 0.f ? (127.f / am) : 0.f;
            int dummy = 0;
            *reinterpret_cast<uint32_t*>(sm.gu_k.xs[mat] + j * 128 + 4 * lane) = quant4_i8(v, inv, dummy);
            if (lane == 0) sm.gu_k.xsc[mat][j] = sc * kW8Scale;
        }
        lds_barrier();
        m24_dec_kloop_i8<K2, 1, true>(t_nb, stride_k, (k0 >> 7) + kb0, wn, sm.gu_k.xs[mat], sm.gu_k.xsc[mat],
                                      cur_kb, cnt, cnt, mr, 0, h, lane, acc, pre0, pre1, pre2, pre3);
    }
}

template <int MODE>
__device__ __forceinline__ void m24_moe_dec_gudn_i8_body(const Exl3M24MoeDecGuDnArgs& arg) {
    __shared__ Exl3M24MoeDecGuDnArgs a;
    if (threadIdx.x < static_cast<int>(sizeof(Exl3M24MoeDecGuDnArgs) / sizeof(uint32_t))) {
        reinterpret_cast<uint32_t*>(&a)[threadIdx.x] = reinterpret_cast<const uint32_t*>(&arg)[threadIdx.x];
    }
    lds_barrier();

    const int bx = static_cast<int>(blockIdx.x);
    const int slot = bx >> 4;
    const int uc = uniform_i32(a.ucount[0]);
    if (slot >= uc) return;

    constexpr int kMaxSlots = 16;
    constexpr int kSlotDone = 128;
    constexpr int kSlotPast = 160;
    constexpr int kSlotClaim = 192;
    constexpr int kSlotU = 224;
    constexpr int kSlotRead = 256;
    constexpr int kWorkCtr = 288;
    constexpr int kSlotsDone = 289;
    constexpr int kDnComb = 320;

    __shared__ int s_mem_all[128];
    __shared__ int s_cnt;
    __shared__ M24MoeDecGuDnSm sm;

    int raw_u = slot;
    int gu_iter = 0;
    for (int iter = 0;; ++iter) {
        const int nb_dn = static_cast<int>(blockIdx.x) & 15;
        const int wave = uniform_i32(threadIdx.x >> 5);
        const int lane = threadIdx.x & 31;
        const int m = lane & 15, h = lane >> 4;
        const int nb_gu = nb_dn & 3;
        const int split = nb_dn >> 2;
        const int mat = wave >> 2;
        const int wn = wave & 3;
        const int wn_d = wave >> 1, wk_d = wave & 1;
        const int col0 = nb_dn * 128 + 4 * lane;
        const int col_gu = nb_gu * 128 + 4 * lane;
        const int n_slots = a.n_slots;
        const int slot_bank = iter & 1;
        const int slot_sb = slot_bank * kMaxSlots + slot;
        const int slot_id = slot * 4 + nb_gu;
        const int c_cap = (a.maxm < 16) ? a.maxm : 16;
        const long long s_stride = static_cast<long long>(2) * c_cap * 128;
        float* z_blk = const_cast<float*>(uniform_ptr(a.z_gu)) + static_cast<long long>(slot_id) * 4 * s_stride;
        unsigned int* flg = const_cast<unsigned int*>(uniform_ptr(a.flags));
        const int u = (raw_u == 0) ? (uc - 1) : (raw_u - 1);
        const int e = uniform_i32(a.uids[u]);
        if (threadIdx.x == 0) {
            int c = 0;
            const int base = u * a.maxm;
            for (int i = 0; i < a.maxm && i < 128; ++i) {
                const int p = a.members[base + i];
                if (p < 0) break;
                s_mem_all[c++] = p;
            }
            s_cnt = c;
        }
        lds_barrier();
        const int total_cnt = s_cnt;

        // Stage 1: Gate+Up (SK=4: 4 nb_gu x 4 splits = 16 WGs/slot) in <=16-row member chunks
        for (int c0 = 0; c0 < total_cnt; c0 += 16) {
            const int cnt = ((total_cnt - c0) < 16) ? (total_cnt - c0) : 16;
            const int* s_mem = s_mem_all + c0;
            const int gu_bank = gu_iter & 1;
            const int sb = gu_bank * kMaxSlots + slot;
            const int gu_flg = gu_bank * 64 + slot_id;
            const int k2g = (MODE != 0) ? MODE : uniform_i32(a.k2_g[e]);
            f32x8 acc[2] = {f32x8{}, f32x8{}};
            if constexpr (MODE == 8) {
                m24_moe_dec_gudn_gu_kloop<8>(a, sm, s_mem, e, nb_gu, split, mat, wn, m, h, lane, cnt, acc);
            } else if constexpr (MODE == 12) {
                m24_moe_dec_gudn_gu_kloop<12>(a, sm, s_mem, e, nb_gu, split, mat, wn, m, h, lane, cnt, acc);
            } else if (k2g == 8) {
                m24_moe_dec_gudn_gu_kloop<8>(a, sm, s_mem, e, nb_gu, split, mat, wn, m, h, lane, cnt, acc);
            } else {
                m24_moe_dec_gudn_gu_kloop<12>(a, sm, s_mem, e, nb_gu, split, mat, wn, m, h, lane, cnt, acc);
            }

            const int n_hp = (cnt > 8) ? 2 : 1;
            for (int hp = 0; hp < n_hp; ++hp) {
                lds_barrier();
                if (h == hp) {
#pragma unroll
                    for (int t = 0; t < 2; ++t) {
                        const int col = wn * 32 + t * 16 + m;
#pragma unroll
                        for (int r = 0; r < 8; ++r) sm.gu_epi[mat][r][col] = acc[t][r];
                    }
                }
                lds_barrier();
                const int r = hp * 8 + wave;
                if (r < cnt) {
                    *reinterpret_cast<f32x4*>(z_blk + split * s_stride + r * 128 + 4 * lane) =
                        *reinterpret_cast<const f32x4*>(&sm.gu_epi[0][wave][4 * lane]);
                    *reinterpret_cast<f32x4*>(z_blk + split * s_stride + (c_cap + r) * 128 + 4 * lane) =
                        *reinterpret_cast<const f32x4*>(&sm.gu_epi[1][wave][4 * lane]);
                }
            }
            __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
            lds_barrier();
            if (threadIdx.x == 0) {
                const unsigned int prev =
                    __scoped_atomic_fetch_add(&flg[gu_flg], 1u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
                sm.flag_tmp = (prev == 3u) ? 1 : 0;
                if (sm.flag_tmp) __scoped_atomic_store_n(&flg[gu_flg], 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
            }
            lds_barrier();
            if (sm.flag_tmp) {
                __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
                float svg[4], svu[4], sud[4];
                load4_f16(a.svh_g, static_cast<long long>(e) * a.N + col_gu, svg);
                load4_f16(a.svh_u, static_cast<long long>(e) * a.N + col_gu, svu);
                load4_f16(a.suh_d, static_cast<long long>(e) * a.N + col_gu, sud);
                for (int r = wave; r < cnt; r += 8) {
                    const int p = s_mem[r];
                    float vg[4] = {0.f, 0.f, 0.f, 0.f};
                    float vu[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
                    for (int sk = 0; sk < 4; ++sk) {
                        const f32x4 qg = *reinterpret_cast<const f32x4*>(z_blk + sk * s_stride + r * 128 + 4 * lane);
                        const f32x4 qu = *reinterpret_cast<const f32x4*>(z_blk + sk * s_stride + (c_cap + r) * 128 + 4 * lane);
                        vg[0] += qg[0]; vg[1] += qg[1]; vg[2] += qg[2]; vg[3] += qg[3];
                        vu[0] += qu[0]; vu[1] += qu[1]; vu[2] += qu[2]; vu[3] += qu[3];
                    }
                    fwht128(vg, lane);
                    fwht128(vu, lane);
                    float vd[4];
#pragma unroll
                    for (int j = 0; j < 4; ++j)
                        vd[j] = silu_f32(vg[j] * kHadScale * svg[j], vu[j] * kHadScale * svu[j], a.limit) * sud[j];
                    fwht128(vd, lane);
                    vd[0] *= kHadScale; vd[1] *= kHadScale; vd[2] *= kHadScale; vd[3] *= kHadScale;
                    float am = fmaxf(fmaxf(fabsf(vd[0]), fabsf(vd[1])), fmaxf(fabsf(vd[2]), fabsf(vd[3])));
                    am = wave_max_f32(am);
                    const float sc = am > 0.f ? (am * (1.f / 127.f)) : 0.f;
                    const float inv = am > 0.f ? (127.f / am) : 0.f;
                    int dummy = 0;
                    *reinterpret_cast<uint32_t*>(a.xd_q + static_cast<long long>(p) * a.N + col_gu) = quant4_i8(vd, inv, dummy);
                    if (lane == 0) a.xd_sc[static_cast<long long>(p) * 4 + nb_gu] = sc * kW8Scale;
                }
                __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
                lds_barrier();
                if (threadIdx.x == 0)
                    __scoped_atomic_fetch_add(&flg[kSlotDone + sb], 1u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
            }

            if (threadIdx.x == 0) {
                while (__scoped_atomic_load_n(&flg[kSlotDone + sb], __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE) < 4u)
                    __builtin_amdgcn_s_sleep(1);
                if (__scoped_atomic_fetch_add(&flg[kSlotPast + sb], 1u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE) == 15u) {
                    __scoped_atomic_store_n(&flg[kSlotDone + sb], 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
                    __scoped_atomic_store_n(&flg[kSlotPast + sb], 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
                }
            }
            lds_barrier();
            __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
            ++gu_iter;
        }

        // Stage 2: Down (16 nb_dn = 16 WGs/slot) in <=16-row chunks + Last-Slot Combine
        if (total_cnt > 0) {
            Exl3M24MoeDecDnArgs da;
            da.xd_q = a.xd_q; da.xd_sc = a.xd_sc; da.tp_d = a.tp_d; da.svh_d = a.svh_d;
            da.uids = a.uids; da.ucount = a.ucount; da.members = a.members; da.y = a.y_dn;
            da.k2_d = a.k2_d; da.wts = a.wts; da.out = a.out; da.flags = flg + kDnComb;
            da.y_kind = a.y_kind; da.K = a.N; da.D = a.K; da.maxm = a.maxm;
            da.packed_nb = a.packed_nb; da.out_kind = a.out_kind; da.slots = a.slots;

            const int k2d = (MODE != 0) ? MODE : uniform_i32(a.k2_d[e]);
            float sv[4];
            load4_f16(a.svh_d, static_cast<long long>(e) * a.K + col0, sv);
            for (int c0 = 0; c0 < total_cnt; c0 += 16) {
                if (c0 > 0) lds_barrier();
                const int cnt = ((total_cnt - c0) < 16) ? (total_cnt - c0) : 16;
                const int* s_mem = s_mem_all + c0;
                f32x8 acc[2] = {f32x8{}, f32x8{}};
                if constexpr (MODE == 8) {
                    m24_moe_dec_dn_kloop_exec<8>(da, sm.dn, s_mem, e, nb_dn, wave, wn_d, wk_d, m, h, lane, cnt, acc);
                } else if constexpr (MODE == 12) {
                    m24_moe_dec_dn_kloop_exec<12>(da, sm.dn, s_mem, e, nb_dn, wave, wn_d, wk_d, m, h, lane, cnt, acc);
                } else if (k2d == 8) {
                    m24_moe_dec_dn_kloop_exec<8>(da, sm.dn, s_mem, e, nb_dn, wave, wn_d, wk_d, m, h, lane, cnt, acc);
                } else {
                    m24_moe_dec_dn_kloop_exec<12>(da, sm.dn, s_mem, e, nb_dn, wave, wn_d, wk_d, m, h, lane, cnt, acc);
                }
                const int n_hp = (cnt > 8) ? 2 : 1;
                for (int hp = 0; hp < n_hp; ++hp) {
                    lds_barrier();
                    if (h == hp) {
#pragma unroll
                        for (int t = 0; t < 2; ++t) {
                            const int col = wn_d * 32 + t * 16 + m;
#pragma unroll
                            for (int r = 0; r < 8; ++r) sm.dn.red[wk_d][r][col] = acc[t][r];
                        }
                    }
                    lds_barrier();
                    const int r = hp * 8 + wave;
                    if (r < cnt) {
                        const int p = s_mem[r];
                        const f32x4 u0 = *reinterpret_cast<const f32x4*>(&sm.dn.red[0][wave][4 * lane]);
                        const f32x4 u1 = *reinterpret_cast<const f32x4*>(&sm.dn.red[1][wave][4 * lane]);
                        float v[4] = {u0[0] + u1[0], u0[1] + u1[1], u0[2] + u1[2], u0[3] + u1[3]};
                        fwht128(v, lane);
                        float o4[4] = {v[0] * kHadScale * sv[0], v[1] * kHadScale * sv[1],
                                       v[2] * kHadScale * sv[2], v[3] * kHadScale * sv[3]};
                        store4_out(a.y_dn, a.y_kind, static_cast<long long>(p) * a.K + col0, o4);
                    }
                }
            }
        }
        if (a.out != nullptr) {
            __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
            lds_barrier();
            if (threadIdx.x == 0) {
                const unsigned int prev =
                    __scoped_atomic_fetch_add(&flg[kDnComb + nb_dn], 1u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
                sm.flag_tmp = (static_cast<int>(prev) + 1 == uc) ? 1 : 0;
                if (sm.flag_tmp) __scoped_atomic_store_n(&flg[kDnComb + nb_dn], 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
            }
            lds_barrier();
            if (sm.flag_tmp) {
                __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
                const float* yf = static_cast<const float*>(a.y_dn);
                for (int row = wave; row < a.maxm; row += 8) {
                    float acc4[4] = {0.f, 0.f, 0.f, 0.f};
                    for (int s = 0; s < a.slots; ++s) {
                        const float w = a.wts[row * a.slots + s];
                        const f32x4 y4 = *reinterpret_cast<const f32x4*>(yf + (static_cast<long long>(row) * a.slots + s) * a.K + col0);
                        acc4[0] += y4[0] * w; acc4[1] += y4[1] * w; acc4[2] += y4[2] * w; acc4[3] += y4[3] * w;
                    }
                    store4_out(a.out, a.out_kind, static_cast<long long>(row) * a.K + col0, acc4);
                }
            }
        }

        if (uc <= n_slots) break;
        lds_barrier();
        if (threadIdx.x == 0) {
            if (__scoped_atomic_fetch_add(&flg[kSlotClaim + slot_sb], 1u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE) == 0u) {
                const unsigned int nu = static_cast<unsigned int>(n_slots) +
                    __scoped_atomic_fetch_add(&flg[kWorkCtr], 1u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
                __scoped_atomic_store_n(&flg[kSlotU + slot_sb], nu + 1u, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
            }
            unsigned int u1;
            while ((u1 = __scoped_atomic_load_n(&flg[kSlotU + slot_sb], __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE)) == 0u)
                __builtin_amdgcn_s_sleep(1);
            sm.flag_tmp = static_cast<int>(u1 - 1u);
            if (__scoped_atomic_fetch_add(&flg[kSlotRead + slot_sb], 1u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE) == 15u) {
                __scoped_atomic_store_n(&flg[kSlotU + slot_sb], 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
                __scoped_atomic_store_n(&flg[kSlotClaim + slot_sb], 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
                __scoped_atomic_store_n(&flg[kSlotRead + slot_sb], 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
            }
        }
        lds_barrier();
        raw_u = sm.flag_tmp;
        if (raw_u >= uc) {
            if (threadIdx.x == 0 &&
                __scoped_atomic_fetch_add(&flg[kSlotsDone], 1u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE) + 1u ==
                    static_cast<unsigned int>(n_slots * 16)) {
                __scoped_atomic_store_n(&flg[kWorkCtr], 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
                __scoped_atomic_store_n(&flg[kSlotsDone], 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
            }
            break;
        }
    }
}

#endif  // TF_DEVICE_WMMA_GFX12
