// Small-M (1..16) hardware gfx1201 i8a8 WMMA decode for mul24 (dense + 128-col deduplicated K4/K6/mixed MoE).

template <int CAP = 120>
struct M24DecSmT {
    union {
        struct {
            int8_t xs[CAP * 128];
            float xsc[CAP];
        } k;
        float red[2][8][128];
    } sm;
    unsigned int last;
};
using M24DecSm = M24DecSmT<120>;

template <int K2, int CAP = 120>
__device__ __forceinline__ bool m24_dec_i8_core(const Exl3M24MmArgs& a, int nb, int slot_id, int split, M24DecSmT<CAP>& st) {
#if TF_DEVICE_WMMA_GFX12
    constexpr int TW = 4 * K2;
    constexpr int kWaves = 8, kWN = 4, kWK = 2, kNT = 2;
    const int wave = uniform_i32(threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int wn = wave / kWK, wk = wave % kWK;
    const int m = lane & 15, h = lane >> 4;
    const int M = a.M, K = a.K, N = a.N;
    const int kslice = K / a.SK, k0 = split * kslice;
    const int n_kb = kslice >> 7;
    const int max_kb = CAP / M;

    auto& sm = st.sm;

    f32x8 acc[kNT] = {f32x8{}, f32x8{}};
    const int mr = (m < M) ? m : 0;

    const uint32_t* t_nb = a.T + static_cast<long long>(nb) * a.stride_nb;
    for (int kb0 = 0; kb0 < n_kb; kb0 += max_kb) {
        const int cur_kb = min(max_kb, n_kb - kb0);
        const int jobs = cur_kb * M;
        const uint32_t* wp0 = t_nb + static_cast<long long>((((k0 >> 7) + kb0) << 3) + wk) * a.stride_k + wn * 2 * TW;
        uint32_t pre0 = 0u, pre1 = 0u, pre2 = 0u, pre3 = 0u;
        m24_prefetch_w0<K2>(wp0, lane, pre0, pre1, pre2, pre3);
        if (kb0 > 0) lds_barrier();
        for (int j = wave; j < jobs; j += kWaves) {
            const int lkb = j / M;
            const int r = j - lkb * M;
            const int kbase = k0 + (kb0 + lkb) * 128;
            const long long at = static_cast<long long>(r) * K + kbase + 4 * lane;
            float v[4];
            if (a.rot) {
                float vx[4], vs[4];
                load4(a.x, a.x_kind, at, vx);
                load4_f16(a.suh, kbase + 4 * lane, vs);
                v[0] = vx[0] * vs[0]; v[1] = vx[1] * vs[1]; v[2] = vx[2] * vs[2]; v[3] = vx[3] * vs[3];
                fwht128(v, lane);
                v[0] *= kHadScale; v[1] *= kHadScale; v[2] *= kHadScale; v[3] *= kHadScale;
            } else {
                load4(a.x, a.x_kind, at, v);
            }
            float am = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
            am = wave_max_f32(am);
            const float sc = am > 0.f ? (am * (1.f / 127.f)) : 0.f;
            const float inv = am > 0.f ? (127.f / am) : 0.f;
            int dummy = 0;
            *reinterpret_cast<uint32_t*>(sm.k.xs + j * 128 + 4 * lane) = quant4_i8(v, inv, dummy);
            if (lane == 0) sm.k.xsc[j] = sc * kW8Scale;
        }
        lds_barrier();

        m24_dec_kloop_i8<K2, kWK, true>(t_nb, a.stride_k, (k0 >> 7) + kb0, wn, sm.k.xs, sm.k.xsc, cur_kb, M, M, mr, wk, h, lane, acc, pre0, pre1, pre2, pre3);
    }

    const int col0 = nb * 128 + 4 * lane;
    const int n_hp = (M > 8) ? 2 : 1;
    if (a.SK == 1) {
        float sv[4];
        load4_f16(a.svh, col0, sv);
        for (int hp = 0; hp < n_hp; ++hp) {
            lds_barrier();
            if (h == hp) {
#pragma unroll
                for (int t = 0; t < kNT; ++t) {
                    const int col = wn * 32 + t * 16 + m;
#pragma unroll
                    for (int r = 0; r < 8; ++r) sm.red[wk][r][col] = acc[t][r];
                }
            }
            lds_barrier();
            const int r = hp * 8 + wave;
            if (r < M) {
                const f32x4 u0 = *reinterpret_cast<const f32x4*>(&sm.red[0][wave][4 * lane]);
                const f32x4 u1 = *reinterpret_cast<const f32x4*>(&sm.red[1][wave][4 * lane]);
                float v[4] = {u0[0] + u1[0], u0[1] + u1[1], u0[2] + u1[2], u0[3] + u1[3]};
                fwht128(v, lane);
                float o4[4] = {v[0] * kHadScale * sv[0], v[1] * kHadScale * sv[1],
                               v[2] * kHadScale * sv[2], v[3] * kHadScale * sv[3]};
                store4_out(a.y, a.y_kind, static_cast<long long>(r) * N + col0, o4);
            }
        }
    } else {
        const long long s_stride = static_cast<long long>(M) * 128;
        float* z_blk = a.z + static_cast<long long>(slot_id) * a.SK * s_stride;
        for (int hp = 0; hp < n_hp; ++hp) {
            lds_barrier();
            if (h == hp) {
#pragma unroll
                for (int t = 0; t < kNT; ++t) {
                    const int col = wn * 32 + t * 16 + m;
#pragma unroll
                    for (int r = 0; r < 8; ++r) sm.red[wk][r][col] = acc[t][r];
                }
            }
            lds_barrier();
            const int r = hp * 8 + wave;
            if (r < M) {
                const f32x4 u0 = *reinterpret_cast<const f32x4*>(&sm.red[0][wave][4 * lane]);
                const f32x4 u1 = *reinterpret_cast<const f32x4*>(&sm.red[1][wave][4 * lane]);
                *reinterpret_cast<f32x4*>(z_blk + split * s_stride + r * 128 + 4 * lane) =
                    f32x4{u0[0] + u1[0], u0[1] + u1[1], u0[2] + u1[2], u0[3] + u1[3]};
            }
        }
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
        lds_barrier();
        if (threadIdx.x == 0) {
            const unsigned int prev = __scoped_atomic_fetch_add(&a.flags[slot_id], 1u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
            st.last = (prev + 1u == static_cast<unsigned int>(a.SK)) ? 1u : 0u;
            if (st.last) __scoped_atomic_store_n(&a.flags[slot_id], 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
        }
        lds_barrier();
        if (!st.last) return false;
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
        float sv[4];
        load4_f16(a.svh, col0, sv);
        for (int r = wave; r < M; r += kWaves) {
            float v[4] = {0.f, 0.f, 0.f, 0.f};
            for (int sk = 0; sk < a.SK; ++sk) {
                const f32x4 u = *reinterpret_cast<const f32x4*>(z_blk + sk * s_stride + r * 128 + 4 * lane);
                v[0] += u[0]; v[1] += u[1]; v[2] += u[2]; v[3] += u[3];
            }
            fwht128(v, lane);
            float o4[4] = {v[0] * kHadScale * sv[0], v[1] * kHadScale * sv[1],
                           v[2] * kHadScale * sv[2], v[3] * kHadScale * sv[3]};
            store4_out(a.y, a.y_kind, static_cast<long long>(r) * N + col0, o4);
        }
    }
    return true;
#else
    (void)a; (void)nb; (void)slot_id; (void)split; (void)st;
    __builtin_trap();
    return false;
#endif
}

template <int K2>
__device__ __forceinline__ void m24_dec_i8_slot(const Exl3M24MmArgs& a, int nb, int slot_id) {
    __shared__ M24DecSm st;
    (void)m24_dec_i8_core<K2>(a, nb, slot_id, blockIdx.y, st);
}

template <int K2>
__device__ __forceinline__ void m24_dec_i8_body(const Exl3M24MmArgs& a, int nb) {
    m24_dec_i8_slot<K2>(a, nb, nb);
}

template <int K2, int CAP = 120>
__device__ __forceinline__ bool m24_dec_i8_m32_core(const Exl3M24MmArgs& a, int nb, int slot_id, int split, M24DecSmT<CAP>& st) {
#if TF_DEVICE_WMMA_GFX12
    constexpr int TW = 4 * K2;
    constexpr int kWaves = 8, kWN = 4, kWK = 2, kNT = 2;
    const int wave = uniform_i32(threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int wn = wave / kWK, wk = wave % kWK;
    const int m = lane & 15, h = lane >> 4;
    const int M = a.M, K = a.K, N = a.N;
    const int kslice = K / a.SK, k0 = split * kslice;
    const int n_kb = kslice >> 7;
    const int max_kb = CAP / M;

    auto& sm = st.sm;
    f32x8 acc0[kNT] = {f32x8{}, f32x8{}};
    f32x8 acc1[kNT] = {f32x8{}, f32x8{}};
    const int mr0 = m;
    const int mr1 = (16 + m < M) ? (16 + m) : 0;
    const int m1_valid = M - 16;

    const uint32_t* t_nb = a.T + static_cast<long long>(nb) * a.stride_nb;
    for (int kb0 = 0; kb0 < n_kb; kb0 += max_kb) {
        const int cur_kb = min(max_kb, n_kb - kb0);
        const int jobs = cur_kb * M;
        const uint32_t* wp0 = t_nb + static_cast<long long>((((k0 >> 7) + kb0) << 3) + wk) * a.stride_k + wn * 2 * TW;
        uint32_t pre0 = 0u, pre1 = 0u, pre2 = 0u, pre3 = 0u;
        m24_prefetch_w0<K2>(wp0, lane, pre0, pre1, pre2, pre3);
        if (kb0 > 0) lds_barrier();
        for (int j = wave; j < jobs; j += kWaves) {
            const int lkb = j / M;
            const int r = j - lkb * M;
            const int kbase = k0 + (kb0 + lkb) * 128;
            const long long at = static_cast<long long>(r) * K + kbase + 4 * lane;
            float v[4];
            if (a.rot) {
                float vx[4], vs[4];
                load4(a.x, a.x_kind, at, vx);
                load4_f16(a.suh, kbase + 4 * lane, vs);
                v[0] = vx[0] * vs[0]; v[1] = vx[1] * vs[1]; v[2] = vx[2] * vs[2]; v[3] = vx[3] * vs[3];
                fwht128(v, lane);
                v[0] *= kHadScale; v[1] *= kHadScale; v[2] *= kHadScale; v[3] *= kHadScale;
            } else {
                load4(a.x, a.x_kind, at, v);
            }
            float am = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
            am = wave_max_f32(am);
            const float sc = am > 0.f ? (am * (1.f / 127.f)) : 0.f;
            const float inv = am > 0.f ? (127.f / am) : 0.f;
            int dummy = 0;
            *reinterpret_cast<uint32_t*>(sm.k.xs + j * 128 + 4 * lane) = quant4_i8(v, inv, dummy);
            if (lane == 0) sm.k.xsc[j] = sc * kW8Scale;
        }
        lds_barrier();
        m24_dec_kloop_i8_m32<K2, kWK, true>(t_nb, a.stride_k, (k0 >> 7) + kb0, wn, sm.k.xs, sm.k.xsc,
                                            cur_kb, M, m1_valid, mr0, mr1, wk, h, lane, acc0, acc1,
                                            pre0, pre1, pre2, pre3);
    }

    const int col0 = nb * 128 + 4 * lane;
    const int n_hp = (M + 7) >> 3;
    if (a.SK == 1) {
        float sv[4];
        load4_f16(a.svh, col0, sv);
        for (int hp = 0; hp < n_hp; ++hp) {
            const int ti = hp >> 1, hh = hp & 1;
            lds_barrier();
            if (h == hh) {
#pragma unroll
                for (int t = 0; t < kNT; ++t) {
                    const int col = wn * 32 + t * 16 + m;
                    const f32x8& av = (ti == 0) ? acc0[t] : acc1[t];
#pragma unroll
                    for (int r = 0; r < 8; ++r) sm.red[wk][r][col] = av[r];
                }
            }
            lds_barrier();
            const int r = hp * 8 + wave;
            if (r < M) {
                const f32x4 u0 = *reinterpret_cast<const f32x4*>(&sm.red[0][wave][4 * lane]);
                const f32x4 u1 = *reinterpret_cast<const f32x4*>(&sm.red[1][wave][4 * lane]);
                float v[4] = {u0[0] + u1[0], u0[1] + u1[1], u0[2] + u1[2], u0[3] + u1[3]};
                fwht128(v, lane);
                float o4[4] = {v[0] * kHadScale * sv[0], v[1] * kHadScale * sv[1],
                               v[2] * kHadScale * sv[2], v[3] * kHadScale * sv[3]};
                store4_out(a.y, a.y_kind, static_cast<long long>(r) * N + col0, o4);
            }
        }
    } else {
        const long long s_stride = static_cast<long long>(M) * 128;
        float* z_blk = a.z + static_cast<long long>(slot_id) * a.SK * s_stride;
        for (int hp = 0; hp < n_hp; ++hp) {
            const int ti = hp >> 1, hh = hp & 1;
            lds_barrier();
            if (h == hh) {
#pragma unroll
                for (int t = 0; t < kNT; ++t) {
                    const int col = wn * 32 + t * 16 + m;
                    const f32x8& av = (ti == 0) ? acc0[t] : acc1[t];
#pragma unroll
                    for (int r = 0; r < 8; ++r) sm.red[wk][r][col] = av[r];
                }
            }
            lds_barrier();
            const int r = hp * 8 + wave;
            if (r < M) {
                const f32x4 u0 = *reinterpret_cast<const f32x4*>(&sm.red[0][wave][4 * lane]);
                const f32x4 u1 = *reinterpret_cast<const f32x4*>(&sm.red[1][wave][4 * lane]);
                *reinterpret_cast<f32x4*>(z_blk + split * s_stride + r * 128 + 4 * lane) =
                    f32x4{u0[0] + u1[0], u0[1] + u1[1], u0[2] + u1[2], u0[3] + u1[3]};
            }
        }
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
        lds_barrier();
        if (threadIdx.x == 0) {
            const unsigned int prev = __scoped_atomic_fetch_add(&a.flags[slot_id], 1u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
            st.last = (prev + 1u == static_cast<unsigned int>(a.SK)) ? 1u : 0u;
            if (st.last) __scoped_atomic_store_n(&a.flags[slot_id], 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
        }
        lds_barrier();
        if (!st.last) return false;
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
        float sv[4];
        load4_f16(a.svh, col0, sv);
        for (int r = wave; r < M; r += kWaves) {
            float v[4] = {0.f, 0.f, 0.f, 0.f};
            for (int sk = 0; sk < a.SK; ++sk) {
                const f32x4 u = *reinterpret_cast<const f32x4*>(z_blk + sk * s_stride + r * 128 + 4 * lane);
                v[0] += u[0]; v[1] += u[1]; v[2] += u[2]; v[3] += u[3];
            }
            fwht128(v, lane);
            float o4[4] = {v[0] * kHadScale * sv[0], v[1] * kHadScale * sv[1],
                           v[2] * kHadScale * sv[2], v[3] * kHadScale * sv[3]};
            store4_out(a.y, a.y_kind, static_cast<long long>(r) * N + col0, o4);
        }
    }
    return true;
#else
    (void)a; (void)nb; (void)slot_id; (void)split; (void)st;
    __builtin_trap();
    return false;
#endif
}

template <int K2>
__device__ __forceinline__ void m24_dec_i8_m32_slot(const Exl3M24MmArgs& a, int nb, int slot_id) {
    __shared__ M24DecSm st;
    (void)m24_dec_i8_m32_core<K2>(a, nb, slot_id, blockIdx.y, st);
}

template <int K2>
__device__ __forceinline__ void m24_dec_i8_m32_body(const Exl3M24MmArgs& a, int nb) {
    m24_dec_i8_m32_slot<K2>(a, nb, nb);
}
