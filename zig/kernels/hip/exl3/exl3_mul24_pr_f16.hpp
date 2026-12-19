// Pre-rotated FP16 concurrent decode kernels for EXL3-INT8 (mul24) on gfx1201 (M=17..64).

struct Exl3M24RotF16Args {
    const void* x;          // [M, K] (0=f32, 1=f16, 2=bf16)
    const __half* suh[4];   // [K] per matrix
    __half* xh[4];          // [K/128, M, 128] fp16 per matrix
    int count;
    int x_kind;
    int M;
    int K;
};

struct Exl3M24PrF16Mat {
    const __half* xh;       // [K/128, M, 128] fp16
    const uint32_t* T;
    long long stride_k;
    long long stride_nb;
    const __half* svh;
    void* y;
    int N;
    int nb_off;
    int k2;
    int _pad;
};

struct Exl3M24PrF16Args {
    Exl3M24PrF16Mat mat;
    float* z;
    unsigned int* flags;
    int y_kind;
    int M;
    int K;
    int SK;
};

struct Exl3M24PrF16GroupArgs {
    Exl3M24PrF16Mat mats[4];
    float* z;
    unsigned int* flags;
    int count;
    int y_kind;
    int M;
    int K;
    int SK;
};

#if TF_DEVICE_WMMA_GFX12

// Pre-rotated FP16 dense decode (M=17..64, kWN=8, kWK=1, kNT=1, 4 KiB LDS): 1x weight read, zero redundant FWHT.
__device__ __forceinline__ void m24_rot_f16_group_body(const Exl3M24RotF16Args& a) {
    const int kb = static_cast<int>(blockIdx.x);
    const int wave = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int r = static_cast<int>(blockIdx.y) * 8 + wave;
    const int mi = static_cast<int>(blockIdx.z);
    if (r >= a.M || mi >= a.count) return;
    const int kbase = kb * 128;
    const long long x_at = static_cast<long long>(r) * a.K + kbase + 4 * lane;
    float vx[4], vs[4];
    load4(a.x, a.x_kind, x_at, vx);
    load4_f16(a.suh[mi], kbase + 4 * lane, vs);
    float v[4] = {vx[0] * vs[0], vx[1] * vs[1], vx[2] * vs[2], vx[3] * vs[3]};
    fwht128(v, lane);
    float o[4] = {v[0] * kHadScale, v[1] * kHadScale, v[2] * kHadScale, v[3] * kHadScale};
    const long long dst_row = static_cast<long long>(kb) * a.M + r;
    store4_f16(a.xh[mi], dst_row * 128 + 4 * lane, o);
}

template <int K2, int MT>
__device__ __forceinline__ void m24_mm16_f16_pr_core(
    const Exl3M24PrF16Mat& mat, float* z_all, unsigned int* flags, int y_kind, int M, int K, int SK, int nb, int slot_id) {
    constexpr int TW = 4 * K2;
    constexpr int kWaves = 8;
    const int wave = uniform_i32(threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int wn = wave;
    const int m = lane & 15;
    const int h = lane >> 4;
    const int split = static_cast<int>(blockIdx.y);
    const int kslice = K / SK;
    const int k0 = split * kslice;
    const int kb_start = k0 >> 7;
    const int n_kb = kslice >> 7;
    const int total_steps = n_kb * 8;

    f32x8 acc[MT];
#pragma unroll
    for (int t = 0; t < MT; ++t) acc[t] = f32x8{};

    int mr[MT];
#pragma unroll
    for (int t = 0; t < MT; ++t) {
        const int r = t * 16 + m;
        mr[t] = (r < M) ? r : 0;
    }

    const uint32_t* t_nb = mat.T + static_cast<long long>(nb) * mat.stride_nb;
    const uint32_t* wp = t_nb + static_cast<long long>(kb_start << 3) * mat.stride_k + wn * TW;
    const long long step_stride = mat.stride_k;
    const _Float16* xh_base = reinterpret_cast<const _Float16*>(mat.xh);

    if constexpr (K2 == 8) {
        uint32_t c0 = __builtin_nontemporal_load(gl(wp + lane));
        wp += step_stride;
        uint32_t n0 = (total_steps > 1) ? __builtin_nontemporal_load(gl(wp + lane)) : 0u;
        wp += step_stride;
        int pref_rem = total_steps - 2;

        for (int kb = 0; kb < n_kb; ++kb) {
            const long long kb_row = static_cast<long long>(kb_start + kb) * M;
            const _Float16* xh_kb = xh_base + kb_row * 128 + 8 * h;
#pragma unroll
            for (int s = 0; s < 8; ++s) {
                uint32_t f0 = 0u;
                if (pref_rem > 0) {
                    f0 = __builtin_nontemporal_load(gl(wp + lane));
                    wp += step_stride;
                    --pref_rem;
                }
                const uint32_t w0 = __shfl(c0, (lane - 1) & 31, 32);
                const f16x8 b0 = i8_frag_to_f16(decode_mul24_i8_k8_words(w0, c0));
#pragma unroll
                for (int t = 0; t < MT; ++t) {
                    const f16x8 xa = *reinterpret_cast<const f16x8*>(xh_kb + mr[t] * 128 + s * 16);
                    acc[t] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(xa, b0, acc[t]);
                }
                c0 = n0;
                n0 = f0;
                __builtin_amdgcn_sched_barrier(0);
            }
        }
    } else {
        const int lhi = 32 + (lane & 15);
        uint32_t lo0 = __builtin_nontemporal_load(gl(wp + lane));
        uint32_t hi0 = __builtin_nontemporal_load(gl(wp + lhi));
        wp += step_stride;
        uint32_t nlo0 = (total_steps > 1) ? __builtin_nontemporal_load(gl(wp + lane)) : 0u;
        uint32_t nhi0 = (total_steps > 1) ? __builtin_nontemporal_load(gl(wp + lhi)) : 0u;
        wp += step_stride;
        int pref_rem = total_steps - 2;

        for (int kb = 0; kb < n_kb; ++kb) {
            const long long kb_row = static_cast<long long>(kb_start + kb) * M;
            const _Float16* xh_kb = xh_base + kb_row * 128 + 8 * h;
#pragma unroll
            for (int s = 0; s < 8; ++s) {
                uint32_t flo0 = 0u, fhi0 = 0u;
                if (pref_rem > 0) {
                    flo0 = __builtin_nontemporal_load(gl(wp + lane));
                    fhi0 = __builtin_nontemporal_load(gl(wp + lhi));
                    wp += step_stride;
                    --pref_rem;
                }
                const f16x8 b0 = i8_frag_to_f16(decode_mul24_i8_k12_words(lo0, hi0, lane));
#pragma unroll
                for (int t = 0; t < MT; ++t) {
                    const f16x8 xa = *reinterpret_cast<const f16x8*>(xh_kb + mr[t] * 128 + s * 16);
                    acc[t] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(xa, b0, acc[t]);
                }
                lo0 = nlo0; hi0 = nhi0;
                nlo0 = flo0; nhi0 = fhi0;
                __builtin_amdgcn_sched_barrier(0);
            }
        }
    }

    __shared__ float red[8][128];
    __shared__ unsigned int sh_last;
    const int col0 = nb * 128 + 4 * lane;
    const int n_hp = (M + 7) >> 3;
    if (SK == 1) {
        float sv[4];
        load4_f16(mat.svh, col0, sv);
#pragma unroll
        for (int hp = 0; hp < MT * 2; ++hp) {
            if (hp < n_hp) {
                const int ti = hp >> 1, hh = hp & 1;
                lds_barrier();
                if (h == hh) {
                    const int col = wn * 16 + m;
#pragma unroll
                    for (int r = 0; r < 8; ++r) red[r][col] = acc[ti][r];
                }
                lds_barrier();
                const int r = hp * 8 + wave;
                if (r < M) {
                    const f32x4 u0 = *reinterpret_cast<const f32x4*>(&red[wave][4 * lane]);
                    float v[4] = {u0[0], u0[1], u0[2], u0[3]};
                    fwht128(v, lane);
                    float o4[4] = {v[0] * kHadScale * sv[0], v[1] * kHadScale * sv[1],
                                   v[2] * kHadScale * sv[2], v[3] * kHadScale * sv[3]};
                    store4_out(mat.y, y_kind, static_cast<long long>(r) * mat.N + col0, o4);
                }
            }
        }
    } else {
        const long long s_stride = static_cast<long long>(M) * 128;
        float* z_blk = z_all + static_cast<long long>(slot_id) * SK * s_stride;
#pragma unroll
        for (int hp = 0; hp < MT * 2; ++hp) {
            if (hp < n_hp) {
                const int ti = hp >> 1, hh = hp & 1;
                lds_barrier();
                if (h == hh) {
                    const int col = wn * 16 + m;
#pragma unroll
                    for (int r = 0; r < 8; ++r) red[r][col] = acc[ti][r];
                }
                lds_barrier();
                const int r = hp * 8 + wave;
                if (r < M) {
                    *reinterpret_cast<f32x4*>(z_blk + split * s_stride + r * 128 + 4 * lane) =
                        *reinterpret_cast<const f32x4*>(&red[wave][4 * lane]);
                }
            }
        }
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
        lds_barrier();
        if (threadIdx.x == 0) {
            const unsigned int prev = __scoped_atomic_fetch_add(&flags[slot_id], 1u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
            sh_last = (prev + 1u == static_cast<unsigned int>(SK)) ? 1u : 0u;
            if (sh_last) __scoped_atomic_store_n(&flags[slot_id], 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
        }
        lds_barrier();
        if (!sh_last) return;
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
        float sv[4];
        load4_f16(mat.svh, col0, sv);
        for (int r = wave; r < M; r += kWaves) {
            float v[4] = {0.f, 0.f, 0.f, 0.f};
            for (int sk = 0; sk < SK; ++sk) {
                const f32x4 u = *reinterpret_cast<const f32x4*>(z_blk + sk * s_stride + r * 128 + 4 * lane);
                v[0] += u[0]; v[1] += u[1]; v[2] += u[2]; v[3] += u[3];
            }
            fwht128(v, lane);
            float o4[4] = {v[0] * kHadScale * sv[0], v[1] * kHadScale * sv[1],
                           v[2] * kHadScale * sv[2], v[3] * kHadScale * sv[3]};
            store4_out(mat.y, y_kind, static_cast<long long>(r) * mat.N + col0, o4);
        }
    }
}

template <int MT>
__device__ __forceinline__ void m24_mm16_f16_pr_group_body(const Exl3M24PrF16GroupArgs& a) {
    const int gnb = static_cast<int>(blockIdx.x);
    int mi = 0;
#pragma unroll
    for (int i = 1; i < 4; ++i) {
        if (i < a.count && gnb >= a.mats[i].nb_off) mi = i;
    }
    mi = uniform_i32(mi);
    const Exl3M24PrF16Mat& m = a.mats[mi];
    const int nb = gnb - m.nb_off;
    if (nb < 0 || nb * 128 >= m.N) return;
    if (m.k2 == 8) {
        m24_mm16_f16_pr_core<8, MT>(m, a.z, a.flags, a.y_kind, a.M, a.K, a.SK, nb, gnb);
    } else {
        m24_mm16_f16_pr_core<12, MT>(m, a.z, a.flags, a.y_kind, a.M, a.K, a.SK, nb, gnb);
    }
}

#else
__device__ __forceinline__ void m24_rot_f16_group_body(const Exl3M24RotF16Args&) { __builtin_trap(); }
template <int K2, int MT>
__device__ __forceinline__ void m24_mm16_f16_pr_core(const Exl3M24PrF16Mat&, float*, unsigned int*, int, int, int, int, int, int) { __builtin_trap(); }
template <int MT>
__device__ __forceinline__ void m24_mm16_f16_pr_group_body(const Exl3M24PrF16GroupArgs&) { __builtin_trap(); }
#endif
