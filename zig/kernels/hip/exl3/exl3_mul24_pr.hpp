#pragma once
// Pre-rotated per-128-K-block INT8 & FP16 mul24 dense decode (M=17..64, 4 KiB LDS) plus optional fused gdn.a+b dot inside rot_q128_group.

struct Exl3M24RotQ128Args {
    const void* x;          // [M, K] (1=f16, 2=bf16)
    const __half* suh[4];   // [K] per matrix
    int8_t* xq[4];          // [K/128, M, 128] per matrix
    float* xsc[4];          // [K/128, M] per matrix (pre-scaled by kW8Scale)
    int count;
    int x_kind;
    int M;
    int K;
};

struct Exl3M24GnormRotQ128Args {
    const float* gnorm_y;   // [M, K] fp32 (K = value_heads * 128)
    const float* gnorm_w;   // [128] fp32 (or null)
    const void* gnorm_z;    // [M, K] (x_kind: 1=f16, 2=bf16)
    const __half* suh;      // [K] fp16
    int8_t* xq;             // [K/128, M, 128]
    float* xsc;             // [K/128, M] (pre-scaled by kW8Scale)
    int x_kind;
    int gnorm_sig;
    float gnorm_eps;
    int M;
    int K;
};

struct Exl3M24PrMat {
    const int8_t* xq;       // [K/128, M, 128]
    const float* xsc;       // [K/128, M]
    const uint32_t* T;
    long long stride_k;
    long long stride_nb;
    const __half* svh;
    void* y;
    int N;
    int nb_off;
};

struct Exl3M24PrArgs {
    Exl3M24PrMat mat;
    float* z;
    unsigned int* flags;
    int y_kind;
    int M;
    int K;
    int SK;
};

struct Exl3M24PrGroupArgs {
    Exl3M24PrMat mats[4];
    float* z;
    unsigned int* flags;
    int count;
    int y_kind;
    int M;
    int K;
    int SK;
};


#if TF_DEVICE_WMMA_GFX12

__device__ __forceinline__ void m24_rot_q128_group_body(const Exl3M24RotQ128Args& a) {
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
    v[0] *= kHadScale; v[1] *= kHadScale; v[2] *= kHadScale; v[3] *= kHadScale;
    const float am = wave_max_f32(fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))));
    const float sc = am > 0.f ? (am * (1.f / 127.f)) : 0.f;
    const float inv = am > 0.f ? (127.f / am) : 0.f;
    int dummy = 0;
    const long long dst_row = static_cast<long long>(kb) * a.M + r;
    *reinterpret_cast<uint32_t*>(a.xq[mi] + dst_row * 128 + 4 * lane) = quant4_i8(v, inv, dummy);
    if (lane == 0) a.xsc[mi][dst_row] = sc * kW8Scale;
}

__device__ __forceinline__ void m24_gnorm_rot_q128_body(const Exl3M24GnormRotQ128Args& a) {
    const int kb = static_cast<int>(blockIdx.x);
    const int wave = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int r = static_cast<int>(blockIdx.y) * 8 + wave;
    if (r >= a.M) return;
    const int kbase = kb * 128;
    const long long at = static_cast<long long>(r) * a.K + kbase + 4 * lane;
    const f32x4 wv = (a.gnorm_w != nullptr)
                         ? *gl(reinterpret_cast<const f32x4*>(a.gnorm_w + 4 * lane))
                         : f32x4{1.f, 1.f, 1.f, 1.f};
    float vs[4];
    load4_f16(a.suh, kbase + 4 * lane, vs);
    const f32x4 yv = *gl(reinterpret_cast<const f32x4*>(a.gnorm_y + at));
    float sq = yv[0] * yv[0] + yv[1] * yv[1] + yv[2] * yv[2] + yv[3] * yv[3];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor(sq, off, 32);
    const float inv_rms = rsqrtf(sq * (1.f / 128.f) + a.gnorm_eps);
    float zv[4];
    if (a.x_kind == 1) {
        load4_f16(reinterpret_cast<const __half*>(a.gnorm_z), at, zv);
    } else {
        const uint16_t* zp = reinterpret_cast<const uint16_t*>(a.gnorm_z) + at;
        const u32x2 raw = *gl(reinterpret_cast<const u32x2*>(zp));
        zv[0] = __uint_as_float(static_cast<uint32_t>(raw[0] & 0xffffu) << 16);
        zv[1] = __uint_as_float(static_cast<uint32_t>(raw[0] >> 16) << 16);
        zv[2] = __uint_as_float(static_cast<uint32_t>(raw[1] & 0xffffu) << 16);
        zv[3] = __uint_as_float(static_cast<uint32_t>(raw[1] >> 16) << 16);
    }
    float v[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const float g = a.gnorm_sig ? (1.f / (1.f + expf(-zv[q]))) : (zv[q] / (1.f + expf(-zv[q])));
        const float xq = m24_round_kind((yv[q] * inv_rms) * wv[q] * m24_round_kind(g, a.x_kind), a.x_kind);
        v[q] = xq * vs[q];
    }
    fwht128(v, lane);
    v[0] *= kHadScale; v[1] *= kHadScale; v[2] *= kHadScale; v[3] *= kHadScale;
    const float am = wave_max_f32(fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))));
    const float sc = am > 0.f ? (am * (1.f / 127.f)) : 0.f;
    const float inv = am > 0.f ? (127.f / am) : 0.f;
    int dummy = 0;
    const long long dst_row = static_cast<long long>(kb) * a.M + r;
    *reinterpret_cast<uint32_t*>(a.xq + dst_row * 128 + 4 * lane) = quant4_i8(v, inv, dummy);
    if (lane == 0) a.xsc[dst_row] = sc * kW8Scale;
}

template <int K2, int MT>
__device__ __forceinline__ void m24_dec_i8_pr_core(
    const Exl3M24PrMat& mat, float* z_all, unsigned int* flags, int y_kind, int M, int K, int SK, int nb, int slot_id) {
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

    if constexpr (K2 == 8) {
        uint32_t c0 = __builtin_nontemporal_load(gl(wp + lane));
        wp += step_stride;
        uint32_t n0 = (total_steps > 1) ? __builtin_nontemporal_load(gl(wp + lane)) : 0u;
        wp += step_stride;
        uint32_t p0 = (total_steps > 2) ? __builtin_nontemporal_load(gl(wp + lane)) : 0u;
        wp += step_stride;
        int pref_rem = total_steps - 3;

        for (int kb = 0; kb < n_kb; ++kb) {
            i32x8 g[MT];
#pragma unroll
            for (int t = 0; t < MT; ++t) g[t] = i32x8{};
            const long long kb_row = static_cast<long long>(kb_start + kb) * M;
            const int8_t* xq_kb = mat.xq + kb_row * 128 + 8 * h;
#pragma unroll
            for (int s = 0; s < 8; ++s) {
                uint32_t f0 = 0u;
                if (pref_rem > 0) {
                    f0 = __builtin_nontemporal_load(gl(wp + lane));
                    wp += step_stride;
                    --pref_rem;
                }
                const uint32_t w0 = __shfl(c0, (lane - 1) & 31, 32);
                const i32x2 b0 = decode_mul24_i8_k8_words(w0, c0);
#pragma unroll
                for (int t = 0; t < MT; ++t) {
                    const i32x2 xa = *reinterpret_cast<const i32x2*>(xq_kb + mr[t] * 128 + s * 16);
                    g[t] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, xa, true, b0, g[t], false);
                }
                c0 = n0;
                n0 = p0;
                p0 = f0;
                __builtin_amdgcn_sched_barrier(0);
            }
            const float* sc_kb = mat.xsc + kb_row;
#pragma unroll
            for (int t = 0; t < MT; ++t) {
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const int rr = t * 16 + 8 * h + r;
                    const float sc = (rr < M) ? sc_kb[rr] : 0.f;
                    acc[t][r] = __builtin_fmaf(sc, static_cast<float>(g[t][r]), acc[t][r]);
                }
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
            i32x8 g[MT];
#pragma unroll
            for (int t = 0; t < MT; ++t) g[t] = i32x8{};
            const long long kb_row = static_cast<long long>(kb_start + kb) * M;
            const int8_t* xq_kb = mat.xq + kb_row * 128 + 8 * h;
#pragma unroll
            for (int s = 0; s < 8; ++s) {
                uint32_t flo0 = 0u, fhi0 = 0u;
                if (pref_rem > 0) {
                    flo0 = __builtin_nontemporal_load(gl(wp + lane));
                    fhi0 = __builtin_nontemporal_load(gl(wp + lhi));
                    wp += step_stride;
                    --pref_rem;
                }
                const i32x2 b0 = decode_mul24_i8_k12_words(lo0, hi0, lane);
#pragma unroll
                for (int t = 0; t < MT; ++t) {
                    const i32x2 xa = *reinterpret_cast<const i32x2*>(xq_kb + mr[t] * 128 + s * 16);
                    g[t] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, xa, true, b0, g[t], false);
                }
                lo0 = nlo0; hi0 = nhi0;
                nlo0 = flo0; nhi0 = fhi0;
                __builtin_amdgcn_sched_barrier(0);
            }
            const float* sc_kb = mat.xsc + kb_row;
#pragma unroll
            for (int t = 0; t < MT; ++t) {
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const int rr = t * 16 + 8 * h + r;
                    const float sc = (rr < M) ? sc_kb[rr] : 0.f;
                    acc[t][r] = __builtin_fmaf(sc, static_cast<float>(g[t][r]), acc[t][r]);
                }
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

template <int K2, int MT>
__device__ __forceinline__ void m24_dec_i8_pr_group_body(const Exl3M24PrGroupArgs& a) {
    const int gnb = static_cast<int>(blockIdx.x);
    int mi = 0;
#pragma unroll
    for (int i = 1; i < 4; ++i) {
        if (i < a.count && gnb >= a.mats[i].nb_off) mi = i;
    }
    mi = uniform_i32(mi);
    const Exl3M24PrMat& m = a.mats[mi];
    const int nb = gnb - m.nb_off;
    if (nb < 0 || nb * 128 >= m.N) return;
    m24_dec_i8_pr_core<K2, MT>(m, a.z, a.flags, a.y_kind, a.M, a.K, a.SK, nb, gnb);
}

#else
__device__ __forceinline__ void m24_rot_q128_group_body(const Exl3M24RotQ128Args&) { __builtin_trap(); }
__device__ __forceinline__ void m24_gnorm_rot_q128_body(const Exl3M24GnormRotQ128Args&) { __builtin_trap(); }
template <int K2, int MT>
__device__ __forceinline__ void m24_dec_i8_pr_core(const Exl3M24PrMat&, float*, unsigned int*, int, int, int, int, int, int) { __builtin_trap(); }
template <int K2, int MT>
__device__ __forceinline__ void m24_dec_i8_pr_group_body(const Exl3M24PrGroupArgs&) { __builtin_trap(); }
#endif
