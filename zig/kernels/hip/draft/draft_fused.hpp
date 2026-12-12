#pragma once

// Fused DFlash2 kernels: absorb K norm+RoPE+ringPut, Q+K norm+RoPE, dynConv+res+RMS, and gfx12 WMMA attention.

namespace {

__device__ __forceinline__ float df_wave_sum(float x) {
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) x += __shfl_xor(x, mask, 32);
    return __shfl(x, 0, 32);
}

// One wave (32 lanes) RMS-norms and rotates one 128-dim head (rotary=128, half=64) with 0 LDS, bit-exact to tf_qk_rope.
__device__ __forceinline__ void df_norm_rope_128(const void* src, int kind, long long at, const float* weight,
                                                 float eps, int p, float theta, float* wide_out, void* ring_out,
                                                 long long ring_at) {
    const int lane = threadIdx.x & 31;
    float v[4];
    float sum = 0.f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float x = load(src, kind, at + lane + 32 * j);
        v[j] = x;
        sum += x * x;
    }
    const float inv = rsqrtf(df_wave_sum(sum) / 128.f + eps);
    float nv[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) nv[j] = rounded(v[j] * inv * weight[lane + 32 * j], kind);

    auto emit = [&](int i, float x1, float x2) {
        const float freq = 1.f / powf(theta, static_cast<float>(i) / 64.f);
        const float ang = static_cast<float>(p) * freq;
        const float c = cosf(ang), sn = sinf(ang);
        const float y0 = rounded(x1 * c - x2 * sn, kind);
        const float y1 = rounded(x1 * sn + x2 * c, kind);
        if (wide_out != nullptr) {
            wide_out[i] = y0;
            wide_out[64 + i] = y1;
        }
        if (ring_out != nullptr) {
            store(ring_out, kind, ring_at + i, y0);
            store(ring_out, kind, ring_at + 64 + i, y1);
        }
    };
    emit(lane, nv[0], nv[2]);
    emit(lane + 32, nv[1], nv[3]);
}

#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12_generic__)

typedef __fp16 df_v8hf __attribute__((ext_vector_type(8)));
typedef __fp16 df_v2hf __attribute__((ext_vector_type(2)));
typedef short df_v8s __attribute__((ext_vector_type(8)));
typedef float df_v8f __attribute__((ext_vector_type(8)));
typedef uint32_t df_u32x4 __attribute__((ext_vector_type(4)));
typedef __attribute__((address_space(1))) df_v8s* df_gv8s;

__device__ __forceinline__ float df_ex2(float x) {
#if __has_builtin(__builtin_amdgcn_exp2f)
    return __builtin_amdgcn_exp2f(x);
#else
    return exp2f(x);
#endif
}

__device__ __forceinline__ df_v8hf df_mk(uint2 lo, uint2 hi) {
    union {
        uint32_t w[4];
        df_v8hf f;
    } u;
    u.w[0] = lo.x;
    u.w[1] = lo.y;
    u.w[2] = hi.x;
    u.w[3] = hi.y;
    return u.f;
}

__device__ __forceinline__ uint32_t df_pk_f16(float x, float y) {
    union {
        df_v2hf h;
        uint32_t u;
    } q;
    q.h = __builtin_amdgcn_cvt_pkrtz(x, y);
    return q.u;
}

template <int kKind>
__device__ __forceinline__ uint32_t df_from16(uint32_t w) {
    if constexpr (kKind == 1) return w;
    union {
        df_v2hf h;
        uint32_t u;
    } q;
    q.h = __builtin_amdgcn_cvt_pkrtz(__builtin_bit_cast(float, w << 16),
                                     __builtin_bit_cast(float, w & 0xffff0000u));
    return q.u;
}

__device__ __forceinline__ float df_swap16(float x) {
    return __uint_as_float(static_cast<uint32_t>(__builtin_amdgcn_permlanex16(
        static_cast<int>(__float_as_uint(x)), static_cast<int>(__float_as_uint(x)), 0x76543210u, 0xFEDCBA98u, false,
        false)));
}

__device__ __forceinline__ float df_swap16_fi(float x) {
    return __uint_as_float(static_cast<uint32_t>(__builtin_amdgcn_permlanex16(
        static_cast<int>(__float_as_uint(x)), static_cast<int>(__float_as_uint(x)), 0x76543210u, 0xFEDCBA98u, true,
        false)));
}

__device__ __forceinline__ uint2 df_swap16_u2(uint2 v) {
    return make_uint2(__builtin_bit_cast(uint32_t, df_swap16(__builtin_bit_cast(float, v.x))),
                      __builtin_bit_cast(uint32_t, df_swap16(__builtin_bit_cast(float, v.y))));
}

__device__ __forceinline__ uint4 df_load_tr_b128(const uint16_t* p) {
    return __builtin_bit_cast(uint4, __builtin_amdgcn_global_load_tr_b128_v8i16((df_gv8s)p));
}

template <int kKind>
__device__ __forceinline__ uint32_t df_pack2(float y0, float y1) {
    if constexpr (kKind == 2) {
        return static_cast<uint32_t>(float_to_bf16(y0)) | (static_cast<uint32_t>(float_to_bf16(y1)) << 16);
    } else {
        return static_cast<uint32_t>(__half_as_ushort(__float2half(y0))) |
               (static_cast<uint32_t>(__half_as_ushort(__float2half(y1))) << 16);
    }
}

// 1-launch gfx12 WMMA drafter attention (head=128, gqa=8, last-split merge); ROPE norms/rotates 16-bit q/k inline.
template <int kKind, bool ROPE = false>
__device__ __forceinline__ void draft_attn_wmma12_impl(const float* __restrict__ Q, const float* __restrict__ KB,
                                                       const uint16_t* __restrict__ VB, const unsigned* __restrict__ mask,
                                                       const DraftSegment* __restrict__ segments, int block_rows,
                                                       int heads, int kv_heads, int W, int window, int layer, int parts,
                                                       float* __restrict__ PM, float* __restrict__ PL,
                                                       float* __restrict__ PO, unsigned int* __restrict__ flags,
                                                       void* __restrict__ OUT, const float* qn = nullptr,
                                                       const float* kn = nullptr, const int* pos = nullptr,
                                                       float theta = 0.f, float eps = 0.f) {
    constexpr int kDim = 128, kGqa = 8, kNks = 8, kW = 8;
    constexpr float kGrow = 14.0f;

    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int c = lane & 15;
    const int h = lane >> 4;
    const int vg = lane >> 3;
    const int vj = lane & 7;
    const int kvh = blockIdx.x;
    const int m = blockIdx.y;
    const int part = blockIdx.z;

    const int stream = m / block_rows;
    const int local = m % block_rows;
    const DraftSegment sg = segments[stream];
    const int width = kv_heads * kDim;
    const uint16_t* RK = reinterpret_cast<const uint16_t*>(sg.ring) + static_cast<long long>(layer) * 2 * W * width;
    const uint16_t* RV = RK + static_cast<long long>(W) * width;
    long long first = max(sg.begin, sg.position + local - window + 1);
    if (first > sg.position) first = sg.position;
    const int ring_keys = static_cast<int>(sg.position - first);
    const int keys = ring_keys + block_rows;

    const int n_tiles = (keys + 15) >> 4;
    int eff_parts = (keys <= 128) ? 1 : ((n_tiles + 7) >> 3);
    if (eff_parts < 1) eff_parts = 1;
    if (eff_parts > parts) eff_parts = parts;
    if (part >= eff_parts) return;

    __shared__ union {
        struct {
            uint32_t qf[kNks][4][32];  // 4 KiB
            float rq[kGqa][kDim];      // ROPE: the block's q heads
            float rk[32][kDim];        // ROPE: its block keys
        } s;
        float o[kW][kGqa][kDim];  // 32 KiB
    } sm;
    __shared__ float sm_m[kW][kGqa];
    __shared__ float sm_l[kW][kGqa];
    __shared__ int is_last_s;

    // 0. ROPE: wave w's q head and block keys w, w + 8, .. normed and rotated into fp32 rows in LDS.
    if constexpr (ROPE) {
        df_norm_rope_128(Q, kKind, (static_cast<long long>(m) * heads + kvh * kGqa + wave) * kDim, qn, eps, pos[m],
                         theta, sm.s.rq[wave], nullptr, 0);
        for (int r = wave; r < block_rows; r += kW) {
            const int row = stream * block_rows + r;
            df_norm_rope_128(KB, kKind, (static_cast<long long>(row) * kv_heads + kvh) * kDim, kn, eps, pos[row], theta,
                             sm.s.rk[r], nullptr, 0);
        }
        __syncthreads();
    }

    // 1. Cooperative 8-wave load of Q -> sm.s.qf (scaled by 1/sqrt(128) * log2(e)).
    {
        const float mul = rsqrtf(static_cast<float>(kDim)) * 1.44269504089f;
        const float* qp = ROPE ? sm.s.rq[min(c, kGqa - 1)]
                               : Q + (static_cast<long long>(m) * heads + kvh * kGqa + min(c, kGqa - 1)) * kDim;
        const float4 lo4 = *reinterpret_cast<const float4*>(qp + 16 * wave + 8 * h);
        const float4 hi4 = *reinterpret_cast<const float4*>(qp + 16 * wave + 8 * h + 4);
        sm.s.qf[wave][0][lane] = df_pk_f16(lo4.x * mul, lo4.y * mul);
        sm.s.qf[wave][1][lane] = df_pk_f16(lo4.z * mul, lo4.w * mul);
        sm.s.qf[wave][2][lane] = df_pk_f16(hi4.x * mul, hi4.y * mul);
        sm.s.qf[wave][3][lane] = df_pk_f16(hi4.z * mul, hi4.w * mul);
    }
    __syncthreads();

    const int total_sub = eff_parts * kW;
    const int sub = part * kW + wave;
    const int t_lo = static_cast<int>(static_cast<long long>(sub) * n_tiles / total_sub);
    const int t_hi = static_cast<int>(static_cast<long long>(sub + 1) * n_tiles / total_sub);
    const int lo = t_lo << 4;
    const int hi = min(keys, t_hi << 4);
    const unsigned seen = mask != nullptr ? mask[m] : 0u;
    auto visible = [&](int index) {
        return index < ring_keys || mask == nullptr || ((seen >> (index - ring_keys)) & 1u) != 0;
    };
    auto ring_row = [&](int index) { return static_cast<long long>((first + index) % W) * width + kvh * kDim; };
    auto block_row = [&](int index) {
        return (static_cast<long long>(stream * block_rows + index - ring_keys) * kv_heads + kvh) * kDim;
    };

    df_v8f acc[kNks];
#pragma unroll
    for (int t = 0; t < kNks; ++t) acc[t] = df_v8f{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float m_ref = -INFINITY, lrow = 0.f;

    if (lo < hi) {
        m_ref = -3.0e38f;
        float off = 3.0e38f, l_i = 0.f;
        for (int t0 = lo; t0 < hi; t0 += 16) {
            const int tn = min(16, hi - t0);
            const int idx_k = t0 + min(c, tn - 1);
            const int idx_v0 = t0 + min(vj, tn - 1);
            const int idx_v1 = t0 + min(8 + vj, tn - 1);
            const uint16_t* vp0 = (idx_v0 < ring_keys ? (RV + ring_row(idx_v0)) : (VB + block_row(idx_v0))) + vg * 8;
            const uint16_t* vp1 = (idx_v1 < ring_keys ? (RV + ring_row(idx_v1)) : (VB + block_row(idx_v1))) + vg * 8;
            uint4 v0 = df_load_tr_b128(vp0);
            uint4 v1 = df_load_tr_b128(vp1);

            const bool is_ring = (idx_k < ring_keys);
            const uint16_t* kr = is_ring ? (RK + ring_row(idx_k)) : nullptr;
            const float* kf = is_ring ? nullptr : ROPE ? sm.s.rk[idx_k - ring_keys] : (KB + block_row(idx_k));
            df_v8f s = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int kg = 0; kg < kNks; kg += 2) {
                df_v8hf kb[2], qv[2];
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const int kt = kg + j;
                    if (is_ring) {
                        const df_u32x4 r4 = *reinterpret_cast<const df_u32x4*>(kr + 16 * kt + 8 * h);
                        kb[j] = df_mk(make_uint2(df_from16<kKind>(r4[0]), df_from16<kKind>(r4[1])),
                                      make_uint2(df_from16<kKind>(r4[2]), df_from16<kKind>(r4[3])));
                    } else {
                        const float4 a4 = *reinterpret_cast<const float4*>(kf + 16 * kt + 8 * h);
                        const float4 b4 = *reinterpret_cast<const float4*>(kf + 16 * kt + 8 * h + 4);
                        kb[j] = df_mk(make_uint2(df_pk_f16(a4.x, a4.y), df_pk_f16(a4.z, a4.w)),
                                      make_uint2(df_pk_f16(b4.x, b4.y), df_pk_f16(b4.z, b4.w)));
                    }
                    qv[j] = df_mk(make_uint2(sm.s.qf[kt][0][lane], sm.s.qf[kt][1][lane]),
                                  make_uint2(sm.s.qf[kt][2][lane], sm.s.qf[kt][3][lane]));
                }
                __builtin_amdgcn_sched_barrier(0);
#pragma unroll
                for (int j = 0; j < 2; ++j) s = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(kb[j], qv[j], s);
            }

            float sc[8];
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int ke = 8 * h + e;
                sc[e] = (ke < tn && visible(t0 + ke)) ? s[e] : -INFINITY;
            }
            float smax = sc[0];
#pragma unroll
            for (int e = 1; e < 8; ++e) smax = fmaxf(smax, sc[e]);

            if (__builtin_amdgcn_ballot_w32(smax > m_ref + kGrow)) {
                const float rmax = fmaxf(smax, df_swap16(smax));
                const float mnew = fmaxf(fmaxf(m_ref, rmax), -3.0e38f);
                const float alpha = df_ex2(m_ref - mnew);
#pragma unroll
                for (int dt = 0; dt < kNks; ++dt)
#pragma unroll
                    for (int e = 0; e < 8; ++e) acc[dt][e] *= alpha;
                l_i *= alpha;
                m_ref = mnew;
                off = -mnew;
            }

            uint32_t pw[4];
            const df_v2hf one = {static_cast<__fp16>(1.0f), static_cast<__fp16>(1.0f)};
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const float p0 = (sc[2 * e] > -3.0e38f) ? df_ex2(sc[2 * e] + off) : 0.f;
                const float p1 = (sc[2 * e + 1] > -3.0e38f) ? df_ex2(sc[2 * e + 1] + off) : 0.f;
                pw[e] = df_pk_f16(p0, p1);
                l_i = __builtin_amdgcn_fdot2(__builtin_bit_cast(df_v2hf, pw[e]), one, l_i, false);
            }
            const df_v8hf p16 = df_mk(make_uint2(pw[0], pw[1]), make_uint2(pw[2], pw[3]));

#pragma unroll
            for (int dg = 0; dg < kDim / 32; ++dg) {
                uint4 nv0, nv1;
                if (dg + 1 < kDim / 32) {
                    nv0 = df_load_tr_b128(vp0 + (dg + 1) * 32);
                    nv1 = df_load_tr_b128(vp1 + (dg + 1) * 32);
                }
                const uint2 s_lo = df_swap16_u2(h == 0 ? make_uint2(v1.x, v1.y) : make_uint2(v0.x, v0.y));
                const uint2 s_hi = df_swap16_u2(h == 0 ? make_uint2(v1.z, v1.w) : make_uint2(v0.z, v0.w));
                const uint2 a0 = (h == 0) ? make_uint2(v0.x, v0.y) : s_lo;
                const uint2 a1 = (h == 0) ? make_uint2(v0.z, v0.w) : s_hi;
                const uint2 b0 = (h == 0) ? s_lo : make_uint2(v1.x, v1.y);
                const uint2 b1 = (h == 0) ? s_hi : make_uint2(v1.z, v1.w);
                const df_v8hf vb0 = df_mk(make_uint2(df_from16<kKind>(a0.x), df_from16<kKind>(a0.y)),
                                          make_uint2(df_from16<kKind>(a1.x), df_from16<kKind>(a1.y)));
                const df_v8hf vb1 = df_mk(make_uint2(df_from16<kKind>(b0.x), df_from16<kKind>(b0.y)),
                                          make_uint2(df_from16<kKind>(b1.x), df_from16<kKind>(b1.y)));
                __builtin_amdgcn_sched_barrier(0);
                acc[2 * dg] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(vb0, p16, acc[2 * dg]);
                acc[2 * dg + 1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(vb1, p16, acc[2 * dg + 1]);
                if (dg + 1 < kDim / 32) {
                    v0 = nv0;
                    v1 = nv1;
                }
            }
        }
        lrow = l_i + df_swap16_fi(l_i);
    }

    if (c < kGqa && h == 0) {
        sm_m[wave][c] = (lrow > 0.f) ? m_ref : -INFINITY;
        sm_l[wave][c] = lrow;
    }
    __syncthreads();

    const int hl = wave;
    float top = -INFINITY;
    float mw[kW], lw[kW];
#pragma unroll
    for (int w = 0; w < kW; ++w) {
        mw[w] = sm_m[w][hl];
        lw[w] = sm_l[w][hl];
        if (lw[w] > 0.f) top = fmaxf(top, mw[w]);
    }
    float ww[kW], lsum = 0.f;
#pragma unroll
    for (int w = 0; w < kW; ++w) {
        ww[w] = (lw[w] > 0.f) ? df_ex2(mw[w] - top) : 0.f;
        lsum += lw[w] * ww[w];
    }

    if (c < kGqa) {
#pragma unroll
        for (int dt = 0; dt < kNks; ++dt) *reinterpret_cast<df_v8f*>(&sm.o[wave][c][dt * 16 + 8 * h]) = acc[dt];
    }
    __syncthreads();

    const int dbase = lane * 4;
    float4 sum = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll 1
    for (int w = 0; w < kW; ++w) {
        const float4 v = *reinterpret_cast<const float4*>(&sm.o[w][hl][dbase]);
        sum.x += v.x * ww[w];
        sum.y += v.y * ww[w];
        sum.z += v.z * ww[w];
        sum.w += v.w * ww[w];
    }

    const long long row_head = static_cast<long long>(m) * heads + kvh * kGqa + hl;
    uint16_t* out16 = static_cast<uint16_t*>(OUT);
    if (eff_parts == 1) {
        const float inv_l = (lsum > 0.f) ? (1.f / lsum) : 0.f;
        const uint32_t o0 = df_pack2<kKind>(sum.x * inv_l, sum.y * inv_l);
        const uint32_t o1 = df_pack2<kKind>(sum.z * inv_l, sum.w * inv_l);
        *reinterpret_cast<uint2*>(out16 + row_head * kDim + dbase) = make_uint2(o0, o1);
        return;
    }

    const long long pslot = row_head * kChunks + part;
    if (lane == 0) {
        PM[pslot] = (lsum > 0.f) ? top : -INFINITY;
        PL[pslot] = lsum;
    }
    *reinterpret_cast<float4*>(PO + pslot * kDim + dbase) = sum;

    __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
    __syncthreads();
    if (tid == 0) {
        const int fidx = m * kv_heads + kvh;
        const unsigned int prev =
            __scoped_atomic_fetch_add(&flags[fidx], 1u, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE);
        is_last_s = (static_cast<int>(prev) == eff_parts - 1) ? 1 : 0;
        if (is_last_s) __scoped_atomic_store_n(&flags[fidx], 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
    }
    __syncthreads();
    if (!is_last_s) return;
    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE);

    const long long base = row_head * kChunks;
    float mtop = -INFINITY;
    float pmv[kChunks], plv[kChunks];
    for (int p = 0; p < eff_parts; ++p) {
        pmv[p] = PM[base + p];
        plv[p] = PL[base + p];
        if (plv[p] > 0.f) mtop = fmaxf(mtop, pmv[p]);
    }
    float total = 0.f;
    float4 oacc = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int p = 0; p < eff_parts; ++p) {
        if (plv[p] <= 0.f) continue;
        const float w = df_ex2(pmv[p] - mtop);
        total += plv[p] * w;
        const float4 v = *reinterpret_cast<const float4*>(PO + (base + p) * kDim + dbase);
        oacc.x += v.x * w;
        oacc.y += v.y * w;
        oacc.z += v.z * w;
        oacc.w += v.w * w;
    }
    const float inv_t = (total > 0.f) ? (1.f / total) : 0.f;
    const uint32_t o0 = df_pack2<kKind>(oacc.x * inv_t, oacc.y * inv_t);
    const uint32_t o1 = df_pack2<kKind>(oacc.z * inv_t, oacc.w * inv_t);
    *reinterpret_cast<uint2*>(out16 + row_head * kDim + dbase) = make_uint2(o0, o1);
}

#endif  // gfx12

template <int kKind>
__device__ __forceinline__ float df_load_s(uint16_t u) {
    if constexpr (kKind == 2) return bf16_to_float(u);
    return __half2float(__ushort_as_half(u));
}

template <int kKind>
__device__ __forceinline__ uint16_t df_store_s(float v) {
    if constexpr (kKind == 2) return float_to_bf16(v);
    return __half_as_ushort(__float2half(v));
}

template <int kKind>
__device__ __forceinline__ float df_round_s(float v) {
    return df_load_s<kKind>(df_store_s<kKind>(v));
}

template <int kKind>
__device__ __forceinline__ void draft_dyn_conv_rms_impl(const void* X, const void* DYN, const float* BASE,
                                                        const void* RES, const float* NORM_W, void* H_OUT, void* X_OUT,
                                                        int D, int group, int branch, int block_rows, int skip_first,
                                                        float eps) {
    const int t = blockIdx.x, tid = threadIdx.x;
    const int local = t % block_rows;
    if (skip_first && local == 0) return;

    const uint16_t* xp = static_cast<const uint16_t*>(X);
    const uint16_t* dp = static_cast<const uint16_t*>(DYN);
    const uint16_t* rp = static_cast<const uint16_t*>(RES);
    uint16_t* hp = static_cast<uint16_t*>(H_OUT);
    uint16_t* op = static_cast<uint16_t*>(X_OUT);

    const int groups = D / group;
    const bool pow2_g = (group & (group - 1)) == 0;
    const int gshift = pow2_g ? (__ffs(group) - 1) : 0;
    const long long xrow0 = static_cast<long long>(t) * D;
    const long long xrow1 = static_cast<long long>(t - 1) * D;
    const long long drow0 = static_cast<long long>(t) * (4 * groups) + static_cast<long long>(branch * 2) * groups;
    const long long drow1 = drow0 + groups;
    const float* b0 = BASE + static_cast<long long>(branch * 2) * D;
    const float* b1 = b0 + D;
    const bool has_l1 = (local > 0);

    uint16_t lx0[8], lx1[8], lr0[8], ld0[8], ld1[8];
    float lb0[8], lb1[8], lnw[8];
    const bool has_res = (rp != nullptr), has_nw = (NORM_W != nullptr);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int c = tid + k * 256;
        if (c >= D) break;
        const int g = pow2_g ? (c >> gshift) : (c / group);
        lx0[k] = xp[xrow0 + c]; ld0[k] = dp[drow0 + g]; lb0[k] = b0[c];
        if (has_l1) { lx1[k] = xp[xrow1 + c]; ld1[k] = dp[drow1 + g]; lb1[k] = b1[c]; }
        if (has_res) lr0[k] = rp[xrow0 + c];
        if (has_nw) lnw[k] = NORM_W[c];
    }
    float rv[8];
    float sum = 0.f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int c = tid + k * 256;
        if (c >= D) break;
        const float x0 = df_load_s<kKind>(lx0[k]);
        const float d0 = df_load_s<kKind>(ld0[k]);
        float total = df_round_s<kKind>(lb0[k] * x0);
        total = df_round_s<kKind>(total + df_round_s<kKind>(d0 * x0));
        if (has_l1) {
            const float x1 = df_load_s<kKind>(lx1[k]);
            const float d1 = df_load_s<kKind>(ld1[k]);
            total = df_round_s<kKind>(total + df_round_s<kKind>(lb1[k] * x1));
            total = df_round_s<kKind>(total + df_round_s<kKind>(d1 * x1));
        }
        if (has_res) total = df_round_s<kKind>(total + df_load_s<kKind>(lr0[k]));
        if (hp != nullptr) hp[xrow0 + c] = df_store_s<kKind>(total);
        rv[k] = total;
        sum += total * total;
    }

    __shared__ float ws[8];
    const int wave = tid >> 5, lane = tid & 31;
    const float wsum = df_wave_sum(sum);
    if (lane == 0) ws[wave] = wsum;
#if defined(__GFX11__) || defined(__GFX12__)
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local"); __builtin_amdgcn_s_barrier(); __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#else
    __syncthreads();
#endif
    const float total_sq = (ws[0] + ws[1]) + (ws[2] + ws[3]) + (ws[4] + ws[5]) + (ws[6] + ws[7]);
    const float inv = rsqrtf(total_sq / static_cast<float>(D) + eps);

    const int out_row = skip_first ? ((t / block_rows) * (block_rows - 1) + local - 1) : t;
    const long long orow = static_cast<long long>(out_row) * D;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int c = tid + k * 256;
        if (c >= D) break;
        float val = rv[k] * inv;
        if (has_nw) val *= lnw[k];
        op[orow + c] = df_store_s<kKind>(val);
    }
}
}  // namespace

extern "C" {

// Fused absorb K RMSNorm+RoPE + ringPut(K, V) directly into RK, RV. Grid (kv_heads, rows, 1), block (32).
__global__ void __launch_bounds__(32)
tf_draft_absorb_kv(const void* K, const uint16_t* V, const float* k_norm, const int* pos, int kind, void* RK,
                   uint16_t* RV, int kv_heads, long long pos0, int W, float theta, float eps) {
    const int kvh = blockIdx.x, r = blockIdx.y, lane = threadIdx.x;
    const int width = kv_heads * kHead;
    const long long src_at = (static_cast<long long>(r) * kv_heads + kvh) * kHead;
    const long long slot = (pos0 + r) % W;
    const long long dst_at = slot * width + static_cast<long long>(kvh) * kHead;
    df_norm_rope_128(K, kind, src_at, k_norm, eps, pos[r], theta, nullptr, RK, dst_at);
    *reinterpret_cast<uint2*>(RV + dst_at + lane * 4) = *reinterpret_cast<const uint2*>(V + src_at + lane * 4);
}

// Batched tf_draft_absorb_kv over streams and layers (`ring_layer` bytes/layer). Grid (kv_heads, rows, layers), 32T.
__global__ void __launch_bounds__(32)
tf_draft_absorb_kv_pass(const void* KV, const float* k_norms, const int* pos, int kind, const DraftPass p, int kv_heads,
                        int W, long long ring_layer, float theta, float eps) {
    const int kvh = blockIdx.x, r = blockIdx.y, z = blockIdx.z, lane = threadIdx.x;
    const int width = kv_heads * kHead;
    const int s = draft_pass_seg(p, r);
    const long long src_at = (static_cast<long long>(r) * gridDim.z + z) * 2 * width + static_cast<long long>(kvh) * kHead;
    const long long slot = (p.start[s] + (r - p.row0[s])) % W;
    const long long dst_at = slot * width + static_cast<long long>(kvh) * kHead;
    void* RK = reinterpret_cast<char*>(p.a[s]) + z * ring_layer;
    uint16_t* RV = reinterpret_cast<uint16_t*>(reinterpret_cast<char*>(p.b[s]) + z * ring_layer);
    df_norm_rope_128(KV, kind, src_at, k_norms + z * kHead, eps, pos[r], theta, nullptr, RK, dst_at);
    const uint16_t* V = static_cast<const uint16_t*>(KV) + src_at + width;
    *reinterpret_cast<uint2*>(RV + dst_at + lane * 4) = *reinterpret_cast<const uint2*>(V + lane * 4);
}

// Fused Q + K RMSNorm+RoPE in one launch (head=128, rotary=128, 0 LDS). Grid (heads + kv_heads, rows, 1), block (32).
__global__ void __launch_bounds__(32)
tf_draft_qk_rope(const void* Q, const void* K, const float* q_norm, const float* k_norm, const int* pos, int kind,
                 float* q32, float* k32, int heads, int kv_heads, float theta, float eps) {
    const int w = blockIdx.x, r = blockIdx.y;
    if (w < heads) {
        const long long at = (static_cast<long long>(r) * heads + w) * kHead;
        df_norm_rope_128(Q, kind, at, q_norm, eps, pos[r], theta, q32 + at, nullptr, 0);
    } else {
        const int h = w - heads;
        const long long at = (static_cast<long long>(r) * kv_heads + h) * kHead;
        df_norm_rope_128(K, kind, at, k_norm, eps, pos[r], theta, k32 + at, nullptr, 0);
    }
}

// Fused dyn_conv(branch=1) + res -> H_OUT + RMSNorm -> X_OUT (D <= 2048; skip_first=1 fuses mask_rows for final_norm).
__global__ void __launch_bounds__(256)
tf_draft_dyn_conv_rms(const void* X, const void* DYN, const float* BASE, const void* RES, const float* NORM_W,
                      void* H_OUT, void* X_OUT, int kind, int D, int group, int branch, int block_rows,
                      int skip_first, float eps) {
    if (kind == 2) {
        draft_dyn_conv_rms_impl<2>(X, DYN, BASE, RES, NORM_W, H_OUT, X_OUT, D, group, branch, block_rows, skip_first,
                                   eps);
    } else {
        draft_dyn_conv_rms_impl<1>(X, DYN, BASE, RES, NORM_W, H_OUT, X_OUT, D, group, branch, block_rows, skip_first,
                                   eps);
    }
}

}  // extern "C"
