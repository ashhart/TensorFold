#pragma once

// Gate sparse attention within one workgroup for short rows; otherwise merge the active splits after arrival.

struct FnSparseVreg1GateArgs {
    const float* q;
    const void* k;
    const void* v;
    const int* ids;
    long long id_stride;
    const int* count;
    const int* sparse;
    float* parts_o;
    float* parts_ms;
    const void* qg;
    void* out;
    unsigned int* flags;
    int heads;
    int kv_heads;
    long long cap;
    float scale;
    int parts;
};

namespace {

#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12_generic__)

__device__ __forceinline__ void svg_lds_barrier() {
#if defined(__GFX11__) || defined(__GFX12__)
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#else
    __syncthreads();
#endif
}

template <int kKind>
__device__ __forceinline__ uint32_t vreg_gate_pack2(float y0, float y1, uint32_t gw) {
    if constexpr (kKind == 2) {
        const float g0 = bf16_to_float(static_cast<uint16_t>(gw & 0xffffu));
        const float g1 = bf16_to_float(static_cast<uint16_t>(gw >> 16));
        return static_cast<uint32_t>(float_to_bf16(y0 * sigmoid(g0))) |
               (static_cast<uint32_t>(float_to_bf16(y1 * sigmoid(g1))) << 16);
    } else {
        const float g0 = __half2float(__ushort_as_half(static_cast<uint16_t>(gw & 0xffffu)));
        const float g1 = __half2float(__ushort_as_half(static_cast<uint16_t>(gw >> 16)));
        return static_cast<uint32_t>(__half_as_ushort(__float2half(y0 * sigmoid(g0)))) |
               (static_cast<uint32_t>(__half_as_ushort(__float2half(y1 * sigmoid(g1)))) << 16);
    }
}

template <int kKind>
__device__ __forceinline__ void sparse_vreg1_gate_impl(FnSparseVreg1GateArgs a) {
    constexpr int kDim = 256, kGqa = 8, kNks = 16, kW = 8;
    constexpr int kPassDt = 8, kPassDim = kPassDt * 16;  // 128 dims/pass -> 32 KiB LDS, 2 passes
    constexpr float kGrow = 14.0f;

    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int c = lane & 15;
    const int h = lane >> 4;
    const int vg = lane >> 3;
    const int vj = lane & 7;
    const int g = blockIdx.x;
    const int r = blockIdx.y;
    const int part = blockIdx.z;

    const int n = a.count[r];
    if (n <= 0) {
        if (part == 0) {
            const long long row_head = static_cast<long long>(r) * a.heads + g * kGqa + wave;
            uint16_t* out16 = static_cast<uint16_t*>(a.out);
            *reinterpret_cast<uint4*>(out16 + row_head * kDim + lane * 8) = make_uint4(0u, 0u, 0u, 0u);
        }
        return;
    }

    const int n_tiles = (n + 15) >> 4;
    int eff_parts = (n <= 128) ? 1 : ((n_tiles + 7) >> 3);
    if (eff_parts < 1) eff_parts = 1;
    if (eff_parts > a.parts) eff_parts = a.parts;
    if (part >= eff_parts) return;

    __shared__ union {
        uint32_t qf[kNks][4][32];     // 8 KiB shared across all 8 waves
        float o[kW][kGqa][kPassDim];  // 32 KiB
    } sm;
    __shared__ float sm_m[kW][kGqa];
    __shared__ float sm_l[kW][kGqa];
    __shared__ int is_last_s;

    // 1. Cooperative 8-wave load of Q -> sm.qf
    {
        const float mul = a.scale * 1.44269504089f;
        const float* qp = a.q + (static_cast<long long>(r) * a.heads + g * kGqa + min(c, kGqa - 1)) * kDim;
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int t = wave * 2 + k;
            const float4 lo4 = *reinterpret_cast<const float4*>(qp + 16 * t + 8 * h);
            const float4 hi4 = *reinterpret_cast<const float4*>(qp + 16 * t + 8 * h + 4);
            sm.qf[t][0][lane] = vreg_pk_f16(lo4.x * mul, lo4.y * mul);
            sm.qf[t][1][lane] = vreg_pk_f16(lo4.z * mul, lo4.w * mul);
            sm.qf[t][2][lane] = vreg_pk_f16(hi4.x * mul, hi4.y * mul);
            sm.qf[t][3][lane] = vreg_pk_f16(hi4.z * mul, hi4.w * mul);
        }
    }
    svg_lds_barrier();

    // 2. Tile-aligned sub-split across eff_parts * 8 waves
    const int total_sub = eff_parts * kW;
    const int sub = part * kW + wave;
    const int t_lo = static_cast<int>(static_cast<long long>(sub) * n_tiles / total_sub);
    const int t_hi = static_cast<int>(static_cast<long long>(sub + 1) * n_tiles / total_sub);
    const int lo = t_lo << 4;
    const int hi = min(n, t_hi << 4);
    const bool listed = a.ids != nullptr && a.sparse != nullptr && a.sparse[r] != 0;

    vreg_v8f acc[kNks];
#pragma unroll
    for (int t = 0; t < kNks; ++t) acc[t] = vreg_v8f{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float m_ref = -INFINITY, lrow = 0.f;

    if (lo < hi) {
        const long long head_base = static_cast<long long>(g) * a.cap * kDim;
        const uint16_t* k16 = static_cast<const uint16_t*>(a.k);
        const uint16_t* v16 = static_cast<const uint16_t*>(a.v);
        m_ref = -3.0e38f;
        float off = 3.0e38f, l_i = 0.f;
        typedef uint32_t u32x4 __attribute__((ext_vector_type(4)));

        for (int t0 = lo; t0 < hi; t0 += 16) {
            const int tn = min(16, hi - t0);
            const int jk = min(c, tn - 1);
            const long long tok_k = listed ? a.ids[r * a.id_stride + t0 + jk] : (t0 + jk);
            const uint16_t* k_row = k16 + head_base + tok_k * kDim;

            const int j0 = min(vj, tn - 1), j1 = min(8 + vj, tn - 1);
            const long long tok0 = listed ? a.ids[r * a.id_stride + t0 + j0] : (t0 + j0);
            const long long tok1 = listed ? a.ids[r * a.id_stride + t0 + j1] : (t0 + j1);
            const uint16_t* vp0 = v16 + head_base + tok0 * kDim + vg * 8;
            const uint16_t* vp1 = v16 + head_base + tok1 * kDim + vg * 8;

            // Preload initial V group before Q*K^T WMMA to overlap HBM latency with score GEMM + softmax.
            uint4 v0 = vreg_load_tr_b128(vp0);
            uint4 v1 = vreg_load_tr_b128(vp1);

            vreg_v8f s = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int kg = 0; kg < kNks; kg += 2) {
                vreg_v8hf kb[2], qv[2];
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const u32x4 r4 = __builtin_nontemporal_load(
                        (const __attribute__((address_space(1))) u32x4*)(k_row + 16 * (kg + j) + 8 * h));
                    kb[j] = vreg_mk(make_uint2(vreg_from_cache<kKind>(r4[0]), vreg_from_cache<kKind>(r4[1])),
                                    make_uint2(vreg_from_cache<kKind>(r4[2]), vreg_from_cache<kKind>(r4[3])));
                    const int kt = kg + j;
                    qv[j] = vreg_mk(make_uint2(sm.qf[kt][0][lane], sm.qf[kt][1][lane]),
                                    make_uint2(sm.qf[kt][2][lane], sm.qf[kt][3][lane]));
                }
                __builtin_amdgcn_sched_barrier(0);
#pragma unroll
                for (int j = 0; j < 2; ++j) s = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(kb[j], qv[j], s);
            }

            float sc[8];
#pragma unroll
            for (int e = 0; e < 8; ++e) sc[e] = (8 * h + e < tn) ? s[e] : -INFINITY;
            float smax = sc[0];
#pragma unroll
            for (int e = 1; e < 8; ++e) smax = fmaxf(smax, sc[e]);

            if (__builtin_amdgcn_ballot_w32(smax > m_ref + kGrow)) {
                const float rmax = fmaxf(smax, vreg_swap16(smax));
                const float mnew = fmaxf(fmaxf(m_ref, rmax), -3.0e38f);
                const float alpha = vreg_ex2(m_ref - mnew);
#pragma unroll
                for (int dt = 0; dt < kNks; ++dt) {
#pragma unroll
                    for (int e = 0; e < 8; ++e) acc[dt][e] *= alpha;
                }
                l_i *= alpha;
                m_ref = mnew;
                off = -mnew;
            }

            uint32_t pw[4];
            const vreg_v2hf one = {static_cast<__fp16>(1.0f), static_cast<__fp16>(1.0f)};
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                pw[e] = vreg_pk_f16(vreg_ex2(sc[2 * e] + off), vreg_ex2(sc[2 * e + 1] + off));
                l_i = __builtin_amdgcn_fdot2(__builtin_bit_cast(vreg_v2hf, pw[e]), one, l_i, false);
            }
            const vreg_v8hf p16 = vreg_mk(make_uint2(pw[0], pw[1]), make_uint2(pw[2], pw[3]));

#pragma unroll
            for (int dg = 0; dg < kDim / 32; ++dg) {
                uint4 nv0, nv1;
                if (dg + 1 < kDim / 32) {
                    nv0 = vreg_load_tr_b128(vp0 + (dg + 1) * 32);
                    nv1 = vreg_load_tr_b128(vp1 + (dg + 1) * 32);
                }
                const uint2 s_lo = vreg_swap16_u2(h == 0 ? make_uint2(v1.x, v1.y) : make_uint2(v0.x, v0.y));
                const uint2 s_hi = vreg_swap16_u2(h == 0 ? make_uint2(v1.z, v1.w) : make_uint2(v0.z, v0.w));
                const uint2 a0 = (h == 0) ? make_uint2(v0.x, v0.y) : s_lo;
                const uint2 a1 = (h == 0) ? make_uint2(v0.z, v0.w) : s_hi;
                const uint2 b0 = (h == 0) ? s_lo : make_uint2(v1.x, v1.y);
                const uint2 b1 = (h == 0) ? s_hi : make_uint2(v1.z, v1.w);
                const vreg_v8hf vb0 = vreg_mk(make_uint2(vreg_from_cache<kKind>(a0.x), vreg_from_cache<kKind>(a0.y)),
                                              make_uint2(vreg_from_cache<kKind>(a1.x), vreg_from_cache<kKind>(a1.y)));
                const vreg_v8hf vb1 = vreg_mk(make_uint2(vreg_from_cache<kKind>(b0.x), vreg_from_cache<kKind>(b0.y)),
                                              make_uint2(vreg_from_cache<kKind>(b1.x), vreg_from_cache<kKind>(b1.y)));
                __builtin_amdgcn_sched_barrier(0);
                acc[2 * dg] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(vb0, p16, acc[2 * dg]);
                acc[2 * dg + 1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(vb1, p16, acc[2 * dg + 1]);
                if (dg + 1 < kDim / 32) {
                    v0 = nv0;
                    v1 = nv1;
                }
            }
        }
        lrow = l_i + vreg_swap16_fi(l_i);
    }

    // 3. Write m/l outside union and sync once before reusing sm.o
    if (c < kGqa && h == 0) {
        sm_m[wave][c] = m_ref;
        sm_l[wave][c] = lrow;
    }
    svg_lds_barrier();

    const int hl = wave;
    float top = -INFINITY;
    float mw[kW], lw[kW];
#pragma unroll
    for (int w = 0; w < kW; ++w) {
        mw[w] = sm_m[w][hl];
        lw[w] = sm_l[w][hl];
        top = fmaxf(top, mw[w]);
    }
    float ww[kW], lsum = 0.f;
#pragma unroll
    for (int w = 0; w < kW; ++w) {
        ww[w] = (mw[w] > -3.0e38f) ? vreg_ex2(mw[w] - top) : 0.f;
        lsum += lw[w] * ww[w];
    }
    const long long row_head = static_cast<long long>(r) * a.heads + g * kGqa + hl;
    if (eff_parts > 1 && lane == 0) {
        const long long out = row_head * a.parts + part;
        *reinterpret_cast<float2*>(a.parts_ms + out * 2) = make_float2(top, lsum);
    }
    const float inv_l = (lsum > 0.f) ? (1.f / lsum) : 0.f;
    const uint16_t* qg16 = static_cast<const uint16_t*>(a.qg);
    uint16_t* out16 = static_cast<uint16_t*>(a.out);

#pragma unroll
    for (int p0 = 0; p0 < kNks; p0 += kPassDt) {
        if (c < kGqa) {
#pragma unroll
            for (int dt = 0; dt < kPassDt; ++dt) {
                *reinterpret_cast<vreg_v8f*>(&sm.o[wave][c][dt * 16 + 8 * h]) = acc[p0 + dt];
            }
        }
        svg_lds_barrier();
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
        const int col = p0 * 16 + dbase;
        if (eff_parts == 1) {
            const uint2 gv2 = *reinterpret_cast<const uint2*>(qg16 + row_head * 512 + 256 + col);
            const uint32_t o0 = vreg_gate_pack2<kKind>(sum.x * inv_l, sum.y * inv_l, gv2.x);
            const uint32_t o1 = vreg_gate_pack2<kKind>(sum.z * inv_l, sum.w * inv_l, gv2.y);
            *reinterpret_cast<uint2*>(out16 + row_head * kDim + col) = make_uint2(o0, o1);
        } else {
            const long long out = row_head * a.parts + part;
            *reinterpret_cast<float4*>(a.parts_o + out * kDim + col) = sum;
        }
        if (p0 + kPassDt < kNks) svg_lds_barrier();
    }
    if (eff_parts == 1) return;

    // 4. Last-Split merge across 0..eff_parts-1 (all 8 heads in parallel, 1 head per wave)
    __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
    svg_lds_barrier();
    if (tid == 0) {
        const int fidx = r * a.kv_heads + g;
        const unsigned int prev =
            __scoped_atomic_fetch_add(&a.flags[fidx], 1u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
        is_last_s = (static_cast<int>(prev) == eff_parts - 1) ? 1 : 0;
        if (is_last_s) __scoped_atomic_store_n(&a.flags[fidx], 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
    }
    svg_lds_barrier();
    if (!is_last_s) return;
    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE);

    const int d0 = lane * 8;
    const long long at = row_head * a.parts;
    const float2 ml = lane < eff_parts ? *reinterpret_cast<const float2*>(a.parts_ms + (at + lane) * 2)
                                       : make_float2(-INFINITY, 0.f);
    float mtop = ml.x;
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) mtop = fmaxf(mtop, __shfl_xor(mtop, mask, 32));
    const bool active = (lane < eff_parts) && (ml.x > -3.0e38f);
    const float wp = active ? vreg_ex2(ml.x - mtop) : 0.f;
    const float lp = active ? ml.y * wp : 0.f;
    uint32_t am = __builtin_amdgcn_ballot_w32(active);
    float total = 0.f;
    float oacc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    if (am != 0u) {
        int bit = __ffs(am) - 1;
        am &= am - 1u;
        float w = __shfl(wp, bit, 32);
        total += __shfl(lp, bit, 32);
        const float* op = a.parts_o + (at + bit) * kDim + d0;
        float4 v0 = *reinterpret_cast<const float4*>(op);
        float4 v1 = *reinterpret_cast<const float4*>(op + 4);
        while (am != 0u) {
            const int nbit = __ffs(am) - 1;
            am &= am - 1u;
            const float nw = __shfl(wp, nbit, 32);
            total += __shfl(lp, nbit, 32);
            const float* nop = a.parts_o + (at + nbit) * kDim + d0;
            const float4 nv0 = *reinterpret_cast<const float4*>(nop);
            const float4 nv1 = *reinterpret_cast<const float4*>(nop + 4);
            oacc[0] += v0.x * w;
            oacc[1] += v0.y * w;
            oacc[2] += v0.z * w;
            oacc[3] += v0.w * w;
            oacc[4] += v1.x * w;
            oacc[5] += v1.y * w;
            oacc[6] += v1.z * w;
            oacc[7] += v1.w * w;
            w = nw;
            v0 = nv0;
            v1 = nv1;
        }
        oacc[0] += v0.x * w;
        oacc[1] += v0.y * w;
        oacc[2] += v0.z * w;
        oacc[3] += v0.w * w;
        oacc[4] += v1.x * w;
        oacc[5] += v1.y * w;
        oacc[6] += v1.z * w;
        oacc[7] += v1.w * w;
    }

    const uint4 gv4 = *reinterpret_cast<const uint4*>(qg16 + row_head * 512 + 256 + d0);
    const uint32_t gw[4] = {gv4.x, gv4.y, gv4.z, gv4.w};
    const float inv_t = (total > 0.f) ? (1.f / total) : 0.f;
    uint32_t ow[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        ow[k] = vreg_gate_pack2<kKind>(oacc[2 * k] * inv_t, oacc[2 * k + 1] * inv_t, gw[k]);
    }
    *reinterpret_cast<uint4*>(out16 + row_head * kDim + d0) = make_uint4(ow[0], ow[1], ow[2], ow[3]);
}

#endif

}  // namespace

extern "C" __global__ __launch_bounds__(256) void tf_fn_sparse_vreg1_gate_f16(FnSparseVreg1GateArgs a) {
#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12_generic__)
    sparse_vreg1_gate_impl<1>(a);
#else
    (void)a;
    __builtin_trap();
#endif
}

extern "C" __global__ __launch_bounds__(256) void tf_fn_sparse_vreg1_gate_bf16(FnSparseVreg1GateArgs a) {
#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12_generic__)
    sparse_vreg1_gate_impl<2>(a);
#else
    (void)a;
    __builtin_trap();
#endif
}
