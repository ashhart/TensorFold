// Vectorized 16-segment paged decode attention for cuda_dense (D = 128, G <= 8): 128-bit coalesced K/V.
constexpr int DENSE_MAXSEG = 16;
struct DenseAttnSegs {
    __nv_bfloat16* KC[DENSE_MAXSEG];
    __nv_bfloat16* VC[DENSE_MAXSEG];
    const int* META[DENSE_MAXSEG];
    const int* PT[DENSE_MAXSEG];
    long long PS;
    int ROW0[DENSE_MAXSEG];
    int N;
};

__device__ __forceinline__ int dseg_of(const DenseAttnSegs& sg, int rq) {
    int k = 0;
    while (k + 1 < sg.N && sg.ROW0[k + 1] <= rq) ++k;
    return k;
}

extern "C" __global__ void __launch_bounds__(128) tf_dense_kv_write_segs(const DenseAttnSegs sg,
                                                                         const __nv_bfloat16* __restrict__ QKV,
                                                                         int NQKV, int QD, int KVD) {
    const int rq = blockIdx.x, k = dseg_of(sg, rq);
    __nv_bfloat16* __restrict__ KC = sg.KC[k];
    __nv_bfloat16* __restrict__ VC = sg.VC[k];
    const int64_t r = rq - sg.ROW0[k], pos = sg.META[k][0], at = key_at(sg.PT[k], sg.PS, pos + r, KVD);
    const int64_t src_k = static_cast<int64_t>(rq) * NQKV + QD;
    if ((KVD & 7) == 0) {
        const int vec = KVD >> 3;
        const uint4* sk = reinterpret_cast<const uint4*>(QKV + src_k);
        const uint4* sv = reinterpret_cast<const uint4*>(QKV + src_k + KVD);
        uint4* dk = reinterpret_cast<uint4*>(KC + at);
        uint4* dv = reinterpret_cast<uint4*>(VC + at);
        for (int o = threadIdx.x; o < vec; o += blockDim.x) {
            dk[o] = sk[o];
            dv[o] = sv[o];
        }
    } else {
        for (int o = threadIdx.x; o < KVD; o += blockDim.x) {
            KC[at + o] = QKV[src_k + o];
            VC[at + o] = QKV[src_k + KVD + o];
        }
    }
}

__device__ __forceinline__ void dense_cp16(void* sdst, const void* gsrc, int bytes) {
    const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(sdst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(s), "l"(gsrc), "r"(bytes) : "memory");
}
__device__ __forceinline__ void dense_cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N> __device__ __forceinline__ void dense_cp_wait() {
    asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory");
}
__device__ __forceinline__ float dense_texp(float x) {
    float y;
    asm("ex2.approx.f32 %0, %1;\n" : "=f"(y) : "f"(__fmul_rn(x, 1.4426950408889634f)));
    return y;
}
__device__ __forceinline__ uint32_t dense_pack(float lo, float hi) {
    __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<uint32_t*>(&v);
}
__device__ __forceinline__ int dense_sw128(int r, int c) { return r * 16 + (c ^ (r & 7)); }
__device__ __forceinline__ void dense_mma_top(float& d0, float& d1, const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    float z2 = 0.0f, z3 = 0.0f;
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(z2), "+f"(z3)
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void dense_mma0_top(float& d0, float& d1, const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    const float z = 0.0f;
    [[maybe_unused]] float z2, z3;
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %10, %10, %10};\n"
        : "=f"(d0), "=f"(d1), "=f"(z2), "=f"(z3)
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "f"(z));
}

// Block (rq, hk, bz): 8 warps, 64 KiB SMEM (2 CTAs/SM); double-buffered cp.async + BF16 mma over TK=16 tiles.
extern "C" __global__ void __launch_bounds__(256, 2) tf_dense_attn_chunk_segs_128_g8(
    const DenseAttnSegs sg, const __nv_bfloat16* __restrict__ Q, float* __restrict__ PO, float* __restrict__ PM,
    float* __restrict__ PL, int NQ, int H, int HK, int G, int NZ, float scale) {
    extern __shared__ uint4 smem[];
    const int rq = blockIdx.x, k = dseg_of(sg, rq), r = rq - sg.ROW0[k], hk = blockIdx.y, bz = blockIdx.z;
    const int limit = sg.META[k][0] + r + 1;
    const int per = ((limit + NZ - 1) / NZ + 127) & ~127;
    const int k_start = bz * per;
    const int k_end = k_start + per < limit ? k_start + per : limit;
    if (k_start >= k_end) {
        if (threadIdx.x < G) {
            const int64_t base = (static_cast<int64_t>(rq) * NZ + bz) * H + hk * G + threadIdx.x;
            PM[base] = -INFINITY;
            PL[base] = 0.0f;
        }
        return;
    }
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, qd = lane & 3, mt = lane >> 3;
    const __nv_bfloat16* __restrict__ KC = sg.KC[k];
    const __nv_bfloat16* __restrict__ VC = sg.VC[k];
    const int* __restrict__ PT = sg.PT[k];
    uint32_t qa[8][2];
    if (g < G) {
        const uint32_t* qrow = reinterpret_cast<const uint32_t*>(
            Q + static_cast<int64_t>(rq) * NQ + static_cast<int64_t>(hk * G + g) * 128);
#pragma unroll
        for (int ki = 0; ki < 8; ++ki) {
            qa[ki][0] = __ldg(qrow + 8 * ki + qd);
            qa[ki][1] = __ldg(qrow + 8 * ki + qd + 4);
        }
    } else {
#pragma unroll
        for (int ki = 0; ki < 8; ++ki) qa[ki][0] = qa[ki][1] = 0u;
    }
    uint4* sk = smem + warp * 512;
    uint4* sv = smem + warp * 512 + 256;
    const int64_t kvd = static_cast<int64_t>(HK) * 128;
    const int s_r0 = lane >> 4, s_c = lane & 15;
    const int64_t h_off = static_cast<int64_t>(hk) * 128 + 8 * s_c;

    auto stage_tile = [&](uint4* dst, const __nv_bfloat16* src, int key0) {
        const int pg = key0 >> 9;
        const int64_t pg_base = PT ? static_cast<int64_t>(__ldg(PT + pg)) * sg.PS
                                   : static_cast<int64_t>(pg) * PAGE * kvd;
        const int row_in_pg = key0 & (PAGE - 1);
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int j = 2 * u + s_r0;
            const int key = key0 + j;
            const bool in = key < k_end;
            const int64_t at = in ? (pg_base + static_cast<int64_t>(row_in_pg + j) * kvd + h_off) : 0;
            dense_cp16(dst + dense_sw128(j, s_c), src + at, in ? 16 : 0);
        }
        dense_cp_commit();
    };

    float m = -INFINITY, den = 0.0f;
    float o[16][2];
#pragma unroll
    for (int i = 0; i < 16; ++i) o[i][0] = o[i][1] = 0.0f;
    const int w_start = k_start + warp * 16;
    if (w_start < k_end) {
        stage_tile(sk, KC, w_start);
        stage_tile(sv, VC, w_start);
        for (int key0 = w_start; key0 < k_end; key0 += 128) {
            const bool has_next = (key0 + 128) < k_end;
            dense_cp_wait<1>();
            __syncwarp();
            float s00 = 0.0f, s01 = 0.0f, s10 = 0.0f, s11 = 0.0f;
#pragma unroll
            for (int ki = 0; ki < 8; ++ki) {
                const uint32_t a[4] = {qa[ki][0], 0u, qa[ki][1], 0u};
                uint32_t b[4];
                qmm_frag::ldmatrix4(b, sk + dense_sw128(8 * (mt >> 1) + (lane & 7), 2 * ki + (mt & 1)));
                if (ki == 0) {
                    dense_mma0_top(s00, s01, a, b[0], b[1]);
                    dense_mma0_top(s10, s11, a, b[2], b[3]);
                } else {
                    dense_mma_top(s00, s01, a, b[0], b[1]);
                    dense_mma_top(s10, s11, a, b[2], b[3]);
                }
            }
            __syncwarp();
            if (has_next) stage_tile(sk, KC, key0 + 128);
            const int c0 = key0 + 2 * qd, c1 = c0 + 8;
            s00 = c0 < k_end ? __fmul_rn(s00, scale) : -INFINITY;
            s01 = c0 + 1 < k_end ? __fmul_rn(s01, scale) : -INFINITY;
            s10 = c1 < k_end ? __fmul_rn(s10, scale) : -INFINITY;
            s11 = c1 + 1 < k_end ? __fmul_rn(s11, scale) : -INFINITY;
            float tm = fmaxf(fmaxf(s00, s01), fmaxf(s10, s11));
            tm = fmaxf(tm, __shfl_xor_sync(0xffffffffu, tm, 1));
            tm = fmaxf(tm, __shfl_xor_sync(0xffffffffu, tm, 2));
            const bool act = tm != -INFINITY;
            const float next = act ? fmaxf(m, tm) : m;
            const float alpha = act ? (m == -INFINITY ? 0.0f : dense_texp(__fsub_rn(m, next))) : 1.0f;
            const float p00 = (act && c0 < k_end) ? dense_texp(__fsub_rn(s00, next)) : 0.0f;
            const float p01 = (act && c0 + 1 < k_end) ? dense_texp(__fsub_rn(s01, next)) : 0.0f;
            const float p10 = (act && c1 < k_end) ? dense_texp(__fsub_rn(s10, next)) : 0.0f;
            const float p11 = (act && c1 + 1 < k_end) ? dense_texp(__fsub_rn(s11, next)) : 0.0f;
            float lsum = __fadd_rn(__fadd_rn(p00, p01), __fadd_rn(p10, p11));
            lsum = __fadd_rn(lsum, __shfl_xor_sync(0xffffffffu, lsum, 1));
            lsum = __fadd_rn(lsum, __shfl_xor_sync(0xffffffffu, lsum, 2));
            den = __fmaf_rn(den, alpha, lsum);
            m = next;
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                o[i][0] = __fmul_rn(o[i][0], alpha);
                o[i][1] = __fmul_rn(o[i][1], alpha);
            }
            const uint32_t pa[4] = {dense_pack(p00, p01), 0u, dense_pack(p10, p11), 0u};
            if (has_next) dense_cp_wait<1>();
            else dense_cp_wait<0>();
            __syncwarp();
#pragma unroll
            for (int i = 0; i < 16; i += 2) {
                uint32_t b[4];
                qmm_frag::ldmatrix4t(b, sv + dense_sw128(8 * (mt & 1) + (lane & 7), i + (mt >> 1)));
                dense_mma_top(o[i][0], o[i][1], pa, b[0], b[1]);
                dense_mma_top(o[i + 1][0], o[i + 1][1], pa, b[2], b[3]);
            }
            __syncwarp();
            if (has_next) stage_tile(sv, VC, key0 + 128);
        }
    }
    __syncthreads();
    float* sm_o = reinterpret_cast<float*>(smem);
    float* sm_m = sm_o + 8 * 8 * 128;
    float* sm_l = sm_m + 64;
    if (g < G) {
        float* wo = sm_o + (warp * 8 + g) * 128;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            wo[8 * i + 2 * qd] = o[i][0];
            wo[8 * i + 2 * qd + 1] = o[i][1];
        }
        if (qd == 0) {
            sm_m[warp * 8 + g] = m;
            sm_l[warp * 8 + g] = den;
        }
    }
    __syncthreads();
    if (warp < G) {
        float fm = -INFINITY, fl = 0.0f;
        float fo0 = 0.0f, fo1 = 0.0f, fo2 = 0.0f, fo3 = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            const float wl = sm_l[w * 8 + warp];
            if (wl <= 0.0f) continue;
            const float wm = sm_m[w * 8 + warp];
            const float next = fmaxf(fm, wm);
            const float a = fm == -INFINITY ? 0.0f : dense_texp(__fsub_rn(fm, next));
            const float b = dense_texp(__fsub_rn(wm, next));
            const float4 vo = *reinterpret_cast<const float4*>(sm_o + (w * 8 + warp) * 128 + 4 * lane);
            fo0 = __fmaf_rn(fo0, a, __fmul_rn(vo.x, b));
            fo1 = __fmaf_rn(fo1, a, __fmul_rn(vo.y, b));
            fo2 = __fmaf_rn(fo2, a, __fmul_rn(vo.z, b));
            fo3 = __fmaf_rn(fo3, a, __fmul_rn(vo.w, b));
            fl = __fmaf_rn(fl, a, __fmul_rn(wl, b));
            fm = next;
        }
        const int64_t base = (static_cast<int64_t>(rq) * NZ + bz) * H + hk * G + warp;
        *reinterpret_cast<float4*>(PO + base * 128 + 4 * lane) = make_float4(fo0, fo1, fo2, fo3);
        if (lane == 0) {
            PM[base] = fm;
            PL[base] = fl;
        }
    }
}

// Block (row rq, query head h): 4 warps (128 threads) merge NZ splits in parallel across all H heads.
extern "C" __global__ void __launch_bounds__(128) tf_dense_attn_merge_segs_128(
    const float* __restrict__ PO, const float* __restrict__ PM, const float* __restrict__ PL,
    __nv_bfloat16* __restrict__ OUT, float* __restrict__ XS, int H, int HK, int G, int NZ) {
    __shared__ __align__(16) float sm_o[4][128];
    __shared__ float sm_m[4], sm_l[4];
    const int rq = blockIdx.x, head = blockIdx.y;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    (void)HK;
    (void)G;
    float m = -INFINITY, den = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    for (int c = warp; c < NZ; c += 4) {
        const int64_t base = (static_cast<int64_t>(rq) * NZ + c) * H + head;
        const float cl = PL[base];
        if (cl <= 0.0f) continue;
        const float cm = PM[base];
        const float next = fmaxf(m, cm);
        const float a = m == -INFINITY ? 0.0f : dense_texp(__fsub_rn(m, next));
        const float b = dense_texp(__fsub_rn(cm, next));
        const float4 po = *reinterpret_cast<const float4*>(PO + base * 128 + 4 * lane);
        o0 = __fmaf_rn(o0, a, __fmul_rn(po.x, b));
        o1 = __fmaf_rn(o1, a, __fmul_rn(po.y, b));
        o2 = __fmaf_rn(o2, a, __fmul_rn(po.z, b));
        o3 = __fmaf_rn(o3, a, __fmul_rn(po.w, b));
        den = __fmaf_rn(den, a, __fmul_rn(cl, b));
        m = next;
    }
    if (NZ > 1) {
        *reinterpret_cast<float4*>(sm_o[warp] + 4 * lane) = make_float4(o0, o1, o2, o3);
        if (lane == 0) {
            sm_m[warp] = m;
            sm_l[warp] = den;
        }
        __syncthreads();
        if (warp != 0) return;
        const int nact = NZ < 4 ? NZ : 4;
        for (int w = 1; w < nact; ++w) {
            const float wl = sm_l[w];
            if (wl <= 0.0f) continue;
            const float wm = sm_m[w];
            const float next = fmaxf(m, wm);
            const float a = m == -INFINITY ? 0.0f : dense_texp(__fsub_rn(m, next));
            const float b = dense_texp(__fsub_rn(wm, next));
            const float4 po = *reinterpret_cast<const float4*>(sm_o[w] + 4 * lane);
            o0 = __fmaf_rn(o0, a, __fmul_rn(po.x, b));
            o1 = __fmaf_rn(o1, a, __fmul_rn(po.y, b));
            o2 = __fmaf_rn(o2, a, __fmul_rn(po.z, b));
            o3 = __fmaf_rn(o3, a, __fmul_rn(po.w, b));
            den = __fmaf_rn(den, a, __fmul_rn(wl, b));
            m = next;
        }
    } else if (warp != 0) {
        return;
    }
    const float inv = den > 0.0f ? __fdiv_rn(1.0f, den) : 0.0f;
    const __nv_bfloat16 y0 = __float2bfloat16_rn(__fmul_rn(o0, inv));
    const __nv_bfloat16 y1 = __float2bfloat16_rn(__fmul_rn(o1, inv));
    const __nv_bfloat16 y2 = __float2bfloat16_rn(__fmul_rn(o2, inv));
    const __nv_bfloat16 y3 = __float2bfloat16_rn(__fmul_rn(o3, inv));
    __nv_bfloat16 yb[4] = {y0, y1, y2, y3};
    *reinterpret_cast<uint2*>(OUT + (static_cast<int64_t>(rq) * H + head) * 128 + 4 * lane) =
        *reinterpret_cast<const uint2*>(yb);
    if (XS != nullptr) {
        float s = __fadd_rn(__fadd_rn(bf(y0), bf(y1)), __fadd_rn(bf(y2), bf(y3)));
        const uint32_t hmask = (lane >= 16) ? 0xFFFF0000u : 0x0000FFFFu;
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) s = __fadd_rn(s, __shfl_xor_sync(hmask, s, off));
        if ((lane & 15) == 0) XS[static_cast<int64_t>(rq) * (H * 2) + head * 2 + (lane >> 4)] = s;
    }
}
