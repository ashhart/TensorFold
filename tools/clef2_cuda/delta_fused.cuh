#pragma once
#include "common.cuh"

// Fast tier: delta()'s gated delta-net chunk recurrence in one launch a layer, rounding to BF16 where its loop does.
namespace clef {
namespace fused_delta_detail {
constexpr int heads = 32, rows = 64, dim = 128, threads = 256;  // one CTA per value head: 32 CTAs x 256 threads
// Shared memory regions (bytes). Later stages reuse regions whose contents are dead.
constexpr int off_q = 0;          // Q bf16 [64][128]; then local bf16 [64][64]
constexpr int off_local = 0;
constexpr int off_qd = 16384;     // q_decay bf16 [64][128]
constexpr int off_ks = 32768;     // conv+SiLU keys before the norm, bf16 [64][128]
constexpr int off_vs = 49152;     // conv+SiLU values, bf16 [64][128]; with K region: u^T fp32 [128][64]
constexpr int off_u = 49152;
constexpr int off_k = 65536;      // K bf16 [64][128]; then L^T fp32 [64][64]
constexpr int off_l = 65536;
constexpr int off_cur = 81920;    // cur bf16 [64][128]; then y bf16 [64][128]
constexpr int off_y = 81920;
constexpr int off_sc = 98304;     // per-row scalars: cum, beta, 1/|k|, left, right
constexpr int smem_bytes = off_sc + 5 * rows * 4;

__device__ __forceinline__ float bf(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
__device__ __forceinline__ float sigmoid(float x) { return 1.f / (1.f + expf(-x)); }
// Fast tier: approximate exp and divide (a few FP32 ulp) ahead of the same BF16 roundings as the reference.
__device__ __forceinline__ float fast_silu(float u) { return __fdividef(u, 1.f + __expf(-u)); }
__device__ __forceinline__ float fast_sigmoid(float x) { return __fdividef(1.f, 1.f + __expf(-x)); }

// Same reduction order as delta_detail::squares.
__device__ __forceinline__ float squares(const float (&a)[4]) {
    float sum = 0;
    #pragma unroll
    for (int j = 0; j < 4; ++j) sum += a[j] * a[j];
    #pragma unroll
    for (int s = 16; s; s >>= 1) sum += __shfl_down_sync(0xffffffff, sum, s);
    return __shfl_sync(0xffffffff, sum, 0);
}

// Swizzled byte offsets: XOR the 16-byte chunk with row&7 so ldmatrix rows hit distinct banks.
__device__ __forceinline__ int sw128(int r, int c) { return r * 256 + ((((c >> 3) ^ (r & 7))) << 4) + ((c & 7) << 1); }
__device__ __forceinline__ int sw64(int r, int c) { return r * 128 + ((((c >> 3) ^ (r & 7))) << 4) + ((c & 7) << 1); }
__device__ __forceinline__ int swu(int v, int tok) { return v * 256 + ((((tok >> 1) ^ ((v & 7) << 2))) << 3) + ((tok & 1) << 2); }

__device__ __forceinline__ uint32_t pack(float lo, float hi) {
    __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<uint32_t*>(&v);
}
__device__ __forceinline__ float lo16(uint32_t u) { return __uint_as_float(u << 16); }
__device__ __forceinline__ float hi16(uint32_t u) { return __uint_as_float(u & 0xffff0000u); }

__device__ __forceinline__ void ldsm4(uint32_t addr, uint32_t (&r)[4]) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr) : "memory");
}
__device__ __forceinline__ void ldsm4t(uint32_t addr, uint32_t (&r)[4]) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr) : "memory");
}
__device__ __forceinline__ void mma(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// One CTA per value head; 8 warps; walks all 64-token chunks in order.
template <bool Pre>  // Pre (unused): `packed` holds conv + SiLU outputs made beforehand; that pass was slower on GB10
static __global__ void __launch_bounds__(threads, 1)
chunks(const B* __restrict__ packed, const B* __restrict__ kernel, const B* __restrict__ bq,
       const B* __restrict__ aq, const B* __restrict__ bias, const B* __restrict__ log_rate,
       const B* __restrict__ weight, B* __restrict__ z, int n, int h0) {
    extern __shared__ __align__(1024) unsigned char sm[];
    const uint32_t sb = static_cast<uint32_t>(__cvta_generic_to_shared(sm));
    // Value heads h0 .. h0 + gridDim.x - 1 (a token split's head share; all 32 from 0 otherwise).
    const int h = h0 + blockIdx.x, kh = h >> 1, tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, t4 = lane & 3;
    float* cum = reinterpret_cast<float*>(sm + off_sc);
    float* betas = cum + rows;
    float* kinvs = cum + 2 * rows;
    float* lefts = cum + 3 * rows;
    float* rights = cum + 4 * rows;
    const bool wide = n <= rows;

    // FP32 recurrent state in registers, mma C layout (warp w: S^T value cols 16w..16w+15): no shared-memory copy.
    float st[16][4];  // S^T[16 warp*16 + (g, g+8)][dk 8nt + 2t4 + (0,1)]
    #pragma unroll
    for (int i = 0; i < 16; ++i) st[i][0] = st[i][1] = st[i][2] = st[i][3] = 0.f;

    const float bias_h = float(bias[h]), rate = expf(float(log_rate[h]));
    // Warp 0 holds a, warp 1 holds b for the coming chunk as raw BF16, so the load latency hides behind a chunk.
    B pa0 = __float2bfloat16_rn(0.f), pa1 = pa0;
    if (warp < 2) {
        const B* src = warp == 0 ? aq : bq;
        if (lane < n) pa0 = src[lane * heads + h];
        if (lane + 32 < n) pa1 = src[(lane + 32) * heads + h];
    }
    // Per chunk: decay scan, conv + SiLU + L2 norms, mma.sync m16n8k16 BF16 pair products, FP32 unit-lower solve,
    for (int start = 0; start < n; start += rows) {  // then the state products and the gated RMS norm
        __syncthreads();
        // Pull the next chunk's rows towards L2 while this chunk computes.
        if (start + rows < n) {
            for (int i = tid; i < rows * 8; i += threads) {
                int r = i >> 3, part = i & 7, tt = start + rows + r;
                if (tt >= n) continue;
                const B* p = part < 2 ? packed + size_t(tt) * 8192 + kh * dim + part * 64
                           : part < 4 ? packed + size_t(tt) * 8192 + 2048 + kh * dim + (part - 2) * 64
                           : part < 6 ? packed + size_t(tt) * 8192 + 4096 + h * dim + (part - 4) * 64
                                      : z + (size_t(tt) * heads + h) * dim + (part - 6) * 64;
                asm volatile("prefetch.global.L2 [%0];" :: "l"(p));
            }
        }
        // Decay: same Sklansky scan order as delta_detail::decay. a and b arrive one chunk ahead.
        if (warp == 0) {
            float lo = 0.f, hi = 0.f;
            if (start + lane < n) {
                float x = float(pa0) + bias_h;
                lo = -rate * (x > 20.f ? x : log1pf(expf(x)));
            }
            if (start + lane + 32 < n) {
                float x = float(pa1) + bias_h;
                hi = -rate * (x > 20.f ? x : log1pf(expf(x)));
            }
            {
                int t0 = start + rows + lane, t1 = t0 + 32;
                if (t0 < n) pa0 = aq[t0 * heads + h];
                if (t1 < n) pa1 = aq[t1 * heads + h];
            }
            if (wide) {
                #pragma unroll
                for (int s = 1; s < 32; s <<= 1) {
                    int src = ((lane & -s) - 1) & 31;
                    float a0 = __shfl_sync(0xffffffff, lo, src), a1 = __shfl_sync(0xffffffff, hi, src);
                    if (lane & s) { lo += a0; hi += a1; }
                }
                hi += __shfl_sync(0xffffffff, lo, 31);
            } else {
                #pragma unroll
                for (int s = 1; s < 32; s <<= 1) {
                    float a0 = __shfl_sync(0xffffffff, lo, ((lane & -s) - 1) & 31);
                    if (lane & s) lo += a0;
                }
                float last = __shfl_sync(0xffffffff, lo, 31);
                if (lane == 0) hi += last;
                #pragma unroll
                for (int s = 1; s < 32; s <<= 1) {
                    float a1 = __shfl_sync(0xffffffff, hi, ((lane & -s) - 1) & 31);
                    if (lane & s) hi += a1;
                }
            }
            cum[lane] = lo;
            cum[lane + 32] = hi;
        } else if (warp == 1) {
            betas[lane] = start + lane < n ? bf(sigmoid(float(pa0))) : 0.f;
            betas[lane + 32] = start + lane + 32 < n ? bf(sigmoid(float(pa1))) : 0.f;
            int t0 = start + rows + lane, t1 = t0 + 32;
            if (t0 < n) pa0 = bq[t0 * heads + h];
            if (t1 < n) pa1 = bq[t1 * heads + h];
        }
        __syncthreads();

        // Causal conv (history from earlier chunks) + SiLU + L2 norms, one warp per row as in prepare.
        {
            const float total = cum[rows - 1];
            const int cq = kh * dim + lane * 4, ck = 2048 + cq, cv = 4096 + h * dim + lane * 4;
            float wq[16], wk[16], wv[16];
            {
                const uint4* pq = reinterpret_cast<const uint4*>(kernel + cq * 4);
                const uint4* pk = reinterpret_cast<const uint4*>(kernel + ck * 4);
                const uint4* pv = reinterpret_cast<const uint4*>(kernel + cv * 4);
                uint4 r[6] = {pq[0], pq[1], pk[0], pk[1], pv[0], pv[1]};
                const uint32_t* u = reinterpret_cast<const uint32_t*>(r);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    wq[2 * i] = lo16(u[i]);      wq[2 * i + 1] = hi16(u[i]);
                    wk[2 * i] = lo16(u[8 + i]);  wk[2 * i + 1] = hi16(u[8 + i]);
                    wv[2 * i] = lo16(u[16 + i]); wv[2 * i + 1] = hi16(u[16 + i]);
                }
            }
            // Each warp owns 8 consecutive rows; load the 11-row window (3 history rows) once.
            const int r0 = warp * 8, t0 = start + r0;
            uint2 xq[11], xk[11], xv[11];
            #pragma unroll
            for (int i = 0; i < 11; ++i) {
                const int pos = t0 + i - 3;
                if (Pre && i < 3) {
                    xq[i] = xk[i] = xv[i] = make_uint2(0u, 0u);
                } else if (pos >= 0 && pos < n) {
                    const B* row = packed + size_t(pos) * 8192;
                    xq[i] = *reinterpret_cast<const uint2*>(row + cq);
                    xk[i] = *reinterpret_cast<const uint2*>(row + ck);
                    xv[i] = *reinterpret_cast<const uint2*>(row + cv);
                } else {
                    xq[i] = xk[i] = xv[i] = make_uint2(0u, 0u);  // adding 0*w leaves the sum unchanged
                }
            }
            #pragma unroll
            for (int rr = 0; rr < 8; ++rr) {
                const int r = r0 + rr, tt = start + r;
                float qs[4] = {0.f, 0.f, 0.f, 0.f}, ks[4] = {0.f, 0.f, 0.f, 0.f}, vs[4] = {0.f, 0.f, 0.f, 0.f};
                if (Pre && tt < n) {
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const uint32_t a = j < 2 ? xq[rr + 3].x : xq[rr + 3].y;
                        const uint32_t b = j < 2 ? xk[rr + 3].x : xk[rr + 3].y;
                        const uint32_t c = j < 2 ? xv[rr + 3].x : xv[rr + 3].y;
                        qs[j] = (j & 1) ? hi16(a) : lo16(a);
                        ks[j] = (j & 1) ? hi16(b) : lo16(b);
                        vs[j] = (j & 1) ? hi16(c) : lo16(c);
                    }
                } else if (tt < n) {
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        float sq = 0.f, sk = 0.f, sv = 0.f;
                        #pragma unroll
                        for (int tap = 0; tap < 4; ++tap) {
                            const uint32_t wq2 = j < 2 ? xq[rr + tap].x : xq[rr + tap].y;
                            const uint32_t wk2 = j < 2 ? xk[rr + tap].x : xk[rr + tap].y;
                            const uint32_t wv2 = j < 2 ? xv[rr + tap].x : xv[rr + tap].y;
                            sq += ((j & 1) ? hi16(wq2) : lo16(wq2)) * wq[j * 4 + tap];
                            sk += ((j & 1) ? hi16(wk2) : lo16(wk2)) * wk[j * 4 + tap];
                            sv += ((j & 1) ? hi16(wv2) : lo16(wv2)) * wv[j * 4 + tap];
                        }
                        qs[j] = bf(fast_silu(bf(sq)));
                        ks[j] = bf(fast_silu(bf(sk)));
                        vs[j] = bf(fast_silu(bf(sv)));
                    }
                }
                float q_inv = rsqrtf(squares(qs) + 1e-6f);
                float k_inv = rsqrtf(squares(ks) + 1e-6f);
                float left = expf(cum[r]), right = expf(total - cum[r]);
                float query[4], key[4];
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    query[j] = qs[j] * q_inv * 0.08838834764831845f;
                    key[j] = ks[j] * k_inv;
                }
                const int o = sw128(r, lane * 4);
                *reinterpret_cast<uint2*>(sm + off_q + o) = make_uint2(pack(query[0], query[1]), pack(query[2], query[3]));
                *reinterpret_cast<uint2*>(sm + off_qd + o) =
                    make_uint2(pack(query[0] * left, query[1] * left), pack(query[2] * left, query[3] * left));
                *reinterpret_cast<uint2*>(sm + off_k + o) = make_uint2(pack(key[0], key[1]), pack(key[2], key[3]));
                *reinterpret_cast<uint2*>(sm + off_ks + o) = make_uint2(pack(ks[0], ks[1]), pack(ks[2], ks[3]));
                *reinterpret_cast<uint2*>(sm + off_vs + o) = make_uint2(pack(vs[0], vs[1]), pack(vs[2], vs[3]));
                if (lane == 0) { kinvs[r] = k_inv; lefts[r] = left; rights[r] = right; }
            }
        }
        __syncthreads();

        // Pairwise products: warps 0-3 gram = (K*beta) K^T, warps 4-7 local = Q K^T; 16 rows each.
        {
            float acc[8][4];
            #pragma unroll
            for (int i = 0; i < 8; ++i) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f;
            const bool gram = warp < 4;
            const int m0 = (warp & 3) * 16;
            const float ki0 = kinvs[m0 + g], ki1 = kinvs[m0 + g + 8];
            const float be0 = betas[m0 + g], be1 = betas[m0 + g + 8];
            #pragma unroll
            for (int kt = 0; kt < 8; ++kt) {
                uint32_t a[4];
                ldsm4(sb + (gram ? off_ks : off_q) + sw128(m0 + (lane & 15), kt * 16 + (lane >> 4) * 8), a);
                if (gram) {
                    // kb = (ks * k_inv) * beta, as in prepare.
                    a[0] = pack(lo16(a[0]) * ki0 * be0, hi16(a[0]) * ki0 * be0);
                    a[1] = pack(lo16(a[1]) * ki1 * be1, hi16(a[1]) * ki1 * be1);
                    a[2] = pack(lo16(a[2]) * ki0 * be0, hi16(a[2]) * ki0 * be0);
                    a[3] = pack(lo16(a[3]) * ki1 * be1, hi16(a[3]) * ki1 * be1);
                }
                #pragma unroll
                for (int np = 0; np < 4; ++np) {
                    uint32_t b[4];
                    ldsm4(sb + off_k + sw128(np * 16 + (lane & 7) + ((lane >> 4) << 3), kt * 16 + ((lane >> 3) & 1) * 8), b);
                    mma(acc[2 * np], a, b[0], b[1]);
                    mma(acc[2 * np + 1], a, b[2], b[3]);
                }
            }
            __syncthreads();
            float* lt = reinterpret_cast<float*>(sm + off_l);
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                #pragma unroll
                for (int half = 0; half < 2; ++half) {
                    const int i = m0 + g + half * 8, j = nt * 8 + 2 * t4;
                    float v0 = bf(acc[nt][2 * half]), v1 = bf(acc[nt][2 * half + 1]);
                    float s0 = j <= i ? expf(cum[i] - cum[j]) : 0.f;
                    float s1 = j + 1 <= i ? expf(cum[i] - cum[j + 1]) : 0.f;
                    if (gram) {
                        lt[j * rows + i] = v0 * s0;
                        lt[(j + 1) * rows + i] = v1 * s1;
                    } else {
                        *reinterpret_cast<uint32_t*>(sm + off_local + sw64(i, j)) = pack(v0 * s0, v1 * s1);
                    }
                }
            }
        }
        __syncthreads();

        // Unit-lower solve L X = [v*beta | k*beta*left] in FP32: one right-hand-side column per thread.
        {
            float x[rows];
            if (tid < dim) {
                #pragma unroll
                for (int i = 0; i < rows; ++i)
                    x[i] = float(*reinterpret_cast<const B*>(sm + off_vs + sw128(i, tid))) * betas[i];
            } else {
                #pragma unroll
                for (int i = 0; i < rows; ++i) {
                    float key = float(*reinterpret_cast<const B*>(sm + off_ks + sw128(i, tid - dim))) * kinvs[i];
                    x[i] = key * betas[i] * lefts[i];
                }
            }
            const float4* l4 = reinterpret_cast<const float4*>(sm + off_l);
            #pragma unroll
            for (int j = 0; j < rows - 1; ++j) {
                const float xj = x[j];
                #pragma unroll
                for (int c = (j + 1) >> 2; c < rows / 4; ++c) {
                    const float4 l = l4[j * (rows / 4) + c];
                    if (4 * c + 0 > j) x[4 * c + 0] = fmaf(-l.x, xj, x[4 * c + 0]);
                    if (4 * c + 1 > j) x[4 * c + 1] = fmaf(-l.y, xj, x[4 * c + 1]);
                    if (4 * c + 2 > j) x[4 * c + 2] = fmaf(-l.z, xj, x[4 * c + 2]);
                    if (4 * c + 3 > j) x[4 * c + 3] = fmaf(-l.w, xj, x[4 * c + 3]);
                }
            }
            __syncthreads();
            if (tid < dim) {
                #pragma unroll
                for (int s = 0; s < rows / 2; ++s)
                    *reinterpret_cast<float2*>(sm + off_u + swu(tid, 2 * s)) = make_float2(x[2 * s], x[2 * s + 1]);
            } else {
                #pragma unroll
                for (int i = 0; i < rows; ++i)
                    *reinterpret_cast<B*>(sm + off_cur + sw128(i, tid - dim)) = __float2bfloat16_rn(x[i]);
            }
        }
        __syncthreads();

        // finish() reads z; issue those loads now so they land during the state products.
        uint2 zv[8];
        #pragma unroll
        for (int rr = 0; rr < 8; ++rr) {
            const int tt = start + warp * 8 + rr;
            zv[rr] = tt < n ? *reinterpret_cast<const uint2*>(z + (size_t(tt) * heads + h) * dim + lane * 4)
                            : make_uint2(0u, 0u);
        }

        // State products. Warp w owns value columns v = 16w + (g, g+8).
        {
            const float gamma = expf(cum[rows - 1]);
            float U[8][4], P[8][4];
            #pragma unroll
            for (int i = 0; i < 8; ++i)
                U[i][0] = U[i][1] = U[i][2] = U[i][3] = P[i][0] = P[i][1] = P[i][2] = P[i][3] = 0.f;
            // update_raw^T = S^T cur^T and past^T = S^T q_decay^T, with S rounded to BF16.
            #pragma unroll
            for (int kt = 0; kt < 8; ++kt) {
                const uint32_t a[4] = {pack(st[2 * kt][0], st[2 * kt][1]), pack(st[2 * kt][2], st[2 * kt][3]),
                                       pack(st[2 * kt + 1][0], st[2 * kt + 1][1]), pack(st[2 * kt + 1][2], st[2 * kt + 1][3])};
                #pragma unroll
                for (int np = 0; np < 4; ++np) {
                    const int o = sw128(np * 16 + (lane & 7) + ((lane >> 4) << 3), kt * 16 + ((lane >> 3) & 1) * 8);
                    uint32_t b[4];
                    ldsm4(sb + off_cur + o, b);
                    mma(U[2 * np], a, b[0], b[1]);
                    mma(U[2 * np + 1], a, b[2], b[3]);
                    ldsm4(sb + off_qd + o, b);
                    mma(P[2 * np], a, b[0], b[1]);
                    mma(P[2 * np + 1], a, b[2], b[3]);
                }
            }
            // update = u - bf(cur S), rounded; kept as A fragments of update^T.
            const int v0 = warp * 16 + g, v1 = v0 + 8;
            uint32_t F[8][2];
            #pragma unroll
            for (int nb = 0; nb < 8; ++nb) {
                const int tok = nb * 8 + 2 * t4;
                const float2 u0 = *reinterpret_cast<const float2*>(sm + off_u + swu(v0, tok));
                const float2 u1 = *reinterpret_cast<const float2*>(sm + off_u + swu(v1, tok));
                F[nb][0] = pack(u0.x - bf(U[nb][0]), u0.y - bf(U[nb][1]));
                F[nb][1] = pack(u1.x - bf(U[nb][2]), u1.y - bf(U[nb][3]));
            }
            // cur_out^T = update^T local^T
            #pragma unroll
            for (int i = 0; i < 8; ++i) U[i][0] = U[i][1] = U[i][2] = U[i][3] = 0.f;
            #pragma unroll
            for (int kj = 0; kj < 4; ++kj) {
                const uint32_t a[4] = {F[2 * kj][0], F[2 * kj][1], F[2 * kj + 1][0], F[2 * kj + 1][1]};
                #pragma unroll
                for (int np = 0; np < 4; ++np) {
                    uint32_t b[4];
                    ldsm4(sb + off_local + sw64(np * 16 + (lane & 7) + ((lane >> 4) << 3), kj * 16 + ((lane >> 3) & 1) * 8), b);
                    mma(U[2 * np], a, b[0], b[1]);
                    mma(U[2 * np + 1], a, b[2], b[3]);
                }
            }
            __syncthreads();  // everyone is done with cur; y reuses its region
            #pragma unroll
            for (int nb = 0; nb < 8; ++nb) {
                const int tok = nb * 8 + 2 * t4;
                *reinterpret_cast<B*>(sm + off_y + sw128(tok, v0)) = __float2bfloat16_rn(bf(P[nb][0]) + bf(U[nb][0]));
                *reinterpret_cast<B*>(sm + off_y + sw128(tok + 1, v0)) = __float2bfloat16_rn(bf(P[nb][1]) + bf(U[nb][1]));
                *reinterpret_cast<B*>(sm + off_y + sw128(tok, v1)) = __float2bfloat16_rn(bf(P[nb][2]) + bf(U[nb][2]));
                *reinterpret_cast<B*>(sm + off_y + sw128(tok + 1, v1)) = __float2bfloat16_rn(bf(P[nb][3]) + bf(U[nb][3]));
            }
            // change^T = update^T k_decay; state = state * exp(total) + bf(change).
            if (start + rows < n) {
                #pragma unroll
                for (int n2 = 0; n2 < 8; ++n2) {
                    float ch[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
                    #pragma unroll
                    for (int kj = 0; kj < 4; ++kj) {
                        const uint32_t a[4] = {F[2 * kj][0], F[2 * kj][1], F[2 * kj + 1][0], F[2 * kj + 1][1]};
                        uint32_t b[4];
                        ldsm4t(sb + off_ks + sw128(kj * 16 + (lane & 7) + ((lane >> 3) & 1) * 8, n2 * 16 + (lane >> 4) * 8), b);
                        const int ta = kj * 16 + 2 * t4, tb = ta + 8;
                        const float2 ka = *reinterpret_cast<const float2*>(kinvs + ta), kb = *reinterpret_cast<const float2*>(kinvs + tb);
                        const float2 ra = *reinterpret_cast<const float2*>(rights + ta), rb = *reinterpret_cast<const float2*>(rights + tb);
                        // k_decay = (ks * k_inv) * right, as in prepare.
                        b[0] = pack(lo16(b[0]) * ka.x * ra.x, hi16(b[0]) * ka.y * ra.y);
                        b[1] = pack(lo16(b[1]) * kb.x * rb.x, hi16(b[1]) * kb.y * rb.y);
                        b[2] = pack(lo16(b[2]) * ka.x * ra.x, hi16(b[2]) * ka.y * ra.y);
                        b[3] = pack(lo16(b[3]) * kb.x * rb.x, hi16(b[3]) * kb.y * rb.y);
                        mma(ch[0], a, b[0], b[1]);
                        mma(ch[1], a, b[2], b[3]);
                    }
                    #pragma unroll
                    for (int q = 0; q < 2; ++q) {
                        #pragma unroll
                        for (int e = 0; e < 4; ++e)
                            st[2 * n2 + q][e] = __fadd_rn(__fmul_rn(st[2 * n2 + q][e], gamma), bf(ch[q][e]));
                    }
                }
            }
        }
        __syncthreads();

        // finish: RMS norm with weight, times sigmoid(z); one warp per row as in finish.
        {
            float wt[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) wt[j] = float(weight[lane * 4 + j]);
            #pragma unroll
            for (int rr = 0; rr < 8; ++rr) {
                const int r = warp * 8 + rr, tt = start + r;
                if (tt >= n) break;
                const uint2 yv = *reinterpret_cast<const uint2*>(sm + off_y + sw128(r, lane * 4));
                float y[4] = {lo16(yv.x), hi16(yv.x), lo16(yv.y), hi16(yv.y)};
                float inv = rsqrtf(squares(y) / dim + 1e-6f);
                float zf[4] = {lo16(zv[rr].x), hi16(zv[rr].x), lo16(zv[rr].y), hi16(zv[rr].y)};
                float o[4];
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float weighted = bf(wt[j] * bf(y[j] * inv));
                    o[j] = weighted * fast_sigmoid(zf[j]);
                }
                *reinterpret_cast<uint2*>(z + (size_t(tt) * heads + h) * dim + lane * 4) =
                    make_uint2(pack(o[0], o[1]), pack(o[2], o[3]));
            }
        }
    }
}
} // namespace fused_delta_detail

namespace fused_delta_detail {
// The kernel reads conv weights 16 bytes at a time; copy them to aligned scratch if the checkpoint binding is not.
inline const B* aligned_conv(Ctx& c, const Weights& w) {
    const B* kernel = w("linear_attn.conv1d.weight");
    if (reinterpret_cast<uintptr_t>(kernel) % 16 == 0) return kernel;
    B* copy = c.alloc<B>(8192 * 4);
    CUDA_TRY(cudaMemcpyAsync(copy, kernel, 8192 * 4 * sizeof(B), cudaMemcpyDeviceToDevice));
    return copy;
}
} // namespace fused_delta_detail

// Replaces delta()'s chunk loop: from the four projections, gates z in place exactly where finish() writes it.
static inline void fused_delta(Ctx& c, const Weights& w, const B* packed, B* z, const B* b, const B* a, int n,
                               int h0 = 0, int count = fused_delta_detail::heads) {
    using namespace fused_delta_detail;  // one launch, no scratch, no host sync; heads h0.. read only their own columns
    static bool configured = false;
    if (!configured) {
        CUDA_TRY(cudaFuncSetAttribute(chunks<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes));
        configured = true;
    }
    if (n < 1 || n > 8192) throw std::runtime_error("fused_delta: n out of range");
    if ((reinterpret_cast<uintptr_t>(packed) | reinterpret_cast<uintptr_t>(z)) & 7)
        throw std::runtime_error("fused_delta: packed and z must be 8-byte aligned");
    const B* kernel = aligned_conv(c, w);
    if (h0 < 0 || count < 1 || h0 + count > heads) throw std::runtime_error("fused_delta: heads out of range");
    // One launch, no scratch or host sync; value heads [h0, h0 + count), each reading only its columns of packed and z.
    chunks<false><<<count, threads, smem_bytes>>>(packed, kernel, b, a, w("linear_attn.dt_bias"),
                                                  w("linear_attn.A_log"), w("linear_attn.norm.weight"), z, n, h0);
    CUDA_TRY(cudaGetLastError());
}

// Drop-in for delta(): same projections and out_proj, fused chunk recurrence; with `tokens`, split by heads.
static inline void delta_fused(Ctx& c, const Weights& w, const B* x, B* out, int n, int out_row = 0, int out_rows = -1,
                               const Tokens* tokens = nullptr) {
    B *packed = c.alloc<B>(size_t(n) * 8192), *z = c.alloc<B>(size_t(n) * 4096);
    B *b = c.alloc<B>(size_t(n) * 32), *a = c.alloc<B>(size_t(n) * 32);
    if (tokens) {
        // This rank projects only its share of the value heads (and their key heads) and runs their recurrence.
        using namespace fused_delta_detail;
        const int count = heads / c.split.world, h0 = c.split.rank * count;
        const B* qkv = w("linear_attn.in_proj_qkv.weight");
        const B* zw = w("linear_attn.in_proj_z.weight");
        // Queries and keys of value heads h0.. are key heads h0/2..; then the values: three bands of packed's columns.
        const int from[3] = {h0 / 2 * dim, 2048 + h0 / 2 * dim, 4096 + h0 * dim};
        const int width[3] = {count / 2 * dim, count / 2 * dim, count * dim};
        // x holds only this rank's rows: their projections run while the other rows arrive on the gather stream.
        auto project = [&](int row, int rows) {
            if (rows <= 0) return;
            const B* xr = x + size_t(row) * 2048;
            for (int i = 0; i < 3; ++i)
                c.linear(xr, qkv + size_t(from[i]) * 2048, packed + size_t(row) * 8192 + from[i], rows, width[i], 2048, 0,
                         0, 8192);
            c.linear(xr, zw + size_t(h0) * dim * 2048, z + size_t(row) * 4096 + h0 * dim, rows, count * dim, 2048, 0, 0,
                     4096);
        };
        c.split.begin();
        c.split.all_gather(const_cast<B*>(x), size_t(tokens->shard) * 4096, c.split.stream);
        project(tokens->row, tokens->rows);
        c.split.join();
        project(0, tokens->row);
        project(tokens->row + tokens->rows, n - tokens->row - tokens->rows);
        c.linear(x, w("linear_attn.in_proj_b.weight"), b, n, 32, 2048);
        c.linear(x, w("linear_attn.in_proj_a.weight"), a, n, 32, 2048);
        fused_delta(c, w, packed, z, b, a, n, h0, count);
        // Its z columns by its out_proj slice, every row; a BF16 reduce-scatter sums those into each rank's own rows.
        auto* partial = c.alloc<B>(size_t(tokens->padded) * 2048);
        c.linear(z + h0 * dim, w("linear_attn.out_proj.weight") + h0 * dim, partial, n, 2048, count * dim, 4096, 4096, 2048);
        c.split.reduce_scatter(partial, out + size_t(tokens->row) * 2048, size_t(tokens->shard) * 2048);
        return;
    }
    // Exact split: all heads on every rank; one block walks each head's chunks in turn, so fewer would not be faster.
    c.linear(x, w("linear_attn.in_proj_qkv.weight"), packed, n, 8192, 2048);
    c.linear(x, w("linear_attn.in_proj_z.weight"), z, n, 4096, 2048);
    c.linear(x, w("linear_attn.in_proj_b.weight"), b, n, 32, 2048);
    c.linear(x, w("linear_attn.in_proj_a.weight"), a, n, 32, 2048);
    // Split ranks each run it whole: one block walks a head's chunks in turn, so fewer heads would not finish sooner.
    fused_delta(c, w, packed, z, b, a, n);
    // The output projection writes only rows [out_row, out_row + out_rows): a token split's own rows, all n by default.
    if (out_rows < 0) out_rows = n;
    c.linear(z + size_t(out_row) * 4096, w("linear_attn.out_proj.weight"), out + size_t(out_row) * 2048, out_rows, 2048,
             4096);
}
} // namespace clef
