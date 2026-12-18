#pragma once
#include "delta_fused_ops.cuh"

// Fast tier: delta()'s gated delta-net chunk recurrence in one launch a layer; one cluster of 3P CTAs a key head.
namespace clef {
// Same arithmetic in the same order for every P, rounding to BF16 at the same points as delta()'s chunk loop.
namespace fused_delta_detail {
// A helper's 64/P rows of chunk `start` into `slot`: queries, keys after SiLU (+ 1/|q|, 1/|k|), both heads' values.
template <int P>
__device__ __forceinline__ void prepare(const B* __restrict__ packed, const B* __restrict__ kernel,
                                        const B* __restrict__ bq, const B* __restrict__ aq, const B* __restrict__ bias,
                                        const B* __restrict__ log_rate, unsigned char* __restrict__ slot, int kh,
                                        int helper, int start, int n) {
    constexpr int RH = rows / P, RQW = RH / 8, RVT = RH / 4;  // rows a helper, of queries a warp, of values a thread
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    B* slot_q = reinterpret_cast<B*>(slot + slot_q_at);
    B* slot_k = reinterpret_cast<B*>(slot + slot_k_at);
    B* slot_v = reinterpret_cast<B*>(slot + slot_v_at);
    float* slot_s = reinterpret_cast<float*>(slot + slot_s_at);  // 1/|q|, 1/|k|, cum A, cum B, beta A, beta B
    if (helper == 0 && warp < 4) {
        // Decay (warps 0, 1), betas (2, 3) of value heads 2 kh, 2 kh + 1: delta_detail::decay's Sklansky scan order.
        const int hd = 2 * kh + (warp & 1);
        const B* src = warp < 2 ? aq : bq;
        B a0 = __float2bfloat16_rn(0.f), a1 = a0;
        if (start + lane < n) a0 = src[(start + lane) * heads + hd];
        if (start + lane + 32 < n) a1 = src[(start + lane + 32) * heads + hd];
        if (warp < 2) {
            const float bias_h = float(bias[hd]), rate = expf(float(log_rate[hd]));
            float lo = 0.f, hi = 0.f;
            if (start + lane < n) {
                float x = float(a0) + bias_h;
                lo = -rate * (x > 20.f ? x : log1pf(expf(x)));
            }
            if (start + lane + 32 < n) {
                float x = float(a1) + bias_h;
                hi = -rate * (x > 20.f ? x : log1pf(expf(x)));
            }
            if (n <= rows) {
                #pragma unroll
                for (int s = 1; s < 32; s <<= 1) {
                    int from = ((lane & -s) - 1) & 31;
                    float x0 = __shfl_sync(0xffffffff, lo, from), x1 = __shfl_sync(0xffffffff, hi, from);
                    if (lane & s) { lo += x0; hi += x1; }
                }
                hi += __shfl_sync(0xffffffff, lo, 31);
            } else {
                #pragma unroll
                for (int s = 1; s < 32; s <<= 1) {
                    float x0 = __shfl_sync(0xffffffff, lo, ((lane & -s) - 1) & 31);
                    if (lane & s) lo += x0;
                }
                float last = __shfl_sync(0xffffffff, lo, 31);
                if (lane == 0) hi += last;
                #pragma unroll
                for (int s = 1; s < 32; s <<= 1) {
                    float x1 = __shfl_sync(0xffffffff, hi, ((lane & -s) - 1) & 31);
                    if (lane & s) hi += x1;
                }
            }
            float* cum = slot_s + (2 + (warp & 1)) * rows;
            cum[lane] = lo;
            cum[lane + 32] = hi;
        } else {
            float* beta = slot_s + (4 + (warp & 1)) * rows;
            beta[lane] = start + lane < n ? bf(sigmoid(float(a0))) : 0.f;
            beta[lane + 32] = start + lane + 32 < n ? bf(sigmoid(float(a1))) : 0.f;
        }
    }
    // Causal conv (history from earlier chunks) + SiLU + L2 norms, one warp per row as in prepare.
    {
        const int cq = kh * dim + lane * 4, ck = 2048 + cq;
        float wq[16], wk[16];
        {
            const uint4* pq = reinterpret_cast<const uint4*>(kernel + cq * 4);
            const uint4* pk = reinterpret_cast<const uint4*>(kernel + ck * 4);
            uint4 r[4] = {pq[0], pq[1], pk[0], pk[1]};
            const uint32_t* u = reinterpret_cast<const uint32_t*>(r);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                wq[2 * i] = lo16(u[i]);      wq[2 * i + 1] = hi16(u[i]);
                wk[2 * i] = lo16(u[8 + i]);  wk[2 * i + 1] = hi16(u[8 + i]);
            }
        }
        // Load the warp's window of RQW rows and 3 history rows once.
        const int r0 = helper * RH + warp * RQW, t0 = start + r0;
        uint2 xq[RQW + 3], xk[RQW + 3];
        #pragma unroll
        for (int i = 0; i < RQW + 3; ++i) {
            const int pos = t0 + i - 3;
            xq[i] = xk[i] = make_uint2(0u, 0u);  // adding 0*w leaves the sum unchanged
            if (pos >= 0 && pos < n) {
                const B* row = packed + size_t(pos) * 8192;
                xq[i] = *reinterpret_cast<const uint2*>(row + cq);
                xk[i] = *reinterpret_cast<const uint2*>(row + ck);
            }
        }
        #pragma unroll
        for (int rr = 0; rr < RQW; ++rr) {
            const int r = r0 + rr, tt = start + r;
            float qs[4] = {0.f, 0.f, 0.f, 0.f}, ks[4] = {0.f, 0.f, 0.f, 0.f};
            if (tt < n) {
                #pragma unroll
                for (int jj = 0; jj < 4; ++jj) {
                    float sq = 0.f, sk = 0.f;
                    #pragma unroll
                    for (int tap = 0; tap < 4; ++tap) {
                        const uint32_t wq2 = jj < 2 ? xq[rr + tap].x : xq[rr + tap].y;
                        const uint32_t wk2 = jj < 2 ? xk[rr + tap].x : xk[rr + tap].y;
                        sq += ((jj & 1) ? hi16(wq2) : lo16(wq2)) * wq[jj * 4 + tap];
                        sk += ((jj & 1) ? hi16(wk2) : lo16(wk2)) * wk[jj * 4 + tap];
                    }
                    qs[jj] = bf(fast_silu(bf(sq)));
                    ks[jj] = bf(fast_silu(bf(sk)));
                }
            }
            const float q_inv = rsqrtf(squares(qs) + 1e-6f);
            const float k_inv = rsqrtf(squares(ks) + 1e-6f);
            // qs and ks are BF16 values: stored exactly.
            *reinterpret_cast<uint2*>(slot_q + r * dim + lane * 4) = make_uint2(pack(qs[0], qs[1]), pack(qs[2], qs[3]));
            *reinterpret_cast<uint2*>(slot_k + r * dim + lane * 4) = make_uint2(pack(ks[0], ks[1]), pack(ks[2], ks[3]));
            if (lane == 0) {
                slot_s[r] = q_inv;
                slot_s[rows + r] = k_inv;
            }
        }
    }
    // Both heads' values (256 columns from 4096 + 2 kh 128): thread t makes columns 4 (t % 64).. of rows RVT (t / 64)..
    {
        const int vg = tid % 64, rv0 = helper * RH + tid / 64 * RVT, cv = 4096 + 2 * kh * dim + vg * 4;
        float wv[16];
        {
            const uint4* pv = reinterpret_cast<const uint4*>(kernel + cv * 4);
            uint4 r[2] = {pv[0], pv[1]};
            const uint32_t* u = reinterpret_cast<const uint32_t*>(r);
            #pragma unroll
            for (int i = 0; i < 8; ++i) { wv[2 * i] = lo16(u[i]); wv[2 * i + 1] = hi16(u[i]); }
        }
        uint2 xv[RVT + 3];
        #pragma unroll
        for (int i = 0; i < RVT + 3; ++i) {
            const int pos = start + rv0 + i - 3;
            xv[i] = pos >= 0 && pos < n ? *reinterpret_cast<const uint2*>(packed + size_t(pos) * 8192 + cv)
                                        : make_uint2(0u, 0u);
        }
        #pragma unroll
        for (int rr = 0; rr < RVT; ++rr) {
            const int r = rv0 + rr;
            float vs[4] = {0.f, 0.f, 0.f, 0.f};
            if (start + r < n) {
                #pragma unroll
                for (int jj = 0; jj < 4; ++jj) {
                    float sv = 0.f;
                    #pragma unroll
                    for (int tap = 0; tap < 4; ++tap) {
                        const uint32_t wv2 = jj < 2 ? xv[rr + tap].x : xv[rr + tap].y;
                        sv += ((jj & 1) ? hi16(wv2) : lo16(wv2)) * wv[jj * 4 + tap];
                    }
                    vs[jj] = bf(fast_silu(bf(sv)));
                }
            }
            *reinterpret_cast<uint2*>(slot_v + r * 2 * dim + vg * 4) = make_uint2(pack(vs[0], vs[1]), pack(vs[2], vs[3]));
        }
    }
}

// Value heads h0 + 2 (blockIdx.x / 3P) + (0, 1), P CTAs each (h0 even), then P helpers; `share`: share_bytes a cluster.
template <int P>
static __global__ void __cluster_dims__(3 * P, 1, 1) __launch_bounds__(threads, 1)
chunks(const B* __restrict__ packed, const B* __restrict__ kernel, const B* __restrict__ bq,
       const B* __restrict__ aq, const B* __restrict__ bias, const B* __restrict__ log_rate,
       const B* __restrict__ weight, B* __restrict__ z, unsigned char* __restrict__ share, int n, int h0) {
    static_assert(P == 1 || P == 2 || P == 4, "P CTAs a head: 1, 2 or 4");
    using L = Layout<P>;
    constexpr int V = L::V, C = 3 * P;
    // T column tiles of 16 value columns, P warps each; a warp takes NP token tiles and N2 key tiles of 16.
    constexpr int T = 8 / P, NP = 4 / P, N2 = 8 / P, R = rows / P, RW = R / 8;  // R rows of the norm a CTA, RW a warp
    extern __shared__ __align__(1024) unsigned char sm[];
    const uint32_t sb = static_cast<uint32_t>(__cvta_generic_to_shared(sm));
    // Cluster rank: head hh of the pair, then column part (value columns [c0, c0 + V) of S, u and y); helpers last.
    const int cr = int(blockIdx.x % C), hh = cr / P, part = cr % P, c0 = part * V;
    const int kh = (h0 >> 1) + int(blockIdx.x / C), h = 2 * kh + hh, tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, t4 = lane & 3;
    unsigned char* slots = share + size_t(blockIdx.x / C) * share_bytes;  // two chunks' slots, by chunk parity

    if (cr >= 2 * P) {
        // Helper: chunk 0 before the heads start, then c + 1 while they work c; barriers match theirs one for one.
        const int helper = cr - 2 * P;
        prepare<P>(packed, kernel, bq, aq, bias, log_rate, slots, kh, helper, 0, n);
        cluster_arrive();
        for (int start = 0, c = 0; start < n; start += rows, ++c) {
            cluster_wait();
            if (start + rows < n)
                prepare<P>(packed, kernel, bq, aq, bias, log_rate, slots + ((c + 1) & 1) * slot_bytes, kh, helper,
                           start + rows, n);
            if constexpr (P > 1) {
                cluster_arrive();
                cluster_wait();
            }
            cluster_arrive();
        }
        cluster_wait();
        return;
    }

    const int vt = warp % T, j = warp / T;  // the warp's column tile and its share of that tile's work
    const int r_lo = part * R + warp * RW;  // the warp's first row of the norm
    float* cum = reinterpret_cast<float*>(sm + L::off_sc);
    float* betas = cum + rows;
    float* kinvs = cum + 2 * rows;
    float* lefts = cum + 3 * rows;
    float* rights = cum + 4 * rows;
    float* qinvs = cum + 5 * rows;

    float st[2 * N2][4];  // FP32 state, mma C fragments: S^T[16 vt + (g, g+8)][dk 16 (N2 j) + 8i + 2t4 + (0,1)]
    #pragma unroll
    for (int i = 0; i < 2 * N2; ++i) st[i][0] = st[i][1] = st[i][2] = st[i][3] = 0.f;
    if constexpr (P > 1) {
        for (int i = tid; i < V * dim / 8; i += threads) reinterpret_cast<uint4*>(sm + L::off_s)[i] = make_uint4(0, 0, 0, 0);
    }
    cluster_arrive();
    for (int start = 0, c = 0; start < n; start += rows, ++c) {  // the 64-token chunks, in order
        // The helpers have this chunk in its slot, and every CTA is done with the last chunk (its y read).
        cluster_wait();
        // Pull the next chunk's z rows of this CTA's norm towards L2.
        if (start + rows < n) {
            for (int i = tid; i < R * 2; i += threads) {
                const int tt = start + rows + part * R + i / 2;
                if (tt < n) asm volatile("prefetch.global.L2 [%0];" :: "l"(z + (size_t(tt) * heads + h) * dim + (i & 1) * 64));
            }
        }
        // Gather via L2 (not L1: slots are rewritten every other chunk): queries to Q, keys to KS, own values, scalars.
        {
            const unsigned char* slot = slots + (c & 1) * slot_bytes;
            for (int i = tid; i < rows * 32; i += threads) {
                const int k = i >> 4 & 1, cc = i & 15, r = i >> 5;
                const uint4 v = __ldcg(reinterpret_cast<const uint4*>(slot + (k ? slot_k_at : slot_q_at) + r * dim * 2) + cc);
                *reinterpret_cast<uint4*>(sm + (k ? L::off_ks : L::off_q) + r * 256 + ((cc ^ (r & 7)) << 4)) = v;
            }
            for (int i = tid; i < rows * V / 8; i += threads) {
                const int r = i / (V / 8), cc = i % (V / 8);
                const uint4 v = __ldcg(reinterpret_cast<const uint4*>(slot + slot_v_at + (r * 2 * dim + hh * dim + c0) * 2) + cc);
                *reinterpret_cast<uint4*>(sm + L::off_vs + r * V * 2 + cc * 16) = v;
            }
            if (tid < rows) {
                const float* s = reinterpret_cast<const float*>(slot + slot_s_at);
                qinvs[tid] = __ldcg(s + tid);
                kinvs[tid] = __ldcg(s + rows + tid);
                cum[tid] = __ldcg(s + (2 + hh) * rows + tid);
                betas[tid] = __ldcg(s + (4 + hh) * rows + tid);
            }
        }
        __syncthreads();
        if (tid < rows) {
            lefts[tid] = expf(cum[tid]);
            rights[tid] = expf(cum[rows - 1] - cum[tid]);
        }
        __syncthreads();
        // Q, q_decay and K from the queries and keys, as the conv makes them; Q replaces the queries in place.
        for (int i = tid; i < rows * 32; i += threads) {
            const int r = i >> 5, o = sw128(r, (i & 31) * 4);
            const uint2 q2 = *reinterpret_cast<const uint2*>(sm + L::off_q + o);
            const uint2 k2 = *reinterpret_cast<const uint2*>(sm + L::off_ks + o);
            const float qs[4] = {lo16(q2.x), hi16(q2.x), lo16(q2.y), hi16(q2.y)};
            const float ks[4] = {lo16(k2.x), hi16(k2.x), lo16(k2.y), hi16(k2.y)};
            const float q_inv = qinvs[r], k_inv = kinvs[r], left = lefts[r];
            float query[4], key[4];
            #pragma unroll
            for (int jj = 0; jj < 4; ++jj) {
                query[jj] = qs[jj] * q_inv * 0.08838834764831845f;
                key[jj] = ks[jj] * k_inv;
            }
            *reinterpret_cast<uint2*>(sm + L::off_q + o) = make_uint2(pack(query[0], query[1]), pack(query[2], query[3]));
            *reinterpret_cast<uint2*>(sm + L::off_qd + o) =
                make_uint2(pack(query[0] * left, query[1] * left), pack(query[2] * left, query[3] * left));
            *reinterpret_cast<uint2*>(sm + L::off_k + o) = make_uint2(pack(key[0], key[1]), pack(key[2], key[3]));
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
                ldsm4(sb + (gram ? L::off_ks : L::off_q) + sw128(m0 + (lane & 15), kt * 16 + (lane >> 4) * 8), a);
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
                    ldsm4(sb + L::off_k + sw128(np * 16 + (lane & 7) + ((lane >> 4) << 3), kt * 16 + ((lane >> 3) & 1) * 8), b);
                    mma(acc[2 * np], a, b[0], b[1]);
                    mma(acc[2 * np + 1], a, b[2], b[3]);
                }
            }
            __syncthreads();
            float* lt = reinterpret_cast<float*>(sm + L::off_l);
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                #pragma unroll
                for (int half = 0; half < 2; ++half) {
                    const int i = m0 + g + half * 8, jc = nt * 8 + 2 * t4;
                    float v0 = bf(acc[nt][2 * half]), v1 = bf(acc[nt][2 * half + 1]);
                    float s0 = jc <= i ? expf(cum[i] - cum[jc]) : 0.f;
                    float s1 = jc + 1 <= i ? expf(cum[i] - cum[jc + 1]) : 0.f;
                    if (gram) {
                        lt[jc * rows + i] = v0 * s0;
                        lt[(jc + 1) * rows + i] = v1 * s1;
                    } else {
                        *reinterpret_cast<uint32_t*>(sm + L::off_local + sw64(i, jc)) = pack(v0 * s0, v1 * s1);
                    }
                }
            }
        }
        __syncthreads();

        // Unit-lower solve L X = [v*beta | k*beta*left] in FP32, a column per thread: tids < V values, 128-255 keys.
        if (tid < V || tid >= dim) {
            float x[rows];
            if (tid < V) {
                #pragma unroll
                for (int i = 0; i < rows; ++i) {
                    const int o = (i * V + tid) * 2;
                    x[i] = float(*reinterpret_cast<const B*>(sm + L::off_vs + o)) * betas[i];
                }
            } else {
                #pragma unroll
                for (int i = 0; i < rows; ++i) {
                    float key = float(*reinterpret_cast<const B*>(sm + L::off_ks + sw128(i, tid - dim))) * kinvs[i];
                    x[i] = key * betas[i] * lefts[i];
                }
            }
            const float4* l4 = reinterpret_cast<const float4*>(sm + L::off_l);
            #pragma unroll
            for (int jr = 0; jr < rows - 1; ++jr) {
                const float xj = x[jr];
                #pragma unroll
                for (int c = (jr + 1) >> 2; c < rows / 4; ++c) {
                    const float4 l = l4[jr * (rows / 4) + c];
                    if (4 * c + 0 > jr) x[4 * c + 0] = fmaf(-l.x, xj, x[4 * c + 0]);
                    if (4 * c + 1 > jr) x[4 * c + 1] = fmaf(-l.y, xj, x[4 * c + 1]);
                    if (4 * c + 2 > jr) x[4 * c + 2] = fmaf(-l.z, xj, x[4 * c + 2]);
                    if (4 * c + 3 > jr) x[4 * c + 3] = fmaf(-l.w, xj, x[4 * c + 3]);
                }
            }
            __syncthreads();
            if (tid < V) {
                #pragma unroll
                for (int s = 0; s < rows / 2; ++s)
                    *reinterpret_cast<float2*>(sm + L::off_u + swu(tid, 2 * s)) = make_float2(x[2 * s], x[2 * s + 1]);
            } else {
                #pragma unroll
                for (int i = 0; i < rows; ++i)
                    *reinterpret_cast<B*>(sm + L::off_cur + sw128(i, tid - dim)) = __float2bfloat16_rn(x[i]);
            }
        } else {
            __syncthreads();
        }
        __syncthreads();

        // finish() reads z; issue those loads now so they land during the state products.
        uint2 zv[8 / P];
        #pragma unroll
        for (int rr = 0; rr < 8 / P; ++rr) {
            const int tt = start + r_lo + rr;
            zv[rr] = tt < n ? *reinterpret_cast<const uint2*>(z + (size_t(tt) * heads + h) * dim + lane * 4)
                            : make_uint2(0u, 0u);
        }

        // State products. Warp w: value columns v = 16 vt + (g, g+8) of this CTA, token tiles j NP.., key tiles j N2..
        {
            const float gamma = expf(cum[rows - 1]);
            float U[2 * NP][4], Pq[2 * NP][4];
            #pragma unroll
            for (int i = 0; i < 2 * NP; ++i)
                U[i][0] = U[i][1] = U[i][2] = U[i][3] = Pq[i][0] = Pq[i][1] = Pq[i][2] = Pq[i][3] = 0.f;
            // update_raw^T = S^T cur^T and past^T = S^T q_decay^T, with S rounded to BF16.
            #pragma unroll
            for (int kt = 0; kt < 8; ++kt) {
                uint32_t a[4];
                if constexpr (P == 1) {
                    a[0] = pack(st[2 * kt][0], st[2 * kt][1]);
                    a[1] = pack(st[2 * kt][2], st[2 * kt][3]);
                    a[2] = pack(st[2 * kt + 1][0], st[2 * kt + 1][1]);
                    a[3] = pack(st[2 * kt + 1][2], st[2 * kt + 1][3]);
                } else {
                    ldsm4(sb + L::off_s + sw128(vt * 16 + (lane & 15), kt * 16 + (lane >> 4) * 8), a);
                }
                #pragma unroll
                for (int q = 0; q < NP; ++q) {
                    const int np = j * NP + q;
                    const int o = sw128(np * 16 + (lane & 7) + ((lane >> 4) << 3), kt * 16 + ((lane >> 3) & 1) * 8);
                    uint32_t b[4];
                    ldsm4(sb + L::off_cur + o, b);
                    mma(U[2 * q], a, b[0], b[1]);
                    mma(U[2 * q + 1], a, b[2], b[3]);
                    ldsm4(sb + L::off_qd + o, b);
                    mma(Pq[2 * q], a, b[0], b[1]);
                    mma(Pq[2 * q + 1], a, b[2], b[3]);
                }
            }
            // update = u - bf(cur S), rounded; as A fragments of update^T (via shared memory when warps split tokens).
            const int v0 = vt * 16 + g, v1 = v0 + 8;
            uint32_t F[2 * NP][2];
            #pragma unroll
            for (int i = 0; i < 2 * NP; ++i) {
                const int tok = (2 * j * NP + i) * 8 + 2 * t4;
                const float2 u0 = *reinterpret_cast<const float2*>(sm + L::off_u + swu(v0, tok));
                const float2 u1 = *reinterpret_cast<const float2*>(sm + L::off_u + swu(v1, tok));
                F[i][0] = pack(u0.x - bf(U[i][0]), u0.y - bf(U[i][1]));
                F[i][1] = pack(u1.x - bf(U[i][2]), u1.y - bf(U[i][3]));
            }
            uint32_t FA[4][4];
            if constexpr (P == 1) {
                #pragma unroll
                for (int kj = 0; kj < 4; ++kj) {
                    FA[kj][0] = F[2 * kj][0];
                    FA[kj][1] = F[2 * kj][1];
                    FA[kj][2] = F[2 * kj + 1][0];
                    FA[kj][3] = F[2 * kj + 1][1];
                }
            } else {
                #pragma unroll
                for (int i = 0; i < 2 * NP; ++i) {
                    const int tok = (2 * j * NP + i) * 8 + 2 * t4;
                    *reinterpret_cast<uint32_t*>(sm + L::off_f + sw64(v0, tok)) = F[i][0];
                    *reinterpret_cast<uint32_t*>(sm + L::off_f + sw64(v1, tok)) = F[i][1];
                }
                __syncthreads();
                #pragma unroll
                for (int kj = 0; kj < 4; ++kj)
                    ldsm4(sb + L::off_f + sw64(vt * 16 + (lane & 15), kj * 16 + (lane >> 4) * 8), FA[kj]);
            }
            // cur_out^T = update^T local^T
            #pragma unroll
            for (int i = 0; i < 2 * NP; ++i) U[i][0] = U[i][1] = U[i][2] = U[i][3] = 0.f;
            #pragma unroll
            for (int kj = 0; kj < 4; ++kj) {
                #pragma unroll
                for (int q = 0; q < NP; ++q) {
                    const int np = j * NP + q;
                    uint32_t b[4];
                    ldsm4(sb + L::off_local + sw64(np * 16 + (lane & 7) + ((lane >> 4) << 3), kj * 16 + ((lane >> 3) & 1) * 8), b);
                    mma(U[2 * q], FA[kj], b[0], b[1]);
                    mma(U[2 * q + 1], FA[kj], b[2], b[3]);
                }
            }
            __syncthreads();  // everyone is done with cur; y reuses its region
            #pragma unroll
            for (int i = 0; i < 2 * NP; ++i) {
                const int tok = (2 * j * NP + i) * 8 + 2 * t4;
                const B y00 = __float2bfloat16_rn(bf(Pq[i][0]) + bf(U[i][0]));
                const B y01 = __float2bfloat16_rn(bf(Pq[i][1]) + bf(U[i][1]));
                const B y10 = __float2bfloat16_rn(bf(Pq[i][2]) + bf(U[i][2]));
                const B y11 = __float2bfloat16_rn(bf(Pq[i][3]) + bf(U[i][3]));
                if constexpr (P == 1) {
                    *reinterpret_cast<B*>(sm + L::off_y + sw128(tok, v0)) = y00;
                    *reinterpret_cast<B*>(sm + L::off_y + sw128(tok + 1, v0)) = y01;
                    *reinterpret_cast<B*>(sm + L::off_y + sw128(tok, v1)) = y10;
                    *reinterpret_cast<B*>(sm + L::off_y + sw128(tok + 1, v1)) = y11;
                } else {
                    B* y = reinterpret_cast<B*>(sm + L::off_y);
                    y[tok * V + v0] = y00;
                    y[(tok + 1) * V + v0] = y01;
                    y[tok * V + v1] = y10;
                    y[(tok + 1) * V + v1] = y11;
                }
            }
            // change^T = update^T k_decay; state = state * exp(total) + bf(change).
            if (start + rows < n) {
                #pragma unroll
                for (int q2 = 0; q2 < N2; ++q2) {
                    const int n2 = j * N2 + q2;
                    float ch[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
                    #pragma unroll
                    for (int kj = 0; kj < 4; ++kj) {
                        uint32_t b[4];
                        ldsm4t(sb + L::off_ks + sw128(kj * 16 + (lane & 7) + ((lane >> 3) & 1) * 8, n2 * 16 + (lane >> 4) * 8), b);
                        const int ta = kj * 16 + 2 * t4, tb = ta + 8;
                        const float2 ka = *reinterpret_cast<const float2*>(kinvs + ta), kb = *reinterpret_cast<const float2*>(kinvs + tb);
                        const float2 ra = *reinterpret_cast<const float2*>(rights + ta), rb = *reinterpret_cast<const float2*>(rights + tb);
                        // k_decay = (ks * k_inv) * right, as in prepare.
                        b[0] = pack(lo16(b[0]) * ka.x * ra.x, hi16(b[0]) * ka.y * ra.y);
                        b[1] = pack(lo16(b[1]) * kb.x * rb.x, hi16(b[1]) * kb.y * rb.y);
                        b[2] = pack(lo16(b[2]) * ka.x * ra.x, hi16(b[2]) * ka.y * ra.y);
                        b[3] = pack(lo16(b[3]) * kb.x * rb.x, hi16(b[3]) * kb.y * rb.y);
                        mma(ch[0], FA[kj], b[0], b[1]);
                        mma(ch[1], FA[kj], b[2], b[3]);
                    }
                    #pragma unroll
                    for (int q = 0; q < 2; ++q) {
                        #pragma unroll
                        for (int e = 0; e < 4; ++e)
                            st[2 * q2 + q][e] = __fadd_rn(__fmul_rn(st[2 * q2 + q][e], gamma), bf(ch[q][e]));
                        if constexpr (P > 1) {
                            // The next chunk's products read the state rounded to BF16, as P = 1 packs it.
                            const int dk = n2 * 16 + q * 8 + 2 * t4;
                            *reinterpret_cast<uint32_t*>(sm + L::off_s + sw128(v0, dk)) = pack(st[2 * q2 + q][0], st[2 * q2 + q][1]);
                            *reinterpret_cast<uint32_t*>(sm + L::off_s + sw128(v1, dk)) = pack(st[2 * q2 + q][2], st[2 * q2 + q][3]);
                        }
                    }
                }
            }
        }
        if constexpr (P > 1) {
            cluster_arrive();  // this CTA's y is in place
            cluster_wait();
        } else {
            __syncthreads();
        }

        // As finish: RMS norm with weight, times sigmoid(z), a warp a row; this CTA's rows R part.., y from every CTA.
        {
            float wt[4];
            #pragma unroll
            for (int jj = 0; jj < 4; ++jj) wt[jj] = float(weight[lane * 4 + jj]);
            const B* ysrc;
            if constexpr (P == 1) {
                ysrc = reinterpret_cast<const B*>(sm + L::off_y);
            } else {
                const int owner = lane * 4 / V;
                ysrc = cg::this_cluster().map_shared_rank(reinterpret_cast<const B*>(sm + L::off_y), hh * P + owner) +
                       (lane * 4 - owner * V);
            }
            #pragma unroll
            for (int rr = 0; rr < 8 / P; ++rr) {
                const int r = r_lo + rr, tt = start + r;
                if (tt >= n) break;
                const uint2 yv = P == 1 ? *reinterpret_cast<const uint2*>(sm + L::off_y + sw128(r, lane * 4))
                                        : *reinterpret_cast<const uint2*>(ysrc + r * V);
                float y[4] = {lo16(yv.x), hi16(yv.x), lo16(yv.y), hi16(yv.y)};
                float inv = rsqrtf(squares(y) / dim + 1e-6f);
                float zf[4] = {lo16(zv[rr].x), hi16(zv[rr].x), lo16(zv[rr].y), hi16(zv[rr].y)};
                float o[4];
                #pragma unroll
                for (int jj = 0; jj < 4; ++jj) {
                    float weighted = bf(wt[jj] * bf(y[jj] * inv));
                    o[jj] = weighted * fast_sigmoid(zf[jj]);
                }
                *reinterpret_cast<uint2*>(z + (size_t(tt) * heads + h) * dim + lane * 4) =
                    make_uint2(pack(o[0], o[1]), pack(o[2], o[3]));
            }
        }
        cluster_arrive();  // done with this chunk: the other CTAs' y read
    }
    // Keep this CTA's shared memory alive until the other CTAs are done with it.
    cluster_wait();
}

} // namespace fused_delta_detail
} // namespace clef
