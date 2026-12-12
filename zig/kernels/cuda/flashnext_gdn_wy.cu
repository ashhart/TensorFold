// Chunked-WY (C = 32) TF32 Tensor-Core GDN prefill: fn_gdn_wy_prep and fn_gdn_wy_recur.

#include <stdint.h>
#include "flashnext_pdl.cuh"

#define GDN_WY_CHUNK 32     // C tokens per chunk (C = 32: A^-1 cond number and mma A-frag rows)
#define GDN_WY_NK 16       // key heads
#define GDN_WY_NV 32       // value heads
#define GDN_WY_DK 128      // key dim
#define GDN_WY_DV 128      // value dim
#define GDN_WY_DV_TILE 16  // Kernel 2 value-dim slice: grid y = DV / DV_TILE = 8 -> 256 CTAs
#define GDN_WY_TILE_STRIDE 132 // 128 + 4: kills the 32-way row alias on sK/sK Q/sSt
#define GDN_WY_SUC_STRIDE 20   // dv_tile + 4: sUc dv columns (16 rows of dv + 4 pad; old stride 32 aliased
                               // the mma B reads 4-8 way)
#define GDN_WY_ST_STRIDE 36    // C + 4: sT columns

static __device__ __forceinline__ float gdn_wy_bf(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }

// Round fp32 to tf32 for mma.sync.aligned.m16n8k8 (g = lane >> 2, t = lane & 3).
static __device__ __forceinline__ uint32_t gdn_wy_tf32(float x) {
    uint32_t r;
    asm("cvt.rna.tf32.f32 %0, %1;\n" : "=r"(r) : "f"(x));
    return r;
}

static __device__ __forceinline__ void gdn_wy_mma(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// ---- Kernel 1: fn_gdn_wy_prep, block = 256, grid (n_chunks, NV, 1) ----
extern "C" __global__ void __launch_bounds__(256) fn_gdn_wy_prep(
        const float* __restrict__ qn, const float* __restrict__ kn, const float* __restrict__ v,
        const float* __restrict__ gb, float* __restrict__ W_buf, float* __restrict__ U_buf,
        float* __restrict__ M_buf, float* __restrict__ G_buf, float* __restrict__ G_end_buf,
        int n_chunks, int rows) {
    flashnext_pdl::enter();
    const int C = GDN_WY_CHUNK, dk = GDN_WY_DK, dv = GDN_WY_DV, nk = GDN_WY_NK, nv = GDN_WY_NV;
    const int KS = GDN_WY_TILE_STRIDE; // sK/sQ row strides (dk + 4)
    const int r0 = blockIdx.x * C;
    const int hv = blockIdx.y, hk = hv / (nv / nk);
    const int L = (rows - r0) < C ? (rows - r0) : C; // tail guard, L >= 1
    const int t = threadIdx.x;
    const float* K = kn + (size_t)r0 * nk * dk + (size_t)hk * dk; // row stride nk * dk
    const float* Q = qn + (size_t)r0 * nk * dk + (size_t)hk * dk;
    const float* V = v + (size_t)r0 * nv * dv + (size_t)hv * dv;  // row stride nv * dv
    const int chunk_hv = blockIdx.x * nv + hv;
    float* wW = W_buf + (size_t)chunk_hv * C * dk;
    float* wU = U_buf + (size_t)chunk_hv * C * dk;
    float* wM = M_buf + (size_t)chunk_hv * C * C;
    float* wG = G_buf + (size_t)chunk_hv * C;

    __shared__ float sT[C][GDN_WY_ST_STRIDE]; // A, then T = A^-1 in place (+4 padding)
    __shared__ float sK[C][KS];   // the chunk's key rows (hk head), padded stride
    __shared__ float sQ[C][KS];  // the chunk's query rows (hk head), padded stride
    __shared__ float sBE[C];     // beta_t (exact zeros on padded rows)
    __shared__ float sPRE[C];   // prefix G_t = sum_{i<=t} log g_i (<= 0)

    // ---- (0) stage the K and Q tiles: 2 x C * dk floats over 256 threads ----
#pragma unroll
    for (int i = t; i < C * dk; i += 256) {
        const int s = i >> 7, cc = i & (dk - 1);
        sK[s][cc] = (s < L) ? K[(size_t)s * nk * dk + cc] : 0.0f; // tail-chunk guard: rows >= L never read
        sQ[s][cc] = (s < L) ? Q[(size_t)s * nk * dk + cc] : 0.0f; // (the lead's OOB catch: kn ends at rows)
    }

    // ---- (1) raw log decay and beta of the chunk's rows ----
    if (t < C) {
        sBE[t] = (t < L) ? gb[((size_t)(r0 + t) * nv + hv) * 2 + 1] : 0.0f;
        sPRE[t] = (t < L) ? logf(fmaxf(gb[((size_t)(r0 + t) * nv + hv) * 2], 1e-30f)) : 0.0f;
    }
    __syncthreads();
    if (t == 0) { // prefix: G_s = G_{s-1} + log g_s
        float acc = 0.0f;
        for (int s = 0; s < C; ++s) {
            acc = acc + sPRE[s];
            sPRE[s] = acc;
        }
        G_end_buf[chunk_hv] = acc; // e^{G_{L-1}} exponentiated once per row into G below
    }
    __syncthreads();

    // ---- (2) A[s][j] = beta_s * exp(G_s - G_j) * (k_s . k_j), j < s < L; unit diagonal, 0 above ----
    for (int e = t; e < C * C; e += blockDim.x) {
        const int s = e / C, j = e % C;
        float a = (s == j) ? 1.0f : 0.0f;
        if (j < s && s < L) {
            float dot = 0.0f;
#pragma unroll
            for (int i = 0; i < dk; ++i) dot = dot + sK[s][i] * sK[j][i];
            a = sBE[s] * expf(sPRE[s] - sPRE[j]) * dot;
        }
        sT[s][j] = a;
    }
    __syncthreads();

    // Invert unit lower-triangular A in place to T; registers hold sums across the barrier split.
    for (int s = 1; s < C; ++s) {
        const float* Arow = sT[s];
        float acc = 0.0f;
        if (t < s) {
            const int j = t;
            for (int m = j; m < s; ++m) acc = acc + Arow[m] * sT[m][j];
        }
        __syncthreads();
        if (t < s) sT[s][t] = -acc;
        __syncthreads();
    }

    // ---- (4) M[t][s] = exp(G_t - G_s) * (q_t . k_s) for s <= t < L, zeros otherwise ----
    for (int e = t; e < C * C; e += blockDim.x) {
        const int p = e / C, q2 = e % C;
        float mm = 0.0f;
        if (q2 <= p && p < L) {
            float dot = 0.0f;
#pragma unroll
            for (int i = 0; i < dk; ++i) dot = dot + sQ[p][i] * sK[q2][i];
            mm = expf(sPRE[p] - sPRE[q2]) * dot;
        }
        wM[(size_t)p * C + q2] = mm;
    }

    // ---- (5) W = T @ (diag(beta e^G) K), U = T @ (diag(beta) V); rows s >= L stay exact zeros ----
    for (int e = t; e < C * dk; e += blockDim.x) {
        const int s = e >> 7, cc = e & (dk - 1); // dk = 128
        float w = 0.0f, u = 0.0f;
        if (s < L) {
            for (int j = 0; j <= s; ++j) {
                const float tj = sT[s][j];
                w = w + tj * expf(sPRE[j]) * sBE[j] * sK[j][cc];
                u = u + tj * sBE[j] * V[(size_t)j * nv * dv + cc];
            }
        }
        wW[(size_t)s * dk + cc] = w;
        wU[(size_t)s * dk + cc] = u;
    }

    // ---- (6) G_buf G_t (raw log <= 0; never underflows), zero log on padded rows ----
    for (int s = t; s < C; s += blockDim.x) wG[s] = sPRE[s]; // raw log G_t <= 0, exact 0 on padded rows
}

// Kernel 2: fn_gdn_wy_recur, grid (NV, DV/16, 1), block 64, 11008 B SMEM (sSt 16x132 + sUc 32x20).
extern "C" __global__ void __launch_bounds__(64) fn_gdn_wy_recur(
        const float* __restrict__ qn, const float* __restrict__ kn,
        const float* __restrict__ gbuf, const float* __restrict__ gend_buf,
        const float* __restrict__ w_buf, const float* __restrict__ u_buf,
        const float* __restrict__ m_buf, const float* __restrict__ state_in,
        float* __restrict__ ys_out, float* __restrict__ state_out, int n_chunks, int rows) {
    flashnext_pdl::enter();
    const int C = GDN_WY_CHUNK, dk = GDN_WY_DK, dv = GDN_WY_DV, nk = GDN_WY_NK, nv = GDN_WY_NV;
    const int dvt = GDN_WY_DV_TILE, SU = GDN_WY_SUC_STRIDE;
    const int dv0 = blockIdx.y * dvt; // 0, 16, ..., 112
    const int hv = blockIdx.x, hk = hv / (nv / nk);
    const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
    const int s0 = warp * 16;     // this warp's m16 row tile inside the 64-row chunk
    const int g = lane >> 2;    // fragment group base row/col 0..7
    const int f2 = (lane & 3) * 2; // fragment column 2t
    const int tt = lane & 3;    // A-fragment column t (t = lane & 3)

    __shared__ float sSt[dvt][dk + 4]; // 8.25 KB: carried DV_TILE x DK state slice (rows dv0..dv0+15)
    __shared__ float sUc[C][SU];     // 9 KB: u_chunk [64 rows][16 dv + 4 pad] — dv column = dg col index
    const float* const Kbase = kn + (size_t)hk * dk;  // + (r0 + s) * nk * dk
    const float* const Qbase = qn + (size_t)hk * dk; // + (r0 + t) * nk * dk

    // ---- (0) incoming state slice: state_in ((size_t)hv * dv + (dv0 + r)) * dk + c ----
    {
        const float* st = state_in + ((size_t)hv * dv + dv0) * dk;
#pragma unroll
        for (int i = t; i < dvt * dk; i += 64) { // i = r * dk + c over the packed layout; block = 64
            const int r = i >> 7, cc = i & (dk - 1);
            sSt[r][cc] = st[i];
        }
    }
    __syncthreads();

    for (int c = 0; c < n_chunks; ++c) {
        const int r0 = c * C;
        const int L = (rows - r0) < C ? (rows - r0) : C; // tail guard: L = min(C, rows - r0)
        const float* W = w_buf + (size_t)(c * nv + hv) * C * dk;
        const float* U = u_buf + (size_t)(c * nv + hv) * C * dk;
        const float* Mb = m_buf + (size_t)(c * nv + hv) * C * C;
        const float* Gv = gbuf + (size_t)(c * nv + hv) * C; // raw G_t logs (<= 0), exact 0 on padded rows
        const float Gend_log = gend_buf[c * nv + hv];      // raw G_{L-1} <= 0
        const float Gend = expf(Gend_log);                   // e^{G_{L-1}} in (0, 1]
        const int row_g = r0 + s0 + g, row_g8 = r0 + s0 + g + 8;
        const bool ok_g = row_g < rows, ok_g8 = row_g8 < rows;
        const float sGg = expf(Gv[s0 + g]), sGg8 = expf(Gv[s0 + g + 8]); // e^{G_t} Qdec scales, (0, 1]
        const float* Mr = Mb + (size_t)s0 * C;
        const float* Wr = W + (size_t)s0 * dk;

        // (a) u_chunk = U - W @ S^T: 2 warps cover C = 32 rows, two n8 tiles (dv_tile 16), k = dk.
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int n8 = nt * 8;
            float d[4];
            d[0] = -U[(size_t)(s0 + g) * dk + dv0 + n8 + f2];
            d[1] = -U[(size_t)(s0 + g) * dk + dv0 + n8 + f2 + 1];
            d[2] = -U[(size_t)(s0 + g + 8) * dk + dv0 + n8 + f2];
            d[3] = -U[(size_t)(s0 + g + 8) * dk + dv0 + n8 + f2 + 1];
#pragma unroll
            for (int k8 = 0; k8 < 16; ++k8) {
                const int dg = k8 * 8;
                const uint32_t a0 = gdn_wy_tf32(Wr[g * dk + dg + tt]);
                const uint32_t a1 = gdn_wy_tf32(Wr[(g + 8) * dk + dg + tt]);
                const uint32_t a2 = gdn_wy_tf32(Wr[g * dk + dg + tt + 4]);
                const uint32_t a3 = gdn_wy_tf32(Wr[(g + 8) * dk + dg + tt + 4]);
                const uint32_t b0 = gdn_wy_tf32(sSt[n8 + g][dg + tt]);
                const uint32_t b1 = gdn_wy_tf32(sSt[n8 + g][dg + tt + 4]);
                gdn_wy_mma(d, a0, a1, a2, a3, b0, b1);
            }
            // u_chunk = U - W @ S^T: mma returns W @ S^T on top of the -U seed, so store -d.
            sUc[s0 + g][n8 + f2] = -d[0];
            sUc[s0 + g][n8 + f2 + 1] = -d[1];
            sUc[s0 + g + 8][n8 + f2] = -d[2];
            sUc[s0 + g + 8][n8 + f2 + 1] = -d[3];
        }
        __syncthreads();

        // ---- (b) O = e^G Q @ S^T + M @ u_chunk; bf() rounded ys_out stores, guarded against the tail ----
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int n8 = nt * 8;
            float o[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
            const float* qr = Qbase + (size_t)row_g * nk * dk;
            const float* qr8 = Qbase + (size_t)row_g8 * nk * dk;
#pragma unroll
            for (int k8 = 0; k8 < 16; ++k8) { // Qdec @ S^T: k = dk
                const int dg = k8 * 8;
                const uint32_t a0 = gdn_wy_tf32(ok_g ? sGg * qr[dg + tt] : 0.0f);
                const uint32_t a1 = gdn_wy_tf32(ok_g8 ? sGg8 * qr8[dg + tt] : 0.0f);
                const uint32_t a2 = gdn_wy_tf32(ok_g ? sGg * qr[dg + tt + 4] : 0.0f);
                const uint32_t a3 = gdn_wy_tf32(ok_g8 ? sGg8 * qr8[dg + tt + 4] : 0.0f);
                const uint32_t b0 = gdn_wy_tf32(sSt[n8 + g][dg + tt]);
                const uint32_t b1 = gdn_wy_tf32(sSt[n8 + g][dg + tt + 4]);
                gdn_wy_mma(o, a0, a1, a2, a3, b0, b1);
            }
#pragma unroll
            for (int k8 = 0; k8 < GDN_WY_CHUNK / 8; ++k8) { // M @ u_chunk: k = s (C rows)
                const int dg = k8 * 8;
                const uint32_t m0 = gdn_wy_tf32(Mr[g * C + dg + tt]);
                const uint32_t m1 = gdn_wy_tf32(Mr[(g + 8) * C + dg + tt]);
                const uint32_t m2 = gdn_wy_tf32(Mr[g * C + dg + tt + 4]);
                const uint32_t m3 = gdn_wy_tf32(Mr[(g + 8) * C + dg + tt + 4]);
                const uint32_t b0 = gdn_wy_tf32(sUc[dg + tt][n8 + g]);
                const uint32_t b1 = gdn_wy_tf32(sUc[dg + tt + 4][n8 + g]);
                gdn_wy_mma(o, m0, m1, m2, m3, b0, b1);
            }
            if (ok_g) {
                float* dst = ys_out + ((size_t)row_g * nv + hv) * dv + dv0 + n8;
                dst[f2] = gdn_wy_bf(o[0]);
                dst[f2 + 1] = gdn_wy_bf(o[1]);
            }
            if (ok_g8) {
                float* dst = ys_out + ((size_t)row_g8 * nv + hv) * dv + dv0 + n8;
                dst[f2] = gdn_wy_bf(o[2]);
                dst[f2 + 1] = gdn_wy_bf(o[3]);
            }
        }
        __syncthreads(); // all warps must finish reading sSt in (b) before (c) updates sSt in place

        // (c) S = e^{G_{L-1}} S + u^T @ Kdec: each warp owns 64 dk columns across k = C/8 = 4 stages.
        const int moff = 0;      // dv rows live in rows 0..15 for both warps
        const int noff = warp * 64; // warps cover dk columns 0..63 and 64..127
        for (int n8 = 0; n8 < 8; ++n8) {
            const int dc = noff + n8 * 8;
            float d2[4];
            d2[0] = Gend * sSt[moff + g][dc + f2];
            d2[1] = Gend * sSt[moff + g][dc + f2 + 1];
            d2[2] = Gend * sSt[moff + g + 8][dc + f2];
            d2[3] = Gend * sSt[moff + g + 8][dc + f2 + 1];
#pragma unroll
            for (int k8 = 0; k8 < GDN_WY_CHUNK / 8; ++k8) { // k = s: rows dg..dg+7 (zeros stay beyond L)
                const int dg = k8 * 8;
                const int sA = dg + tt, sB = dg + tt + 4;
                const bool inA = sA < L, inB = sB < L;
                // Direct exp(G_{L-1} - G_s) <= 1 avoids 0/0 NaN under strong decay.
                const float facA = expf(Gend_log - Gv[sA]);
                const float facB = expf(Gend_log - Gv[sB]);
                const uint32_t a0 = gdn_wy_tf32(sUc[sA][moff + g]);
                const uint32_t a1 = gdn_wy_tf32(sUc[sA][moff + g + 8]);
                const uint32_t a2 = gdn_wy_tf32(sUc[sB][moff + g]);
                const uint32_t a3 = gdn_wy_tf32(sUc[sB][moff + g + 8]);
                const uint32_t b0 = gdn_wy_tf32(inA ? facA * Kbase[(size_t)(r0 + sA) * nk * dk + dc + g] : 0.0f);
                const uint32_t b1 = gdn_wy_tf32(inB ? facB * Kbase[(size_t)(r0 + sB) * nk * dk + dc + g] : 0.0f);
                gdn_wy_mma(d2, a0, a1, a2, a3, b0, b1);
            }
            sSt[moff + g][dc + f2] = d2[0];
            sSt[moff + g][dc + f2 + 1] = d2[1];
            sSt[moff + g + 8][dc + f2] = d2[2];
            sSt[moff + g + 8][dc + f2 + 1] = d2[3];
        }
        __syncthreads(); // the next chunk's GEMM1 reads sSt and sUc; the carried state is now in SMEM
    }

    // ---- final state write: rows dv0..dv0+15, all dk, back out to state_out ----
    {
        float* st = state_out + ((size_t)hv * dv + dv0) * dk;
#pragma unroll
        for (int i = t; i < dvt * dk; i += 64) {
            const int r = i >> 7, cc = i & (dk - 1);
            st[i] = sSt[r][cc];
        }
    }
}