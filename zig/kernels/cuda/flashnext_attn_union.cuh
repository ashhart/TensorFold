// Multi-row (UQ=4) union sparse QSA prompt attention for G<=8 (256t, 2 CTAs/SM, 48,640 B dyn SMEM, 0 spills).
#pragma once

namespace fn_attn_union {

constexpr int UQ4 = 4;
constexpr int ULIST4_CAP = 1280;   // 5,120 B; total dynamic SMEM = 48,640 B (+ 1,104 B static = 49.7 KiB -> 2 CTAs/SM)
constexpr int WIN4_BLKS = 49152;   // 196,608 tokens per bitmap window (24 KiB overlaid on B0+B1+B2, 8 nibbles/u32)

__device__ __forceinline__ int swz8(int r, int v) { return (v ^ (r & 7)) * 8; }

// Hardware base-2 exponential for log2-space attention softmax.
__device__ __forceinline__ float exp2_approx(float x) {
    float r;
    asm("ex2.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

// Bit-exact fused fn_attn_gate epilogue: bf16(o / (1 + e^-g)) and exact butterfly 32-group sum into XS.
__device__ __forceinline__ void write_gated(const float (&v)[8][2], const __nv_bfloat16* P, __nv_bfloat16* OUT,
                                            float* XS, int r, int hh, int H, int PW, int warp, int g, int t) {
    const long long out_row = (static_cast<long long>(r) * H + hh) * HD + warp * 64 + 2 * t;
    const long long g_row = static_cast<long long>(r) * PW + hh * 2 * HD + HD + warp * 64 + 2 * t;
    const unsigned qmask = 0xFu << (g * 4);
#pragma unroll
    for (int grp = 0; grp < 2; ++grp) {
        float y[4][2];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int q = grp * 4 + i;
            const __nv_bfloat162 g2 = *reinterpret_cast<const __nv_bfloat162*>(P + g_row + q * 8);
            const float g0 = __bfloat162float(g2.x), g1 = __bfloat162float(g2.y);
            const float o0 = rbf(v[q][0]), o1 = rbf(v[q][1]);
            y[i][0] = rbf(__fdiv_rn(o0, __fadd_rn(1.0f, tf_exp(-g0))));
            y[i][1] = rbf(__fdiv_rn(o1, __fadd_rn(1.0f, tf_exp(-g1))));
            *reinterpret_cast<__nv_bfloat162*>(OUT + out_row + q * 8) = __floats2bfloat162_rn(y[i][0], y[i][1]);
        }
        float c0 = __fadd_rn(__fadd_rn(y[0][0], y[2][0]), __fadd_rn(y[1][0], y[3][0]));
        float c1 = __fadd_rn(__fadd_rn(y[0][1], y[2][1]), __fadd_rn(y[1][1], y[3][1]));
        c0 = __fadd_rn(c0, __shfl_xor_sync(qmask, c0, 2));
        c1 = __fadd_rn(c1, __shfl_xor_sync(qmask, c1, 2));
        c0 = __fadd_rn(c0, __shfl_xor_sync(qmask, c0, 1));
        c1 = __fadd_rn(c1, __shfl_xor_sync(qmask, c1, 1));
        if (t == 0) XS[static_cast<long long>(r) * (H * HD / 32) + hh * (HD / 32) + warp * 2 + grp] = __fadd_rn(c0, c1);
    }
}

}  // namespace fn_attn_union

template <bool PAGED = false>
__device__ __forceinline__ void attn_fused_g8_union4(const __nv_bfloat16* Q, const __nv_bfloat16* KC,
                                                     const __nv_bfloat16* VC, const int* POS0, __nv_bfloat16* OUT,
                                                     const int* IDS, const int* NKR, const int* SPR,
                                                     const __nv_bfloat16* P, float* XS, int H, int HK, int G, int rows,
                                                     int IDW, int PW, float SCALE, Pg pg = {}) {
    using namespace fn_attn_union;
    // Dynamic SMEM: qs[32][256] + b0/b1/b2[16][256] + ps[32][40] + ulist[1280] = 48,640 B.
    extern __shared__ __align__(16) unsigned char smem_raw[];
    __nv_bfloat16* qs = reinterpret_cast<__nv_bfloat16*>(smem_raw);
    __nv_bfloat16* b0 = qs + 32 * HD;
    __nv_bfloat16* b1 = b0 + 16 * HD;
    __nv_bfloat16* b2 = b1 + 16 * HD;
    __nv_bfloat16 (*ps)[TK + 8] = reinterpret_cast<__nv_bfloat16 (*)[TK + 8]>(b2 + 16 * HD);
    uint32_t* ulist =
        reinterpret_cast<uint32_t*>(reinterpret_cast<unsigned char*>(ps) + 32 * (TK + 8) * sizeof(__nv_bfloat16));

    __shared__ float red_m[4][32], red_l[4][32];
    __shared__ int warp_scan[8];
    __shared__ int row_end[UQ4], row_spr[UQ4], row_nkr[UQ4];

    const int rb = blockIdx.x * UQ4, hk = blockIdx.y;
    const int tid = threadIdx.x, mg = tid >> 7, warp = (tid >> 5) & 3;
    const int w_id = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int pos0 = POS0[0];
    const float SCALE_LOG2E = __fmul_rn(SCALE, 1.4426950408889634074f);

    if (tid < UQ4) {
        const int rr = rb + tid;
        if (rr < rows) {
            row_end[tid] = pos0 + rr + 1;
            row_spr[tid] = SPR[rr];
            row_nkr[tid] = NKR[rr];
        } else {
            row_end[tid] = 0;
            row_spr[tid] = 0;
            row_nkr[tid] = 0;
        }
    }

    // Stage UQ=4 rows x G query heads into qs[0..31][0..HD-1] (4 cp.async per thread).
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int e = tid + i * 256;
        const int qr = e >> 5, v = e & 31;
        const int rr = rb + (qr >> 3), hi = qr & 7;
        const bool ok = (rr < rows) && (hi < G);
        tf_common::cp16z_ca(qs + qr * HD + swz8(qr, v),
                            Q + (static_cast<long long>(ok ? rr : rb) * H + hk * G + (ok ? hi : 0)) * HD + 8 * v, ok);
    }
    qmm_frag::commit();
    __syncthreads();

    const int last_valid = min(rows - 1, rb + UQ4 - 1);
    if (last_valid < rb) return;
    const int max_end = pos0 + last_valid + 1;
    const int max_blk = (max_end + 3) >> 2;
    if (max_blk <= 0) return;

    auto stage_kv16 = [&](__nv_bfloat16* dst, const __nv_bfloat16* src, int blk_base, int ucnt) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int e = tid + i * 256;
            const int k = e >> 5, v = e & 31;
            const int uidx = blk_base + (k >> 2);
            const bool has_u = uidx < ucnt;
            const int key = has_u ? ((static_cast<int>(ulist[uidx] >> 4) << 2) + (k & 3)) : 0;
            const bool ok = has_u && (key < max_end);
            const long long off =
                PAGED ? (ok ? page_row(pg, key, pg.ptok, static_cast<long long>(HK) * HD) + hk * HD : 0)
                      : (static_cast<long long>(ok ? key : 0) * HK + hk) * HD;
            tf_common::cp16z_ca(dst + k * HD + swz8(k, v), src + off + 8 * v, ok);
        }
    };

    float m[2] = {-INFINITY, -INFINITY};
    float l[2] = {0.0f, 0.0f};
    float o[8][4] = {};

    bool first_win = true;
    int w0 = 0;
    while (w0 < max_blk) {
        const int w_blks = min(WIN4_BLKS, max_blk - w0);
        const int w_words = (w_blks + 7) >> 3;
        uint32_t* bmap32 = reinterpret_cast<uint32_t*>(b0);

        if (!first_win) __syncthreads();
        for (int i = tid; i < w_words; i += 256) bmap32[i] = 0u;
        __syncthreads();

        // Populate 4-bit row-membership nibble bitmap across all 4 rows in parallel (64 threads per row).
        {
            const int u = tid >> 6, k = tid & 63;
            const int end_u = row_end[u];
            if (end_u > 0) {
                const uint32_t bit = 1u << u;
                if (row_spr[u] != 0) {
                    const int nkr_u = row_nkr[u];
                    const int n_comp = nkr_u >> 2;
                    const int* r_ids = IDS + static_cast<long long>(rb + u) * IDW;
                    for (int j = k; j < n_comp; j += 64) {
                        const int b = r_ids[j * 4] >> 2;
                        if (b >= w0 && b < w0 + w_blks) {
                            const int rel = b - w0;
                            atomicOr(&bmap32[rel >> 3], bit << ((rel & 7) * 4));
                        }
                    }
                    if (k == 0 && (nkr_u & 3) != 0) {
                        const int b = (end_u - 1) >> 2;
                        if (b >= w0 && b < w0 + w_blks) {
                            const int rel = b - w0;
                            atomicOr(&bmap32[rel >> 3], bit << ((rel & 7) * 4));
                        }
                    }
                } else {
                    const int n_all = (end_u + 3) >> 2;
                    for (int b = w0 + k; b < min(n_all, w0 + w_blks); b += 64) {
                        const int rel = b - w0;
                        atomicOr(&bmap32[rel >> 3], bit << ((rel & 7) * 4));
                    }
                }
            }
        }
        __syncthreads();

        // Compact non-zero nibbles in 256-word stripes (falling back to 128-word sub-stripes near ULIST4_CAP=1280).
        int ucnt = 0;
        int next_w0 = w0 + w_blks;
        for (int sw = 0; sw < w_words;) {
            const int wi = sw + tid;
            const uint32_t w32 = (wi < w_words) ? bmap32[wi] : 0u;
            const uint32_t nz = (w32 | (w32 >> 1) | (w32 >> 2) | (w32 >> 3)) & 0x11111111u;
            const int c = __popc(nz);
            int inc = c;
#pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const int v = __shfl_up_sync(0xffffffffu, inc, off);
                if (lane >= off) inc += v;
            }
            if (lane == 31) warp_scan[w_id] = inc;
            __syncthreads();
            if (w_id == 0) {
                int ws = (lane < 8) ? warp_scan[lane] : 0;
#pragma unroll
                for (int off = 1; off < 8; off <<= 1) {
                    const int v = __shfl_up_sync(0xffffffffu, ws, off);
                    if (lane >= off) ws += v;
                }
                if (lane < 8) warp_scan[lane] = ws;
            }
            __syncthreads();
            int stripe_tot = warp_scan[7];
            int take_words = 256;
            if (ucnt + stripe_tot > ULIST4_CAP) {
                const int half_tot = warp_scan[3];
                if (ucnt + half_tot <= ULIST4_CAP) {
                    stripe_tot = half_tot;
                    take_words = 128;
                } else {
                    next_w0 = w0 + sw * 8;
                    break;
                }
            }
            if (tid < take_words && c > 0) {
                const int w_base = (w_id > 0) ? warp_scan[w_id - 1] : 0;
                int pos = ucnt + w_base + inc - c;
                const int b_base = w0 + wi * 8;
                uint32_t tmp = w32;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const uint32_t mj = tmp & 0xFu;
                    if (mj) ulist[pos++] = (static_cast<uint32_t>(b_base + j) << 4) | mj;
                    tmp >>= 4;
                }
            }
            ucnt += stripe_tot;
            sw += take_words;
            __syncthreads();
            if (take_words < 256) {
                next_w0 = w0 + sw * 8;
                break;
            }
        }

        const int ntiles = (ucnt + 7) >> 3;
        if (ntiles > 0) {
            // Prefetch tile 0 K[0..15] into b0 and K[16..31] into b1 as one group.
            stage_kv16(b0, KC, 0, ucnt);
            stage_kv16(b1, KC, 4, ucnt);
            qmm_frag::commit();

            const int qrow = mg * 16 + (lane & 15);
            const int kr16 = (warp & 1) * 8 + (lane & 7);
            const int row_u0 = mg * 2;
            const int end0 = row_end[row_u0], end1 = row_end[row_u0 + 1];

            for (int it = 0; it < ntiles; ++it) {
                const int tile_blk0 = it * 8;
                __nv_bfloat16* k0 = (it & 1) ? b2 : b0;
                __nv_bfloat16* k1 = b1;
                __nv_bfloat16* v0 = (it & 1) ? b0 : b2;
                __nv_bfloat16* v1 = k0;

                // Wait for K[0..31] (and ensure previous tile PV1 finished reading v0).
                qmm_frag::wait<0>();
                __syncthreads();

                // Overlap V[0..15] into v0 with QK MMA.
                stage_kv16(v0, VC, tile_blk0, ucnt);
                qmm_frag::commit();

                uint32_t m_lo = 0u, m_hi = 0u;
                if (tile_blk0 + 8 <= ucnt) {
                    const uint4 ul0 = *reinterpret_cast<const uint4*>(ulist + tile_blk0);
                    const uint4 ul1 = *reinterpret_cast<const uint4*>(ulist + tile_blk0 + 4);
                    m_lo = ul0.x | ul0.y | ul0.z | ul0.w;
                    m_hi = ul1.x | ul1.y | ul1.z | ul1.w;
                } else {
#pragma unroll
                    for (int b = 0; b < 4; ++b) {
                        if (tile_blk0 + b < ucnt) m_lo |= ulist[tile_blk0 + b];
                        if (tile_blk0 + 4 + b < ucnt) m_hi |= ulist[tile_blk0 + 4 + b];
                    }
                }
                const bool mg_live = (((m_lo | m_hi) >> row_u0) & 3u) != 0u;

                const int bi0 = tile_blk0 + warp * 2;
                const int bi1 = bi0 + 1;
                const uint32_t u0 = (bi0 < ucnt) ? ulist[bi0] : 0u;
                const uint32_t u1 = (bi1 < ucnt) ? ulist[bi1] : 0u;
                const uint32_t w_live = ((u0 | u1) >> row_u0) & 3u;

                float s[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
                if (w_live != 0u) {
                    const __nv_bfloat16* ksrc = (warp < 2) ? k0 : k1;
                    s[0] = s[1] = s[2] = s[3] = 0.0f;
                    float s1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    uint32_t a0_c[4], a1_c[4], b_c[4], a0_n[4], a1_n[4], b_n[4];
                    qmm_frag::ldmatrix4(a0_c, qs + qrow * HD + swz8(qrow, lane >> 4));
                    qmm_frag::ldmatrix4(a1_c, qs + qrow * HD + swz8(qrow, 2 + (lane >> 4)));
                    qmm_frag::ldmatrix4(b_c, ksrc + kr16 * HD + swz8(kr16, lane >> 3));
#pragma unroll
                    for (int ks = 0; ks < HD / 16; ks += 2) {
                        if (ks + 2 < HD / 16) {
                            qmm_frag::ldmatrix4(a0_n, qs + qrow * HD + swz8(qrow, (ks + 2) * 2 + (lane >> 4)));
                            qmm_frag::ldmatrix4(a1_n, qs + qrow * HD + swz8(qrow, (ks + 3) * 2 + (lane >> 4)));
                            qmm_frag::ldmatrix4(b_n, ksrc + kr16 * HD + swz8(kr16, (ks + 2) * 2 + (lane >> 3)));
                        }
                        qmm_frag::mma(s, a0_c, b_c[0], b_c[1]);
                        qmm_frag::mma(s1, a1_c, b_c[2], b_c[3]);
                        if (ks + 2 < HD / 16) {
#pragma unroll
                            for (int r = 0; r < 4; ++r) {
                                a0_c[r] = a0_n[r];
                                a1_c[r] = a1_n[r];
                                b_c[r] = b_n[r];
                            }
                        }
                    }
#pragma unroll
                    for (int e = 0; e < 4; ++e) s[e] = __fadd_rn(s[e], s1[e]);
                    float tile_m[2] = {-INFINITY, -INFINITY};
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const int h = e >> 1;
                        const int kw = 2 * t + (e & 1);
                        const uint32_t ue = (kw < 4) ? u0 : u1;
                        const int key = (static_cast<int>(ue >> 4) << 2) + (kw & 3);
                        const bool valid = ((ue & (1u << (row_u0 + h))) != 0u) && (key < (h == 0 ? end0 : end1));
                        s[e] = valid ? __fmul_rn(s[e], SCALE_LOG2E) : -INFINITY;
                        tile_m[h] = fmaxf(tile_m[h], s[e]);
                    }
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        tile_m[h] = fmaxf(tile_m[h], __shfl_xor_sync(0xffffffffu, tile_m[h], 1));
                        tile_m[h] = fmaxf(tile_m[h], __shfl_xor_sync(0xffffffffu, tile_m[h], 2));
                        if (t == 0) red_m[warp][mg * 16 + g + 8 * h] = tile_m[h];
                    }
                } else if (mg_live && t == 0) {
                    red_m[warp][mg * 16 + g] = -INFINITY;
                    red_m[warp][mg * 16 + g + 8] = -INFINITY;
                }
                __syncthreads();

                // k0 is now free: overlap V[16..31] into v1 (= k0) with softmax, o rescale, and PV0.
                stage_kv16(v1, VC, tile_blk0 + 4, ucnt);
                qmm_frag::commit();

                float next_m[2] = {m[0], m[1]}, alpha[2] = {1.0f, 1.0f};
                if (mg_live) {
                    float rsum[2] = {0.0f, 0.0f};
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const int row = mg * 16 + g + 8 * h;
                        const float tm = fmaxf(fmaxf(red_m[0][row], red_m[1][row]), fmaxf(red_m[2][row], red_m[3][row]));
                        if (tm > m[h]) {
                            next_m[h] = tm;
                            alpha[h] = (m[h] == -INFINITY) ? 0.0f : fn_attn_union::exp2_approx(__fsub_rn(m[h], tm));
                        }
                    }
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const float s0 = s[2 * h], s1 = s[2 * h + 1];
                        const float p0 = (s0 == -INFINITY) ? 0.0f : fn_attn_union::exp2_approx(__fsub_rn(s0, next_m[h]));
                        const float p1 = (s1 == -INFINITY) ? 0.0f : fn_attn_union::exp2_approx(__fsub_rn(s1, next_m[h]));
                        rsum[h] = __fadd_rn(p0, p1);
                        *reinterpret_cast<__nv_bfloat162*>(&ps[mg * 16 + g + 8 * h][warp * 8 + 2 * t]) =
                            __floats2bfloat162_rn(p0, p1);
                    }
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        rsum[h] = __fadd_rn(rsum[h], __shfl_xor_sync(0xffffffffu, rsum[h], 1));
                        rsum[h] = __fadd_rn(rsum[h], __shfl_xor_sync(0xffffffffu, rsum[h], 2));
                        if (t == 0) red_l[warp][mg * 16 + g + 8 * h] = rsum[h];
                    }
                    // Overlap o rescale with V[0..15] cp.async and skip when alpha == 1.0f.
                    if (alpha[0] != 1.0f || alpha[1] != 1.0f) {
#pragma unroll
                        for (int q = 0; q < 8; ++q) {
                            o[q][0] = __fmul_rn(o[q][0], alpha[0]);
                            o[q][1] = __fmul_rn(o[q][1], alpha[0]);
                            o[q][2] = __fmul_rn(o[q][2], alpha[1]);
                            o[q][3] = __fmul_rn(o[q][3], alpha[1]);
                        }
                    }
                }

                // Wait only for V[0..15] (v0), keeping V[16..31] (v1) in flight across PV0.
                qmm_frag::wait<1>();
                __syncthreads();

                if (mg_live) {
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const int row = mg * 16 + g + 8 * h;
                        const float sum =
                            __fadd_rn(__fadd_rn(__fadd_rn(red_l[0][row], red_l[1][row]), red_l[2][row]), red_l[3][row]);
                        l[h] = __fmaf_rn(l[h], alpha[h], sum);
                        m[h] = next_m[h];
                    }

                    if (((m_lo >> row_u0) & 3u) != 0u) {
                        uint32_t a[4], b_cur[4], b_nxt[4];
                        qmm_frag::ldmatrix4(a, &ps[mg * 16 + (lane & 15)][(lane >> 4) * 8]);
                        const int vr = lane & 15;
                        const int v_base = warp * 8 + (lane >> 4);
                        ldmatrix4t(b_cur, v0 + vr * HD + swz8(vr, v_base));
#pragma unroll
                        for (int q = 0; q < 8; q += 2) {
                            if (q + 2 < 8) ldmatrix4t(b_nxt, v0 + vr * HD + swz8(vr, v_base + q + 2));
                            qmm_frag::mma(o[q], a, b_cur[0], b_cur[1]);
                            qmm_frag::mma(o[q + 1], a, b_cur[2], b_cur[3]);
                            if (q + 2 < 8) {
                                b_cur[0] = b_nxt[0]; b_cur[1] = b_nxt[1];
                                b_cur[2] = b_nxt[2]; b_cur[3] = b_nxt[3];
                            }
                        }
                    }
                }

                // Wait for V[16..31] (v1), ensure all warps done with v0, and overlap next K[0..31] with PV1.
                qmm_frag::wait<0>();
                __syncthreads();
                if (it + 1 < ntiles) {
                    stage_kv16(v0, KC, tile_blk0 + 8, ucnt);
                    stage_kv16(k1, KC, tile_blk0 + 12, ucnt);
                    qmm_frag::commit();
                }

                if (((m_hi >> row_u0) & 3u) != 0u) {
                    uint32_t a[4], b_cur[4], b_nxt[4];
                    qmm_frag::ldmatrix4(a, &ps[mg * 16 + (lane & 15)][16 + (lane >> 4) * 8]);
                    const int vr = lane & 15;
                    const int v_base = warp * 8 + (lane >> 4);
                    ldmatrix4t(b_cur, v1 + vr * HD + swz8(vr, v_base));
#pragma unroll
                    for (int q = 0; q < 8; q += 2) {
                        if (q + 2 < 8) ldmatrix4t(b_nxt, v1 + vr * HD + swz8(vr, v_base + q + 2));
                        qmm_frag::mma(o[q], a, b_cur[0], b_cur[1]);
                        qmm_frag::mma(o[q + 1], a, b_cur[2], b_cur[3]);
                        if (q + 2 < 8) {
                            b_cur[0] = b_nxt[0]; b_cur[1] = b_nxt[1];
                            b_cur[2] = b_nxt[2]; b_cur[3] = b_nxt[3];
                        }
                    }
                }
            }
        }
        first_win = false;
        w0 = next_w0;
    }

#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int rr = rb + mg * 2 + h;
        if (rr >= rows || g >= G) continue;
        if (P != nullptr) {
            float v[8][2];
#pragma unroll
            for (int q = 0; q < 8; ++q) {
                v[q][0] = __fdiv_rn(o[q][2 * h], l[h]);
                v[q][1] = __fdiv_rn(o[q][2 * h + 1], l[h]);
            }
            write_gated(v, P, OUT, XS, rr, hk * G + g, H, PW, warp, g, t);
        } else {
            const long long row = (static_cast<long long>(rr) * H + hk * G + g) * HD;
#pragma unroll
            for (int q = 0; q < 8; ++q) {
                OUT[row + warp * 64 + q * 8 + 2 * t] = __float2bfloat16_rn(__fdiv_rn(o[q][2 * h], l[h]));
                OUT[row + warp * 64 + q * 8 + 2 * t + 1] = __float2bfloat16_rn(__fdiv_rn(o[q][2 * h + 1], l[h]));
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(256, 2)
    fn_attn_fused_g8_union4(const __nv_bfloat16* Q, const __nv_bfloat16* KC, const __nv_bfloat16* VC,
                            const int* POS0, __nv_bfloat16* OUT, const int* IDS, const int* NKR, const int* SPR,
                            const __nv_bfloat16* P, float* XS, int H, int HK, int G, int rows, int IDW, int PW,
                            float SCALE) { flashnext_pdl::enter();
    attn_fused_g8_union4<false>(Q, KC, VC, POS0, OUT, IDS, NKR, SPR, P, XS, H, HK, G, rows, IDW, PW, SCALE);
}

extern "C" __global__ void __launch_bounds__(256, 2)
    fn_attn_fused_g8_union4_paged(const __nv_bfloat16* Q, const __nv_bfloat16* KC, const __nv_bfloat16* VC,
                                  const int* POS0, __nv_bfloat16* OUT, const int* IDS, const int* NKR,
                                  const int* SPR, const __nv_bfloat16* P, float* XS, int H, int HK, int G, int rows,
                                  int IDW, int PW, float SCALE, Pg pg) { flashnext_pdl::enter();
    attn_fused_g8_union4<true>(Q, KC, VC, POS0, OUT, IDS, NKR, SPR, P, XS, H, HK, G, rows, IDW, PW, SCALE, pg);
}
