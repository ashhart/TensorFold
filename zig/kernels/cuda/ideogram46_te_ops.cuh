#pragma once
namespace tf_id46_fa2 {

// 2-slot double-buffered WARPS=8 (Br=128, BN=32, 96 KiB SMEM): 2x KV reuse vs w4 and 2x warp occupancy.
__device__ __forceinline__ void fa2_d256_w8_2slot_body(const __nv_bfloat16* __restrict__ q,
                                                       const __nv_bfloat16* __restrict__ kc,
                                                       const __nv_bfloat16* __restrict__ vc,
                                                       __nv_bfloat16* __restrict__ out,
                                                       int L, int H, float scale) {
    constexpr int WARPS = 8;
    constexpr int THREADS = 32 * WARPS;
    extern __shared__ uint4 smem[];
    auto slot_ptr = [&](int s) -> uint4* { return smem + s * SLOT_U4; };
    uint4* q_smem = smem + 2 * SLOT_U4; // 8*16*32 = 4096 u4 (64 KiB) + 2*16 KiB = 96 KiB

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int qd = lane & 3;
    const int mt = lane >> 3;
    const int hd = blockIdx.y;
    const int row0 = blockIdx.x * 16 * WARPS;
    const int wrow = row0 + warp * 16;
    if (row0 >= L) return;

    const int tiles = (L + BN - 1) / BN;
    const int full_tiles = L / BN;
    const float scale_l2 = scale * LOG2E;

    auto stage_tile = [&](uint4* dst, const __nv_bfloat16* src, int key0, bool tail) {
        if (!tail) {
#pragma unroll
            for (int i = threadIdx.x; i < SLOT_U4; i += THREADS) {
                const int r = i / C;
                const int c = i % C;
                cp16(dst + sw(r, c), src + ((int64_t)(key0 + r) * H + hd) * D + c * 8);
            }
        } else {
            for (int i = threadIdx.x; i < SLOT_U4; i += THREADS) {
                const int r = i / C;
                const int c = i % C;
                const int key = key0 + r;
                const bool in = key < L;
                const int safe_key = in ? key : 0;
                cp16z(dst + sw(r, c), src + ((int64_t)safe_key * H + hd) * D + c * 8, in);
            }
        }
    };

    for (int i = threadIdx.x; i < WARPS * 16 * C; i += THREADS) {
        const int r = i / C;
        const int c = i % C;
        const int qr = row0 + r;
        cp16z(q_smem + sw(r, c), q + ((int64_t)min(qr, L - 1) * H + hd) * D + c * 8, qr < L);
    }
    commit();
    cp_wait<0>();
    __syncthreads();

    stage_tile(slot_ptr(0), kc, 0, full_tiles == 0);
    commit();
    stage_tile(slot_ptr(1), vc, 0, full_tiles == 0);
    commit();

    float o[NB][4];
#pragma unroll
    for (int i = 0; i < NB; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.0f;
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.0f, l1 = 0.0f;

    const uint4* qw_smem = q_smem + warp * 16 * C;

    for (int t = 0; t < tiles; ++t) {
        cp_wait<1>();
        __syncthreads();
        const uint4* ks = slot_ptr(0);

        float sc[4][4];
#pragma unroll
        for (int n = 0; n < 4; ++n) sc[n][0] = sc[n][1] = sc[n][2] = sc[n][3] = 0.0f;

#pragma unroll
        for (int k = 0; k < K16; ++k) {
            uint32_t qa[4];
            ldmatrix4(qa, qw_smem + sw(lane % 16, 2 * k + (lane >> 4)));
#pragma unroll
            for (int n = 0; n < 4; n += 2) {
                uint32_t b[4];
                ldmatrix4(b, ks + sw(8 * (n + mt / 2) + lane % 8, 2 * k + mt % 2));
                mma(sc[n], qa, b[0], b[1]);
                mma(sc[n + 1], qa, b[2], b[3]);
            }
        }

        uint32_t pa[2][4];
        if (t < full_tiles) {
            float tm0 = -INFINITY, tm1 = -INFINITY;
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                tm0 = fmaxf(tm0, fmaxf(sc[n][0], sc[n][1]));
                tm1 = fmaxf(tm1, fmaxf(sc[n][2], sc[n][3]));
            }
            tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 1));
            tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 2));
            tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 1));
            tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 2));

            const float n0 = fmaxf(m0, tm0);
            const float n1 = fmaxf(m1, tm1);
            const bool chg0 = (t > 0) && __any_sync(0xffffffffu, n0 > m0);
            const bool chg1 = (t > 0) && __any_sync(0xffffffffu, n1 > m1);
            const float a0 = chg0 ? ex2_approx((m0 - n0) * scale_l2) : 1.0f;
            const float a1 = chg1 ? ex2_approx((m1 - n1) * scale_l2) : 1.0f;
            const float neg_n0_s = -n0 * scale_l2;
            const float neg_n1_s = -n1 * scale_l2;

            float c0 = 0.0f, c1 = 0.0f;
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                sc[n][0] = ex2_approx(fmaf(sc[n][0], scale_l2, neg_n0_s));
                sc[n][1] = ex2_approx(fmaf(sc[n][1], scale_l2, neg_n0_s));
                sc[n][2] = ex2_approx(fmaf(sc[n][2], scale_l2, neg_n1_s));
                sc[n][3] = ex2_approx(fmaf(sc[n][3], scale_l2, neg_n1_s));
                c0 += sc[n][0] + sc[n][1];
                c1 += sc[n][2] + sc[n][3];
            }
            c0 += __shfl_xor_sync(0xffffffffu, c0, 1);
            c0 += __shfl_xor_sync(0xffffffffu, c0, 2);
            c1 += __shfl_xor_sync(0xffffffffu, c1, 1);
            c1 += __shfl_xor_sync(0xffffffffu, c1, 2);
            if (t == 0) {
                l0 = c0;
                l1 = c1;
            } else {
                l0 = chg0 ? fmaf(l0, a0, c0) : (l0 + c0);
                l1 = chg1 ? fmaf(l1, a1, c1) : (l1 + c1);
                if (chg0) {
#pragma unroll
                    for (int i = 0; i < NB; ++i) { o[i][0] *= a0; o[i][1] *= a0; }
                }
                if (chg1) {
#pragma unroll
                    for (int i = 0; i < NB; ++i) { o[i][2] *= a1; o[i][3] *= a1; }
                }
            }
            m0 = n0;
            m1 = n1;
        } else {
            const int kb = t * BN + 2 * qd;
            float tm0 = -INFINITY, tm1 = -INFINITY;
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                const int c = kb + 8 * n;
                if (c >= L) sc[n][0] = -INFINITY, sc[n][2] = -INFINITY;
                if (c + 1 >= L) sc[n][1] = -INFINITY, sc[n][3] = -INFINITY;
                tm0 = fmaxf(tm0, fmaxf(sc[n][0], sc[n][1]));
                tm1 = fmaxf(tm1, fmaxf(sc[n][2], sc[n][3]));
            }
            tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 1));
            tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 2));
            tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 1));
            tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 2));
            const float n0 = fmaxf(m0, tm0);
            const float n1 = fmaxf(m1, tm1);
            const bool chg0 = (t > 0) && __any_sync(0xffffffffu, n0 > m0);
            const bool chg1 = (t > 0) && __any_sync(0xffffffffu, n1 > m1);
            const float a0 = chg0 ? ex2_approx((m0 - n0) * scale_l2) : 1.0f;
            const float a1 = chg1 ? ex2_approx((m1 - n1) * scale_l2) : 1.0f;
            const float neg_n0_s = -n0 * scale_l2;
            const float neg_n1_s = -n1 * scale_l2;
            float c0 = 0.0f, c1 = 0.0f;
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                const int c = kb + 8 * n;
                sc[n][0] = (c < L) ? ex2_approx(fmaf(sc[n][0], scale_l2, neg_n0_s)) : 0.0f;
                sc[n][1] = (c + 1 < L) ? ex2_approx(fmaf(sc[n][1], scale_l2, neg_n0_s)) : 0.0f;
                sc[n][2] = (c < L) ? ex2_approx(fmaf(sc[n][2], scale_l2, neg_n1_s)) : 0.0f;
                sc[n][3] = (c + 1 < L) ? ex2_approx(fmaf(sc[n][3], scale_l2, neg_n1_s)) : 0.0f;
                c0 += sc[n][0] + sc[n][1];
                c1 += sc[n][2] + sc[n][3];
            }
            c0 += __shfl_xor_sync(0xffffffffu, c0, 1);
            c0 += __shfl_xor_sync(0xffffffffu, c0, 2);
            c1 += __shfl_xor_sync(0xffffffffu, c1, 1);
            c1 += __shfl_xor_sync(0xffffffffu, c1, 2);
            if (t == 0) {
                l0 = c0;
                l1 = c1;
            } else {
                l0 = chg0 ? fmaf(l0, a0, c0) : (l0 + c0);
                l1 = chg1 ? fmaf(l1, a1, c1) : (l1 + c1);
                if (chg0) {
#pragma unroll
                    for (int i = 0; i < NB; ++i) { o[i][0] *= a0; o[i][1] *= a0; }
                }
                if (chg1) {
#pragma unroll
                    for (int i = 0; i < NB; ++i) { o[i][2] *= a1; o[i][3] *= a1; }
                }
            }
            m0 = n0;
            m1 = n1;
        }

#pragma unroll
        for (int j = 0; j < 2; ++j) {
            pa[j][0] = pack2(sc[2 * j][0], sc[2 * j][1]);
            pa[j][1] = pack2(sc[2 * j][2], sc[2 * j][3]);
            pa[j][2] = pack2(sc[2 * j + 1][0], sc[2 * j + 1][1]);
            pa[j][3] = pack2(sc[2 * j + 1][2], sc[2 * j + 1][3]);
        }

        __syncthreads();
        if (t + 1 < tiles) {
            stage_tile(slot_ptr(0), kc, (t + 1) * BN, (t + 1) == tiles - 1);
            commit();
            cp_wait<1>();
        } else {
            cp_wait<0>();
        }
        __syncthreads();
        const uint4* vs = slot_ptr(1);

#pragma unroll
        for (int kg = 0; kg < 2; ++kg) {
#pragma unroll
            for (int i = 0; i < NB; i += 2) {
                uint32_t b[4];
                ldmatrix4t(b, vs + sw(16 * kg + 8 * (mt % 2) + lane % 8, i + mt / 2));
                mma(o[i], pa[kg], b[0], b[1]);
                mma(o[i + 1], pa[kg], b[2], b[3]);
            }
        }

        if (t + 1 < tiles) {
            __syncthreads();
            stage_tile(slot_ptr(1), vc, (t + 1) * BN, (t + 1) == tiles - 1);
            commit();
        }
    }

    const float inv0 = (l0 > 0.0f) ? __frcp_rn(l0) : 0.0f;
    const float inv1 = (l1 > 0.0f) ? __frcp_rn(l1) : 0.0f;
    const int r0 = wrow + g;
    const int r1 = r0 + 8;
#pragma unroll
    for (int i = 0; i < NB; ++i) {
        const int d = 8 * i + 2 * qd;
        if (r0 < L) {
            const __nv_bfloat162 pv = __floats2bfloat162_rn(o[i][0] * inv0, o[i][1] * inv0);
            *reinterpret_cast<uint32_t*>(out + ((int64_t)r0 * H + hd) * D + d) = *reinterpret_cast<const uint32_t*>(&pv);
        }
        if (r1 < L) {
            const __nv_bfloat162 pv = __floats2bfloat162_rn(o[i][2] * inv1, o[i][3] * inv1);
            *reinterpret_cast<uint32_t*>(out + ((int64_t)r1 * H + hd) * D + d) = *reinterpret_cast<const uint32_t*>(&pv);
        }
    }
}

}  // namespace tf_id46_fa2

extern "C" __global__ void __launch_bounds__(256, 1)
tf_id46_fa2_bf16_d256_w8(const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ kc,
                         const __nv_bfloat16* __restrict__ vc, __nv_bfloat16* __restrict__ out,
                         int L, int H, float scale) {
    tf_id46_fa2::fa2_d256_w8_2slot_body(q, kc, vc, out, L, H, scale);
}

// Re-quantize / copy helper? Wait: what about Q in registers for W8? Test W4 (80 KiB SMEM) first!

// Add bias row broadcast: Y[r, c] += B[c]
extern "C" __global__ void __launch_bounds__(256)
tf_id46_add_bias(const __nv_bfloat16* __restrict__ B, __nv_bfloat16* __restrict__ Y, int rows, int width) {
    const int r = blockIdx.x;
    const int c = blockIdx.y * 256 + threadIdx.x;
    if (r >= rows || c >= width) return;
    __nv_bfloat16* p = Y + (size_t)r * width + c;
    *p = __float2bfloat16_rn(__bfloat162float(*p) + __bfloat162float(B[c]));
}

// Scatter one Qwen3-VL tap [rows, 4096] into interleaved [rows, 4096 * num_taps] at tap_idx.
extern "C" __global__ void __launch_bounds__(256)
tf_id46_scatter_tap(const __nv_bfloat16* __restrict__ src, __nv_bfloat16* __restrict__ dst,
                    int rows, int hidden, int num_taps, int tap_idx) {
    const int r = blockIdx.x;
    const int d = blockIdx.y * 256 + threadIdx.x;
    if (r >= rows || d >= hidden) return;
    dst[((size_t)r * hidden + d) * num_taps + tap_idx] = src[(size_t)r * hidden + d];
}

// Embedding gather [rows, width] from i32 token ids
extern "C" __global__ void __launch_bounds__(256)
tf_id46_embed_gather(const int* __restrict__ ids, const __nv_bfloat16* __restrict__ emb,
                     __nv_bfloat16* __restrict__ y, int width, int rows) {
    const int r = blockIdx.x;
    const int c = blockIdx.y * 256 + threadIdx.x;
    if (r >= rows || c >= width) return;
    const int id = ids[r];
    y[(size_t)r * width + c] = emb[(size_t)id * width + c];
}

// Qwen3-VL TE per-head Q/K RMSNorm + split-half (j, j+64) 1D RoPE + V scatter
extern "C" __global__ void __launch_bounds__(256)
tf_id46_qwen3_qk_rope(const __nv_bfloat16* __restrict__ QKV, const __nv_bfloat16* __restrict__ NQ,
                      const __nv_bfloat16* __restrict__ NK, const float* __restrict__ CS,
                      const float* __restrict__ SN, __nv_bfloat16* __restrict__ Qout,
                      __nv_bfloat16* __restrict__ Kout, __nv_bfloat16* __restrict__ Vout,
                      int rows, int h_q, int h_kv, float eps) {
    const int r = blockIdx.x;
    const int ghead = blockIdx.y * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int total_heads = h_q + 2 * h_kv;
    if (r >= rows || ghead >= total_heads) return;

    const size_t src_off = ((size_t)r * total_heads + ghead) * 128 + lane * 4;
    const uint2 raw = *reinterpret_cast<const uint2*>(QKV + src_off);
    if (ghead >= h_q + h_kv) {
        const int hv = ghead - h_q - h_kv;
        *reinterpret_cast<uint2*>(Vout + ((size_t)r * h_kv + hv) * 128 + lane * 4) = raw;
        return;
    }

    const bool is_k = ghead >= h_q;
    const __nv_bfloat16* norm_w = is_k ? NK : NQ;
    const uint2 nw_raw = *reinterpret_cast<const uint2*>(norm_w + lane * 4);
    const __nv_bfloat16* rb = reinterpret_cast<const __nv_bfloat16*>(&raw);
    const __nv_bfloat16* nwb = reinterpret_cast<const __nv_bfloat16*>(&nw_raw);

    float val[4], ss = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        val[i] = __bfloat162float(rb[i]);
        ss += val[i] * val[i];
    }
    const float inv = rsqrtf(warp_sum(ss) / 128.0f + eps);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        val[i] = bf(val[i] * inv * __bfloat162float(nwb[i]));
    }

    const float sign = (lane < 16) ? -1.0f : 1.0f;
    uint2 out_w;
    __nv_bfloat16* ob = reinterpret_cast<__nv_bfloat16*>(&out_w);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float partner = sign * __shfl_xor_sync(0xffffffffu, val[i], 16);
        const int j = (lane & 15) * 4 + i;
        const float c = CS[(size_t)r * 64 + j];
        const float s = SN[(size_t)r * 64 + j];
        ob[i] = __float2bfloat16_rn(val[i] * c + partner * s);
    }

    if (is_k) {
        const int hk = ghead - h_q;
        *reinterpret_cast<uint2*>(Kout + ((size_t)r * h_kv + hk) * 128 + lane * 4) = out_w;
    } else {
        *reinterpret_cast<uint2*>(Qout + ((size_t)r * h_q + ghead) * 128 + lane * 4) = out_w;
    }
}

// Build static cond_bias[L, 4608] from llm_proj, optional ref_proj, and img/ref indicator embeddings.
extern "C" __global__ void __launch_bounds__(288)
tf_id46_prepare_cond_bias(const __nv_bfloat16* __restrict__ llm_proj, const __nv_bfloat16* __restrict__ ref_proj,
                          const __nv_bfloat16* __restrict__ img_ind, const __nv_bfloat16* __restrict__ ref_ind,
                          const int* __restrict__ indicator, __nv_bfloat16* __restrict__ cond_bias,
                          int cond_len, int L) {
    const int r = blockIdx.x;
    if (r >= L) return;
    const int base = threadIdx.x * 16;
    const int ind = indicator[r];
    const int img_idx = (ind == 2) ? 1 : 0;
    const int ref_idx = (ind == 5) ? 1 : 0;

    const uint4 iw0 = *reinterpret_cast<const uint4*>(img_ind + (size_t)img_idx * 4608 + base);
    const uint4 iw1 = *reinterpret_cast<const uint4*>(img_ind + (size_t)img_idx * 4608 + base + 8);
    const uint4 rw0 = *reinterpret_cast<const uint4*>(ref_ind + (size_t)ref_idx * 4608 + base);
    const uint4 rw1 = *reinterpret_cast<const uint4*>(ref_ind + (size_t)ref_idx * 4608 + base + 8);
    const __nv_bfloat16* ib0 = reinterpret_cast<const __nv_bfloat16*>(&iw0);
    const __nv_bfloat16* ib1 = reinterpret_cast<const __nv_bfloat16*>(&iw1);
    const __nv_bfloat16* rb0 = reinterpret_cast<const __nv_bfloat16*>(&rw0);
    const __nv_bfloat16* rb1 = reinterpret_cast<const __nv_bfloat16*>(&rw1);

    float acc0[8], acc1[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        acc0[i] = __bfloat162float(ib0[i]) + __bfloat162float(rb0[i]);
        acc1[i] = __bfloat162float(ib1[i]) + __bfloat162float(rb1[i]);
    }
    if (ind == 3 && llm_proj && r < cond_len) {
        const uint4 lw0 = *reinterpret_cast<const uint4*>(llm_proj + (size_t)r * 4608 + base);
        const uint4 lw1 = *reinterpret_cast<const uint4*>(llm_proj + (size_t)r * 4608 + base + 8);
        const __nv_bfloat16* lb0 = reinterpret_cast<const __nv_bfloat16*>(&lw0);
        const __nv_bfloat16* lb1 = reinterpret_cast<const __nv_bfloat16*>(&lw1);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc0[i] += __bfloat162float(lb0[i]);
            acc1[i] += __bfloat162float(lb1[i]);
        }
    } else if (ind == 5 && ref_proj && r < cond_len) {
        const uint4 rpw0 = *reinterpret_cast<const uint4*>(ref_proj + (size_t)r * 4608 + base);
        const uint4 rpw1 = *reinterpret_cast<const uint4*>(ref_proj + (size_t)r * 4608 + base + 8);
        const __nv_bfloat16* rpb0 = reinterpret_cast<const __nv_bfloat16*>(&rpw0);
        const __nv_bfloat16* rpb1 = reinterpret_cast<const __nv_bfloat16*>(&rpw1);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc0[i] += __bfloat162float(rpb0[i]);
            acc1[i] += __bfloat162float(rpb1[i]);
        }
    }
    uint4 ow0, ow1;
    __nv_bfloat16* ob0 = reinterpret_cast<__nv_bfloat16*>(&ow0);
    __nv_bfloat16* ob1 = reinterpret_cast<__nv_bfloat16*>(&ow1);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        ob0[i] = __float2bfloat16_rn(acc0[i]);
        ob1[i] = __float2bfloat16_rn(acc1[i]);
    }
    *reinterpret_cast<uint4*>(cond_bias + (size_t)r * 4608 + base) = ow0;
    *reinterpret_cast<uint4*>(cond_bias + (size_t)r * 4608 + base + 8) = ow1;
}

// Convert F32 latent [n_tok, 128] -> packed BF16 [L, 128] (rows 0..cond_len-1 = 0, rows cond_len..L-1 = BF16(z))
extern "C" __global__ void __launch_bounds__(128)
tf_id46_pack_z_bf16(const float* __restrict__ z_f32, __nv_bfloat16* __restrict__ x_bf16, int cond_len, int L) {
    const int r = blockIdx.x;
    const int c = threadIdx.x;
    if (r >= L || c >= 128) return;
    if (r < cond_len) {
        x_bf16[(size_t)r * 128 + c] = __float2bfloat16_rn(0.0f);
    } else {
        x_bf16[(size_t)r * 128 + c] = __float2bfloat16_rn(z_f32[(size_t)(r - cond_len) * 128 + c]);
    }
}

// Extract v0 [n_tok, 128] f32 from final_out [L, 128] bf16 and update z_f32 += v * delta
extern "C" __global__ void __launch_bounds__(128)
tf_id46_slice_v_euler_f32(const __nv_bfloat16* __restrict__ final_out, float* __restrict__ v_out,
                          float* __restrict__ z_f32, int cond_len, int n_tok, float delta) {
    const int r = blockIdx.x;
    const int c = threadIdx.x;
    if (r >= n_tok || c >= 128) return;
    const size_t idx = (size_t)r * 128 + c;
    const float v = __bfloat162float(final_out[(size_t)(cond_len + r) * 128 + c]);
    if (v_out) v_out[idx] = v;
    if (z_f32) z_f32[idx] += v * delta;
}

extern "C" __global__ void __launch_bounds__(256)
tf_id46_f32_to_bf16(const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, int64_t count) {
    const int64_t i = (int64_t)blockIdx.x * 256 + threadIdx.x;
    if (i < count) dst[i] = __float2bfloat16_rn(src[i]);
}
