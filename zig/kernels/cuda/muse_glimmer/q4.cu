// Muse Glimmer 1.5 fractional_q4 K-major W4A16 MMA kernels (sm_80..sm_121, 0-spill, 0-ULP exact).

#include "muse_glimmer/q4_common.cuh"

// Repack fractional_q4 into K-major [K/256, N_pad/8, 2, 32, uint4] tiles and [K/256, N_pad/8, 8] (scale, off).
extern "C" __global__ void __launch_bounds__(256)
tf_mg_q4_repack_mma(const uint8_t* __restrict__ src_packed, const uint16_t* __restrict__ src_scale,
                    const uint16_t* __restrict__ src_offset, uint32_t* __restrict__ dst_mma,
                    uint32_t* __restrict__ dst_so, int n_offset, int rows_chunk, int n_total, int K) {
    const int k_tiles = K >> 5;
    const int n_groups = K >> 8;
    const int n_tiles_total = (n_total + 7) >> 3;
    const int tile_local = static_cast<int>(blockIdx.y);
    const int kt = static_cast<int>(blockIdx.x) * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int n_tile_global = (n_offset >> 3) + tile_local;
    const int r_local = tile_local * 8 + (lane >> 2);
    const int t = lane & 3;

    if (kt < k_tiles) {
        const int grp = kt >> 3;
        const int sub = kt & 7;
        const int half = sub >> 2;
        const int elem = sub & 3;
        const int64_t dst_idx =
            ((((static_cast<int64_t>(grp) * n_tiles_total + n_tile_global) * 2 + half) * 32) + lane) * 4 + elem;
        if (r_local < rows_chunk) {
            const int64_t row_base = static_cast<int64_t>(r_local) * static_cast<int64_t>(K >> 1);
            const int64_t k_byte = static_cast<int64_t>(kt) * 16;
            const uint32_t b0 = src_packed[row_base + k_byte + t];
            const uint32_t b1 = src_packed[row_base + k_byte + 4 + t];
            const uint32_t b2 = src_packed[row_base + k_byte + 8 + t];
            const uint32_t b3 = src_packed[row_base + k_byte + 12 + t];
            dst_mma[dst_idx] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        } else {
            dst_mma[dst_idx] = 0u;
        }
    }

    if (kt < n_groups && t == 0) {
        const int g = lane >> 2;
        const int64_t so_idx = (static_cast<int64_t>(kt) * n_tiles_total + n_tile_global) * 8 + g;
        if (r_local < rows_chunk) {
            const int64_t src_i = static_cast<int64_t>(r_local) * n_groups + kt;
            dst_so[so_idx] = static_cast<uint32_t>(src_scale[src_i]) |
                             (static_cast<uint32_t>(src_offset[src_i]) << 16);
        } else {
            dst_so[so_idx] = 0u;
        }
    }
}

// Target fractional_q4 embedding lookup with Muse-Glimmer RMS normalization -> FP32 residual.
extern "C" __global__ void __launch_bounds__(256)
tf_mg_q4_embed_lookup(const uint8_t* __restrict__ w_packed, const uint16_t* __restrict__ w_scale,
                      const uint16_t* __restrict__ w_offset, const uint32_t* __restrict__ ids,
                      float* __restrict__ out, int hidden, int vocab, float eps) {
    __shared__ float scratch[8];
    const int64_t row = blockIdx.x;
    const uint32_t tok = ids[row];
    const int64_t dst_base = row * static_cast<int64_t>(hidden);
    if (tok >= static_cast<uint32_t>(vocab)) {
        for (int d = threadIdx.x; d < hidden; d += blockDim.x) out[dst_base + d] = 0.0f;
        return;
    }
    const int n_groups = hidden >> 8;
    const int64_t pk_base = static_cast<int64_t>(tok) * static_cast<int64_t>(hidden >> 1);
    const int64_t gr_base = static_cast<int64_t>(tok) * static_cast<int64_t>(n_groups);

    float ss = 0.0f;
    for (int d = threadIdx.x; d < hidden; d += blockDim.x) {
        const uint8_t b = w_packed[pk_base + (d >> 1)];
        const uint32_t q = (d & 1) ? ((b >> 4) & 0xFu) : (b & 0xFu);
        const int grp = d >> 8;
        const float sc = __half2float(__ushort_as_half(w_scale[gr_base + grp]));
        const float off = __half2float(__ushort_as_half(w_offset[gr_base + grp]));
        const float v = __bfloat162float(__ushort_as_bfloat16(mg_q4::dequant_q4_bf16(q, sc, off)));
        ss = __fmaf_rn(v, v, ss);
    }
    ss = mg_q4::block_sum_serial(ss, scratch);
    const float inv = mg_q4::rms_scale(ss, hidden, eps);
    for (int d = threadIdx.x; d < hidden; d += blockDim.x) {
        const uint8_t b = w_packed[pk_base + (d >> 1)];
        const uint32_t q = (d & 1) ? ((b >> 4) & 0xFu) : (b & 0xFu);
        const int grp = d >> 8;
        const float sc = __half2float(__ushort_as_half(w_scale[gr_base + grp]));
        const float off = __half2float(__ushort_as_half(w_offset[gr_base + grp]));
        const float v = __bfloat162float(__ushort_as_bfloat16(mg_q4::dequant_q4_bf16(q, sc, off)));
        out[dst_base + d] = mg_q4::rbf(__fmul_rn(v, inv));
    }
}

// Raw fractional_q4 block embedding for DFlash-2 (row 0 = *anchor_dev, rows 1..block-1 = mask_tok).
extern "C" __global__ void __launch_bounds__(256)
tf_mg_q4_block_embed_raw(const uint8_t* __restrict__ w_packed, const uint16_t* __restrict__ w_scale,
                         const uint16_t* __restrict__ w_offset, const uint32_t* __restrict__ anchor_dev,
                         uint16_t* __restrict__ out, int hidden, int vocab, int block, uint32_t mask_tok) {
    const int d = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int r = static_cast<int>(blockIdx.y);
    if (d >= hidden || r >= block) return;
    const uint32_t tok = (r == 0) ? anchor_dev[0] : mask_tok;
    const int64_t dst = static_cast<int64_t>(r) * static_cast<int64_t>(hidden) + d;
    if (tok >= static_cast<uint32_t>(vocab)) {
        out[dst] = 0u;
        return;
    }
    const int n_groups = hidden >> 8;
    const uint8_t b = w_packed[static_cast<int64_t>(tok) * static_cast<int64_t>(hidden >> 1) + (d >> 1)];
    const uint32_t q = (d & 1) ? ((b >> 4) & 0xFu) : (b & 0xFu);
    const int grp = d >> 8;
    const float sc = __half2float(__ushort_as_half(w_scale[static_cast<int64_t>(tok) * n_groups + grp]));
    const float off = __half2float(__ushort_as_half(w_offset[static_cast<int64_t>(tok) * n_groups + grp]));
    out[dst] = mg_q4::dequant_q4_bf16(q, sc, off);
}

// K-major BN=128 (8 warps x 2 n_tiles) MMA GEMM for wide outputs (lm_head: 1520+ GB/s).
extern "C" __global__ void __launch_bounds__(256)
tf_mg_q4_gemm_mma(const uint16_t* __restrict__ x, const uint32_t* __restrict__ w_mma,
                  const uint32_t* __restrict__ w_so, void* __restrict__ out,
                  int M, int N, int K, int out_f32, int splits) {
    __shared__ uint16_t s_x[16][mg_q4::kSmemStride];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int m0 = static_cast<int>(blockIdx.y) * 16;
    const int sp = static_cast<int>(blockIdx.z);
    const int n_tile0 = static_cast<int>(blockIdx.x) * 16 + warp * 2;
    const int n_tile1 = n_tile0 + 1;
    const int n0 = n_tile0 * 8;
    const int n1 = n_tile1 * 8;
    const int n_tiles = (N + 7) >> 3;
    const int n_groups = K >> 8;
    const int grp0 = (sp * n_groups) / splits;
    const int grp1 = ((sp + 1) * n_groups) / splits;
    if (grp0 >= grp1) return;

    const uint64_t pol = mg_q4::ld_nc_evict_pol();
    const uint4* w_v4 = reinterpret_cast<const uint4*>(w_mma);
    float d00 = 0.0f, d01 = 0.0f, d02 = 0.0f, d03 = 0.0f;
    float d10 = 0.0f, d11 = 0.0f, d12 = 0.0f, d13 = 0.0f;

    for (int grp = grp0; grp < grp1; ++grp) {
        mg_q4::load_x_group_256(s_x, x, m0, M, K, grp << 8);
        __syncthreads();
        const int64_t gbase = static_cast<int64_t>(grp) * n_tiles;
        if (n0 < N) {
            const int64_t idx = gbase + n_tile0;
            const uint4 w_lo = mg_q4::ld_nc_evict(w_v4 + idx * 64 + lane, pol);
            const uint4 w_hi = mg_q4::ld_nc_evict(w_v4 + idx * 64 + 32 + lane, pol);
            const uint32_t so = __ldg(w_so + idx * 8 + g);
            mg_q4::eval_uint4_pair(s_x, w_lo, w_hi, so, g, t, d00, d01, d02, d03);
        }
        if (n1 < N) {
            const int64_t idx = gbase + n_tile1;
            const uint4 w_lo = mg_q4::ld_nc_evict(w_v4 + idx * 64 + lane, pol);
            const uint4 w_hi = mg_q4::ld_nc_evict(w_v4 + idx * 64 + 32 + lane, pol);
            const uint32_t so = __ldg(w_so + idx * 8 + g);
            mg_q4::eval_uint4_pair(s_x, w_lo, w_hi, so, g, t, d10, d11, d12, d13);
        }
        __syncthreads();
    }

    void* dst = (splits == 1)
                    ? out
                    : static_cast<void*>(static_cast<float*>(out) + static_cast<int64_t>(sp) * static_cast<int64_t>(M) * N);
    const int dst_f32 = (splits == 1) ? out_f32 : 1;
    if (n0 < N) mg_q4::store_mma_tile(dst, dst_f32, M, N, m0, n0, g, t, d00, d01, d02, d03);
    if (n1 < N) mg_q4::store_mma_tile(dst, dst_f32, M, N, m0, n1, g, t, d10, d11, d12, d13);
}

// K-major BN=64 (8 warps x 1 n_tile, 36 regs) MMA GEMM for Split-K down/o/fc (1420+ GB/s).
extern "C" __global__ void __launch_bounds__(256)
tf_mg_q4_gemm_mma_bn64(const uint16_t* __restrict__ x, const uint32_t* __restrict__ w_mma,
                       const uint32_t* __restrict__ w_so, void* __restrict__ out,
                       int M, int N, int K, int out_f32, int splits) {
    __shared__ uint16_t s_x[16][mg_q4::kSmemStride];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int m0 = static_cast<int>(blockIdx.y) * 16;
    const int sp = static_cast<int>(blockIdx.z);
    const int n_tile = static_cast<int>(blockIdx.x) * 8 + warp;
    const int n0 = n_tile * 8;
    const int n_tiles = (N + 7) >> 3;
    const int n_groups = K >> 8;
    const int grp0 = (sp * n_groups) / splits;
    const int grp1 = ((sp + 1) * n_groups) / splits;
    if (grp0 >= grp1) return;

    const uint64_t pol = mg_q4::ld_nc_evict_pol();
    const uint4* w_v4 = reinterpret_cast<const uint4*>(w_mma);
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

    for (int grp = grp0; grp < grp1; ++grp) {
        mg_q4::load_x_group_256(s_x, x, m0, M, K, grp << 8);
        __syncthreads();
        if (n0 < N) {
            const int64_t idx = static_cast<int64_t>(grp) * n_tiles + n_tile;
            const uint4 w_lo = mg_q4::ld_nc_evict(w_v4 + idx * 64 + lane, pol);
            const uint4 w_hi = mg_q4::ld_nc_evict(w_v4 + idx * 64 + 32 + lane, pol);
            const uint32_t so = __ldg(w_so + idx * 8 + g);
            mg_q4::eval_uint4_pair(s_x, w_lo, w_hi, so, g, t, d0, d1, d2, d3);
        }
        __syncthreads();
    }

    void* dst = (splits == 1)
                    ? out
                    : static_cast<void*>(static_cast<float*>(out) + static_cast<int64_t>(sp) * static_cast<int64_t>(M) * N);
    const int dst_f32 = (splits == 1) ? out_f32 : 1;
    if (n0 < N) mg_q4::store_mma_tile(dst, dst_f32, M, N, m0, n0, g, t, d0, d1, d2, d3);
}

// Deterministic Split-K reduction in fixed ascending split order (0 + 1 + ... + splits-1).
extern "C" __global__ void __launch_bounds__(256)
tf_mg_q4_splitk_reduce(const float* __restrict__ part, void* __restrict__ out,
                       int64_t elems, int splits, int out_f32) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= elems) return;
    float acc = part[i];
    for (int s = 1; s < splits; ++s) acc = __fadd_rn(acc, part[static_cast<int64_t>(s) * elems + i]);
    if (out_f32) {
        static_cast<float*>(out)[i] = acc;
    } else {
        static_cast<uint16_t*>(out)[i] = mg_q4::store_bf16(acc);
    }
}

// K-major fused Q+K+V+Gate (BN=64, 8 warps, optional Split-K -> 544 CTAs @ 1055+ GB/s; ng==0 / nv==0 supported).
extern "C" __global__ void __launch_bounds__(256)
tf_mg_q4_qkvg_mma(const uint16_t* __restrict__ x,
                  const uint32_t* __restrict__ wq, const uint32_t* __restrict__ soq, uint16_t* __restrict__ oq, int nq,
                  const uint32_t* __restrict__ wk, const uint32_t* __restrict__ sok, uint16_t* __restrict__ ok, int nk,
                  const uint32_t* __restrict__ wv, const uint32_t* __restrict__ sov, uint16_t* __restrict__ ov, int nv,
                  const uint32_t* __restrict__ wg, const uint32_t* __restrict__ sog, uint16_t* __restrict__ og, int ng,
                  float* __restrict__ sk_buf, int M, int K, int splits) {
    __shared__ uint16_t s_x[16][mg_q4::kSmemStride];
    const int bq = (nq + 63) >> 6;
    const int bk = (nk + 63) >> 6;
    const int bv = (nv + 63) >> 6;
    const int bx = static_cast<int>(blockIdx.x);
    const int sp = static_cast<int>(blockIdx.z);
    const int n_tot = nq + nk + nv + ng;

    const uint32_t* w_mma = nullptr;
    const uint32_t* w_so = nullptr;
    uint16_t* out = nullptr;
    int N = 0, local_bx = 0, col_off = 0;
    if (bx < bq) {
        w_mma = wq; w_so = soq; out = oq; N = nq; local_bx = bx; col_off = 0;
    } else if (bx < bq + bk) {
        w_mma = wk; w_so = sok; out = ok; N = nk; local_bx = bx - bq; col_off = nq;
    } else if (bx < bq + bk + bv) {
        w_mma = wv; w_so = sov; out = ov; N = nv; local_bx = bx - bq - bk; col_off = nq + nk;
    } else {
        w_mma = wg; w_so = sog; out = og; N = ng; local_bx = bx - bq - bk - bv; col_off = nq + nk + nv;
    }

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int m0 = static_cast<int>(blockIdx.y) * 16;
    const int n_tile = local_bx * 8 + warp;
    const int n0 = n_tile * 8;
    const int n_tiles = (N + 7) >> 3;
    const int n_groups = K >> 8;
    const int grp0 = (sp * n_groups) / splits;
    const int grp1 = ((sp + 1) * n_groups) / splits;
    if (grp0 >= grp1) return;

    const uint64_t pol = mg_q4::ld_nc_evict_pol();
    const uint4* w_v4 = reinterpret_cast<const uint4*>(w_mma);
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

    for (int grp = grp0; grp < grp1; ++grp) {
        mg_q4::load_x_group_256(s_x, x, m0, M, K, grp << 8);
        __syncthreads();
        if (n0 < N) {
            const int64_t idx = static_cast<int64_t>(grp) * n_tiles + n_tile;
            const uint4 w_lo = mg_q4::ld_nc_evict(w_v4 + idx * 64 + lane, pol);
            const uint4 w_hi = mg_q4::ld_nc_evict(w_v4 + idx * 64 + 32 + lane, pol);
            const uint32_t so = __ldg(w_so + idx * 8 + g);
            mg_q4::eval_uint4_pair(s_x, w_lo, w_hi, so, g, t, d0, d1, d2, d3);
        }
        __syncthreads();
    }
    if (n0 < N) {
        if (splits == 1) {
            mg_q4::store_mma_tile(out, 0, M, N, m0, n0, g, t, d0, d1, d2, d3);
        } else {
            float* dst = sk_buf + static_cast<int64_t>(sp) * static_cast<int64_t>(M) * n_tot;
            mg_q4::store_mma_tile(dst, 1, M, n_tot, m0, col_off + n0, g, t, d0, d1, d2, d3);
        }
    }
}

// Vectorized 2D Split-K scatter reduction for fused Q+K+V+Gate (float4 reads + uint2 writes, 0-ULP exact).
extern "C" __global__ void __launch_bounds__(256)
tf_mg_q4_qkvg_splitk_reduce(const float* __restrict__ sk_buf,
                            uint16_t* __restrict__ oq, int nq,
                            uint16_t* __restrict__ ok, int nk,
                            uint16_t* __restrict__ ov, int nv,
                            uint16_t* __restrict__ og, int ng,
                            int M, int splits) {
    const int n_tot = nq + nk + nv + ng;
    const int r = static_cast<int>(blockIdx.y);
    const int c4 = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int n4 = n_tot >> 2;
    if (r >= M || c4 >= n4) return;
    const int64_t stride4 = static_cast<int64_t>(M) * n4;
    const int64_t idx4 = static_cast<int64_t>(r) * n4 + c4;
    const float4* sk4 = reinterpret_cast<const float4*>(sk_buf);
    float4 acc = sk4[idx4];
    for (int s = 1; s < splits; ++s) {
        const float4 v = sk4[static_cast<int64_t>(s) * stride4 + idx4];
        acc.x = __fadd_rn(acc.x, v.x);
        acc.y = __fadd_rn(acc.y, v.y);
        acc.z = __fadd_rn(acc.z, v.z);
        acc.w = __fadd_rn(acc.w, v.w);
    }
    const uint2 pk = make_uint2(
        static_cast<uint32_t>(mg_q4::store_bf16(acc.x)) | (static_cast<uint32_t>(mg_q4::store_bf16(acc.y)) << 16),
        static_cast<uint32_t>(mg_q4::store_bf16(acc.z)) | (static_cast<uint32_t>(mg_q4::store_bf16(acc.w)) << 16));
    const int nq4 = nq >> 2, nk4 = nk >> 2, nv4 = nv >> 2, ng4 = ng >> 2;
    if (c4 < nq4) {
        reinterpret_cast<uint2*>(oq)[static_cast<int64_t>(r) * nq4 + c4] = pk;
    } else if (c4 < nq4 + nk4) {
        reinterpret_cast<uint2*>(ok)[static_cast<int64_t>(r) * nk4 + (c4 - nq4)] = pk;
    } else if (c4 < nq4 + nk4 + nv4) {
        reinterpret_cast<uint2*>(ov)[static_cast<int64_t>(r) * nv4 + (c4 - nq4 - nk4)] = pk;
    } else {
        reinterpret_cast<uint2*>(og)[static_cast<int64_t>(r) * ng4 + (c4 - nq4 - nk4 - nv4)] = pk;
    }
}

// K-major fused MLP gate + up + SwiGLU (BN=32, 4 warps = 640 CTAs, 1594-1616 GB/s on RTX 5090!).
extern "C" __global__ void __launch_bounds__(128)
tf_mg_q4_gate_up_swiglu_mma(const uint16_t* __restrict__ x,
                            const uint32_t* __restrict__ w_gate, const uint32_t* __restrict__ so_gate,
                            const uint32_t* __restrict__ w_up, const uint32_t* __restrict__ so_up,
                            uint16_t* __restrict__ out, int M, int N, int K) {
    __shared__ uint16_t s_x[16][mg_q4::kSmemStride];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int m0 = static_cast<int>(blockIdx.y) * 16;
    const int n_tile = static_cast<int>(blockIdx.x) * 4 + warp;
    const int n0 = n_tile * 8;
    const int n_tiles = (N + 7) >> 3;
    const int n_groups = K >> 8;

    const uint64_t pol = mg_q4::ld_nc_evict_pol();
    const uint4* wg_v4 = reinterpret_cast<const uint4*>(w_gate);
    const uint4* wu_v4 = reinterpret_cast<const uint4*>(w_up);

    float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
    float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;

    for (int grp = 0; grp < n_groups; ++grp) {
        mg_q4::load_x_group_128(s_x, x, m0, M, K, grp << 8);
        __syncthreads();
        if (n0 < N) {
            const int64_t idx = static_cast<int64_t>(grp) * n_tiles + n_tile;
            const uint4 g_lo = mg_q4::ld_nc_evict(wg_v4 + idx * 64 + lane, pol);
            const uint4 g_hi = mg_q4::ld_nc_evict(wg_v4 + idx * 64 + 32 + lane, pol);
            const uint32_t sog = __ldg(so_gate + idx * 8 + g);
            mg_q4::eval_uint4_pair(s_x, g_lo, g_hi, sog, g, t, g0, g1, g2, g3);

            const uint4 u_lo = mg_q4::ld_nc_evict(wu_v4 + idx * 64 + lane, pol);
            const uint4 u_hi = mg_q4::ld_nc_evict(wu_v4 + idx * 64 + 32 + lane, pol);
            const uint32_t sou = __ldg(so_up + idx * 8 + g);
            mg_q4::eval_uint4_pair(s_x, u_lo, u_hi, sou, g, t, u0, u1, u2, u3);
        }
        __syncthreads();
    }
    if (n0 < N) {
        const float y0 = __fmul_rn(mg_q4::tf_silu(mg_q4::rbf(g0)), mg_q4::rbf(u0));
        const float y1 = __fmul_rn(mg_q4::tf_silu(mg_q4::rbf(g1)), mg_q4::rbf(u1));
        const float y2 = __fmul_rn(mg_q4::tf_silu(mg_q4::rbf(g2)), mg_q4::rbf(u2));
        const float y3 = __fmul_rn(mg_q4::tf_silu(mg_q4::rbf(g3)), mg_q4::rbf(u3));
        mg_q4::store_mma_tile(out, 0, M, N, m0, n0, g, t, y0, y1, y2, y3);
    }
}

#include "muse_glimmer/q4_prefill.cuh"
#include "muse_glimmer/q4_prefill_a8.cuh"
