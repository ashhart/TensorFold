// SPDX-License-Identifier: Apache-2.0 | NemoChonk-Flash-422B (Mistral 5) KERNEL_ABI §5.2 EXL3 drop-ins and Q8_row em...
#pragma once

extern "C" {

// KERNEL_ABI.md §5.2 Drop-In Entry Points (zero Zig ABI changes for tf-mistral5-family) Supports mixed per-expert ha...

// Step 1: Rotate latent input x [rows, K] -> FP16 x_rot [rows * topk, K] using w1_suh[top_ids[p]]. Compatible with G...
__global__ void __launch_bounds__(128) tf_ml5_exl3_moe_rot_in(
    const __nv_bfloat16* __restrict__ x, const int32_t* __restrict__ top_ids,
    const half* __restrict__ suh, half* __restrict__ x_rot,
    int32_t rows, int32_t topk, int32_t K) {
    if (threadIdx.x >= 32) return;
    const int p = (int)blockIdx.x;
    const int blk = (int)blockIdx.y;
    const int P = rows * topk;
    if (p >= P || blk * 128 >= K) return;
    const int e = top_ids[p];
    if (e < 0) return;
    const int row = p / topk;
    const int lane = (int)threadIdx.x;
    const int off = blk * 128 + 4 * lane;
    const uint2 x2 = *reinterpret_cast<const uint2*>(x + (size_t)row * K + off);
    const __nv_bfloat16* xv = reinterpret_cast<const __nv_bfloat16*>(&x2);
    float v[4];
    if (suh != nullptr) {
        const uint2 s2 = *reinterpret_cast<const uint2*>(suh + (size_t)e * K + off);
        const half* sv = reinterpret_cast<const half*>(&s2);
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = __bfloat162float(xv[j]) * __half2float(sv[j]);
    } else {
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = __bfloat162float(xv[j]);
    }
    tf_ml5_exl3::fwht128(v, lane);
    half2* o = reinterpret_cast<half2*>(x_rot + (size_t)p * K + off);
    o[0] = __halves2half2(__float2half_rn(v[0] * tf_ml5_exl3::HAD_SCALE), __float2half_rn(v[1] * tf_ml5_exl3::HAD_SCALE));
    o[1] = __halves2half2(__float2half_rn(v[2] * tf_ml5_exl3::HAD_SCALE), __float2half_rn(v[3] * tf_ml5_exl3::HAD_SCALE));
}

// Single-row EXL3 128-column block dot product across 4 warps (each warp handles K/16/4 K-tiles of 16). Uses streami...
}  // extern "C"

namespace tf_ml5_exl3 {

template <int CB, int K2, bool X_IS_SMEM = false>
__device__ __forceinline__ void single_row_block128_k2(
    const uint32_t* __restrict__ T, int NTILES, int kt0, int nkt, int nt0,
    const half* __restrict__ x_row, uint32_t* stage, int lane, float (&acc)[8][2][4]) {
    using S = LdStep<K2, 8>;
    const int g = lane >> 2, t = lane & 3;
    const size_t kstride = (size_t)NTILES * S::TW;
    const uint32_t* tp = T + ((size_t)kt0 * NTILES + nt0) * S::TW;
    const LaneMap<K2> map(lane);

    for (int s = 0; s < nkt; ++s) {
        const uint32_t* src = tp + (size_t)s * kstride;
        __syncwarp();
#pragma unroll
        for (int v = 0; v < S::NV; ++v) {
            const int off = 128 * v + 4 * lane;
            if (off < S::WORDS) *reinterpret_cast<uint4*>(stage + off) = ldg_v4(src + off);
        }
        __syncwarp();
        uint32_t w[8][S::LW];
#pragma unroll
        for (int i = 0; i < 8; ++i)
#pragma unroll
            for (int l = 0; l < S::LW; ++l)
                w[i][l] = (S::TW % 32 == 0 || l * 32 + lane < S::TW) ? stage[i * S::TW + l * 32 + lane] : 0u;
        uint32_t a[4] = {0u, 0u, 0u, 0u};
        if (g == 0) {
            if constexpr (X_IS_SMEM) {
                const int k_local = s * 16;
                a[0] = *reinterpret_cast<const uint32_t*>(x_row + k_local + 2 * t);
                a[2] = *reinterpret_cast<const uint32_t*>(x_row + k_local + 8 + 2 * t);
            } else {
                const int k = (kt0 + s) * 16;
                a[0] = ldg_pair(x_row + k + 2 * t, true);
                a[2] = ldg_pair(x_row + k + 8 + 2 * t, true);
            }
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            uint32_t b0[2], b1[2];
            decode_tile<CB, K2>(w[i], map, lane, b0, b1);
            mma16816(acc[i][0], a, b0);
            mma16816(acc[i][1], a, b1);
        }
    }
    __syncwarp();
}

template <int CB, bool X_IS_SMEM = false>
__device__ __forceinline__ void single_row_block128_cb(
    int k2, const uint32_t* __restrict__ T, int NTILES, int kt0, int nkt, int nt0,
    const half* __restrict__ x_row, uint32_t* stage, int lane, float (&acc)[8][2][4]) {
    if (k2 == 0 || T == nullptr) return;
    switch (k2) {
#define ML5_SR_CASE(K2_) case K2_: single_row_block128_k2<CB, K2_, X_IS_SMEM>(T, NTILES, kt0, nkt, nt0, x_row, stage, lane, acc); break;
        ML5_SR_CASE(2)
        ML5_SR_CASE(3)
        ML5_SR_CASE(4)
        ML5_SR_CASE(5)
        ML5_SR_CASE(6)
        ML5_SR_CASE(7)
        ML5_SR_CASE(8)
        ML5_SR_CASE(9)
        ML5_SR_CASE(10)
        ML5_SR_CASE(11)
        ML5_SR_CASE(12)
#undef ML5_SR_CASE
        default: __trap();
    }
}

template <bool X_IS_SMEM = false>
__device__ __forceinline__ void single_row_block128_dispatch(
    int cb, int k2, const uint32_t* __restrict__ T, int NTILES, int kt0, int nkt, int nt0,
    const half* __restrict__ x_row, uint32_t* stage, int lane, float (&acc)[8][2][4]) {
    if (cb == 2) single_row_block128_cb<2, X_IS_SMEM>(k2, T, NTILES, kt0, nkt, nt0, x_row, stage, lane, acc);
    else if (cb == 1) single_row_block128_cb<1, X_IS_SMEM>(k2, T, NTILES, kt0, nkt, nt0, x_row, stage, lane, acc);
    else single_row_block128_cb<0, X_IS_SMEM>(k2, T, NTILES, kt0, nkt, nt0, x_row, stage, lane, acc);
}

}  // namespace tf_ml5_exl3

extern "C" {

// Step 2 (KERNEL_ABI.md §5.2): Non-gated EXL3 W1 + FWHT128 + svh + Clamped ReLU^2 -> inter [rows*topk, N_inter]. Acc...
__global__ void __launch_bounds__(128, 3) tf_ml5_exl3_moe_w1_relu2(
    const half* __restrict__ x_rot, const uint64_t* __restrict__ w1_trellis_ptrs,
    const int32_t* __restrict__ w1_k2, const half* __restrict__ w1_svh,
    const int32_t* __restrict__ top_ids, __nv_bfloat16* __restrict__ inter,
    int32_t rows, int32_t topk, int32_t N_inter, int32_t K_latent,
    int32_t codebook, float clamp_scale, float inv_clamp_scale) {
    const int nblk = N_inter >> 7;
    int blk = (int)blockIdx.x;
    if ((int)gridDim.x > nblk) {
        if ((blk & 7) != 0) return;
        blk >>= 3;
    }
    if (blk >= nblk) return;
    const int slot = (int)blockIdx.y;
    const int row = (int)blockIdx.z;
    if (row >= rows || slot >= topk) return;
    const int p = row * topk + slot;
    const int e = top_ids[p];
    const int warp = (int)threadIdx.x >> 5, lane = (int)threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3;
    const int n0 = blk * 128 + 4 * lane;

    if (e < 0 || w1_k2[e] == 0 || w1_trellis_ptrs[e] == 0) {
        if (warp == 0) {
            __nv_bfloat162* dst = reinterpret_cast<__nv_bfloat162*>(inter + (size_t)p * N_inter + n0);
            dst[0] = __halves2bfloat162(__float2bfloat16_rn(0.0f), __float2bfloat16_rn(0.0f));
            dst[1] = __halves2bfloat162(__float2bfloat16_rn(0.0f), __float2bfloat16_rn(0.0f));
        }
        return;
    }

    // 4 warps x 384 uint32 words max (8 tiles x 48 words at K2=12) = 6144 bytes smem!
    __shared__ __align__(16) uint32_t stage_sh[4][384];
    __shared__ __align__(16) float red_sh[4][128];

    const uint32_t* T = reinterpret_cast<const uint32_t*>(w1_trellis_ptrs[e]);
    const int k2 = w1_k2[e];
    const int KT = K_latent >> 4, NTILES = N_inter >> 4;
    const int per_warp = KT >> 2;
    const int kt0 = warp * per_warp;
    const half* x_row = x_rot + (size_t)p * K_latent;

    float acc[8][2][4];
#pragma unroll
    for (int i = 0; i < 8; ++i)
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[i][h][c] = 0.0f;

    tf_ml5_exl3::single_row_block128_dispatch(codebook, k2, T, NTILES, kt0, per_warp, blk * 8, x_row, stage_sh[warp], lane, acc);

    if (g == 0) {
#pragma unroll
        for (int i = 0; i < 8; ++i)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int col = i * 16 + h * 8 + 2 * t;
                red_sh[warp][col] = acc[i][h][0];
                red_sh[warp][col + 1] = acc[i][h][1];
            }
    }
    __syncthreads();

    if (warp == 0) {
        float v[4];
#pragma unroll
        for (int j = 0; j < 4; ++j)
            v[j] = red_sh[0][4 * lane + j] + red_sh[1][4 * lane + j] + red_sh[2][4 * lane + j] + red_sh[3][4 * lane + j];
        tf_ml5_exl3::fwht128(v, lane);
        const size_t ecol = (size_t)e * N_inter + n0;
        __nv_bfloat16 out4[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float sv = (w1_svh != nullptr) ? __half2float(w1_svh[ecol + j]) : 1.0f;
            const float xval = v[j] * tf_ml5_exl3::HAD_SCALE * sv;
            out4[j] = __float2bfloat16_rn(tf_ml5_exl3::clamped_relu2(xval, clamp_scale, inv_clamp_scale, 0));
        }
        *reinterpret_cast<uint2*>(inter + (size_t)p * N_inter + n0) = *reinterpret_cast<const uint2*>(out4);
    }
}

// Step 3 (KERNEL_ABI.md §5.2): On-the-fly w2_suh FWHT128 rotation + EXL3 W2 + FWHT128 + svh + top_weights accum -> o...
__global__ void __launch_bounds__(128, 2) tf_ml5_exl3_moe_w2_accum(
    const __nv_bfloat16* __restrict__ inter, half* __restrict__ inter_rot_scratch,
    const uint64_t* __restrict__ w2_trellis_ptrs, const int32_t* __restrict__ w2_k2,
    const half* __restrict__ w2_suh, const half* __restrict__ w2_svh,
    const int32_t* __restrict__ top_ids, const float* __restrict__ top_weights,
    __nv_bfloat16* __restrict__ out, int32_t rows, int32_t topk, int32_t K_latent, int32_t N_inter, int32_t codebook) {
    (void)inter_rot_scratch;
    const int nblk = K_latent >> 7;
    int blk = (int)blockIdx.x;
    if ((int)gridDim.x > nblk) {
        if ((blk & 7) != 0) return;
        blk >>= 3;
    }
    if (blk >= nblk) return;
    const int row = (int)blockIdx.y;
    if (row >= rows) return;

    const int warp = (int)threadIdx.x >> 5, lane = (int)threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3;
    const int n0 = blk * 128 + 4 * lane;

    __shared__ __align__(16) uint32_t stage_sh[4][384];
    __shared__ __align__(16) half xrot_sh[4][128];
    __shared__ __align__(16) float red_sh[4][128];
    __shared__ __align__(16) float out_sh[128];

    const int KBLKS = N_inter >> 7;  // Flash: 7168 / 128 = 56 (14 per warp)
    const int NTILES = K_latent >> 4;
    out_sh[threadIdx.x] = 0.0f;
    __syncthreads();

    for (int slot = 0; slot < topk; ++slot) {
        const int p = row * topk + slot;
        const int e = top_ids[p];
        if (e < 0) continue;
        const int k2 = w2_k2[e];
        const uint32_t* T = reinterpret_cast<const uint32_t*>(w2_trellis_ptrs[e]);
        if (k2 == 0 || T == nullptr) continue;

        float acc[8][2][4];
#pragma unroll
        for (int i = 0; i < 8; ++i)
#pragma unroll
            for (int h = 0; h < 2; ++h)
#pragma unroll
                for (int c = 0; c < 4; ++c) acc[i][h][c] = 0.0f;

        // Each warp rotates and accumulates its strided 128-wide K blocks on-the-fly in xrot_sh[warp]!
        for (int kb = warp; kb < KBLKS; kb += 4) {
            const int koff = kb * 128 + 4 * lane;
            const uint2 x2 = *reinterpret_cast<const uint2*>(inter + (size_t)p * N_inter + koff);
            const __nv_bfloat16* xv = reinterpret_cast<const __nv_bfloat16*>(&x2);
            float rv[4];
            if (w2_suh != nullptr) {
                const uint2 s2 = *reinterpret_cast<const uint2*>(w2_suh + (size_t)e * N_inter + koff);
                const half* sv = reinterpret_cast<const half*>(&s2);
#pragma unroll
                for (int j = 0; j < 4; ++j) rv[j] = __bfloat162float(xv[j]) * __half2float(sv[j]);
            } else {
#pragma unroll
                for (int j = 0; j < 4; ++j) rv[j] = __bfloat162float(xv[j]);
            }
            tf_ml5_exl3::fwht128(rv, lane);
            half2* xo = reinterpret_cast<half2*>(xrot_sh[warp] + 4 * lane);
            xo[0] = __halves2half2(__float2half_rn(rv[0] * tf_ml5_exl3::HAD_SCALE), __float2half_rn(rv[1] * tf_ml5_exl3::HAD_SCALE));
            xo[1] = __halves2half2(__float2half_rn(rv[2] * tf_ml5_exl3::HAD_SCALE), __float2half_rn(rv[3] * tf_ml5_exl3::HAD_SCALE));
            __syncwarp();
            // 8 K-tiles of 16 inside this 128-wide K block; xrot_sh[warp] lives in shared memory starting at local k...
            tf_ml5_exl3::single_row_block128_dispatch<true>(
                codebook, k2, T, NTILES, kb * 8, 8, blk * 8, xrot_sh[warp], stage_sh[warp], lane, acc);
        }

        if (g == 0) {
#pragma unroll
            for (int i = 0; i < 8; ++i)
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int col = i * 16 + h * 8 + 2 * t;
                    red_sh[warp][col] = acc[i][h][0];
                    red_sh[warp][col + 1] = acc[i][h][1];
                }
        }
        __syncthreads();

        if (warp == 0) {
            float v[4];
#pragma unroll
            for (int j = 0; j < 4; ++j)
                v[j] = red_sh[0][4 * lane + j] + red_sh[1][4 * lane + j] + red_sh[2][4 * lane + j] + red_sh[3][4 * lane + j];
            tf_ml5_exl3::fwht128(v, lane);
            const size_t ecol = (size_t)e * K_latent + n0;
            const float wt = top_weights[p];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float sv = (w2_svh != nullptr) ? __half2float(w2_svh[ecol + j]) : 1.0f;
                const float yj = v[j] * tf_ml5_exl3::HAD_SCALE * sv;
                out_sh[4 * lane + j] = fmaf(wt, yj, out_sh[4 * lane + j]);
            }
        }
        __syncthreads();
    }

    if (warp == 0) {
        __nv_bfloat162* dst = reinterpret_cast<__nv_bfloat162*>(out + (size_t)row * K_latent + n0);
        dst[0] = __halves2bfloat162(__float2bfloat16_rn(out_sh[4 * lane + 0]), __float2bfloat16_rn(out_sh[4 * lane + 1]));
        dst[1] = __halves2bfloat162(__float2bfloat16_rn(out_sh[4 * lane + 2]), __float2bfloat16_rn(out_sh[4 * lane + 3]));
    }
}

// PACK_CONTRACT.md §3.3 Q8_row Embedding Lookup (saves 1.37 GiB VRAM vs BF16)
__global__ void __launch_bounds__(256) tf_ml5_embed_init_q8_indirect(
    const int8_t* __restrict__ qweight, const half* __restrict__ row_scales,
    const __nv_bfloat16* __restrict__ vision_override, float* __restrict__ streams,
    const int32_t* __restrict__ d_meta, int32_t num_res, int32_t dim) {
    const int c = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (c >= dim) return;
    const bool use_vis = ((d_meta[3] & 1) != 0) && (vision_override != nullptr);
    float v;
    if (use_vis) {
        v = __bfloat162float(vision_override[c]);
    } else {
        const int64_t tid = d_meta[0];
        const float sc = __half2float(row_scales[tid]);
        v = __bfloat162float(__float2bfloat16_rn((float)qweight[tid * dim + c] * sc));
    }
    for (int r = 0; r < num_res; ++r) streams[(int64_t)r * dim + c] = v;
}

__global__ void __launch_bounds__(256) tf_ml5_embed_init_q8_rows(
    const int8_t* __restrict__ qweight, const half* __restrict__ row_scales,
    const int32_t* __restrict__ token_ids, const __nv_bfloat16* __restrict__ vision_embeds,
    const int32_t* __restrict__ vision_row_map, float* __restrict__ streams,
    int32_t rows, int32_t num_res, int32_t dim) {
    const int row = (int)blockIdx.x;
    const int c = (int)(blockIdx.y * blockDim.x + threadIdx.x);
    if (row >= rows || c >= dim) return;
    const int32_t vis_idx = (vision_row_map != nullptr) ? vision_row_map[row] : -1;
    float v;
    if (vis_idx >= 0 && vision_embeds != nullptr) {
        v = __bfloat162float(vision_embeds[(int64_t)vis_idx * dim + c]);
    } else {
        const int64_t tid = token_ids[row];
        const float sc = __half2float(row_scales[tid]);
        v = __bfloat162float(__float2bfloat16_rn((float)qweight[tid * dim + c] * sc));
    }
    float* base = streams + (int64_t)row * num_res * dim + c;
    for (int r = 0; r < num_res; ++r) base[(int64_t)r * dim] = v;
}

}  // extern "C"
