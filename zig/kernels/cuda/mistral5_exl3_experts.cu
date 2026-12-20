// SPDX-License-Identifier: Apache-2.0 | NemoChonk-Flash-422B (Mistral 5) non-gated 2-matrix latent-1536 EXL3 decode...

#include "mistral5_exl3_common.cuh"

#include "mistral5_exl3_decode.cuh"

extern "C" {

// Single-block device grouping supporting E up to 512 inclusive (4096 capacity across 1024 threads).
__global__ void __launch_bounds__(1024) tf_ml5_exl3_group(const tf_ml5_exl3::GroupArgs a) {
    extern __shared__ int sh_pick[];
    __shared__ int warp_tot[32];
    const int n = a.rows * a.slots;
    for (int i = threadIdx.x; i < n; i += 1024) sh_pick[i] = a.pick[i];
    __syncthreads();
    const int e = threadIdx.x;
    int c = 0;
    if (e < a.experts) {
        for (int i = 0; i < n; ++i) c += (sh_pick[i] == e);
    }
    const int used = c > 0 ? 1 : 0;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int inc = used;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int v = __shfl_up_sync(0xffffffffu, inc, o);
        if (lane >= o) inc += v;
    }
    if (lane == 31) warp_tot[warp] = inc;
    __syncthreads();
    if (warp == 0) {
        const int v = warp_tot[lane];
        int s = v;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int x = __shfl_up_sync(0xffffffffu, s, o);
            if (lane >= o) s += x;
        }
        warp_tot[lane] = s - v;
        if (lane == 31) a.ucount[0] = s;
    }
    __syncthreads();
    if (used) {
        const int place = warp_tot[warp] + inc - 1;
        a.uids[place] = e;
        int j = 0;
        for (int i = 0; i < n && j < a.maxm; ++i) {
            if (sh_pick[i] == e) a.members[(size_t)place * a.maxm + j++] = (i / a.slots) * 32 + (i % a.slots);
        }
        for (; j < a.maxm; ++j) a.members[(size_t)place * a.maxm + j] = -1;
    }
}

// Single-matrix vectorized input Hadamard rotation for non-gated w1: Grid: (P, ceil(K / 1024)), Block: 256 (8 warps...
__global__ void __launch_bounds__(256) tf_ml5_exl3_rot_in(const tf_ml5_exl3::RotInArgs a) {
    qmm_frag::grid_wait();
    const int p = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int blk = blockIdx.y * 8 + warp;
    if (blk * 128 >= a.k) return;
    const int e = a.pick[p];
    if (e < 0 || e >= a.experts) return;
    const int row = p / a.slots;
    const int off = blk * 128 + 4 * lane;
    const uint2 x2 = *reinterpret_cast<const uint2*>(
        reinterpret_cast<const uint16_t*>(a.x) + (size_t)row * a.x_stride + off);
    const uint2 s2 = *reinterpret_cast<const uint2*>(a.suh + (size_t)e * a.k + off);
    const half* sh = reinterpret_cast<const half*>(&s2);
    float v[4];
    if (a.x_dtype == 1) {
        const __nv_bfloat16* xv = reinterpret_cast<const __nv_bfloat16*>(&x2);
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = __bfloat162float(xv[j]) * __half2float(sh[j]);
    } else {
        const half* xv = reinterpret_cast<const half*>(&x2);
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = __half2float(xv[j]) * __half2float(sh[j]);
    }
    tf_ml5_exl3::fwht128(v, lane);
    half2* o = reinterpret_cast<half2*>(a.out + (size_t)p * a.k + off);
    o[0] = __halves2half2(__float2half_rn(v[0] * tf_ml5_exl3::HAD_SCALE), __float2half_rn(v[1] * tf_ml5_exl3::HAD_SCALE));
    o[1] = __halves2half2(__float2half_rn(v[2] * tf_ml5_exl3::HAD_SCALE), __float2half_rn(v[3] * tf_ml5_exl3::HAD_SCALE));
    qmm_frag::grid_launch();
}

// Primary ultra-low-bit decode kernels (mul1 codebook, K2 in 2..8 = 1.0..4.0 half-bit trellis, plus 2..12): - Fused...
__global__ void __launch_bounds__(128, 3) tf_ml5_exl3_w1_fused_mul1_k2_8(
    const tf_ml5_exl3::DecodeArgs a, const tf_ml5_exl3::DecodeEpiArgs epi) {
    qmm_frag::grid_wait();
    tf_ml5_exl3::decode_body<2, 8, 2, 2, 8, 1>(a, epi);
    qmm_frag::grid_launch();
}

__global__ void __launch_bounds__(128, 3) tf_ml5_exl3_w2_fused_mul1_k2_8(
    const tf_ml5_exl3::DecodeArgs a, const tf_ml5_exl3::DecodeEpiArgs epi) {
    qmm_frag::grid_wait();
    tf_ml5_exl3::decode_body<2, 8, 2, 2, 8, 2>(a, epi);
    qmm_frag::grid_launch();
}

__global__ void __launch_bounds__(128, 3) tf_ml5_exl3_gemv_mul1_k2_8(const tf_ml5_exl3::DecodeArgs a) {
    qmm_frag::grid_wait();
    tf_ml5_exl3::DecodeEpiArgs unused{};
    tf_ml5_exl3::decode_body<2, 8, 2, 2, 8, 0>(a, unused);
    qmm_frag::grid_launch();
}

__global__ void __launch_bounds__(128, 3) tf_ml5_exl3_w1_fused_mul1_k2_12(
    const tf_ml5_exl3::DecodeArgs a, const tf_ml5_exl3::DecodeEpiArgs epi) {
    qmm_frag::grid_wait();
    tf_ml5_exl3::decode_body<2, 8, 1, 2, 12, 1>(a, epi);
    qmm_frag::grid_launch();
}

__global__ void __launch_bounds__(128, 3) tf_ml5_exl3_w2_fused_mul1_k2_12(
    const tf_ml5_exl3::DecodeArgs a, const tf_ml5_exl3::DecodeEpiArgs epi) {
    qmm_frag::grid_wait();
    tf_ml5_exl3::decode_body<2, 8, 1, 2, 12, 2>(a, epi);
    qmm_frag::grid_launch();
}

__global__ void __launch_bounds__(128, 3) tf_ml5_exl3_gemv_mul1_k2_12(const tf_ml5_exl3::DecodeArgs a) {
    qmm_frag::grid_wait();
    tf_ml5_exl3::DecodeEpiArgs unused{};
    tf_ml5_exl3::decode_body<2, 8, 1, 2, 12, 0>(a, unused);
    qmm_frag::grid_launch();
}

// Alternate codebooks (CB=0 3inst, CB=1 mcg) for K2 in 2..8 (in case Cody-1 selects mcg/3inst).
__global__ void __launch_bounds__(128, 3) tf_ml5_exl3_gemv_cb0_k2_8(const tf_ml5_exl3::DecodeArgs a) {
    qmm_frag::grid_wait();
    tf_ml5_exl3::DecodeEpiArgs unused{};
    tf_ml5_exl3::decode_body<0, 8, 2, 2, 8, 0>(a, unused);
    qmm_frag::grid_launch();
}

__global__ void __launch_bounds__(128, 3) tf_ml5_exl3_gemv_cb1_k2_8(const tf_ml5_exl3::DecodeArgs a) {
    qmm_frag::grid_wait();
    tf_ml5_exl3::DecodeEpiArgs unused{};
    tf_ml5_exl3::decode_body<1, 8, 2, 2, 8, 0>(a, unused);
    qmm_frag::grid_launch();
}

// Standalone non-gated w1 epilogue for split-K (SK >= 1): Grid (P, N/128), Block 32.
__global__ void __launch_bounds__(32) tf_ml5_exl3_w1_epilogue(
    const float* __restrict__ Z, const int* __restrict__ pick, const half* __restrict__ svh_w1,
    const half* __restrict__ suh_w2, half* __restrict__ xd_out, int P, int N, int SK, int E,
    float clamp_scale, float inv_clamp_scale, int act_mode) {
    qmm_frag::grid_wait();
    const int p = blockIdx.x, blk = blockIdx.y;
    const int e = pick[p];
    if (e < 0 || e >= E) return;
    const int lane = threadIdx.x;
    const int n0 = blk * 128 + 4 * lane;
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float s = 0.0f;
        for (int q = 0; q < SK; ++q) s += Z[((size_t)q * P + p) * N + n0 + j];
        v[j] = s;
    }
    tf_ml5_exl3::fwht128(v, lane);
    const size_t ecol = (size_t)e * N + n0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float xval = v[j] * tf_ml5_exl3::HAD_SCALE * __half2float(svh_w1[ecol + j]);
        const float act = tf_ml5_exl3::clamped_relu2(xval, clamp_scale, inv_clamp_scale, act_mode);
        v[j] = act * __half2float(suh_w2[ecol + j]);
    }
    tf_ml5_exl3::fwht128(v, lane);
    half2* o = reinterpret_cast<half2*>(xd_out + (size_t)p * N + n0);
    o[0] = __halves2half2(__float2half_rn(v[0] * tf_ml5_exl3::HAD_SCALE), __float2half_rn(v[1] * tf_ml5_exl3::HAD_SCALE));
    o[1] = __halves2half2(__float2half_rn(v[2] * tf_ml5_exl3::HAD_SCALE), __float2half_rn(v[3] * tf_ml5_exl3::HAD_SCALE));
    qmm_frag::grid_launch();
}

// Standalone w2 epilogue + weighted combine for split-K (SK >= 1): Grid (rows, D/128), Block (slots * 32) (for Flash...
__global__ void __launch_bounds__(320) tf_ml5_exl3_w2_combine(
    const float* __restrict__ Z, const int* __restrict__ pick, const half* __restrict__ svh_w2,
    const float* __restrict__ wts, void* __restrict__ out, int P, int D, int SK, int E, int slots, int out_dtype) {
    qmm_frag::grid_wait();
    __shared__ float4 part[16][32];  // supports slots <= 16 (Flash-422B: slots = 10)
    const int r = blockIdx.x, blk = blockIdx.y;
    const int k = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (k >= slots) return;
    const int n0 = blk * 128 + 4 * lane;
    const int p = r * slots + k;
    const int e = pick[p];
    float4 o = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (e >= 0 && e < E) {
        float v[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float s = 0.0f;
            for (int q = 0; q < SK; ++q) s += Z[((size_t)q * P + p) * D + n0 + j];
            v[j] = s;
        }
        tf_ml5_exl3::fwht128(v, lane);
        const size_t ecol = (size_t)e * D + n0;
        o.x = v[0] * tf_ml5_exl3::HAD_SCALE * __half2float(svh_w2[ecol + 0]);
        o.y = v[1] * tf_ml5_exl3::HAD_SCALE * __half2float(svh_w2[ecol + 1]);
        o.z = v[2] * tf_ml5_exl3::HAD_SCALE * __half2float(svh_w2[ecol + 2]);
        o.w = v[3] * tf_ml5_exl3::HAD_SCALE * __half2float(svh_w2[ecol + 3]);
    }
    part[k][lane] = o;
    __syncthreads();
    if (k == 0) {
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (int q = 0; q < slots; ++q) {
            const float w = wts[r * slots + q];
            const float4 pq = part[q][lane];
            a0 = fmaf(w, pq.x, a0);
            a1 = fmaf(w, pq.y, a1);
            a2 = fmaf(w, pq.z, a2);
            a3 = fmaf(w, pq.w, a3);
        }
        if (out_dtype == 1) {
            __nv_bfloat162* dst = reinterpret_cast<__nv_bfloat162*>(reinterpret_cast<__nv_bfloat16*>(out) + (size_t)r * D + n0);
            dst[0] = __halves2bfloat162(__float2bfloat16_rn(a0), __float2bfloat16_rn(a1));
            dst[1] = __halves2bfloat162(__float2bfloat16_rn(a2), __float2bfloat16_rn(a3));
        } else {
            *reinterpret_cast<float4*>(reinterpret_cast<float*>(out) + (size_t)r * D + n0) = make_float4(a0, a1, a2, a3);
        }
    }
    qmm_frag::grid_launch();
}

// Standalone weighted combine for prefill y[P, D] -> out[rows, D] (FP32 or BF16).
__global__ void __launch_bounds__(256) tf_ml5_exl3_combine_rows(const tf_ml5_exl3::CombineArgs a) {
    const int r = blockIdx.x;
    const int d = (blockIdx.y * blockDim.x + threadIdx.x) * 4;
    if (r >= a.rows || d >= a.d) return;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int k = 0; k < a.slots; ++k) {
        const float w = a.wts[r * a.slots + k];
        const float4 v = *reinterpret_cast<const float4*>(a.y + ((size_t)r * a.slots + k) * a.d + d);
        a0 = fmaf(w, v.x, a0);
        a1 = fmaf(w, v.y, a1);
        a2 = fmaf(w, v.z, a2);
        a3 = fmaf(w, v.w, a3);
    }
    if (a.out_dtype == 1) {
        __nv_bfloat162* dst = reinterpret_cast<__nv_bfloat162*>(reinterpret_cast<__nv_bfloat16*>(a.out) + (size_t)r * a.d + d);
        dst[0] = __halves2bfloat162(__float2bfloat16_rn(a0), __float2bfloat16_rn(a1));
        dst[1] = __halves2bfloat162(__float2bfloat16_rn(a2), __float2bfloat16_rn(a3));
    } else {
        *reinterpret_cast<float4*>(reinterpret_cast<float*>(a.out) + (size_t)r * a.d + d) = make_float4(a0, a1, a2, a3);
    }
}

}  // extern "C"

#include "mistral5_exl3_abi.cuh"
