// Qwen3-VL text decoder CUDA kernels: QK-norm + 3D mRoPE [24, 20, 20] and DeepStack residual injection.
#include <cuda_bf16.h>
#include <math.h>
#include <stdint.h>

#include "common/reduce.cuh"

namespace {

constexpr int HD = 128;
constexpr int HALF = HD / 2;
constexpr int PAGE = 512;

__device__ __forceinline__ float bf(__nv_bfloat16 v) { return __bfloat162float(v); }
__device__ __forceinline__ float bfr(float v) { return __bfloat162float(__float2bfloat16_rn(v)); }

// Interleaved 3D mRoPE section [24, 20, 20] over 64 frequency pairs: h at j%3==1 (j<60), w at j%3==2 (j<60), else t.
__device__ __forceinline__ int mrope_axis(int j) {
    if (j % 3 == 1 && j < 60) return 1;
    if (j % 3 == 2 && j < 60) return 2;
    return 0;
}

__device__ __forceinline__ int64_t kv_page_off(const int* pt, int64_t ps, int64_t pos, int kvd) {
    return static_cast<int64_t>(pt[pos / PAGE]) * ps + (pos % PAGE) * kvd;
}

}  // namespace

// QK-norm + 3D mRoPE [24,20,20] on qkv -> Q [rows, H, 128], KV (or paged kc/vc when kc != nullptr).
extern "C" __global__ void __launch_bounds__(64) tf_q3vl_qk_mrope(
    const __nv_bfloat16* __restrict__ qkv, const __nv_bfloat16* __restrict__ q_norm,
    const __nv_bfloat16* __restrict__ k_norm, const float* __restrict__ inv, const int* __restrict__ pos1,
    const int* __restrict__ pos3, int pos_stride, int pos_off, __nv_bfloat16* __restrict__ q,
    __nv_bfloat16* __restrict__ kv, __nv_bfloat16* __restrict__ kc, __nv_bfloat16* __restrict__ vc,
    const int* __restrict__ pt, long long ps, const int* __restrict__ meta, int H, int HK, float eps) {
    __shared__ float warp_ss[2];
    const int r = static_cast<int>(blockIdx.x);
    const int h = static_cast<int>(blockIdx.y);
    const int j = static_cast<int>(threadIdx.x);
    const int64_t in_off = (static_cast<int64_t>(r) * (H + 2 * HK) + h) * HD;
    const float a0 = bf(qkv[in_off + j]);
    const float a1 = bf(qkv[in_off + j + HALF]);

    const int64_t q_off = (static_cast<int64_t>(r) * H + h) * HD;
    const int kvd = HK * HD;
    __nv_bfloat16* out;
    if (h < H) {
        out = q + q_off;
    } else if (kc != nullptr) {
        const int64_t pg = kv_page_off(pt, ps, static_cast<int64_t>(meta[0]) + r, kvd);
        const int hk = (h < H + HK) ? (h - H) : (h - H - HK);
        out = ((h < H + HK) ? kc : vc) + pg + static_cast<int64_t>(hk) * HD;
    } else {
        out = kv + (static_cast<int64_t>(r) * 2 * HK + h - H) * HD;
    }

    if (h >= H + HK) {
        out[j] = __float2bfloat16_rn(a0);
        out[j + HALF] = __float2bfloat16_rn(a1);
        return;
    }

    const float ss = tf_common::warp_sum(__fadd_rn(__fmul_rn(a0, a0), __fmul_rn(a1, a1)));
    if ((j & 31) == 0) warp_ss[j >> 5] = ss;
    __syncthreads();
    const float inv_rms = rsqrtf(__fadd_rn(__fdiv_rn(__fadd_rn(warp_ss[0], warp_ss[1]), static_cast<float>(HD)), eps));

    const __nv_bfloat16* nw = (h < H) ? q_norm : k_norm;
    const float q0 = bfr(__fmul_rn(bf(nw[j]), bfr(__fmul_rn(a0, inv_rms))));
    const float q1 = bfr(__fmul_rn(bf(nw[j + HALF]), bfr(__fmul_rn(a1, inv_rms))));

    const int ax = mrope_axis(j);
    const int p = (pos3 != nullptr) ? pos3[static_cast<int64_t>(ax) * pos_stride + pos_off + r] : pos1[r];
    const float angle = __fmul_rn(static_cast<float>(p), inv[j]);
    const float cs = bfr(cosf(angle));
    const float sn = bfr(sinf(angle));
    out[j] = __float2bfloat16_rn(__fadd_rn(bfr(__fmul_rn(q0, cs)), bfr(__fmul_rn(-q1, sn))));
    out[j + HALF] = __float2bfloat16_rn(__fadd_rn(bfr(__fmul_rn(q1, cs)), bfr(__fmul_rn(q0, sn))));
}

// Post-layer residual + DeepStack injection: h = bf16(h + r) (+ deep[from] when src[at+row] >= 0).
extern "C" __global__ void __launch_bounds__(256) tf_q3vl_deepstack_add(
    __nv_bfloat16* __restrict__ h, const __nv_bfloat16* __restrict__ r, const __nv_bfloat16* __restrict__ deep,
    const int* __restrict__ src, int at, int n, int D) {
    const int row = static_cast<int>(blockIdx.x);
    const int col = static_cast<int>(blockIdx.y) * blockDim.x + static_cast<int>(threadIdx.x);
    if (col >= D) return;
    const int64_t idx = static_cast<int64_t>(row) * D + col;
    float v = bfr(__fadd_rn(bf(h[idx]), bf(r[idx])));
    if (deep != nullptr && src != nullptr) {
        const int logical = at + row;
        if (logical < n) {
            const int from = src[logical];
            if (from >= 0) v = bfr(__fadd_rn(v, bf(deep[static_cast<int64_t>(from) * D + col])));
        }
    }
    h[idx] = __float2bfloat16_rn(v);
}
