// SM120 skinny BF16 LDG.E.NA.128 warp-GEMV (M<=16, N<=1024) and fused shared-expert SwiGLU.

#include <cooperative_groups.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

#include "common/cp_async.cuh"
#include "common/glue_math.cuh"
#include "common/qmm_frag.cuh"
#include "flashnext_pdl.cuh"

namespace tf_qmmf_skinny {

constexpr int GS = 64;
constexpr int TILE_BYTES = 64 * GS * 2;  // 8192 B per (n64, k64) packed BF16 tile
constexpr int JJ_BYTES = 8 * GS * 2;     // 1024 B per (n8, k64) packed BF16 sub-tile
constexpr int THREADS = 128;

__device__ __forceinline__ float bflo(uint32_t p) { return __uint_as_float(p << 16); }
__device__ __forceinline__ float bfhi(uint32_t p) { return __uint_as_float(p & 0xFFFF0000u); }

__device__ __forceinline__ uint4 ld_stream_v4(const uint4* p) {
    uint4 r;
#if __CUDA_ARCH__ >= 900
    uint64_t pol;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(pol));
    asm("ld.global.nc.L1::evict_first.L2::cache_hint.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4], %5;\n"
        : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p), "l"(pol));
#else
    r = __ldg(p);
#endif
    return r;
}

template <int BM>
struct SmemLayout {
    // Double-buffered x (BM * 512 B, max 8192 B at BM=16), reused for intra-CTA and DSMEM reductions.
    static constexpr int STAGE_BYTES = 2 * BM * 128;
    static constexpr int TOTAL_BYTES = 2 * STAGE_BYTES;
};

template <int BM>
__device__ __forceinline__ void load_x_stage(
        unsigned char* stage_ptr, const __nv_bfloat16* __restrict__ x,
        int M, int ldx, int g_base, int g0, int g1) {
    const int tid = static_cast<int>(threadIdx.x);
    constexpr int CHUNKS_PER_SLOT = BM * 8;
    constexpr int TOTAL_CHUNKS = 2 * CHUNKS_PER_SLOT;
#pragma unroll
    for (int c = tid; c < TOTAL_CHUNKS; c += THREADS) {
        const int slot = c / CHUNKS_PER_SLOT;
        const int in_slot = c % CHUNKS_PER_SLOT;
        const int r = in_slot >> 3;
        const int ch = in_slot & 7;
        const int g = g_base + slot;
        const bool ok = (r < M) && (g < g1);
        const int safe_r = r < M ? r : (M - 1);
        const int safe_g = g < g1 ? g : g0;
        const __nv_bfloat16* src = x + static_cast<size_t>(safe_r) * ldx + static_cast<size_t>(safe_g) * GS + ch * 8;
        tf_common::cp16z(stage_ptr + (slot * BM + r) * 128 + ch * 16, src, ok);
    }
}

template <int BM, bool F32, bool CLUSTER>
__device__ __forceinline__ void skinny_gemv_body(
        const __nv_bfloat16* __restrict__ x, const unsigned char* __restrict__ w,
        float scale, void* __restrict__ out, float* __restrict__ part,
        int M, int N, int K, int SK, int ldx) {
    flashnext_pdl::enter();

    __shared__ __align__(128) unsigned char smem_buf[SmemLayout<BM>::TOTAL_BYTES];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g_slot = warp >> 1;          // 0 (warps 0..1) or 1 (warps 2..3)
    const int idx = tid & 63;              // 0..63 within the k64 group
    const int kt = idx >> 4;               // 0..3 (k16 step)
    const int q = idx & 15;                // 0..15 (uint4 within kt)
    const int q_odd = q & 1;
    const int k_base = kt * 16 + q_odd * 4;

    const int tile_n = static_cast<int>(blockIdx.x);
    const int n0 = tile_n * 8;
    const int n64 = n0 >> 6;
    const int jj = (n0 >> 3) & 7;
    const int KG = K / GS;
    const int slice = static_cast<int>(blockIdx.z);
    const int g0 = (slice * KG) / SK;
    const int g1 = ((slice + 1) * KG) / SK;
    const int num_pairs = (g1 - g0 + 1) / 2;

    const unsigned char* w_base = w + static_cast<size_t>(n64) * KG * TILE_BYTES + static_cast<size_t>(jj) * JJ_BYTES;

    float acc[BM];
#pragma unroll
    for (int m = 0; m < BM; ++m) acc[m] = 0.0f;

    if (num_pairs > 0) {
        load_x_stage<BM>(smem_buf, x, M, ldx, g0, g0, g1);
        tf_common::cp_commit();
    }

    for (int it = 0; it < num_pairs; ++it) {
        const int next = it + 1;
        if (next < num_pairs) {
            load_x_stage<BM>(smem_buf + (next & 1) * SmemLayout<BM>::STAGE_BYTES, x, M, ldx, g0 + next * 2, g0, g1);
            tf_common::cp_commit();
            tf_common::cp_wait<1>();
        } else {
            tf_common::cp_wait<0>();
        }
        __syncthreads();

        const int g = g0 + it * 2 + g_slot;
        if (g < g1) {
            const uint4* wp = reinterpret_cast<const uint4*>(w_base + static_cast<size_t>(g) * TILE_BYTES);
            const uint4 wv = ld_stream_v4(wp + idx);
            const float wx0 = bflo(wv.x), wx1 = bfhi(wv.x);
            const float wz0 = bflo(wv.z), wz1 = bfhi(wv.z);
            const float wy0 = bflo(wv.y), wy1 = bfhi(wv.y);
            const float ww0 = bflo(wv.w), ww1 = bfhi(wv.w);

            const unsigned char* stage_x = smem_buf + (it & 1) * SmemLayout<BM>::STAGE_BYTES + g_slot * BM * 128;
#pragma unroll
            for (int m = 0; m < BM; ++m) {
                const uint2* xr = reinterpret_cast<const uint2*>(stage_x + m * 128);
                const uint2 x0 = xr[k_base >> 2];
                const uint2 x1 = xr[(k_base + 8) >> 2];
                float a = acc[m];
                a = __fmaf_rn(bflo(x0.x), wx0, a);
                a = __fmaf_rn(bfhi(x0.x), wx1, a);
                a = __fmaf_rn(bflo(x0.y), wz0, a);
                a = __fmaf_rn(bfhi(x0.y), wz1, a);
                a = __fmaf_rn(bflo(x1.x), wy0, a);
                a = __fmaf_rn(bfhi(x1.x), wy1, a);
                a = __fmaf_rn(bflo(x1.y), ww0, a);
                a = __fmaf_rn(bfhi(x1.y), ww1, a);
                acc[m] = a;
            }
        }
        if (next < num_pairs) __syncthreads();
    }

    // Intra-warp reduction across the 4 k-lanes per output column (lane bits 0 and 4).
#pragma unroll
    for (int m = 0; m < BM; ++m) {
        float v = acc[m];
        v = __fadd_rn(v, __shfl_xor_sync(0xFFFFFFFFu, v, 1));
        v = __fadd_rn(v, __shfl_xor_sync(0xFFFFFFFFu, v, 16));
        acc[m] = v;
    }

    __syncthreads();
    float* red = reinterpret_cast<float*>(smem_buf);  // [4 warps][8 cols][BM]
    if ((lane & 17) == 0) {
        const int col = lane >> 1;
#pragma unroll
        for (int m = 0; m < BM; ++m) {
            red[(warp * 8 + col) * BM + m] = acc[m];
        }
    }
    __syncthreads();

    float sum = 0.0f;
    if (tid < BM * 8) {
        const int m = tid >> 3;
        const int col = tid & 7;
        const float s01 = __fadd_rn(red[(0 * 8 + col) * BM + m], red[(1 * 8 + col) * BM + m]);
        const float s23 = __fadd_rn(red[(2 * 8 + col) * BM + m], red[(3 * 8 + col) * BM + m]);
        sum = __fadd_rn(s01, s23);
    }

    if constexpr (CLUSTER) {
#if __CUDA_ARCH__ >= 900
        auto cluster = cooperative_groups::this_cluster();
        __syncthreads();
        float* mine = reinterpret_cast<float*>(smem_buf);
        if (slice != 0 && tid < BM * 8) {
            mine[tid] = sum;
        }
        cluster.sync();
        if (slice == 0 && tid < BM * 8) {
            for (int peer = 1; peer < SK; ++peer) {
                const float* theirs = cluster.map_shared_rank(mine, peer);
                sum = __fadd_rn(sum, theirs[tid]);
            }
        }
        cluster.sync();
        if (slice != 0) return;
#else
        __trap();
#endif
    }

    if (tid >= BM * 8) return;
    const int m = tid >> 3;
    const int col = tid & 7;
    const int out_col = n0 + col;
    if (m >= M || out_col >= N) return;

    if (!CLUSTER && SK > 1) {
        part[(static_cast<size_t>(slice) * M + m) * N + out_col] = sum;
        return;
    }

    const float val = __fmul_rn(sum, scale);
    if constexpr (F32) {
        reinterpret_cast<float*>(out)[static_cast<size_t>(m) * N + out_col] = val;
    } else {
        reinterpret_cast<__nv_bfloat16*>(out)[static_cast<size_t>(m) * N + out_col] = __float2bfloat16_rn(val);
    }
}

template <int BM, bool CLUSTER>
__device__ __forceinline__ void shared_swiglu_body(
        const __nv_bfloat16* __restrict__ x,
        const unsigned char* __restrict__ w_gate,
        const unsigned char* __restrict__ w_up,
        float scale_gate, float scale_up,
        __nv_bfloat16* __restrict__ act, float* __restrict__ part,
        int M, int N, int K, int SK, int ldx) {
    flashnext_pdl::enter();

    __shared__ __align__(128) unsigned char smem_buf[SmemLayout<BM>::TOTAL_BYTES];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g_slot = warp >> 1;
    const int idx = tid & 63;
    const int kt = idx >> 4;
    const int q = idx & 15;
    const int q_odd = q & 1;
    const int k_base = kt * 16 + q_odd * 4;

    const int tile_n = static_cast<int>(blockIdx.x);
    const int n0 = tile_n * 8;
    const int n64 = n0 >> 6;
    const int jj = (n0 >> 3) & 7;
    const int KG = K / GS;
    const int slice = static_cast<int>(blockIdx.z);
    const int g0 = (slice * KG) / SK;
    const int g1 = ((slice + 1) * KG) / SK;
    const int num_pairs = (g1 - g0 + 1) / 2;

    const size_t w_off = static_cast<size_t>(n64) * KG * TILE_BYTES + static_cast<size_t>(jj) * JJ_BYTES;
    const unsigned char* wg_base = w_gate + w_off;
    const unsigned char* wu_base = w_up + w_off;

    float acc_g[BM];
    float acc_u[BM];
#pragma unroll
    for (int m = 0; m < BM; ++m) {
        acc_g[m] = 0.0f;
        acc_u[m] = 0.0f;
    }

    if (num_pairs > 0) {
        load_x_stage<BM>(smem_buf, x, M, ldx, g0, g0, g1);
        tf_common::cp_commit();
    }

    for (int it = 0; it < num_pairs; ++it) {
        const int next = it + 1;
        if (next < num_pairs) {
            load_x_stage<BM>(smem_buf + (next & 1) * SmemLayout<BM>::STAGE_BYTES, x, M, ldx, g0 + next * 2, g0, g1);
            tf_common::cp_commit();
            tf_common::cp_wait<1>();
        } else {
            tf_common::cp_wait<0>();
        }
        __syncthreads();

        const int g = g0 + it * 2 + g_slot;
        if (g < g1) {
            const size_t g_off = static_cast<size_t>(g) * TILE_BYTES;
            const uint4 wg = ld_stream_v4(reinterpret_cast<const uint4*>(wg_base + g_off) + idx);
            const uint4 wu = ld_stream_v4(reinterpret_cast<const uint4*>(wu_base + g_off) + idx);

            const float gx0 = bflo(wg.x), gx1 = bfhi(wg.x);
            const float gz0 = bflo(wg.z), gz1 = bfhi(wg.z);
            const float gy0 = bflo(wg.y), gy1 = bfhi(wg.y);
            const float gw0 = bflo(wg.w), gw1 = bfhi(wg.w);

            const float ux0 = bflo(wu.x), ux1 = bfhi(wu.x);
            const float uz0 = bflo(wu.z), uz1 = bfhi(wu.z);
            const float uy0 = bflo(wu.y), uy1 = bfhi(wu.y);
            const float uw0 = bflo(wu.w), uw1 = bfhi(wu.w);

            const unsigned char* stage_x = smem_buf + (it & 1) * SmemLayout<BM>::STAGE_BYTES + g_slot * BM * 128;
#pragma unroll
            for (int m = 0; m < BM; ++m) {
                const uint2* xr = reinterpret_cast<const uint2*>(stage_x + m * 128);
                const uint2 x0 = xr[k_base >> 2];
                const uint2 x1 = xr[(k_base + 8) >> 2];

                const float fx0 = bflo(x0.x), fx1 = bfhi(x0.x);
                const float fx2 = bflo(x0.y), fx3 = bfhi(x0.y);
                const float fx4 = bflo(x1.x), fx5 = bfhi(x1.x);
                const float fx6 = bflo(x1.y), fx7 = bfhi(x1.y);

                float ag = acc_g[m];
                ag = __fmaf_rn(fx0, gx0, ag);
                ag = __fmaf_rn(fx1, gx1, ag);
                ag = __fmaf_rn(fx2, gz0, ag);
                ag = __fmaf_rn(fx3, gz1, ag);
                ag = __fmaf_rn(fx4, gy0, ag);
                ag = __fmaf_rn(fx5, gy1, ag);
                ag = __fmaf_rn(fx6, gw0, ag);
                ag = __fmaf_rn(fx7, gw1, ag);
                acc_g[m] = ag;

                float au = acc_u[m];
                au = __fmaf_rn(fx0, ux0, au);
                au = __fmaf_rn(fx1, ux1, au);
                au = __fmaf_rn(fx2, uz0, au);
                au = __fmaf_rn(fx3, uz1, au);
                au = __fmaf_rn(fx4, uy0, au);
                au = __fmaf_rn(fx5, uy1, au);
                au = __fmaf_rn(fx6, uw0, au);
                au = __fmaf_rn(fx7, uw1, au);
                acc_u[m] = au;
            }
        }
        if (next < num_pairs) __syncthreads();
    }

#pragma unroll
    for (int m = 0; m < BM; ++m) {
        float vg = acc_g[m];
        vg = __fadd_rn(vg, __shfl_xor_sync(0xFFFFFFFFu, vg, 1));
        vg = __fadd_rn(vg, __shfl_xor_sync(0xFFFFFFFFu, vg, 16));
        acc_g[m] = vg;

        float vu = acc_u[m];
        vu = __fadd_rn(vu, __shfl_xor_sync(0xFFFFFFFFu, vu, 1));
        vu = __fadd_rn(vu, __shfl_xor_sync(0xFFFFFFFFu, vu, 16));
        acc_u[m] = vu;
    }

    __syncthreads();
    float* red_g = reinterpret_cast<float*>(smem_buf);             // [4][8][BM]
    float* red_u = red_g + 4 * 8 * BM;                             // [4][8][BM]
    if ((lane & 17) == 0) {
        const int col = lane >> 1;
#pragma unroll
        for (int m = 0; m < BM; ++m) {
            red_g[(warp * 8 + col) * BM + m] = acc_g[m];
            red_u[(warp * 8 + col) * BM + m] = acc_u[m];
        }
    }
    __syncthreads();

    float sum_g = 0.0f;
    float sum_u = 0.0f;
    if (tid < BM * 8) {
        const int m = tid >> 3;
        const int col = tid & 7;
        const float g01 = __fadd_rn(red_g[(0 * 8 + col) * BM + m], red_g[(1 * 8 + col) * BM + m]);
        const float g23 = __fadd_rn(red_g[(2 * 8 + col) * BM + m], red_g[(3 * 8 + col) * BM + m]);
        sum_g = __fadd_rn(g01, g23);

        const float u01 = __fadd_rn(red_u[(0 * 8 + col) * BM + m], red_u[(1 * 8 + col) * BM + m]);
        const float u23 = __fadd_rn(red_u[(2 * 8 + col) * BM + m], red_u[(3 * 8 + col) * BM + m]);
        sum_u = __fadd_rn(u01, u23);
    }

    if constexpr (CLUSTER) {
#if __CUDA_ARCH__ >= 900
        auto cluster = cooperative_groups::this_cluster();
        __syncthreads();
        float* mine_g = reinterpret_cast<float*>(smem_buf);
        float* mine_u = mine_g + BM * 8;
        if (slice != 0 && tid < BM * 8) {
            mine_g[tid] = sum_g;
            mine_u[tid] = sum_u;
        }
        cluster.sync();
        if (slice == 0 && tid < BM * 8) {
            for (int peer = 1; peer < SK; ++peer) {
                const float* theirs_g = cluster.map_shared_rank(mine_g, peer);
                const float* theirs_u = theirs_g + BM * 8;
                sum_g = __fadd_rn(sum_g, theirs_g[tid]);
                sum_u = __fadd_rn(sum_u, theirs_u[tid]);
            }
        }
        cluster.sync();
        if (slice != 0) return;
#else
        __trap();
#endif
    }

    if (tid >= BM * 8) return;
    const int m = tid >> 3;
    const int col = tid & 7;
    const int out_col = n0 + col;
    if (m >= M || out_col >= N) return;

    if (!CLUSTER && SK > 1) {
        const size_t mn = static_cast<size_t>(M) * N;
        const size_t off = static_cast<size_t>(m) * N + out_col;
        part[(static_cast<size_t>(slice) * 2 + 0) * mn + off] = sum_g;
        part[(static_cast<size_t>(slice) * 2 + 1) * mn + off] = sum_u;
        return;
    }

    // Exact fn_shared_swiglu rounding points: bf16(gate), bf16(up), bf16(silu(gate)) * up -> bf16.
    const float g_bf = tf_glue::rbf(__fmul_rn(sum_g, scale_gate));
    const float u_bf = tf_glue::rbf(__fmul_rn(sum_u, scale_up));
    const float act_f = __fmul_rn(tf_glue::rbf(tf_glue::tf_silu(g_bf)), u_bf);
    act[static_cast<size_t>(m) * N + out_col] = __float2bfloat16_rn(act_f);
}

}  // namespace tf_qmmf_skinny

#define TF_SKINNY_GEMV_ENTRY(NAME, BM, F32, CLUSTER) \
extern "C" __global__ void __launch_bounds__(128) NAME( \
        const __nv_bfloat16* __restrict__ x, const unsigned char* __restrict__ w, \
        float scale, void* __restrict__ out, float* __restrict__ part, \
        int M, int N, int K, int SK, int ldx) { \
    tf_qmmf_skinny::skinny_gemv_body<BM, F32, CLUSTER>(x, w, scale, out, part, M, N, K, SK, ldx); \
}

TF_SKINNY_GEMV_ENTRY(tf_qmmf_bf16_skinny_na128_bf16_bm1, 1, false, false)
TF_SKINNY_GEMV_ENTRY(tf_qmmf_bf16_skinny_na128_bf16_bm1c, 1, false, true)
TF_SKINNY_GEMV_ENTRY(tf_qmmf_bf16_skinny_na128_bf16_bm4, 4, false, false)
TF_SKINNY_GEMV_ENTRY(tf_qmmf_bf16_skinny_na128_bf16_bm4c, 4, false, true)
TF_SKINNY_GEMV_ENTRY(tf_qmmf_bf16_skinny_na128_bf16_bm8, 8, false, false)
TF_SKINNY_GEMV_ENTRY(tf_qmmf_bf16_skinny_na128_bf16_bm8c, 8, false, true)
TF_SKINNY_GEMV_ENTRY(tf_qmmf_bf16_skinny_na128_bf16_bm16, 16, false, false)
TF_SKINNY_GEMV_ENTRY(tf_qmmf_bf16_skinny_na128_bf16_bm16c, 16, false, true)

TF_SKINNY_GEMV_ENTRY(tf_qmmf_bf16_skinny_na128_f32_bm1, 1, true, false)
TF_SKINNY_GEMV_ENTRY(tf_qmmf_bf16_skinny_na128_f32_bm1c, 1, true, true)
TF_SKINNY_GEMV_ENTRY(tf_qmmf_bf16_skinny_na128_f32_bm4, 4, true, false)
TF_SKINNY_GEMV_ENTRY(tf_qmmf_bf16_skinny_na128_f32_bm4c, 4, true, true)
TF_SKINNY_GEMV_ENTRY(tf_qmmf_bf16_skinny_na128_f32_bm8, 8, true, false)
TF_SKINNY_GEMV_ENTRY(tf_qmmf_bf16_skinny_na128_f32_bm8c, 8, true, true)
TF_SKINNY_GEMV_ENTRY(tf_qmmf_bf16_skinny_na128_f32_bm16, 16, true, false)
TF_SKINNY_GEMV_ENTRY(tf_qmmf_bf16_skinny_na128_f32_bm16c, 16, true, true)
#undef TF_SKINNY_GEMV_ENTRY

extern "C" __global__ void tf_qmmf_bf16_skinny_reduce(
        const float* __restrict__ part, __nv_bfloat16* __restrict__ out,
        long long total, int SK, float scale) {
    flashnext_pdl::enter();
    const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) return;
    float acc = part[i];
    for (int s = 1; s < SK; ++s) acc = __fadd_rn(acc, part[static_cast<long long>(s) * total + i]);
    out[i] = __float2bfloat16_rn(__fmul_rn(acc, scale));
}

extern "C" __global__ void tf_qmmf_bf16_skinny_reduce_f32(
        const float* __restrict__ part, float* __restrict__ out,
        long long total, int SK, float scale) {
    flashnext_pdl::enter();
    const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) return;
    float acc = part[i];
    for (int s = 1; s < SK; ++s) acc = __fadd_rn(acc, part[static_cast<long long>(s) * total + i]);
    out[i] = __fmul_rn(acc, scale);
}

#define TF_SHARED_SWIGLU_ENTRY(NAME, BM, CLUSTER) \
extern "C" __global__ void __launch_bounds__(128) NAME( \
        const __nv_bfloat16* __restrict__ x, \
        const unsigned char* __restrict__ w_gate, \
        const unsigned char* __restrict__ w_up, \
        float scale_gate, float scale_up, \
        __nv_bfloat16* __restrict__ act, float* __restrict__ part, \
        int M, int N, int K, int SK, int ldx) { \
    tf_qmmf_skinny::shared_swiglu_body<BM, CLUSTER>(x, w_gate, w_up, scale_gate, scale_up, act, part, M, N, K, SK, ldx); \
}

TF_SHARED_SWIGLU_ENTRY(tf_qmmf_shared_swiglu_bf16_bm1, 1, false)
TF_SHARED_SWIGLU_ENTRY(tf_qmmf_shared_swiglu_bf16_bm1c, 1, true)
TF_SHARED_SWIGLU_ENTRY(tf_qmmf_shared_swiglu_bf16_bm4, 4, false)
TF_SHARED_SWIGLU_ENTRY(tf_qmmf_shared_swiglu_bf16_bm4c, 4, true)
TF_SHARED_SWIGLU_ENTRY(tf_qmmf_shared_swiglu_bf16_bm8, 8, false)
TF_SHARED_SWIGLU_ENTRY(tf_qmmf_shared_swiglu_bf16_bm8c, 8, true)
TF_SHARED_SWIGLU_ENTRY(tf_qmmf_shared_swiglu_bf16_bm16, 16, false)
TF_SHARED_SWIGLU_ENTRY(tf_qmmf_shared_swiglu_bf16_bm16c, 16, true)
#undef TF_SHARED_SWIGLU_ENTRY

extern "C" __global__ void tf_qmmf_shared_swiglu_reduce(
        const float* __restrict__ part, __nv_bfloat16* __restrict__ act,
        long long total, int SK, float scale_gate, float scale_up) {
    flashnext_pdl::enter();
    const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) return;
    float sum_g = part[i];
    float sum_u = part[total + i];
    for (int s = 1; s < SK; ++s) {
        const long long base = static_cast<long long>(s) * 2 * total + i;
        sum_g = __fadd_rn(sum_g, part[base]);
        sum_u = __fadd_rn(sum_u, part[base + total]);
    }
    const float g_bf = tf_glue::rbf(__fmul_rn(sum_g, scale_gate));
    const float u_bf = tf_glue::rbf(__fmul_rn(sum_u, scale_up));
    const float act_f = __fmul_rn(tf_glue::rbf(tf_glue::tf_silu(g_bf)), u_bf);
    act[i] = __float2bfloat16_rn(act_f);
}
