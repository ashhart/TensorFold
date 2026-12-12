// fn_gdn_chain_v8: parallel-V bit-exact GDN prefill chain (NV=32, V_SPLITS=8, TPR=2, 35328 B cp.async SMEM, 0 ULP).
#include <cuda_bf16.h>
#include <stdint.h>

#include "flashnext_pdl.cuh"

namespace gdn_vsplit {
constexpr int NK = 16, NV = 32, DK = 128, DV = 128;
constexpr int V_SPLITS = 8, ROWS_PER_BLK = DV / V_SPLITS, TPR = 2, THREADS = ROWS_PER_BLK * TPR, STEPS = 16;
constexpr int L = 32 / TPR;  // 16 float4 lanes per thread (64 FP32 state elements per thread)
constexpr int K_OFF = 0, Q_OFF = 512, V_OFF = 1024, GB_OFF = 1088;
constexpr int ROW_BYTES = 1104;                 // 16-byte aligned: 512 + 512 + 64 + 16
constexpr int STAGE_BYTES = STEPS * ROW_BYTES;  // 17,664 B
constexpr int SMEM_BYTES = 2 * STAGE_BYTES;     // 35,328 B

static_assert(ROWS_PER_BLK == 16 && THREADS == 32 && L == 16 && (ROW_BYTES % 16) == 0 && SMEM_BYTES == 35328, "gdn_vsplit geometry");

__device__ __forceinline__ float bf(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }

// Exact gdn_tpr::tree<2> order: in-thread 16 -> 1 halving, then 1 warp XOR shuffle (mask 1).
template <int T>
__device__ __forceinline__ float tree(float (&x)[32 / T]) {
#pragma unroll
    for (int h = 16 / T; h >= 1; h >>= 1)
#pragma unroll
        for (int i = 0; i < h; ++i) x[i] = x[i] + x[i + h];
    float r = x[0];
#pragma unroll
    for (int m = T / 2; m >= 1; m >>= 1) r = r + __shfl_xor_sync(0xffffffffu, r, m);
    return r;
}

__device__ __forceinline__ void cp16(void* dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(static_cast<uint32_t>(__cvta_generic_to_shared(dst))), "l"(src));
}
__device__ __forceinline__ void cp8(void* dst, const void* src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"(static_cast<uint32_t>(__cvta_generic_to_shared(dst))), "l"(src));
}

__device__ __forceinline__ void load_stage(unsigned char* buf, const float* __restrict__ kn, const float* __restrict__ qn,
                                           const float* __restrict__ v, const float* __restrict__ gb,
                                           int hv, int hk, int dv0, int r0, int n, int tid) {
    for (int rr = 0; rr < n; ++rr) {
        const size_t kbase = ((size_t)(r0 + rr) * NK + hk) * DK;
        unsigned char* d = buf + rr * ROW_BYTES;
        cp16(d + K_OFF + tid * 16, kn + kbase + tid * 4);
        cp16(d + Q_OFF + tid * 16, qn + kbase + tid * 4);
        if (tid < ROWS_PER_BLK / 4) cp16(d + V_OFF + tid * 16, v + ((size_t)(r0 + rr) * NV + hv) * DV + dv0 + tid * 4);
        if (tid == ROWS_PER_BLK / 4) cp8(d + GB_OFF, gb + ((size_t)(r0 + rr) * NV + hv) * 2);
    }
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <bool CUTS>
__device__ __forceinline__ void body(const float* __restrict__ qn, const float* __restrict__ kn,
                                     const float* __restrict__ v, const float* __restrict__ gb,
                                     const float* __restrict__ state_in, float* __restrict__ state_out,
                                     int rows, float* __restrict__ ys_out,
                                     int cut0, float* __restrict__ cut0_state,
                                     int cut1, float* __restrict__ cut1_state) {
    extern __shared__ __align__(16) unsigned char smem[];
    const int hv = blockIdx.x, hk = hv / (NV / NK), dv0 = blockIdx.y * ROWS_PER_BLK;
    const int tid = threadIdx.x, local_row = tid >> 1, t = tid & 1;
    const int row = dv0 + local_row;
    const size_t sbase = (size_t)hv * DV * DK + (size_t)row * DK;
    float s[L][4];
#pragma unroll
    for (int l = 0; l < L; ++l)
#pragma unroll
        for (int i = 0; i < 4; ++i) s[l][i] = state_in[sbase + (l * TPR + t) * 4 + i];

    const int batches = (rows + STEPS - 1) / STEPS;
    if (batches > 0) {
        const int n0 = rows < STEPS ? rows : STEPS;
        load_stage(smem, kn, qn, v, gb, hv, hk, dv0, 0, n0, tid);
    }
    for (int bi = 0; bi < batches; ++bi) {
        const int r0 = bi * STEPS;
        const int n = (rows - r0) < STEPS ? (rows - r0) : STEPS;
        if (bi + 1 < batches) {
            const int nr0 = (bi + 1) * STEPS;
            const int nr = (rows - nr0) < STEPS ? (rows - nr0) : STEPS;
            load_stage(smem + ((bi + 1) & 1) * STAGE_BYTES, kn, qn, v, gb, hv, hk, dv0, nr0, nr, tid);
            asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        }
        const unsigned char* base = smem + (bi & 1) * STAGE_BYTES;
        __syncwarp();
        for (int rr = 0; rr < n; ++rr) {
            const unsigned char* d = base + rr * ROW_BYTES;
            const float vv = reinterpret_cast<const float*>(d + V_OFF)[local_row];
            const float2 gbv = *reinterpret_cast<const float2*>(d + GB_OFF);
            const float g = gbv.x, beta = gbv.y;
            float x[L];
#pragma unroll
            for (int l = 0; l < L; ++l) {
                const float4 k4 = *reinterpret_cast<const float4*>(d + K_OFF + (l * TPR + t) * 16);
                const float kk[4] = {k4.x, k4.y, k4.z, k4.w};
                float kv = 0.0f;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    s[l][i] = s[l][i] * g;
                    kv = kv + s[l][i] * kk[i];
                }
                x[l] = kv;
            }
            const float kv = tree<TPR>(x);
            const float delta = (vv - kv) * beta;
#pragma unroll
            for (int l = 0; l < L; ++l) {
                const float4 k4 = *reinterpret_cast<const float4*>(d + K_OFF + (l * TPR + t) * 16);
                const float4 q4 = *reinterpret_cast<const float4*>(d + Q_OFF + (l * TPR + t) * 16);
                const float kk[4] = {k4.x, k4.y, k4.z, k4.w};
                const float qq[4] = {q4.x, q4.y, q4.z, q4.w};
                float o = 0.0f;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    s[l][i] = s[l][i] + kk[i] * delta;
                    o = o + s[l][i] * qq[i];
                }
                x[l] = o;
            }
            const float o = bf(tree<TPR>(x));
            if constexpr (CUTS) {
                const int done = r0 + rr + 1;
                if (done == cut0 || done == cut1) {
                    float* cs_out = (done == cut0) ? cut0_state : cut1_state;
#pragma unroll
                    for (int l = 0; l < L; ++l)
#pragma unroll
                        for (int i = 0; i < 4; ++i) cs_out[sbase + (l * TPR + t) * 4 + i] = s[l][i];
                }
            }
            if (t == 0) ys_out[((size_t)(r0 + rr) * NV + hv) * DV + row] = o;
        }
        __syncwarp();
    }
#pragma unroll
    for (int l = 0; l < L; ++l)
#pragma unroll
        for (int i = 0; i < 4; ++i) state_out[sbase + (l * TPR + t) * 4 + i] = s[l][i];
}
}  // namespace gdn_vsplit

extern "C" __global__ void __launch_bounds__(gdn_vsplit::THREADS, 4) fn_gdn_chain_v8(
    const float* __restrict__ qn, const float* __restrict__ kn, const float* __restrict__ v,
    const float* __restrict__ gb, const float* __restrict__ state_in, float* __restrict__ state_out,
    int rows, float* __restrict__ ys_out, int cut0, float* __restrict__ cut0_state,
    int cut1, float* __restrict__ cut1_state) {
    flashnext_pdl::enter();
    using namespace gdn_vsplit;
    if (cut0 == 0 && cut1 == 0)
        body<false>(qn, kn, v, gb, state_in, state_out, rows, ys_out, 0, nullptr, 0, nullptr);
    else
        body<true>(qn, kn, v, gb, state_in, state_out, rows, ys_out, cut0, cut0_state, cut1, cut1_state);
}
