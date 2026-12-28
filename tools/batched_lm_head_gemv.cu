// One-pass batched multi-vector BF16 LM-head GEMV (one warp per row) on AMD HIP / CUDA.
// Compares projecting K=4 pre-computed hidden states against a 128 MiB BF16 vocab table:
//   - Baseline: 4 separate GEMV launches streaming the 128 MiB vocab table from GDDR6 each time.
//   - Batched kernel: 1 launch keeping each BF16 vocab row in registers across all K=4 vectors
//     (4x less GDDR6 weight traffic).
// Note: benchmarks batched multi-vector projection (all K hidden states prefilled), not a
// serial autoregressive draft walk with token-to-token dependencies.
//
// Compile & run (AMD Radeon RX 9070 XT, gfx1201, ROCm 7.2.1):
//   hipcc -O3 --offload-arch=gfx1201 -x hip tools/batched_lm_head_gemv.cu -o /tmp/batched_lm && /tmp/batched_lm
//   (or nvcc -O3 tools/batched_lm_head_gemv.cu -o /tmp/batched_lm && /tmp/batched_lm)
// Measured output on RX 9070 XT:
//   BATCHED_LM_HEAD_CPU_REF: 0/1024 logit bit mismatches vs CPU std::fmaf reference
//   BATCHED_LM_HEAD_BIT_EXACT: 0/524288 logit bit mismatches
//   BATCHED_LM_HEAD_ABA_131K_K4: ctrl1=0.8616 ms | batched=0.2252 ms | ctrl2=0.8610 ms (3.82x vs ctrl mean)

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#ifdef __HIPCC__
#include <hip/hip_runtime.h>
#define GPU(fn) hip##fn
__device__ __forceinline__ float warp_sum32(float v) {
    for (int offset = 16; offset > 0; offset >>= 1)
        v += __shfl_down(v, offset, 32);
    return v;
}
#else
#include <cuda_runtime.h>
#define GPU(fn) cuda##fn
__device__ __forceinline__ float warp_sum32(float v) {
    for (int offset = 16; offset > 0; offset >>= 1)
        v += __shfl_down_sync(0xffffffffu, v, offset);
    return v;
}
#endif

#define CHECK_GPU(call) do {                                                        \
    auto _e = (GPU(call));                                                          \
    if (_e != GPU(Success)) {                                                       \
        fprintf(stderr, "GPU error %s:%d: %s\n", __FILE__, __LINE__,                \
                GPU(GetErrorString)(_e));                                           \
        exit(1);                                                                    \
    }                                                                               \
} while (0)

// Vocab table: V = 131,072 rows, D = 512 hidden dim -> 128 MiB BF16 (2x larger than 64 MiB L3,
// so streaming 4 separate launches reads 128 MiB from GDDR6 4 times).
constexpr int V_ROWS  = 131072; // 131K vocab (128 MiB BF16)
constexpr int H_DIM   = 512;    // Hidden dim (32 lanes x 16 floats = 4 float4/lane)
constexpr int K_STEPS = 4;      // K=4 batched hidden-state vectors

__host__ __device__ __forceinline__ uint16_t f2bf16(float f) {
    uint32_t u; memcpy(&u, &f, 4); return uint16_t(u >> 16);
}
__host__ __device__ __forceinline__ float bf162f(uint16_t b) {
    uint32_t u = uint32_t(b) << 16; float f; memcpy(&f, &u, 4); return f;
}

// Baseline: 1-step vocab projection GEMV (launched K_STEPS times, streaming 128 MiB from GDDR6 each time)
// Grid: V_ROWS / 4 blocks, Block: 128 threads (4 warps = 4 rows per block)
__global__ void lm_head_step_baseline(
    float *__restrict__ logits,       // [V_ROWS]
    const uint16_t *__restrict__ W,   // [V_ROWS, H_DIM] BF16
    const float *__restrict__ x)      // [H_DIM]
{
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp;
    if (row >= V_ROWS) return;

    const uint16_t *w_row = W + (size_t)row * H_DIM;
    float acc = 0.0f;
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        int off = (g * 32 + lane) * 4;
        float4 xv = reinterpret_cast<const float4 *>(x + off)[0];
        uint2 wb = reinterpret_cast<const uint2 *>(w_row + off)[0];
        acc = __fmaf_rn(xv.x, bf162f(wb.x & 0xFFFFu), acc);
        acc = __fmaf_rn(xv.y, bf162f(wb.x >> 16), acc);
        acc = __fmaf_rn(xv.z, bf162f(wb.y & 0xFFFFu), acc);
        acc = __fmaf_rn(xv.w, bf162f(wb.y >> 16), acc);
    }
    float sum = warp_sum32(acc);
    if (lane == 0) logits[row] = sum;
}

// One-pass batched GEMV: loads each BF16 vocab row ONCE into registers and projects
// all K_STEPS batched vectors before moving to the next row -> 4x less GDDR6 weight traffic.
__global__ void lm_head_batched_gemv(
    float *__restrict__ logits_all,   // [K_STEPS, V_ROWS]
    const uint16_t *__restrict__ W,   // [V_ROWS, H_DIM] BF16
    const float *__restrict__ x_all)  // [K_STEPS, H_DIM]
{
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp;
    if (row >= V_ROWS) return;

    const uint16_t *w_row = W + (size_t)row * H_DIM;
    float acc[K_STEPS] = {0.0f, 0.0f, 0.0f, 0.0f};

    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        int off = (g * 32 + lane) * 4;
        // Load weight ONCE from GDDR6 and keep in registers across all K_STEPS!
        uint2 wb = reinterpret_cast<const uint2 *>(w_row + off)[0];
        float w0 = bf162f(wb.x & 0xFFFFu);
        float w1 = bf162f(wb.x >> 16);
        float w2 = bf162f(wb.y & 0xFFFFu);
        float w3 = bf162f(wb.y >> 16);

        #pragma unroll
        for (int k = 0; k < K_STEPS; ++k) {
            float4 xv = reinterpret_cast<const float4 *>(x_all + (size_t)k * H_DIM + off)[0];
            acc[k] = __fmaf_rn(xv.x, w0, acc[k]);
            acc[k] = __fmaf_rn(xv.y, w1, acc[k]);
            acc[k] = __fmaf_rn(xv.z, w2, acc[k]);
            acc[k] = __fmaf_rn(xv.w, w3, acc[k]);
        }
    }

    #pragma unroll
    for (int k = 0; k < K_STEPS; ++k) {
        float sum = warp_sum32(acc[k]);
        if (lane == 0) logits_all[(size_t)k * V_ROWS + row] = sum;
    }
}

int main() {
    size_t w_elems = (size_t)V_ROWS * H_DIM;
    std::vector<uint16_t> h_W(w_elems);
    std::vector<float> h_x((size_t)K_STEPS * H_DIM);
    // Seeded pseudo-random full-mantissa floats and varied-magnitude BF16 weights
    // so FMA contraction and accumulation-order differences are genuinely exercised.
    std::mt19937 rng(20261228u);
    std::uniform_real_distribution<float> dist_x(-3.5f, 3.5f);
    std::uniform_real_distribution<float> dist_w(-1.0f, 1.0f);
    std::uniform_int_distribution<int> dist_exp(-8, 4);
    for (size_t i = 0; i < w_elems; ++i) {
        float val = std::ldexp(dist_w(rng), dist_exp(rng));
        h_W[i] = f2bf16(val);
    }
    for (size_t i = 0; i < h_x.size(); ++i)
        h_x[i] = dist_x(rng);

    uint16_t *d_W;
    float *d_x, *d_logits_base, *d_logits_stay;
    CHECK_GPU(Malloc(&d_W, w_elems * sizeof(uint16_t)));
    CHECK_GPU(Malloc(&d_x, h_x.size() * sizeof(float)));
    CHECK_GPU(Malloc(&d_logits_base, (size_t)K_STEPS * V_ROWS * sizeof(float)));
    CHECK_GPU(Malloc(&d_logits_stay, (size_t)K_STEPS * V_ROWS * sizeof(float)));
    CHECK_GPU(Memcpy(d_W, h_W.data(), w_elems * sizeof(uint16_t), GPU(MemcpyHostToDevice)));
    CHECK_GPU(Memcpy(d_x, h_x.data(), h_x.size() * sizeof(float), GPU(MemcpyHostToDevice)));

    int grid = (V_ROWS + 3) / 4;
    for (int k = 0; k < K_STEPS; ++k)
        lm_head_step_baseline<<<grid, 128>>>(d_logits_base + (size_t)k * V_ROWS, d_W, d_x + (size_t)k * H_DIM);
    lm_head_batched_gemv<<<grid, 128>>>(d_logits_stay, d_W, d_x);
    CHECK_GPU(DeviceSynchronize());

    std::vector<float> lb((size_t)K_STEPS * V_ROWS), ls((size_t)K_STEPS * V_ROWS);
    CHECK_GPU(Memcpy(lb.data(), d_logits_base, lb.size() * sizeof(float), GPU(MemcpyDeviceToHost)));
    CHECK_GPU(Memcpy(ls.data(), d_logits_stay, ls.size() * sizeof(float), GPU(MemcpyDeviceToHost)));

    // CPU reference with std::fmaf in the exact same column walk and 16/8/4/2/1 shuffle sum tree
    constexpr int CPU_CHECK_ROWS = 256;
    int cpu_mismatches = 0;
    for (int row = 0; row < CPU_CHECK_ROWS; ++row) {
        const uint16_t *w_row = h_W.data() + (size_t)row * H_DIM;
        for (int k = 0; k < K_STEPS; ++k) {
            const float *xk = h_x.data() + (size_t)k * H_DIM;
            float lane_acc[32];
            for (int lane = 0; lane < 32; ++lane) {
                float acc = 0.0f;
                for (int g = 0; g < 4; ++g) {
                    int off = (g * 32 + lane) * 4;
                    acc = std::fmaf(xk[off + 0], bf162f(w_row[off + 0]), acc);
                    acc = std::fmaf(xk[off + 1], bf162f(w_row[off + 1]), acc);
                    acc = std::fmaf(xk[off + 2], bf162f(w_row[off + 2]), acc);
                    acc = std::fmaf(xk[off + 3], bf162f(w_row[off + 3]), acc);
                }
                lane_acc[lane] = acc;
            }
            for (int offset = 16; offset > 0; offset >>= 1)
                for (int lane = 0; lane < offset; ++lane)
                    lane_acc[lane] += lane_acc[lane + offset];
            float ref = lane_acc[0];
            if (memcmp(&ref, &ls[(size_t)k * V_ROWS + row], sizeof(float)) != 0) ++cpu_mismatches;
        }
    }

    int bit_mismatches = 0;
    for (size_t i = 0; i < lb.size(); ++i)
        if (memcmp(&lb[i], &ls[i], sizeof(float)) != 0) ++bit_mismatches;

    auto bench_base = [&]() {
        for (int w = 0; w < 10; ++w)
            for (int k = 0; k < K_STEPS; ++k)
                lm_head_step_baseline<<<grid, 128>>>(d_logits_base + (size_t)k * V_ROWS, d_W, d_x + (size_t)k * H_DIM);
        CHECK_GPU(DeviceSynchronize());
        auto t0 = std::chrono::steady_clock::now();
        for (int it = 0; it < 50; ++it)
            for (int k = 0; k < K_STEPS; ++k)
                lm_head_step_baseline<<<grid, 128>>>(d_logits_base + (size_t)k * V_ROWS, d_W, d_x + (size_t)k * H_DIM);
        CHECK_GPU(DeviceSynchronize());
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 50.0;
    };

    auto bench_stay = [&]() {
        for (int w = 0; w < 10; ++w)
            lm_head_batched_gemv<<<grid, 128>>>(d_logits_stay, d_W, d_x);
        CHECK_GPU(DeviceSynchronize());
        auto t0 = std::chrono::steady_clock::now();
        for (int it = 0; it < 50; ++it)
            lm_head_batched_gemv<<<grid, 128>>>(d_logits_stay, d_W, d_x);
        CHECK_GPU(DeviceSynchronize());
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 50.0;
    };

    double c1 = bench_base();
    double cand = bench_stay();
    double c2 = bench_base();

    printf("BATCHED_LM_HEAD_CPU_REF: %d/%d logit bit mismatches vs CPU std::fmaf reference\n",
           cpu_mismatches, CPU_CHECK_ROWS * K_STEPS);
    printf("BATCHED_LM_HEAD_BIT_EXACT: %d/%zu logit bit mismatches\n", bit_mismatches, lb.size());
    printf("BATCHED_LM_HEAD_ABA_131K_K4: ctrl1=%.4f ms | batched=%.4f ms | ctrl2=%.4f ms (%.2fx vs ctrl mean)\n",
           c1, cand, c2, ((c1 + c2) * 0.5) / cand);
    return (bit_mismatches || cpu_mismatches) ? 1 : 0;
}
