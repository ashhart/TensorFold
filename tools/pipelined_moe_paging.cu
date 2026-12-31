// Bit-Exact Double-Buffered Pinned-RAM + VRAM Asynchronous MoE Expert Paging on AMD HIP / CUDA.
// Compares streaming 8 cold BF16 MoE experts (each [N_OUT=2048, K_IN=4096] = 16 MiB, 128 MiB total)
// from pinned host RAM across PCIe:
//   - Baseline (sync): sequential H2D copy into a single VRAM buffer followed by expert GEMV.
//   - Pipelined (double-buffered): overlaps async H2D prefetch of expert e+1 on a copy stream
//     with BF16 GEMV compute of expert e on a compute stream using two VRAM staging buffers and
//     device-side stream events (zero host sync between experts).
// Guarantees 100% bit-exact float32 output parity across all 16,384 outputs (8 experts x 2048 rows)
// vs synchronous baseline AND vs an independent CPU std::fmaf reference matching the kernel's
// column walk and 16/8/4/2/1 shuffle sum tree.
//
// Compile & run (AMD Radeon RX 9070 XT, gfx1201, ROCm 7.2.1):
//   hipcc -O3 --offload-arch=gfx1201 -x hip tools/pipelined_moe_paging.cu -o /tmp/moe_pipe && /tmp/moe_pipe
// Compile & run (NVIDIA CUDA, e.g. RTX 3060 sm_86):
//   nvcc -O3 -arch=sm_86 tools/pipelined_moe_paging.cu -o /tmp/moe_pipe && /tmp/moe_pipe
// Measured output on RX 9070 XT (gfx1201, ROCm 7.2.1):
//   PIPELINED_MOE_CPU_REF: 0/16384 output bit mismatches vs CPU std::fmaf reference
//   PIPELINED_MOE_BIT_EXACT: 0/16384 output bit mismatches
//   PIPELINED_MOE_ABA_8EXP_128MIB: sync1=4.105 ms | pipe=3.674 ms | sync2=3.998 ms (1.10x vs sync mean)
// Measured output on RTX 3060 (sm_86, CUDA nvcc):
//   PIPELINED_MOE_CPU_REF: 0/16384 output bit mismatches vs CPU std::fmaf reference
//   PIPELINED_MOE_BIT_EXACT: 0/16384 output bit mismatches
//   PIPELINED_MOE_ABA_8EXP_128MIB: sync1=10.570 ms | pipe=10.158 ms | sync2=10.567 ms (1.04x vs sync mean)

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
static inline hipError_t gpu_host_malloc(void **ptr, size_t bytes) {
    return hipHostMalloc(ptr, bytes);
}
static inline hipError_t gpu_host_free(void *ptr) {
    return hipHostFree(ptr);
}
__device__ __forceinline__ float warp_sum32(float v) {
    for (int offset = 16; offset > 0; offset >>= 1)
        v += __shfl_down(v, offset, 32);
    return v;
}
#else
#include <cuda_runtime.h>
#define GPU(fn) cuda##fn
static inline cudaError_t gpu_host_malloc(void **ptr, size_t bytes) {
    return cudaMallocHost(ptr, bytes);
}
static inline cudaError_t gpu_host_free(void *ptr) {
    return cudaFreeHost(ptr);
}
__device__ __forceinline__ float warp_sum32(float v) {
    for (int offset = 16; offset > 0; offset >>= 1)
        v += __shfl_down_sync(0xffffffffu, v, offset);
    return v;
}
#endif

#define CHECK_GPU_ERR(err) do {                                                     \
    auto _e = (err);                                                                \
    if (_e != GPU(Success)) {                                                       \
        fprintf(stderr, "GPU error %s:%d: %s\n", __FILE__, __LINE__,                \
                GPU(GetErrorString)(_e));                                           \
        exit(1);                                                                    \
    }                                                                               \
} while (0)
#define CHECK_GPU(call) CHECK_GPU_ERR(GPU(call))

constexpr int N_EXPERTS = 8;    // 8 cold experts streamed from pinned host RAM (128 MiB total)
constexpr int N_OUT     = 2048; // Expert output rows
constexpr int K_IN      = 4096; // Hidden dim (16 MiB BF16 per expert)
static_assert(N_EXPERTS >= 2 && K_IN == 4096 && N_OUT % 4 == 0,
              "Kernel assumes N_EXPERTS >= 2, K_IN == 4096, and N_OUT % 4 == 0");

__host__ __device__ __forceinline__ uint16_t f2bf16(float f) {
    uint32_t u; memcpy(&u, &f, 4); return uint16_t(u >> 16);
}
__host__ __device__ __forceinline__ float bf162f(uint16_t b) {
    uint32_t u = uint32_t(b) << 16; float f; memcpy(&f, &u, 4); return f;
}

__global__ void expert_bf16_gemv(
    float *__restrict__ out,
    const uint16_t *__restrict__ W,
    const float *__restrict__ x)
{
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp;
    if (row >= N_OUT) return;
    const uint16_t *w_row = W + (size_t)row * K_IN;
    float acc = 0.0f;
    for (int g = 0; g < K_IN / 256; ++g) {
        int off = (g * 32 + lane) * 8;
        float4 x0 = reinterpret_cast<const float4 *>(x + off)[0];
        float4 x1 = reinterpret_cast<const float4 *>(x + off + 4)[0];
        uint4 wb = reinterpret_cast<const uint4 *>(w_row + off)[0];
        acc = __fmaf_rn(x0.x, bf162f(wb.x & 0xFFFFu), acc);
        acc = __fmaf_rn(x0.y, bf162f(wb.x >> 16), acc);
        acc = __fmaf_rn(x0.z, bf162f(wb.y & 0xFFFFu), acc);
        acc = __fmaf_rn(x0.w, bf162f(wb.y >> 16), acc);
        acc = __fmaf_rn(x1.x, bf162f(wb.z & 0xFFFFu), acc);
        acc = __fmaf_rn(x1.y, bf162f(wb.z >> 16), acc);
        acc = __fmaf_rn(x1.z, bf162f(wb.w & 0xFFFFu), acc);
        acc = __fmaf_rn(x1.w, bf162f(wb.w >> 16), acc);
    }
    float sum = warp_sum32(acc);
    if (lane == 0) out[row] = sum;
}

int main() {
    const size_t exp_elems = (size_t)N_OUT * K_IN;
    const size_t exp_bytes = exp_elems * sizeof(uint16_t);
    const size_t total_out = (size_t)N_EXPERTS * N_OUT;

    std::mt19937 rng(20261230u);
    std::uniform_real_distribution<float> dist_x(-3.5f, 3.5f);
    std::uniform_real_distribution<float> dist_w(-1.0f, 1.0f);
    std::uniform_int_distribution<int> dist_exp(-8, 4);

    // Pinned host expert pool (varies across exponents and signs to exercise rounding)
    uint16_t *h_experts[N_EXPERTS];
    for (int e = 0; e < N_EXPERTS; ++e) {
        CHECK_GPU_ERR(gpu_host_malloc(reinterpret_cast<void **>(&h_experts[e]), exp_bytes));
        for (size_t i = 0; i < exp_elems; ++i)
            h_experts[e][i] = f2bf16(std::ldexp(dist_w(rng), dist_exp(rng)));
    }
    std::vector<float> h_x(K_IN);
    for (auto &v : h_x) v = dist_x(rng);

    float *d_x = nullptr, *d_out_sync = nullptr, *d_out_pipe = nullptr;
    uint16_t *d_buf[2] = {nullptr, nullptr};
    CHECK_GPU(Malloc(&d_x, K_IN * sizeof(float)));
    CHECK_GPU(Malloc(&d_out_sync, total_out * sizeof(float)));
    CHECK_GPU(Malloc(&d_out_pipe, total_out * sizeof(float)));
    // Distinct non-equal byte poison patterns so unwritten rows always fail parity
    CHECK_GPU(Memset(d_out_sync, 0x7F, total_out * sizeof(float)));
    CHECK_GPU(Memset(d_out_pipe, 0xFF, total_out * sizeof(float)));
    CHECK_GPU(Malloc(&d_buf[0], exp_bytes));
    CHECK_GPU(Malloc(&d_buf[1], exp_bytes));
    CHECK_GPU(Memcpy(d_x, h_x.data(), K_IN * sizeof(float), GPU(MemcpyHostToDevice)));

    GPU(Stream_t) s_copy, s_comp;
    GPU(Event_t) ev_ready[2], ev_done[2];
    CHECK_GPU(StreamCreate(&s_copy));
    CHECK_GPU(StreamCreate(&s_comp));
    for (int i = 0; i < 2; ++i) {
        CHECK_GPU(EventCreate(&ev_ready[i]));
        CHECK_GPU(EventCreate(&ev_done[i]));
    }

    auto run_sync = [&]() {
        for (int e = 0; e < N_EXPERTS; ++e) {
            CHECK_GPU(Memcpy(d_buf[0], h_experts[e], exp_bytes, GPU(MemcpyHostToDevice)));
            expert_bf16_gemv<<<N_OUT / 4, 128>>>(d_out_sync + (size_t)e * N_OUT, d_buf[0], d_x);
            CHECK_GPU(GetLastError());
        }
        CHECK_GPU(DeviceSynchronize());
    };

    auto run_pipelined = [&]() {
        CHECK_GPU(MemcpyAsync(d_buf[0], h_experts[0], exp_bytes, GPU(MemcpyHostToDevice), s_copy));
        CHECK_GPU(EventRecord(ev_ready[0], s_copy));
        for (int e = 0; e < N_EXPERTS; ++e) {
            int cur = e & 1, nxt = (e + 1) & 1;
            if (e + 1 < N_EXPERTS) {
                if (e >= 1) CHECK_GPU(StreamWaitEvent(s_copy, ev_done[nxt], 0));
                CHECK_GPU(MemcpyAsync(d_buf[nxt], h_experts[e + 1], exp_bytes, GPU(MemcpyHostToDevice), s_copy));
                CHECK_GPU(EventRecord(ev_ready[nxt], s_copy));
            }
            CHECK_GPU(StreamWaitEvent(s_comp, ev_ready[cur], 0));
            expert_bf16_gemv<<<N_OUT / 4, 128, 0, s_comp>>>(d_out_pipe + (size_t)e * N_OUT, d_buf[cur], d_x);
            CHECK_GPU(GetLastError());
            CHECK_GPU(EventRecord(ev_done[cur], s_comp));
        }
        CHECK_GPU(DeviceSynchronize());
    };

    run_sync();
    // Poison staging buffers between baseline and pipelined run so missing H2D copies cannot inherit stale weights
    CHECK_GPU(Memset(d_buf[0], 0xFF, exp_bytes));
    CHECK_GPU(Memset(d_buf[1], 0xFF, exp_bytes));
    run_pipelined();

    std::vector<float> os(total_out), op(total_out);
    CHECK_GPU(Memcpy(os.data(), d_out_sync, total_out * sizeof(float), GPU(MemcpyDeviceToHost)));
    CHECK_GPU(Memcpy(op.data(), d_out_pipe, total_out * sizeof(float), GPU(MemcpyDeviceToHost)));

    // Exhaustive independent CPU std::fmaf reference across ALL N_EXPERTS x N_OUT (16,384 outputs)
    int cpu_mismatches = 0;
    for (int e = 0; e < N_EXPERTS; ++e) {
        for (int r = 0; r < N_OUT; ++r) {
            const uint16_t *w_row = h_experts[e] + (size_t)r * K_IN;
            float lane_acc[32];
            for (int lane = 0; lane < 32; ++lane) {
                float acc = 0.0f;
                for (int g = 0; g < K_IN / 256; ++g) {
                    int off = (g * 32 + lane) * 8;
                    for (int j = 0; j < 8; ++j)
                        acc = std::fmaf(h_x[off + j], bf162f(w_row[off + j]), acc);
                }
                lane_acc[lane] = acc;
            }
            for (int offset = 16; offset > 0; offset >>= 1)
                for (int lane = 0; lane < offset; ++lane)
                    lane_acc[lane] += lane_acc[lane + offset];
            float ref = lane_acc[0];
            float got = op[(size_t)e * N_OUT + r];
            if (!std::isfinite(ref) || !std::isfinite(got) || memcmp(&ref, &got, sizeof(float)) != 0)
                ++cpu_mismatches;
        }
    }

    int bit_mismatches = 0;
    for (size_t i = 0; i < total_out; ++i)
        if (!std::isfinite(os[i]) || !std::isfinite(op[i]) || memcmp(&os[i], &op[i], sizeof(float)) != 0)
            ++bit_mismatches;

    auto bench = [&](auto fn) {
        for (int w = 0; w < 3; ++w) fn();
        auto t0 = std::chrono::steady_clock::now();
        for (int it = 0; it < 15; ++it) fn();
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 15.0;
    };
    double c1 = bench(run_sync), cand = bench(run_pipelined), c2 = bench(run_sync);

    printf("PIPELINED_MOE_CPU_REF: %d/%zu output bit mismatches vs CPU std::fmaf reference\n",
           cpu_mismatches, total_out);
    printf("PIPELINED_MOE_BIT_EXACT: %d/%zu output bit mismatches\n", bit_mismatches, total_out);
    printf("PIPELINED_MOE_ABA_8EXP_128MIB: sync1=%.3f ms | pipe=%.3f ms | sync2=%.3f ms (%.2fx vs sync mean)\n",
           c1, cand, c2, ((c1 + c2) * 0.5) / cand);

    for (int i = 0; i < 2; ++i) {
        CHECK_GPU(EventDestroy(ev_ready[i]));
        CHECK_GPU(EventDestroy(ev_done[i]));
    }
    CHECK_GPU(StreamDestroy(s_copy));
    CHECK_GPU(StreamDestroy(s_comp));
    CHECK_GPU(Free(d_buf[0])); CHECK_GPU(Free(d_buf[1]));
    CHECK_GPU(Free(d_out_pipe)); CHECK_GPU(Free(d_out_sync)); CHECK_GPU(Free(d_x));
    for (int e = 0; e < N_EXPERTS; ++e) CHECK_GPU_ERR(gpu_host_free(h_experts[e]));
    return (bit_mismatches || cpu_mismatches) ? 1 : 0;
}
