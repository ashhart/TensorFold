// Bit-Exact Split GPU/CPU Sparse Recurrent State Update (GhostCake, arXiv:2612.47987)
// on AMD HIP / NVIDIA CUDA.
//
// Models high-concurrency serving of Sparse Delta Memory (SDM) / sparse linear-attention states
// where gigabyte-scale per-request recurrent tables overflow consumer GPU VRAM while each token
// touches only K_RW=8 read rows and K_RW=8 write rows per head (Sec. 3.2 & Sec. 4.2-4.3):
//   - GPU pins transcendental decay computation d = expf(-log_decay) once per step so host and
//     device share identical FP32 decay bits across tiers.
//   - Canonical update equations (identical FP32 FMA order on GPU __fmaf_rn and CPU std::fmaf):
//       u   = sum_{i in W} (d * w_i) * s_i
//       dlt = (v - u) * beta
//       s_i <- d * s_i + w_i * dlt   (for distinct i in W)
//       o   = sum_{j in R} q_j * s_j
//   - Three-way split execution (Sec. 4.2):
//       * Disjoint fast path (W cap R = empty): persistent CPU worker pool reads untouched R rows
//         and returns compact outputs o to the GPU BEFORE running deferred u, dlt, and W writebacks.
//       * Overlap path (W cap R != empty): CPU computes and caches dlt across W, updates only
//         overlapping rows W cap R, returns o to the GPU, and defers writeback of W \ R.
//   - Contract: write row indices W must be distinct within each (request, head) step (enforced
//     in the harness). End-to-end serving parity awaits integration into an SDM/GDN backend.
//
// Guarantees:
//   1. 24-step multi-regime GPU vs CPU bit-exact rollout covering purely disjoint (W cap R = empty),
//      partial overlap (3/8 rows), and full overlap (W == R, 8/8 rows), with injected signed zeros
//      (-0.0f, +0.0f) and nonzero FP32 subnormals: 0/49152 output bit mismatches and
//      0/16777216 final state bit mismatches (memcmp == 0 + std::isfinite).
//   2. Independent FP64 CPU oracle across all 2,048 final-step outputs (max_abs_err <= 1e-5).
//   3. Interleaved A/B/A hybrid concurrency benchmark (B=4 VRAM-capped GPU-only vs B=4+28 hybrid
//      with amortized 64 MiB shared-weight GEMM and persistent CPU worker pool).
//
// Compile & run (AMD Radeon RX 9070 XT, gfx1201, ROCm 7.2.1):
//   hipcc -O3 -pthread --offload-arch=gfx1201 -x hip tools/ghostcake_split_sdm.cu -o /tmp/gc_sdm && /tmp/gc_sdm
//   Measured: 0/49152 out bits, 0/16777216 state bits, 0/2048 FP64 (max=1.18e-08), 8274->23328 tok/s (2.82x).
// Compile & run (NVIDIA GeForce RTX 3060, sm_86, nvcc):
//   nvcc -O3 -arch=sm_86 -Xcompiler -pthread tools/ghostcake_split_sdm.cu -o /tmp/gc_sdm && /tmp/gc_sdm
//   Measured: 0/49152 out bits, 0/16777216 state bits, 0/2048 FP64 (max=1.18e-08), 12434->6869 tok/s (0.55x, CPU-bound host).

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <thread>
#include <vector>

#ifdef __HIPCC__
#include <hip/hip_runtime.h>
#define GPU(fn) hip##fn
static inline hipError_t gpu_host_malloc(void **p, size_t n) { return hipHostMalloc(p, n); }
static inline hipError_t gpu_host_free(void *p) { return hipHostFree(p); }
__device__ __forceinline__ float warp_sum32(float v) {
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off, 32);
    return v;
}
#else
#include <cuda_runtime.h>
#define GPU(fn) cuda##fn
static inline cudaError_t gpu_host_malloc(void **p, size_t n) { return cudaMallocHost(p, n); }
static inline cudaError_t gpu_host_free(void *p) { return cudaFreeHost(p); }
__device__ __forceinline__ float warp_sum32(float v) {
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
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

#define CHECK_GPU_ERR(expr) do {                                                    \
    auto _e = (expr);                                                               \
    if (_e != GPU(Success)) {                                                       \
        fprintf(stderr, "GPU error %s:%d: %s\n", __FILE__, __LINE__,                \
                GPU(GetErrorString)(_e));                                           \
        exit(1);                                                                    \
    }                                                                               \
} while (0)

constexpr int SDM_HEADS = 8;
constexpr int SDM_ROWS  = 8192; // 8 * 8192 * 128 * 4B = 32 MiB/req/layer (32 layers = 1 GiB/req)
constexpr int SDM_DIM   = 128;
constexpr int K_RW      = 8;    // Active write rows |W|=8 and read rows |R|=8 per token per head

struct StepMsg {
    int32_t w_idx[K_RW];
    int32_t r_idx[K_RW];
    float   w_wt[K_RW];
    float   q_wt[K_RW];
    float   decay; // GPU-computed expf(-log_decay)
    float   beta;
    float   v[SDM_DIM];
};

// GPU-resident SDM update kernel (canonical FP32 __fmaf_rn order).
__global__ void sdm_gpu_step_kernel(
    float *__restrict__ states,       // [B, SDM_HEADS, SDM_ROWS, SDM_DIM]
    const StepMsg *__restrict__ msgs, // [B, SDM_HEADS]
    float *__restrict__ out,          // [B, SDM_HEADS, SDM_DIM]
    int B)
{
    int b = blockIdx.y, h = blockIdx.x, d = threadIdx.x;
    if (b >= B || h >= SDM_HEADS || d >= SDM_DIM) return;
    const StepMsg &m = msgs[b * SDM_HEADS + h];
    float *st = states + (size_t(b) * SDM_HEADS + h) * SDM_ROWS * SDM_DIM;
    float decay = m.decay;

    float u = 0.0f;
    for (int i = 0; i < K_RW; ++i) {
        float si = st[size_t(m.w_idx[i]) * SDM_DIM + d];
        u = __fmaf_rn(decay * m.w_wt[i], si, u);
    }
    float delta = (m.v[d] - u) * m.beta;
    for (int i = 0; i < K_RW; ++i) {
        size_t off = size_t(m.w_idx[i]) * SDM_DIM + d;
        st[off] = __fmaf_rn(decay, st[off], m.w_wt[i] * delta);
    }
    float o = 0.0f;
    for (int j = 0; j < K_RW; ++j) {
        float sj = st[size_t(m.r_idx[j]) * SDM_DIM + d];
        o = __fmaf_rn(m.q_wt[j], sj, o);
    }
    out[(size_t(b) * SDM_HEADS + h) * SDM_DIM + d] = o;
}

// Pin transcendental decay expf(-log_decay) on GPU so host and device share exact decay bits.
__global__ void sdm_gpu_decay_kernel(StepMsg *msgs, const float *log_decay, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) msgs[idx].decay = expf(-log_decay[idx]);
}

// Shared 64 MiB linear layer GEMM read once across batch B to model fixed per-step weight traffic.
__global__ void shared_weight_gemm_kernel(
    const float *__restrict__ W, const float *__restrict__ X, float *__restrict__ Y,
    int B, int N_OUT, int K_IN)
{
    int row = blockIdx.x * 4 + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (row >= N_OUT) return;
    const float *wr = W + size_t(row) * K_IN;
    float acc[32] = {};
    int bm = min(B, 32);
    for (int k = lane; k < K_IN; k += 32) {
        float wv = wr[k];
        for (int b = 0; b < bm; ++b) acc[b] = __fmaf_rn(wv, X[b * K_IN + k], acc[b]);
    }
    for (int b = 0; b < bm; ++b) {
        float v = warp_sum32(acc[b]);
        if (lane == 0) Y[b * N_OUT + row] = v;
    }
}

struct DeferredWrite {
    bool  had_overlap;
    float delta[SDM_DIM];
    bool  w_done[K_RW];
};

static bool check_distinct_w(const StepMsg &m) {
    for (int i = 0; i < K_RW; ++i) {
        if (m.w_idx[i] < 0 || m.w_idx[i] >= SDM_ROWS) return false;
        if (m.r_idx[i] < 0 || m.r_idx[i] >= SDM_ROWS) return false;
        for (int j = i + 1; j < K_RW; ++j)
            if (m.w_idx[i] == m.w_idx[j]) return false;
    }
    return true;
}

// GhostCake Sec. 4.2 Phase 1 (critical path): produces bit-exact output o before deferred writeback.
static void sdm_cpu_phase1_output(
    float *st, const StepMsg &m, float *out, DeferredWrite &dw)
{
    bool overlap = false;
    bool w_in_r[K_RW] = {};
    for (int i = 0; i < K_RW; ++i) {
        for (int j = 0; j < K_RW; ++j) {
            if (m.w_idx[i] == m.r_idx[j]) { overlap = true; w_in_r[i] = true; break; }
        }
    }
    dw.had_overlap = overlap;
    if (!overlap) {
        for (int i = 0; i < K_RW; ++i) dw.w_done[i] = false;
        for (int d = 0; d < SDM_DIM; ++d) {
            float o = 0.0f;
            for (int j = 0; j < K_RW; ++j)
                o = std::fmaf(m.q_wt[j], st[size_t(m.r_idx[j]) * SDM_DIM + d], o);
            out[d] = o;
        }
    } else {
        float decay = m.decay;
        for (int d = 0; d < SDM_DIM; ++d) {
            float u = 0.0f;
            for (int i = 0; i < K_RW; ++i)
                u = std::fmaf(decay * m.w_wt[i], st[size_t(m.w_idx[i]) * SDM_DIM + d], u);
            float delta = (m.v[d] - u) * m.beta;
            dw.delta[d] = delta;
            for (int i = 0; i < K_RW; ++i) {
                if (w_in_r[i]) {
                    size_t off = size_t(m.w_idx[i]) * SDM_DIM + d;
                    st[off] = std::fmaf(decay, st[off], m.w_wt[i] * delta);
                }
            }
            float o = 0.0f;
            for (int j = 0; j < K_RW; ++j)
                o = std::fmaf(m.q_wt[j], st[size_t(m.r_idx[j]) * SDM_DIM + d], o);
            out[d] = o;
        }
        for (int i = 0; i < K_RW; ++i) dw.w_done[i] = w_in_r[i];
    }
}

// GhostCake Sec. 4.2 Phase 2 (deferred writeback): completes untouched write rows in host RAM.
static void sdm_cpu_phase2_defer(float *st, const StepMsg &m, const DeferredWrite &dw) {
    float decay = m.decay;
    if (!dw.had_overlap) {
        for (int d = 0; d < SDM_DIM; ++d) {
            float u = 0.0f;
            for (int i = 0; i < K_RW; ++i)
                u = std::fmaf(decay * m.w_wt[i], st[size_t(m.w_idx[i]) * SDM_DIM + d], u);
            float delta = (m.v[d] - u) * m.beta;
            for (int i = 0; i < K_RW; ++i) {
                size_t off = size_t(m.w_idx[i]) * SDM_DIM + d;
                st[off] = std::fmaf(decay, st[off], m.w_wt[i] * delta);
            }
        }
    } else {
        for (int d = 0; d < SDM_DIM; ++d) {
            float delta = dw.delta[d];
            for (int i = 0; i < K_RW; ++i) {
                if (!dw.w_done[i]) {
                    size_t off = size_t(m.w_idx[i]) * SDM_DIM + d;
                    st[off] = std::fmaf(decay, st[off], m.w_wt[i] * delta);
                }
            }
        }
    }
}

int main() {
    // 1. 24-step bit-exactness verification across disjoint, partial-overlap, and full-overlap regimes
    //    plus independent FP64 CPU reference on the final state.
    constexpr int B_TEST = 2, N_STEPS = 24;
    size_t st_elems = size_t(B_TEST) * SDM_HEADS * SDM_ROWS * SDM_DIM;
    std::vector<float> h_st_cpu(st_elems);
    std::vector<double> h_st_fp64(st_elems);
    std::mt19937 rng(20261231u);
    std::normal_distribution<float> nd(0.0f, 0.25f);
    std::uniform_real_distribution<float> ud(0.05f, 0.5f);
    std::uniform_int_distribution<int> ridx(0, SDM_ROWS / K_RW - 1);
    for (size_t i = 0; i < st_elems; ++i) { h_st_cpu[i] = nd(rng); }
    // Inject signed zeros and nonzero FP32 subnormals into active edge rows of head 0.
    h_st_cpu[0] = -0.0f; h_st_cpu[1] = 0.0f;
    h_st_cpu[2] = 1.40129846e-45f; h_st_cpu[3] = -1.17549421e-38f;
    for (size_t i = 0; i < st_elems; ++i) h_st_fp64[i] = double(h_st_cpu[i]);

    float *d_st = nullptr, *d_out = nullptr, *d_ld = nullptr;
    StepMsg *d_msgs = nullptr;
    CHECK_GPU(Malloc(&d_st, st_elems * sizeof(float)));
    CHECK_GPU(Malloc(&d_out, size_t(B_TEST) * SDM_HEADS * SDM_DIM * sizeof(float)));
    CHECK_GPU(Malloc(&d_msgs, size_t(B_TEST) * SDM_HEADS * sizeof(StepMsg)));
    CHECK_GPU(Malloc(&d_ld, size_t(B_TEST) * SDM_HEADS * sizeof(float)));
    CHECK_GPU(Memcpy(d_st, h_st_cpu.data(), st_elems * sizeof(float), GPU(MemcpyHostToDevice)));

    int out_bit_mismatches = 0, disjoint_h = 0, partial_h = 0, full_h = 0;
    std::vector<StepMsg> msgs(B_TEST * SDM_HEADS);
    std::vector<float> log_dec(B_TEST * SDM_HEADS);
    std::vector<float> out_gpu(B_TEST * SDM_HEADS * SDM_DIM), out_cpu(B_TEST * SDM_HEADS * SDM_DIM);
    std::vector<double> out_fp64(B_TEST * SDM_HEADS * SDM_DIM);
    std::vector<DeferredWrite> dws(B_TEST * SDM_HEADS);

    for (int step = 0; step < N_STEPS; ++step) {
        int mode = step % 3; // 0=disjoint, 1=partial overlap (3/8), 2=full overlap (W==R)
        for (int idx = 0; idx < B_TEST * SDM_HEADS; ++idx) {
            log_dec[idx] = ud(rng);
            msgs[idx].beta = ud(rng);
            int base = (step == 0 && idx == 0) ? 0 : (ridx(rng) * K_RW);
            for (int i = 0; i < K_RW; ++i) {
                msgs[idx].w_idx[i] = base + i;
                if (mode == 0)      msgs[idx].r_idx[i] = (base + 4096 + i) % SDM_ROWS;
                else if (mode == 1) msgs[idx].r_idx[i] = (i < 3) ? (base + i * 2) : ((base + 4096 + i) % SDM_ROWS);
                else                msgs[idx].r_idx[i] = base + (K_RW - 1 - i);
                msgs[idx].w_wt[i] = nd(rng) * 0.2f;
                msgs[idx].q_wt[i] = nd(rng) * 0.2f;
            }
            for (int d = 0; d < SDM_DIM; ++d) msgs[idx].v[d] = nd(rng);
            if (!check_distinct_w(msgs[idx])) { fprintf(stderr, "Invalid write indices\n"); return 1; }
        }
        CHECK_GPU(Memcpy(d_msgs, msgs.data(), msgs.size() * sizeof(StepMsg), GPU(MemcpyHostToDevice)));
        CHECK_GPU(Memcpy(d_ld, log_dec.data(), log_dec.size() * sizeof(float), GPU(MemcpyHostToDevice)));
        sdm_gpu_decay_kernel<<<1, B_TEST * SDM_HEADS>>>(d_msgs, d_ld, B_TEST * SDM_HEADS);
        CHECK_GPU(GetLastError());
        CHECK_GPU(Memcpy(msgs.data(), d_msgs, msgs.size() * sizeof(StepMsg), GPU(MemcpyDeviceToHost)));

        CHECK_GPU(Memset(d_out, 0xA5, out_gpu.size() * sizeof(float)));
        sdm_gpu_step_kernel<<<dim3(SDM_HEADS, B_TEST), SDM_DIM>>>(d_st, d_msgs, d_out, B_TEST);
        CHECK_GPU(GetLastError());
        CHECK_GPU(DeviceSynchronize());
        CHECK_GPU(Memcpy(out_gpu.data(), d_out, out_gpu.size() * sizeof(float), GPU(MemcpyDeviceToHost)));

        for (int idx = 0; idx < B_TEST * SDM_HEADS; ++idx) {
            float *st = &h_st_cpu[size_t(idx) * SDM_ROWS * SDM_DIM];
            sdm_cpu_phase1_output(st, msgs[idx], &out_cpu[size_t(idx) * SDM_DIM], dws[idx]);
            if (mode == 0) ++disjoint_h; else if (mode == 1) ++partial_h; else ++full_h;
            sdm_cpu_phase2_defer(st, msgs[idx], dws[idx]);

            // Independent FP64 CPU reference
            double *st64 = &h_st_fp64[size_t(idx) * SDM_ROWS * SDM_DIM];
            double dec64 = double(msgs[idx].decay), beta64 = double(msgs[idx].beta);
            for (int d = 0; d < SDM_DIM; ++d) {
                double u = 0.0;
                for (int i = 0; i < K_RW; ++i) u += (dec64 * double(msgs[idx].w_wt[i])) * st64[size_t(msgs[idx].w_idx[i]) * SDM_DIM + d];
                double dlt = (double(msgs[idx].v[d]) - u) * beta64;
                for (int i = 0; i < K_RW; ++i) {
                    size_t off = size_t(msgs[idx].w_idx[i]) * SDM_DIM + d;
                    st64[off] = dec64 * st64[off] + double(msgs[idx].w_wt[i]) * dlt;
                }
                double o = 0.0;
                for (int j = 0; j < K_RW; ++j) o += double(msgs[idx].q_wt[j]) * st64[size_t(msgs[idx].r_idx[j]) * SDM_DIM + d];
                out_fp64[size_t(idx) * SDM_DIM + d] = o;
            }
        }
        for (size_t i = 0; i < out_gpu.size(); ++i)
            if (!std::isfinite(out_gpu[i]) || !std::isfinite(out_cpu[i]) || memcmp(&out_gpu[i], &out_cpu[i], sizeof(float)) != 0)
                ++out_bit_mismatches;
    }

    int fp64_bad = 0;
    double fp64_max_err = 0.0;
    for (size_t i = 0; i < out_gpu.size(); ++i) {
        double err = std::fabs(out_fp64[i] - double(out_gpu[i]));
        fp64_max_err = std::max(fp64_max_err, err);
        if (!std::isfinite(out_gpu[i]) || err > 1e-5) ++fp64_bad;
    }
    std::vector<float> h_st_gpu_final(st_elems);
    CHECK_GPU(Memcpy(h_st_gpu_final.data(), d_st, st_elems * sizeof(float), GPU(MemcpyDeviceToHost)));
    int state_bit_mismatches = 0;
    for (size_t i = 0; i < st_elems; ++i)
        if (memcmp(&h_st_gpu_final[i], &h_st_cpu[i], sizeof(float)) != 0) ++state_bit_mismatches;

    CHECK_GPU(Free(d_ld)); CHECK_GPU(Free(d_msgs)); CHECK_GPU(Free(d_out)); CHECK_GPU(Free(d_st));

    // 2. Interleaved A/B/A Hybrid Concurrency Benchmark: B=4 GPU-only vs B=4+28 GhostCake hybrid.
    constexpr int B_GPU = 4, B_HOST = 28, B_TOT = B_GPU + B_HOST;
    constexpr int W_N = 8192, W_K = 2048; // 64 MiB FP32 shared weights
    float *d_W = nullptr, *d_X = nullptr, *d_Y = nullptr, *d_st4 = nullptr, *d_o4 = nullptr, *d_o28 = nullptr;
    StepMsg *d_m4 = nullptr;
    CHECK_GPU(Malloc(&d_W, size_t(W_N) * W_K * sizeof(float)));
    CHECK_GPU(Malloc(&d_X, size_t(B_TOT) * W_K * sizeof(float)));
    CHECK_GPU(Malloc(&d_Y, size_t(B_TOT) * W_N * sizeof(float)));
    CHECK_GPU(Malloc(&d_st4, size_t(B_GPU) * SDM_HEADS * SDM_ROWS * SDM_DIM * sizeof(float)));
    CHECK_GPU(Malloc(&d_o4, size_t(B_GPU) * SDM_HEADS * SDM_DIM * sizeof(float)));
    CHECK_GPU(Malloc(&d_o28, size_t(B_HOST) * SDM_HEADS * SDM_DIM * sizeof(float)));
    CHECK_GPU(Malloc(&d_m4, size_t(B_GPU) * SDM_HEADS * sizeof(StepMsg)));
    CHECK_GPU(Memset(d_W, 0, size_t(W_N) * W_K * sizeof(float)));
    CHECK_GPU(Memset(d_X, 0, size_t(B_TOT) * W_K * sizeof(float)));
    CHECK_GPU(Memset(d_st4, 0, size_t(B_GPU) * SDM_HEADS * SDM_ROWS * SDM_DIM * sizeof(float)));

    std::vector<StepMsg> m_all(B_TOT * SDM_HEADS);
    for (int i = 0; i < B_TOT * SDM_HEADS; ++i) m_all[i] = msgs[i % msgs.size()];
    CHECK_GPU(Memcpy(d_m4, m_all.data(), size_t(B_GPU) * SDM_HEADS * sizeof(StepMsg), GPU(MemcpyHostToDevice)));

    std::vector<float> host_states(size_t(B_HOST) * SDM_HEADS * SDM_ROWS * SDM_DIM, 0.01f);
    void *p_out_host = nullptr;
    CHECK_GPU_ERR(gpu_host_malloc(&p_out_host, size_t(B_HOST) * SDM_HEADS * SDM_DIM * sizeof(float)));
    float *h_o28 = static_cast<float *>(p_out_host);
    std::vector<DeferredWrite> dw28(B_HOST * SDM_HEADS);

    int n_threads = std::min(8, std::max(1, int(std::thread::hardware_concurrency())));
    std::atomic<int> phase_gen{0}, phase_mode{0}, done_workers{0};
    std::atomic<bool> stop_pool{false};
    int total_jobs = B_HOST * SDM_HEADS;
    std::vector<std::thread> workers;
    workers.reserve(n_threads);
    for (int t = 0; t < n_threads; ++t) {
        workers.emplace_back([&, t]() {
            int last_gen = 0;
            int lo = (total_jobs * t) / n_threads, hi = (total_jobs * (t + 1)) / n_threads;
            while (true) {
                int g;
                while ((g = phase_gen.load(std::memory_order_acquire)) == last_gen) {
                    if (stop_pool.load(std::memory_order_relaxed)) return;
                }
                last_gen = g;
                if (phase_mode.load(std::memory_order_relaxed) == 1) {
                    for (int j = lo; j < hi; ++j)
                        sdm_cpu_phase1_output(&host_states[size_t(j) * SDM_ROWS * SDM_DIM],
                                              m_all[B_GPU * SDM_HEADS + j], &h_o28[size_t(j) * SDM_DIM], dw28[j]);
                } else {
                    for (int j = lo; j < hi; ++j)
                        sdm_cpu_phase2_defer(&host_states[size_t(j) * SDM_ROWS * SDM_DIM],
                                             m_all[B_GPU * SDM_HEADS + j], dw28[j]);
                }
                done_workers.fetch_add(1, std::memory_order_release);
            }
        });
    }
    auto dispatch_cpu = [&](int mode) {
        done_workers.store(0, std::memory_order_relaxed);
        phase_mode.store(mode, std::memory_order_relaxed);
        phase_gen.fetch_add(1, std::memory_order_release);
    };
    auto wait_cpu = [&]() { while (done_workers.load(std::memory_order_acquire) < n_threads) {} };

    auto run_gpu_only_b4 = [&]() {
        shared_weight_gemm_kernel<<<W_N / 4, 128>>>(d_W, d_X, d_Y, B_GPU, W_N, W_K);
        sdm_gpu_step_kernel<<<dim3(SDM_HEADS, B_GPU), SDM_DIM>>>(d_st4, d_m4, d_o4, B_GPU);
        CHECK_GPU(GetLastError());
        CHECK_GPU(DeviceSynchronize());
    };
    auto run_ghostcake_b32 = [&]() {
        shared_weight_gemm_kernel<<<W_N / 4, 128>>>(d_W, d_X, d_Y, B_TOT, W_N, W_K);
        sdm_gpu_step_kernel<<<dim3(SDM_HEADS, B_GPU), SDM_DIM>>>(d_st4, d_m4, d_o4, B_GPU);
        CHECK_GPU(GetLastError());
        dispatch_cpu(1);
        wait_cpu();
        CHECK_GPU(MemcpyAsync(d_o28, h_o28, size_t(B_HOST) * SDM_HEADS * SDM_DIM * sizeof(float), GPU(MemcpyHostToDevice)));
        dispatch_cpu(2);
        CHECK_GPU(DeviceSynchronize());
        wait_cpu();
    };

    auto bench = [&](auto fn, int iters) {
        for (int w = 0; w < 3; ++w) fn();
        auto t0 = std::chrono::steady_clock::now();
        for (int it = 0; it < iters; ++it) fn();
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / iters;
    };
    double c1 = bench(run_gpu_only_b4, 25), cand = bench(run_ghostcake_b32, 25), c2 = bench(run_gpu_only_b4, 25);
    double c_mean = 0.5 * (c1 + c2);
    double tps_base = double(B_GPU) / (c_mean * 1e-3);
    double tps_gc   = double(B_TOT) / (cand * 1e-3);

    printf("GHOSTCAKE_BIT_EXACT: out_mismatches=%d/%zu | final_state_mismatches=%d/%zu "
           "(steps=%d, disjoint=%d, partial=%d, full_overlap=%d)\n",
           out_bit_mismatches, size_t(N_STEPS) * B_TEST * SDM_HEADS * SDM_DIM,
           state_bit_mismatches, st_elems, N_STEPS, disjoint_h, partial_h, full_h);
    printf("GHOSTCAKE_CPU_FP64_REF: %d/%zu outputs exceeding 1e-5 (max_abs_err=%.2e)\n",
           fp64_bad, out_gpu.size(), fp64_max_err);
    printf("GHOSTCAKE_ABA_CONCURRENCY: gpu1(B=%d)=%.3f ms | hybrid(B=%d+%d, %d thr)=%.3f ms | "
           "gpu2(B=%d)=%.3f ms | tok/s: %.0f -> %.0f (%.2fx)\n",
           B_GPU, c1, B_GPU, B_HOST, n_threads, cand, B_GPU, c2, tps_base, tps_gc, tps_gc / tps_base);

    stop_pool.store(true, std::memory_order_release);
    for (auto &th : workers) th.join();
    CHECK_GPU_ERR(gpu_host_free(p_out_host));
    CHECK_GPU(Free(d_m4)); CHECK_GPU(Free(d_o28)); CHECK_GPU(Free(d_o4)); CHECK_GPU(Free(d_st4));
    CHECK_GPU(Free(d_Y)); CHECK_GPU(Free(d_X)); CHECK_GPU(Free(d_W));
    return (out_bit_mismatches || state_bit_mismatches || fp64_bad) ? 1 : 0;
}
