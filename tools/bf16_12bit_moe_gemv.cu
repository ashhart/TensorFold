// Bit-Exact 12-bit Exponent-Windowed BF16 MoE Expert GEMV (with Per-Row Raw Fallback) on HIP / CUDA.
// Packs 8 active BF16 MoE experts (each [N_OUT=2048, K_IN=4096] -> 128 MiB uncompressed BF16,
// 2x larger than RX 9070 XT's 64 MiB L3) into coalesced 128-bit (uint4) 12-bit exponent-windowed
// rows (14-binade window [base_exp - 6 .. base_exp + 7] + code 14 for exact +/-0.0f).
// Any row whose nonzero exponent span exceeds 14 binades falls back uniformly to uncompressed BF16
// stored in a compact raw-row side table (row_raw_idx >= 0).
// Note: this standalone benchmark generates a synthetic fixture designed to fit within 14 binades
// (except for 1.00% planted outlier rows). Because every row reserves a 12-bit slot in W12, net
// weight storage is (0.75 + f) of BF16 (plus 5 B/row metadata), which is larger than BF16 when
// fallback fraction f > 25%. Real-model compression depends on weight distribution.
//
// Compile & run (AMD Radeon RX 9070 XT, gfx1201, ROCm 7.2.1):
//   hipcc -O3 --offload-arch=gfx1201 -x hip tools/bf16_12bit_moe_gemv.cu -o /tmp/bf16_12b && /tmp/bf16_12b
//   (or nvcc -O3 tools/bf16_12bit_moe_gemv.cu -o /tmp/bf16_12b && /tmp/bf16_12b)
// Measured output on RX 9070 XT:
//   MOE_12B_EXHAUSTIVE_CODEC: 0/(65536*256) bit mismatches
//   MOE_12B_WEIGHT_ROUNDTRIP: 0/66437120 compressed weight bit mismatches
//   MOE_12B_CPU_REF: 0/128 output bit mismatches vs CPU std::fmaf reference
//   MOE_12B_BIT_EXACT: 0/16384 output bit mismatches (raw_fallback_rows=164/16384, 1.00%)
//   MOE_12B_WEIGHT_SIZE (synthetic fit fixture; >BF16 if fallback >25%): 97.36 MiB vs 128.00 MiB BF16 (1.315x)
//   MOE_12B_ABA_8EXP: ctrl1=0.2152 ms | moe12b=0.1688 ms | ctrl2=0.2156 ms (1.28x vs ctrl mean)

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

constexpr int N_ACTIVE_EXP = 8;    // Top-8 active experts per token
constexpr int N_OUT        = 2048; // Expert intermediate dim
constexpr int K_IN         = 4096; // Model hidden dim (32 lanes x 128 floats = 16 tiles of 8 floats/lane)
static_assert(K_IN == 4096 && N_OUT % 4 == 0, "moe_12b_gemv assumes K_IN == 4096 and N_OUT % 4 == 0");
// Total active BF16 weights = 8 * 2048 * 4096 * 2 B = 128 MiB (2x L3 cache)

__host__ __device__ __forceinline__ uint16_t f2bf16(float f) {
    uint32_t u; memcpy(&u, &f, 4); return uint16_t(u >> 16);
}
__host__ __device__ __forceinline__ float bf162f(uint16_t b) {
    uint32_t u = uint32_t(b) << 16; float f; memcpy(&f, &u, 4); return f;
}

static inline bool try_pack_12b(uint16_t bf16, uint8_t base_exp, uint16_t &out_c12) {
    uint16_t sign = (bf16 >> 15) & 1u;
    uint16_t exp = (bf16 >> 7) & 0xFFu;
    uint16_t mant = bf16 & 0x7Fu;
    if (exp == 0 && mant == 0) {
        out_c12 = uint16_t((sign << 11) | (14u << 7));
        return true;
    }
    int delta = int(exp) - int(base_exp) + 6;
    if (delta >= 0 && delta <= 13) {
        out_c12 = uint16_t((sign << 11) | (uint16_t(delta) << 7) | mant);
        return true;
    }
    return false;
}

static inline uint16_t unpack_12b_bf16(uint32_t c12, uint32_t base_exp) {
    uint32_t sign = (c12 >> 11) & 1u;
    uint32_t code = (c12 >> 7) & 0xFu;
    uint32_t mant = c12 & 0x7Fu;
    uint32_t exp = (code == 14u) ? 0u : ((base_exp + code - 6u) & 0xFFu);
    return uint16_t((sign << 15) | (exp << 7) | mant);
}

static size_t run_exhaustive_codec_self_test() {
    size_t mismatches = 0;
    for (int be = 0; be < 256; ++be) {
        for (int b = 0; b < 65536; ++b) {
            uint16_t bf16 = static_cast<uint16_t>(b);
            uint16_t c12 = 0;
            if (try_pack_12b(bf16, static_cast<uint8_t>(be), c12)) {
                if (unpack_12b_bf16(c12, static_cast<uint32_t>(be)) != bf16) ++mismatches;
            }
        }
    }
    return mismatches;
}

__device__ __forceinline__ float unpack_12b(uint32_t c12, uint32_t base_exp) {
    uint32_t sign = (c12 >> 11) & 1u;
    uint32_t code = (c12 >> 7) & 0xFu;
    uint32_t mant = c12 & 0x7Fu;
    uint32_t exp = (code == 14u) ? 0u : ((base_exp + code - 6u) & 0xFFu);
    return __uint_as_float((sign << 31) | (exp << 23) | (mant << 16));
}

// Baseline: Uncompressed BF16 MoE Expert GEMV (Grid: (N_OUT/4, N_ACTIVE_EXP), Block: 128)
__global__ void moe_bf16_gemv(
    float *__restrict__ out,         // [N_ACTIVE_EXP, N_OUT]
    const uint16_t *__restrict__ W,  // [N_ACTIVE_EXP, N_OUT, K_IN]
    const float *__restrict__ x)     // [K_IN]
{
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp;
    int exp_id = blockIdx.y;
    if (row >= N_OUT) return;

    const uint16_t *w_row = W + ((size_t)exp_id * N_OUT + row) * K_IN;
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
    if (lane == 0) out[(size_t)exp_id * N_OUT + row] = sum;
}

// Coalesced 128-bit (uint4) 12-bit Exponent-Windowed BF16 MoE Expert GEMV with per-row raw fallback.
// Each group of 32 floats/lane (= 32 * 12 bits = 384 bits = 48 bytes = 3x uint4 per lane)
// replaces 4x uint4 (64 bytes) of BF16 -> 25% fewer 128-bit GDDR6 loads on compressed rows.
__global__ void moe_12b_gemv(
    float *__restrict__ out,              // [N_ACTIVE_EXP, N_OUT]
    const uint4 *__restrict__ W12,        // [N_ACTIVE_EXP, N_OUT, K_IN/1024, 3, 32] of uint4
    const uint8_t *__restrict__ be,       // [N_ACTIVE_EXP, N_OUT]
    const int32_t *__restrict__ raw_idx,  // [N_ACTIVE_EXP, N_OUT] (-1 if compressed, >=0 side index)
    const uint16_t *__restrict__ W_raw,   // [n_raw_rows, K_IN] compact raw-row side table
    const float *__restrict__ x)          // [K_IN]
{
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp;
    int exp_id = blockIdx.y;
    if (row >= N_OUT) return;

    size_t row_id = (size_t)exp_id * N_OUT + row;
    int32_t ridx = raw_idx[row_id];
    if (ridx >= 0) {
        // Uniform warp-wide fallback reading uncompressed BF16 from compact side table
        const uint16_t *w_row = W_raw + (size_t)ridx * K_IN;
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
        if (lane == 0) out[row_id] = sum;
        return;
    }

    uint32_t base_exp = be[row_id];
    const uint4 *w_row = W12 + row_id * (4 * 96); // 4 super-groups x 96 uint4

    float acc = 0.0f;
    for (int sg = 0; sg < 4; ++sg) {
        size_t base = (size_t)sg * 96 + lane;
        uint4 w0 = w_row[base + 0];
        uint4 w1 = w_row[base + 32];
        uint4 w2 = w_row[base + 64];
        uint32_t ww[12] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w, w2.x, w2.y, w2.z, w2.w};

        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            int g = sg * 4 + u;
            int off = (g * 32 + lane) * 8;
            float4 x0 = reinterpret_cast<const float4 *>(x + off)[0];
            float4 x1 = reinterpret_cast<const float4 *>(x + off + 4)[0];

            // 8 weights = 96 bits = 3 uint32 words starting at ww[u*3]
            uint32_t a = ww[u * 3 + 0];
            uint32_t b = ww[u * 3 + 1];
            uint32_t c = ww[u * 3 + 2];

            uint32_t c0 = a & 0xFFFu;
            uint32_t c1 = (a >> 12) & 0xFFFu;
            uint32_t c2 = ((a >> 24) | ((b & 0xFu) << 8)) & 0xFFFu;
            uint32_t c3 = (b >> 4) & 0xFFFu;
            uint32_t c4 = (b >> 16) & 0xFFFu;
            uint32_t c5 = ((b >> 28) | ((c & 0xFFu) << 4)) & 0xFFFu;
            uint32_t c6 = (c >> 8) & 0xFFFu;
            uint32_t c7 = (c >> 20) & 0xFFFu;

            acc = __fmaf_rn(x0.x, unpack_12b(c0, base_exp), acc);
            acc = __fmaf_rn(x0.y, unpack_12b(c1, base_exp), acc);
            acc = __fmaf_rn(x0.z, unpack_12b(c2, base_exp), acc);
            acc = __fmaf_rn(x0.w, unpack_12b(c3, base_exp), acc);
            acc = __fmaf_rn(x1.x, unpack_12b(c4, base_exp), acc);
            acc = __fmaf_rn(x1.y, unpack_12b(c5, base_exp), acc);
            acc = __fmaf_rn(x1.z, unpack_12b(c6, base_exp), acc);
            acc = __fmaf_rn(x1.w, unpack_12b(c7, base_exp), acc);
        }
    }
    float sum = warp_sum32(acc);
    if (lane == 0) out[row_id] = sum;
}

int main() {
    size_t codec_mismatches = run_exhaustive_codec_self_test();
    printf("MOE_12B_EXHAUSTIVE_CODEC: %zu/(65536*256) bit mismatches\n", codec_mismatches);

    size_t n_rows = (size_t)N_ACTIVE_EXP * N_OUT;
    size_t w_elems = n_rows * K_IN;
    std::vector<uint16_t> h_W(w_elems);
    std::vector<uint4> h_W12(n_rows * 4 * 96);
    std::vector<uint8_t> h_be(n_rows, 127);
    std::vector<int32_t> h_raw_idx(n_rows, -1);
    std::vector<uint16_t> h_W_raw;
    std::vector<float> h_x(K_IN);
    std::mt19937 rng(20261228u);
    std::uniform_real_distribution<float> dist_x(-3.5f, 3.5f);
    for (int i = 0; i < K_IN; ++i) h_x[i] = dist_x(rng);

    // Generate weights covering all 7 mantissa bits, both signs, signed zeros (+0.0/-0.0),
    // all 14 exponent codes, plus explicit wide-span outlier rows (~1%) to exercise per-row fallback.
    // Per-row base exponent is selected dynamically from each row's actual nonzero exponents.
    size_t weight_bit_mismatches = 0;
    size_t raw_rows = 0;
    for (size_t r = 0; r < n_rows; ++r) {
        uint8_t synth_center = uint8_t(115u + (r % 20u));
        int min_e = 256, max_e = -1;
        for (int k = 0; k < K_IN; ++k) {
            uint32_t rv = rng();
            uint16_t sign = uint16_t((rv >> 31) & 1u);
            uint16_t wb;
            if ((rv & 0x1Fu) == 0u) {
                wb = uint16_t(sign << 15); // exact +0.0 or -0.0
            } else {
                uint32_t delta = (rv >> 8) % 14u;
                uint16_t exp = uint16_t(int(synth_center) + int(delta) - 6);
                uint16_t mant = uint16_t((rv >> 16) & 0x7Fu);
                wb = uint16_t((sign << 15) | (exp << 7) | mant);
            }
            if ((r % 100u) == 13u && k == 0) wb = f2bf16(65536.0f); // wide-span outlier row (>14 binades)
            h_W[r * K_IN + k] = wb;
            if ((wb & 0x7FFFu) != 0) {
                int e = (wb >> 7) & 0xFF;
                if (e < min_e) min_e = e;
                if (e > max_e) max_e = e;
            }
        }
        uint8_t be = (max_e >= min_e) ? uint8_t(std::min(255, min_e + 6)) : uint8_t(127);
        h_be[r] = be;

        bool any_escape = false;
        for (int sg = 0; sg < 4; ++sg) {
            for (int lane = 0; lane < 32; ++lane) {
                uint32_t ww[12] = {};
                for (int u = 0; u < 4; ++u) {
                    int g = sg * 4 + u;
                    int off = (g * 32 + lane) * 8;
                    uint32_t c[8];
                    for (int j = 0; j < 8; ++j) {
                        uint16_t wb = h_W[r * K_IN + off + j];
                        uint16_t c12 = 0;
                        if (!try_pack_12b(wb, be, c12)) {
                            any_escape = true;
                        } else if (unpack_12b_bf16(c12, be) != wb) {
                            ++weight_bit_mismatches;
                        }
                        c[j] = c12;
                    }
                    ww[u * 3 + 0] = c[0] | (c[1] << 12) | ((c[2] & 0xFFu) << 24);
                    ww[u * 3 + 1] = (c[2] >> 8) | (c[3] << 4) | (c[4] << 16) | ((c[5] & 0xFu) << 28);
                    ww[u * 3 + 2] = (c[5] >> 4) | (c[6] << 8) | (c[7] << 20);
                }
                size_t base = r * (4 * 96) + (size_t)sg * 96 + lane;
                h_W12[base + 0]  = make_uint4(ww[0], ww[1], ww[2], ww[3]);
                h_W12[base + 32] = make_uint4(ww[4], ww[5], ww[6], ww[7]);
                h_W12[base + 64] = make_uint4(ww[8], ww[9], ww[10], ww[11]);
            }
        }
        if (any_escape) {
            h_raw_idx[r] = static_cast<int32_t>(raw_rows);
            size_t old_sz = h_W_raw.size();
            h_W_raw.resize(old_sz + K_IN);
            memcpy(h_W_raw.data() + old_sz, h_W.data() + r * K_IN, K_IN * sizeof(uint16_t));
            ++raw_rows;
        }
    }

    uint16_t *d_W, *d_W_raw = nullptr;
    uint4 *d_W12;
    uint8_t *d_be;
    int32_t *d_raw_idx;
    float *d_x, *d_out_bf16, *d_out_12b;
    CHECK_GPU(Malloc(&d_W, w_elems * sizeof(uint16_t)));
    CHECK_GPU(Malloc(&d_W12, h_W12.size() * sizeof(uint4)));
    CHECK_GPU(Malloc(&d_be, n_rows));
    CHECK_GPU(Malloc(&d_raw_idx, n_rows * sizeof(int32_t)));
    if (!h_W_raw.empty()) {
        CHECK_GPU(Malloc(&d_W_raw, h_W_raw.size() * sizeof(uint16_t)));
        CHECK_GPU(Memcpy(d_W_raw, h_W_raw.data(), h_W_raw.size() * sizeof(uint16_t), GPU(MemcpyHostToDevice)));
    }
    CHECK_GPU(Malloc(&d_x, K_IN * sizeof(float)));
    CHECK_GPU(Malloc(&d_out_bf16, n_rows * sizeof(float)));
    CHECK_GPU(Malloc(&d_out_12b, n_rows * sizeof(float)));
    // Pre-fill outputs with distinct byte patterns so unwritten rows always fail parity
    CHECK_GPU(Memset(d_out_bf16, 0x7F, n_rows * sizeof(float)));
    CHECK_GPU(Memset(d_out_12b, 0xFF, n_rows * sizeof(float)));

    CHECK_GPU(Memcpy(d_W, h_W.data(), w_elems * sizeof(uint16_t), GPU(MemcpyHostToDevice)));
    CHECK_GPU(Memcpy(d_W12, h_W12.data(), h_W12.size() * sizeof(uint4), GPU(MemcpyHostToDevice)));
    CHECK_GPU(Memcpy(d_be, h_be.data(), n_rows, GPU(MemcpyHostToDevice)));
    CHECK_GPU(Memcpy(d_raw_idx, h_raw_idx.data(), n_rows * sizeof(int32_t), GPU(MemcpyHostToDevice)));
    CHECK_GPU(Memcpy(d_x, h_x.data(), K_IN * sizeof(float), GPU(MemcpyHostToDevice)));

    dim3 grid(N_OUT / 4, N_ACTIVE_EXP);
    moe_bf16_gemv<<<grid, 128>>>(d_out_bf16, d_W, d_x);
    moe_12b_gemv<<<grid, 128>>>(d_out_12b, d_W12, d_be, d_raw_idx, d_W_raw, d_x);
    CHECK_GPU(DeviceSynchronize());

    std::vector<float> ob(n_rows), oz(n_rows);
    CHECK_GPU(Memcpy(ob.data(), d_out_bf16, n_rows * sizeof(float), GPU(MemcpyDeviceToHost)));
    CHECK_GPU(Memcpy(oz.data(), d_out_12b, n_rows * sizeof(float), GPU(MemcpyDeviceToHost)));

    // CPU reference with std::fmaf in the exact same column walk and 16/8/4/2/1 shuffle sum tree
    constexpr size_t CPU_CHECK_ROWS = 128;
    int cpu_mismatches = 0;
    for (size_t r = 0; r < CPU_CHECK_ROWS; ++r) {
        const uint16_t *w_row = h_W.data() + r * K_IN;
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
        if (memcmp(&lane_acc[0], &oz[r], sizeof(float)) != 0) ++cpu_mismatches;
    }

    int bit_mismatches = 0;
    for (size_t i = 0; i < n_rows; ++i)
        if (memcmp(&ob[i], &oz[i], sizeof(float)) != 0) ++bit_mismatches;

    auto bench_bf16 = [&]() {
        for (int w = 0; w < 10; ++w) moe_bf16_gemv<<<grid, 128>>>(d_out_bf16, d_W, d_x);
        CHECK_GPU(DeviceSynchronize());
        auto t0 = std::chrono::steady_clock::now();
        for (int it = 0; it < 50; ++it) moe_bf16_gemv<<<grid, 128>>>(d_out_bf16, d_W, d_x);
        CHECK_GPU(DeviceSynchronize());
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 50.0;
    };
    auto bench_12b = [&]() {
        for (int w = 0; w < 10; ++w) moe_12b_gemv<<<grid, 128>>>(d_out_12b, d_W12, d_be, d_raw_idx, d_W_raw, d_x);
        CHECK_GPU(DeviceSynchronize());
        auto t0 = std::chrono::steady_clock::now();
        for (int it = 0; it < 50; ++it) moe_12b_gemv<<<grid, 128>>>(d_out_12b, d_W12, d_be, d_raw_idx, d_W_raw, d_x);
        CHECK_GPU(DeviceSynchronize());
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 50.0;
    };

    double c1 = bench_bf16();
    double cand = bench_12b();
    double c2 = bench_bf16();

    double bf16_mib = double(w_elems * sizeof(uint16_t)) / (1024.0 * 1024.0);
    double net_mib = double(
        h_W12.size() * sizeof(uint4) +
        n_rows * (1 + sizeof(int32_t)) +
        h_W_raw.size() * sizeof(uint16_t)
    ) / (1024.0 * 1024.0);
    size_t expected_raw_rows = (n_rows + 86u) / 100u; // rows with r % 100 == 13
    int fallback_mismatch = (raw_rows != expected_raw_rows) ? 1 : 0;
    printf("MOE_12B_WEIGHT_ROUNDTRIP: %zu/%zu compressed weight bit mismatches\n", weight_bit_mismatches, (n_rows - raw_rows) * K_IN);
    printf("MOE_12B_CPU_REF: %d/%zu output bit mismatches vs CPU std::fmaf reference\n", cpu_mismatches, CPU_CHECK_ROWS);
    printf("MOE_12B_BIT_EXACT: %d/%zu output bit mismatches (raw_fallback_rows=%zu/%zu, %.2f%%, expected=%zu)\n",
           bit_mismatches, n_rows, raw_rows, n_rows, 100.0 * double(raw_rows) / double(n_rows), expected_raw_rows);
    printf("MOE_12B_WEIGHT_SIZE (synthetic fit fixture; >BF16 if fallback >25%%): %.2f MiB vs %.2f MiB BF16 (%.3fx)\n",
           net_mib, bf16_mib, bf16_mib / net_mib);
    printf("MOE_12B_ABA_8EXP: ctrl1=%.4f ms | moe12b=%.4f ms | ctrl2=%.4f ms (%.2fx vs ctrl mean)\n",
           c1, cand, c2, ((c1 + c2) * 0.5) / cand);
    return (codec_mismatches || bit_mismatches || weight_bit_mismatches || cpu_mismatches || fallback_mismatch) ? 1 : 0;
}
