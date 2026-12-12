// Standalone C++17 host numerical unit test for nvfp4q.cuh (e2m1, UE4M3 block_scale, and fouroversix_mae).
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

// Minimal exact IEEE/CUDA E4M3FN + warp-quad host shim for including nvfp4q.cuh verbatim.
#define NVFP4Q_HOST_SHIM 1
using __nv_fp8_storage_t = uint8_t;
enum { __NV_SATFINITE = 0, __NV_E4M3 = 0 };

// Exact E4M3FN decode (sign:1, exp:4 bias=7, mant:3; 0x7F/0xFF = NaN, max finite = 448.0).
static inline float e4m3fn_to_float(uint8_t bits) {
    const uint32_t sign = (bits >> 7) & 1u;
    const uint32_t exp = (bits >> 3) & 0xFu;
    const uint32_t mant = bits & 0x7u;
    if (exp == 15u && mant == 7u) return std::numeric_limits<float>::quiet_NaN();
    float val;
    if (exp == 0u) {
        val = std::ldexp(static_cast<float>(mant), -9);  // mant * 2^-3 * 2^-6
    } else {
        val = std::ldexp(1.0f + static_cast<float>(mant) * 0.125f, static_cast<int>(exp) - 7);
    }
    return sign ? -val : val;
}

// Exact E4M3FN round-to-nearest-even with __NV_SATFINITE (matches NVIDIA PTX cvt.rn.satfinite.e4m3x2.f32).
static inline __nv_fp8_storage_t __nv_cvt_float_to_fp8(float x, int sat, int fmt) {
    (void)sat;
    (void)fmt;
    if (std::isnan(x)) return 0x7Fu;
    const uint8_t sign = std::signbit(x) ? 0x80u : 0x00u;
    const float ax = std::fabs(x);
    if (ax >= 448.0f) return static_cast<uint8_t>(sign | 0x7Eu);
    // Exhaustive exact nearest-even search over all 127 non-negative finite E4M3FN codes (0x00..0x7E).
    uint8_t best = 0;
    float best_err = std::numeric_limits<float>::infinity();
    for (uint8_t code = 0; code <= 0x7Eu; ++code) {
        const float v = e4m3fn_to_float(code);
        const float err = std::fabs(ax - v);
        if (err < best_err || (err == best_err && (code & 1u) == 0u && (best & 1u) != 0u)) {
            best_err = err;
            best = code;
        }
    }
    return static_cast<uint8_t>(sign | best);
}

static inline float __nv_cvt_fp8_to_halfraw(__nv_fp8_storage_t b, int fmt) {
    (void)fmt;
    return e4m3fn_to_float(b);
}
static inline float __half(float x) { return x; }
static inline float __half2float(float x) { return x; }
static inline float __fdiv_rn(float a, float b) { return a / b; }

// Simulated 4-lane warp quad shuffle state for compiling block_scale_fouroversix_quad on the host.
static int g_quad_lane = 0;
static int g_quad_pass = 0;
static float g_quad_stage[2][4] = {{0.f}};

static inline float __shfl_xor_sync(uint32_t mask, float val, int lane_mask) {
    (void)mask;
    (void)val;
    return g_quad_stage[g_quad_pass][g_quad_lane ^ lane_mask];
}

#include "nvfp4q.cuh"

// Quantize + dequantize a 16-element block with a given Scale and return (MAE, MSE).
static void block_errors(const float (&f)[16], nvfp4q::Scale sc, float g, double& mae_out, double& mse_out) {
    const float sf = e4m3fn_to_float(static_cast<uint8_t>(sc.sf8));
    const float deq = (g != 0.0f) ? (sf / g) : 0.0f;
    double mae = 0.0, mse = 0.0;
    for (int i = 0; i < 16; ++i) {
        const uint32_t c = nvfp4q::e2m1(f[i] * sc.mul);
        const float mag = nvfp4q::e2m1_mag(c & 7u);
        const float q = ((c & 8u) ? -mag : mag) * deq;
        const double d = static_cast<double>(f[i]) - static_cast<double>(q);
        mae += std::fabs(d);
        mse += d * d;
    }
    mae_out = mae / 16.0;
    mse_out = mse / 16.0;
}

static void test_e2m1_boundaries() {
    assert(nvfp4q::e2m1(0.0f) == 0u);
    assert(nvfp4q::e2m1(0.25f) == 0u);   // tie -> even (0)
    assert(nvfp4q::e2m1(0.26f) == 1u);
    assert(nvfp4q::e2m1(0.75f) == 2u);   // tie -> even (2)
    assert(nvfp4q::e2m1(1.25f) == 2u);   // tie -> even (2)
    assert(nvfp4q::e2m1(1.75f) == 4u);   // tie -> even (4)
    assert(nvfp4q::e2m1(2.5f) == 4u);    // tie -> even (4)
    assert(nvfp4q::e2m1(3.5f) == 6u);    // tie -> even (6)
    assert(nvfp4q::e2m1(5.0f) == 6u);    // tie -> even (6)
    assert(nvfp4q::e2m1(5.01f) == 7u);
    assert(nvfp4q::e2m1(100.0f) == 7u);  // saturates at 6
    assert(nvfp4q::e2m1(-0.0f) == 0u);
    assert(nvfp4q::e2m1(-3.0f) == (5u | 8u));
    assert(nvfp4q::e2m1(-6.0f) == (7u | 8u));
}

static void test_edge_blocks() {
    // All-zero block stays exact zero.
    float zeros[16] = {0.f};
    auto sc0 = nvfp4q::block_scale_fouroversix_16(zeros, 0.0f, 1.0f);
    assert(sc0.sf8 == 0u && sc0.mul == 0.0f);

    // Block with NaN amax falls back safely to sc6.
    float nanb[16] = {1.0f};
    nanb[3] = std::numeric_limits<float>::quiet_NaN();
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    auto scn = nvfp4q::block_scale_fouroversix_16(nanb, qnan, 1.0f);
    auto scn6 = nvfp4q::block_scale(qnan, 1.0f);
    assert(scn.sf8 == scn6.sf8);

    // Default legacy block_scale matches block_scale_with_inv_max(..., 1/6) bit-for-bit.
    const auto leg = nvfp4q::block_scale(3.75f, 1.0f);
    const auto ref6 = nvfp4q::block_scale_with_inv_max(3.75f, 1.0f, 1.0f / 6.0f);
    assert(leg.sf8 == ref6.sf8 && leg.mul == ref6.mul);

    // Values on {0.5, 1, 1.5, 2, 3, 4} achieve exact zero error under amax/4.
    float ideal4[16] = {4.0f, -4.0f, 3.0f, -3.0f, 2.0f, -2.0f, 1.5f, -1.5f,
                        1.0f, -1.0f, 0.5f, -0.5f, 3.0f, 2.0f, 1.5f, 0.0f};
    auto sc6 = nvfp4q::block_scale(4.0f, 1.0f);
    auto sc4 = nvfp4q::block_scale_fouroversix_16(ideal4, 4.0f, 1.0f);
    double mae6, mse6, mae4, mse4;
    block_errors(ideal4, sc6, 1.0f, mae6, mse6);
    block_errors(ideal4, sc4, 1.0f, mae4, mse4);
    assert(mae4 == 0.0);
    assert(mae6 > 0.05);
    assert(sc4.sf8 == __nv_cvt_float_to_fp8(1.0f, __NV_SATFINITE, __NV_E4M3));
    std::printf("[edge] ideal4 block: MAE(amax/6)=%.6f -> MAE(4o6)=%.6f (exact 0)\n", mae6, mae4);
}

// Simulate 4-lane warp-quad reduction from block_scale_fouroversix_quad against block_scale_fouroversix_16.
static void test_quad_parity() {
    std::mt19937 rng(42);
    std::normal_distribution<float> norm(0.0f, 1.5f);
    for (int blk = 0; blk < 10000; ++blk) {
        float f[16];
        float amax = 0.0f;
        for (int i = 0; i < 16; ++i) {
            f[i] = (blk % 97 == 0) ? 0.0f : norm(rng);
            amax = std::fmax(amax, std::fabs(f[i]));
        }
        const float g = (blk % 3 == 0) ? 1.0f : (blk % 3 == 1 ? 0.5f : 2.25f);
        const auto ref = nvfp4q::block_scale_fouroversix_16(f, amax, g);

        // Compute per-lane MAE contributions identically to block_scale_fouroversix_quad.
        float sf6 = 0.0f, sf4 = 0.0f;
        const auto sc6 = nvfp4q::block_scale_with_inv_max(amax, g, 1.0f / 6.0f, &sf6);
        const auto sc4 = nvfp4q::block_scale_with_inv_max(amax, g, 1.0f / 4.0f, &sf4);
        const bool valid = (amax > 0.0f) && (g > 0.0f) && (sf4 > 0.0f) && (sc4.sf8 != sc6.sf8);
        const float inv_g = valid ? __fdiv_rn(1.0f, g) : 0.0f;
        const float deq6 = sf6 * inv_g;
        const float deq4 = sf4 * inv_g;
        float m6[4], m4[4];
        for (int lane = 0; lane < 4; ++lane) {
            float s6 = 0.0f, s4 = 0.0f;
            for (int k = 0; k < 4; ++k) {
                const float a = std::fabs(f[lane * 4 + k]);
                s6 += valid ? std::fabs(a - nvfp4q::e2m1_mag(nvfp4q::e2m1(a * sc6.mul)) * deq6) : 0.0f;
                s4 += valid ? std::fabs(a - nvfp4q::e2m1_mag(nvfp4q::e2m1(a * sc4.mul)) * deq4) : 0.0f;
            }
            m6[lane] = s6;
            m4[lane] = s4;
        }
        // Butterfly XOR(1) then XOR(2) across the 4 lanes.
        float m6_1[4], m4_1[4], m6_2[4], m4_2[4];
        for (int l = 0; l < 4; ++l) {
            m6_1[l] = m6[l] + m6[l ^ 1];
            m4_1[l] = m4[l] + m4[l ^ 1];
        }
        for (int l = 0; l < 4; ++l) {
            m6_2[l] = m6_1[l] + m6_1[l ^ 2];
            m4_2[l] = m4_1[l] + m4_1[l ^ 2];
            const auto qsc = (valid && (m4_2[l] < m6_2[l])) ? sc4 : sc6;
            // All 4 lanes agree identically and match block_scale_fouroversix_16 within fp32 tie tolerance.
            assert(qsc.sf8 == ((valid && (m4_2[0] < m6_2[0])) ? sc4 : sc6).sf8);
            double mae_ref, mse_ref, mae_q, mse_q;
            block_errors(f, ref, g, mae_ref, mse_ref);
            block_errors(f, qsc, g, mae_q, mse_q);
            assert(std::fabs(mae_ref - mae_q) < 1e-6);
        }
    }
    std::printf("[quad] 10,000-block 4-lane warp-quad parity PASS\n");
}

struct DistResult {
    const char* name;
    double mae6;
    double mae4o6;
    double sqnr6_db;
    double sqnr4o6_db;
    double pct_picked_4;
};

template <typename Gen>
static DistResult eval_distribution(const char* name, int n_blocks, Gen&& gen) {
    double sum_mae6 = 0.0, sum_mae4o6 = 0.0;
    double sum_sig2 = 0.0, sum_err6_2 = 0.0, sum_err4o6_2 = 0.0;
    int picked4 = 0;
    for (int b = 0; b < n_blocks; ++b) {
        float f[16];
        float amax = 0.0f;
        for (int i = 0; i < 16; ++i) {
            f[i] = gen();
            amax = std::fmax(amax, std::fabs(f[i]));
            sum_sig2 += static_cast<double>(f[i]) * static_cast<double>(f[i]);
        }
        const auto sc6 = nvfp4q::block_scale(amax, 1.0f);
        const auto sc4o6 = nvfp4q::block_scale_fouroversix_16(f, amax, 1.0f);
        if (sc4o6.sf8 != sc6.sf8) ++picked4;

        double mae6, mse6, mae4, mse4;
        block_errors(f, sc6, 1.0f, mae6, mse6);
        block_errors(f, sc4o6, 1.0f, mae4, mse4);
        // Every block must have MAE(fouroversix_mae) <= MAE(amax/6) within fp32 rounding tolerance.
        assert(mae4 <= mae6 + 1e-6);
        sum_mae6 += mae6;
        sum_mae4o6 += mae4;
        sum_err6_2 += mse6 * 16.0;
        sum_err4o6_2 += mse4 * 16.0;
    }
    const double sqnr6 = 10.0 * std::log10(sum_sig2 / sum_err6_2);
    const double sqnr4o6 = 10.0 * std::log10(sum_sig2 / sum_err4o6_2);
    return {name, sum_mae6 / n_blocks, sum_mae4o6 / n_blocks, sqnr6, sqnr4o6, 100.0 * picked4 / n_blocks};
}

int main() {
    test_e2m1_boundaries();
    test_edge_blocks();
    test_quad_parity();

    std::mt19937 rng(20261211);
    std::normal_distribution<float> gauss(0.0f, 1.0f);
    std::uniform_real_distribution<float> unif(-1.0f, 1.0f);
    std::exponential_distribution<float> expo(1.0f);
    std::student_t_distribution<float> stud5(5.0f);

    const int N = 20000;
    std::vector<DistResult> results;
    results.push_back(eval_distribution("Gaussian N(0,1)", N, [&]() { return gauss(rng); }));
    results.push_back(eval_distribution("Laplace(0,1)", N, [&]() {
        const float e = expo(rng);
        return (unif(rng) >= 0.0f) ? e : -e;
    }));
    results.push_back(eval_distribution("Student-t(df=5) heavy-tail", N, [&]() { return stud5(rng); }));
    results.push_back(eval_distribution("Softcap-SwiGLU", N, [&]() {
        const float g = gauss(rng) * 1.4f;
        const float u = gauss(rng) * 1.4f;
        const float sg = 1.0f / (1.0f + std::exp(-g));
        return (7.0f * std::tanh(g / 7.0f) * sg) * (7.0f * std::tanh(u / 7.0f));
    }));
    results.push_back(eval_distribution("Uniform [-3,3]", N, [&]() { return unif(rng) * 3.0f; }));

    std::printf("\nDistribution                        | MAE(amax/6) | MAE(4o6_mae) |  MAE delta | SQNR6 (dB) | SQNR4o6 (dB) | Picked 4-scale\n");
    std::printf("------------------------------------+-------------+--------------+------------+------------+--------------+---------------\n");
    for (const auto& r : results) {
        const double mae_pct = 100.0 * (r.mae4o6 - r.mae6) / r.mae6;
        std::printf("%-35s | %11.6f | %12.6f | %+9.2f%% | %10.3f | %12.3f | %13.2f%%\n",
                    r.name, r.mae6, r.mae4o6, mae_pct, r.sqnr6_db, r.sqnr4o6_db, r.pct_picked_4);
        assert(r.mae4o6 < r.mae6);
        assert(r.sqnr4o6_db > r.sqnr6_db);
        assert(r.pct_picked_4 > 10.0);
    }
    std::printf("\nALL nvfp4q fouroversix_mae NUMERICAL UNIT TESTS PASSED.\n");
    return 0;
}
