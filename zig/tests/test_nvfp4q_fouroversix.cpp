// Standalone C++17 host numerical unit test for nvfp4q.cuh (e2m1, UE4M3 block_scale, and fouroversix_mae).
#undef NDEBUG  // asserts run in every mode; build: zig c++ -std=c++17 -O1 -I zig/kernels/cuda (this file)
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

static inline bool same_bits(float a, float b) {
    if (std::isnan(a) || std::isnan(b)) return std::isnan(a) && std::isnan(b);
    uint32_t x, y;
    std::memcpy(&x, &a, 4);
    std::memcpy(&y, &b, 4);
    return x == y;
}

// One 4-lane quad on the host: call k of a lane must offer its staged value under the expected mask.
struct QuadShim {
    int lane = 0;
    int call = 0;
    int fault = 0;  // a control: 1 folds the second stage with the xor-1 lane, 2 feeds the mae4 folds the mae6 stages
    int bad = 0;
    float local6[4], fold6[4], local4[4], fold4[4];
};
static QuadShim g_quad;

static inline float __shfl_xor_sync(uint32_t mask, float val, int lane_mask) {
    static const int want_mask[4] = {1, 2, 1, 2};
    QuadShim& q = g_quad;
    const float* offer[4] = {q.local6, q.fold6, q.local4, q.fold4};
    const int k = q.call++;
    if (k > 3 || mask != 0xffffffffu || lane_mask != want_mask[k] || !same_bits(val, offer[k][q.lane])) {
        ++q.bad;
        return 0.0f;
    }
    const int partner = (q.fault == 1 && k % 2 == 1) ? (q.lane ^ 1) : (q.lane ^ lane_mask);
    return (q.fault == 2 && k >= 2) ? offer[k - 2][partner] : offer[k][partner];
}

#include "nvfp4q.cuh"

// main's block_scale before the helper split, frozen as the legacy oracle: amax/6, E4M3 with SATFINITE, then g / sf.
static nvfp4q::Scale legacy_block_scale(float amax, float g) {
    const __nv_fp8_storage_t sf8 = __nv_cvt_float_to_fp8(g * (amax * (1.0f / 6.0f)), __NV_SATFINITE, __NV_E4M3);
    const float sf = __half2float(__half(__nv_cvt_fp8_to_halfraw(sf8, __NV_E4M3)));
    return {static_cast<uint32_t>(sf8), sf != 0.0f ? __fdiv_rn(g, sf) : 0.0f};
}

// The same frozen expression for either candidate divisor, with the decoded scale; independent of the header's helpers.
static nvfp4q::Scale oracle_scale(float amax, float g, float inv_max, float& sf) {
    const __nv_fp8_storage_t sf8 = __nv_cvt_float_to_fp8(g * (amax * inv_max), __NV_SATFINITE, __NV_E4M3);
    sf = e4m3fn_to_float(sf8);
    return {static_cast<uint32_t>(sf8), sf != 0.0f ? g / sf : 0.0f};
}

// The nearest e2m1 magnitude by search (ties to the even code), saturating at 6, as a value.
static float oracle_e2m1_value(float a) {
    static const float grid[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    int best = 0;
    for (int c = 1; c < 8; ++c) {
        const float d = std::fabs(a - grid[c]), e = std::fabs(a - grid[best]);
        if (d < e || (d == e && c % 2 == 0)) best = c;
    }
    return grid[best];
}

static uint32_t oracle_e2m1_code(float v) {
    static const float grid[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const float m = oracle_e2m1_value(std::fabs(v));
    uint32_t c = 0;
    while (grid[c] != m) ++c;
    return (v < 0.0f && c != 0) ? (c | 8u) : c;
}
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

// block_scale against the frozen legacy expression: a log sweep, random pairs, underflow, saturation, zero and NaN.
static void test_legacy_oracle() {
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> e(-30.0f, 30.0f);
    std::vector<std::pair<float, float>> cases;
    for (int i = 0; i < 4000; ++i) cases.push_back({std::ldexp(1.0f + (i % 97) / 97.0f, i / 97 - 20), 1.0f});
    for (int i = 0; i < 20000; ++i) cases.push_back({std::exp2(e(rng)), std::exp2(e(rng) / 3.0f)});
    const float nan = std::numeric_limits<float>::quiet_NaN(), inf = std::numeric_limits<float>::infinity();
    for (float g : {1.0f, 0.5f, 2.25f, 0.0f, -1.0f, nan}) {
        for (float amax : {0.0f, -0.0f, 1e-30f, 1e-9f, 0.01f, 3.75f, 6.0f, 2688.0f, 1e6f, 1e30f, inf, nan}) {
            cases.push_back({amax, g});
        }
    }
    int seen = 0;
    for (const auto& c : cases) {
        const auto got = nvfp4q::block_scale(c.first, c.second);
        const auto want = legacy_block_scale(c.first, c.second);
        assert(got.sf8 == want.sf8 && same_bits(got.mul, want.mul));
        ++seen;
    }
    std::printf("[legacy] block_scale equals the frozen legacy expression on %d (amax, g) cases\n", seen);
}

// The header's e2m1 against the search oracle over a dense sweep, both signs, with every rounding tie.
static void test_e2m1_oracle() {
    int seen = 0;
    for (int i = -40000; i <= 40000; ++i) {
        const float v = i / 4096.0f;
        assert(nvfp4q::e2m1(v) == oracle_e2m1_code(v));
        ++seen;
    }
    for (float tie : {0.25f, 0.75f, 1.25f, 1.75f, 2.5f, 3.5f, 5.0f}) {
        assert(nvfp4q::e2m1(tie) == oracle_e2m1_code(tie) && nvfp4q::e2m1(-tie) == oracle_e2m1_code(-tie));
    }
    std::printf("[e2m1] %d values and the seven ties match the search oracle\n", seen);
}

struct QuadRun {
    int blocks = 0;
    int mismatches = 0;
    int bad_calls = 0;
};

// One block through the actual quad helper on all four lanes against an independent quad-order oracle.
static void quad_block(const float (&f)[16], float amax, float g, QuadRun& run, bool serial) {
    float sf6 = 0.0f, sf4 = 0.0f;
    const auto sc6 = oracle_scale(amax, g, 1.0f / 6.0f, sf6);
    const auto sc4 = oracle_scale(amax, g, 1.0f / 4.0f, sf4);
    const bool valid = (amax > 0.0f) && (g > 0.0f) && (sf4 > 0.0f) && (sc4.sf8 != sc6.sf8);
    const float deq6 = valid ? sf6 * (1.0f / g) : 0.0f, deq4 = valid ? sf4 * (1.0f / g) : 0.0f;
    QuadShim& q = g_quad;
    for (int l = 0; l < 4; ++l) {
        float m6 = 0.0f, m4 = 0.0f;
        for (int k = 0; k < 4; ++k) {
            const float a = std::fabs(f[l * 4 + k]);
            const float e6 = std::fabs(a - oracle_e2m1_value(a * sc6.mul) * deq6);
            const float e4 = std::fabs(a - oracle_e2m1_value(a * sc4.mul) * deq4);
            m6 = k == 0 ? e6 : m6 + e6;
            m4 = k == 0 ? e4 : m4 + e4;
        }
        q.local6[l] = valid ? m6 : 0.0f;
        q.local4[l] = valid ? m4 : 0.0f;
    }
    for (int l = 0; l < 4; ++l) {
        q.fold6[l] = q.local6[l] + q.local6[l ^ 1];
        q.fold4[l] = q.local4[l] + q.local4[l ^ 1];
    }
    const bool four = valid && (q.fold4[0] + q.fold4[2] < q.fold6[0] + q.fold6[2]);
    const auto want = four ? sc4 : sc6;
    for (int l = 0; l < 4; ++l) {
        q.lane = l;
        q.call = 0;
        const float* v = f + l * 4;
        const auto got = nvfp4q::block_scale_fouroversix_quad(v[0], v[1], v[2], v[3], amax, g);
        if (q.call != 4) ++q.bad;
        if (got.sf8 != want.sf8 || !same_bits(got.mul, want.mul)) ++run.mismatches;
    }
    ++run.blocks;
    if (!serial || !valid) return;
    double mae_s, mse_s, mae_q, mse_q;
    block_errors(f, nvfp4q::block_scale_fouroversix_16(f, amax, g), g, mae_s, mse_s);
    block_errors(f, want, g, mae_q, mse_q);
    assert(std::fabs(mae_s - mae_q) < 1e-6);  // the serial and quad sums may round a near tie apart
}

// Random blocks plus tie-to-six, all-zero, nonpositive or NaN scale and near-threshold blocks; `fault` is a control.
static QuadRun run_quad_cases(int fault) {
    g_quad = QuadShim{};
    g_quad.fault = fault;
    QuadRun run;
    std::mt19937 rng(42);
    std::normal_distribution<float> norm(0.0f, 1.5f);
    for (int blk = 0; blk < 10000; ++blk) {
        float f[16];
        float amax = 0.0f;
        for (int i = 0; i < 16; ++i) {
            f[i] = (blk % 97 == 0) ? 0.0f : norm(rng);
            amax = std::fmax(amax, std::fabs(f[i]));
        }
        quad_block(f, amax, (blk % 3 == 0) ? 1.0f : (blk % 3 == 1 ? 0.5f : 2.25f), run, fault == 0);
    }
    const float tie6[16] = {6.0f, 3.0f, 1.5f};  // both scales are exact here: an equal MAE keeps amax/6
    const float zeros[16] = {0.0f};
    const float nan = std::numeric_limits<float>::quiet_NaN();
    for (float g : {1.0f, 0.0f, -1.0f}) quad_block(tie6, 6.0f, g, run, false);
    quad_block(zeros, 0.0f, 1.0f, run, false);
    quad_block(tie6, nan, 1.0f, run, false);
    for (int s = 0; s < 64; ++s) {
        float f[16];
        const float th[7] = {0.25f, 0.75f, 1.25f, 1.75f, 2.5f, 3.5f, 5.0f};
        for (int i = 0; i < 16; ++i) {
            const float near = std::nextafter(th[(i + s) % 7], (i + s) % 2 ? 0.0f : 9.0f);
            f[i] = s % 2 ? -near : near;
        }
        f[0] = 6.0f;
        quad_block(f, 6.0f, 1.0f, run, false);
    }
    run.bad_calls = g_quad.bad;
    return run;
}

static void test_quad_helper() {
    const auto ok = run_quad_cases(0);
    assert(ok.mismatches == 0 && ok.bad_calls == 0);
    std::printf("[quad] actual helper on 4 lanes: %d blocks equal the quad-order oracle\n", ok.blocks);
    for (int fault : {1, 2}) {
        const auto c = run_quad_cases(fault);
        assert(c.mismatches + c.bad_calls > 0);
        std::printf("[quad] wrong-shuffle control %d caught: %d lanes, %d calls\n", fault, c.mismatches, c.bad_calls);
    }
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
    test_e2m1_oracle();
    test_legacy_oracle();
    test_edge_blocks();
    test_quad_helper();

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
