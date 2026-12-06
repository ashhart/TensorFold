// fn_loop_cd (flashnext_loop.cu) against a float64 reference of vLLM's LoopCD-Hidden, plus identities and a planted control.
// Build: nvcc -std=c++17 -O3 --fmad=false --ftz=false --prec-div=true --prec-sqrt=true -arch=sm_121 -I<repo>/zig/kernels/cuda
#include "flashnext_loop.cu"
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { printf("CUDA %s at %d\n", cudaGetErrorString(e), __LINE__); return 2; } } while (0)

static float b2f(__nv_bfloat16 v) { return __bfloat162float(v); }

// The kernel's own fp32 op sequence for one element (no contraction: volatile intermediates), used for the bit-exact check
// at rms_match 0, where there is no reduction-order freedom.
static float h32(float mv, float rv, float omega) {
    volatile float d = mv - rv;
    volatile float p = omega * d;
    volatile float h = mv + p;
    return h;
}

static int run(int rows, int W, float omega, int rms_match, bool ref_is_m, std::vector<__nv_bfloat16>& m, std::vector<__nv_bfloat16>& r,
               std::vector<__nv_bfloat16>& out) {
    __nv_bfloat16 *dm, *dr;
    const size_t n = (size_t) rows * W;
    CK(cudaMalloc(&dm, n * 2));
    CK(cudaMalloc(&dr, n * 2));
    CK(cudaMemcpy(dm, m.data(), n * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dr, ref_is_m ? m.data() : r.data(), n * 2, cudaMemcpyHostToDevice));
    fn_loop_cd<<<dim3(rows, 1), 256>>>(dm, dr, omega, rms_match, W, 1e-6f);
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());
    out.resize(n);
    CK(cudaMemcpy(out.data(), dm, n * 2, cudaMemcpyDeviceToHost));
    cudaFree(dm);
    cudaFree(dr);
    return 0;
}

int main() {
    const int W = 4 * 2560;
    int fails = 0;
    std::mt19937 g(0x100bcd);
    std::normal_distribution<float> nd(0.f, 1.f);
    for (int rows : {1, 17, 128}) {
        std::vector<__nv_bfloat16> m((size_t) rows * W), r((size_t) rows * W), out;
        for (size_t i = 0; i < m.size(); ++i) {
            const float mv = nd(g) * 3.f * (i % 997 == 0 ? 40.f : 1.f);  // a few massive channels, as the HC streams have
            m[i] = __float2bfloat16_rn(mv);
            r[i] = __float2bfloat16_rn(mv + nd(g) * 0.5f);
        }
        for (float omega : {0.1f, 0.15f, 0.25f}) for (int rm : {1, 0}) for (int plant : {0, 1}) {
            if (run(rows, W, omega, rm, false, m, r, out)) return 2;
            // plant 1: score the same output against the reference at omega + 0.01; the bound must catch it (not vacuous)
            const double wo = (double) omega + (plant ? 0.01 : 0.0);
            size_t inexact = 0;
            double worst = 0;
            size_t bad = 0;
            for (int t = 0; t < rows; ++t) {
                double sm = 0, sh = 0;
                std::vector<double> h(W);
                for (int i = 0; i < W; ++i) {
                    const double mv = b2f(m[(size_t) t * W + i]), rv = b2f(r[(size_t) t * W + i]);
                    h[i] = mv + wo * (mv - rv);
                    sm += mv * mv;
                    sh += h[i] * h[i];
                }
                const double k = rm ? std::sqrt(sm / W + 1e-6) / std::sqrt(sh / W + 1e-6) : 1.0;
                for (int i = 0; i < W; ++i) {
                    const double mv = b2f(m[(size_t) t * W + i]), rv = b2f(r[(size_t) t * W + i]);
                    const double want = h[i] * k, got = b2f(out[(size_t) t * W + i]);
                    // bf16 output: half an ulp of rounding plus the fp32 path's few ulps, relative to |want|; plus the fp32
                    // path's rounding of its operands (|m| and |omega (m - ref)|, a few ulps each), which dominates when
                    // m + omega (m - ref) cancels to ~0 (fp32 h may then be exactly 0 while the float64 h is ~1e-9)
                    const double ops = k * (std::fabs(mv) + std::fabs(wo * (mv - rv)));
                    const double tol = std::fabs(want) * (0x1p-8 * 1.01 + 64 * 0x1p-24) + ops * 4 * 0x1p-24 + 0x1p-133;
                    if (!rm && !plant) {
                        const __nv_bfloat16 e = __float2bfloat16_rn(h32((float) mv, (float) rv, omega));
                        if (std::memcmp(&e, &out[(size_t) t * W + i], 2) != 0) ++inexact;
                    }
                    const double err = std::fabs(got - want);
                    if (err > tol) ++bad;
                    if (std::fabs(want) > 0) worst = std::fmax(worst, err / std::fabs(want));
                }
            }
            if (plant) {
                printf("%s rows %3d omega %.2f rms_match %d planted: scored at omega+0.01, %zu out of bound (must be > 0)\n", bad ? "PASS" : "FAIL", rows, omega, rm, bad);
                fails += bad == 0;
                continue;
            }
            printf("%s rows %3d omega %.2f rms_match %d: %zu out of bound, worst rel %.3g\n", bad ? "FAIL" : "PASS", rows, omega, rm, bad, worst);
            fails += bad != 0;
            if (!rm) {
                printf("%s rows %3d omega %.2f rms_match 0: %zu elements differ from the fp32 emulation (bit exact)\n", inexact ? "FAIL" : "PASS", rows, omega, inexact);
                fails += inexact != 0;
            }
        }
        // identities, bit for bit: ref == m (h == m, ratio exactly 1)
        if (run(rows, W, 0.15f, 1, true, m, r, out)) return 2;
        const bool same = std::memcmp(out.data(), m.data(), m.size() * 2) == 0;
        printf("%s rows %3d ref == m: output == input bit for bit\n", same ? "PASS" : "FAIL", rows);
        fails += !same;
        // planted control: omega 0.15 must move the rows (a no-op kernel would pass the identities)
        if (run(rows, W, 0.15f, 1, false, m, r, out)) return 2;
        const bool moved = std::memcmp(out.data(), m.data(), m.size() * 2) != 0;
        printf("%s rows %3d control: omega 0.15 changes the rows\n", moved ? "PASS" : "FAIL", rows);
        fails += !moved;
    }
    printf("%s fn_loop_cd: %d failing checks\n", fails ? "FAIL" : "PASS", fails);
    return fails ? 1 : 0;
}
