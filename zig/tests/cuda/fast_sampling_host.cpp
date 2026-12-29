// TF_DSV41_CHOOSE kernels on the host beside the ones they stand in for: every output bit equal.
#include "kernel_warps_host.h"


// glue.cu's old kernel, cut out by the build
namespace dsv41_glue {
#include "glue_choose_old.cuh"
}  // namespace dsv41_glue
#include "deepseek_v41/choose_par.cuh"

namespace {

struct Rng {
    uint64_t s;
    uint32_t next() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return static_cast<uint32_t>(s >> 32); }
    int below(int n) { return static_cast<int>(next() % static_cast<uint32_t>(n)); }
    float unit() { return next() * 0x1p-32f; }
};
template <typename T> bool same(const T& a, const T& b) { return memcmp(&a, &b, sizeof(T)) == 0; }

enum Kind { SMOOTH, SKEWED, COARSE, TIED, ZEROS, NANS, PLUS_INF, MINUS_INF, KINDS };
float score(Rng& r, int kind) {
    const float g = (r.unit() + r.unit() + r.unit() - 1.5f) * 8.f;
    switch (kind) {
        case SKEWED: return r.below(400) ? -30.f + g * 0.01f : 20.f + g;
        case COARSE: return __uint_as_float(__float_as_uint(g) & 0xFFFF0000u);
        case TIED: return 1.25f;
        case ZEROS: { const int c = r.below(8); return c < 3 ? 0.f : c < 6 ? -0.f : -r.unit(); }
        case NANS: return r.below(3000) ? g : __uint_as_float(r.below(2) ? 0x7FC00000u : 0xFFC00001u);
        case PLUS_INF: return r.below(9000) ? g : INFINITY;
        case MINUS_INF: return r.below(3) ? -INFINITY : g;
        default: return g;
    }
}

}  // namespace

extern "C" int tf_choose_host(uint64_t seed, int k, int kind, int sorted, int* host_rows) {
    using namespace dsv41_glue;
    Rng r{seed * 0x9e3779b97f4a7c15ull | 1};
    const int n = 1 + r.below(7), W = r.below(6) ? 2 : 1;
    std::vector<float> g(static_cast<size_t>(W) * n * 2 * k);
    for (int w = 0; w < W; ++w) for (int i = 0; i < n; ++i) {
        std::vector<std::pair<float, int>> c(k);
        int id = w * 64640;
        for (auto& e : c) e = {kind == PLUS_INF && r.below(3) ? INFINITY : score(r, kind), id += 1 + r.below(50)};   // ties
        if (sorted) std::sort(c.begin(), c.end(), [](auto& a, auto& b) { return std::isnan(b.first) ? !std::isnan(a.first) : a.first > b.first; });
        float* row = &g[(static_cast<size_t>(w) * n + i) * 2 * k];
        for (int j = 0; j < k; ++j) { row[j] = c[j].first; row[k + j] = __int_as_float(c[j].second); }
    }
    const uint64_t key = (uint64_t(r.next()) << 32) | r.next();
    const long long pos0 = r.below(100000) - 5;                 // a segment's rows may start the gather below 0
    const double temp = r.below(8) ? 0.2 + 1.2 * r.unit() : r.below(2) ? 0.0 : 1e-9;
    const int top_k = r.below(4) ? 1 + r.below(k + 3) : 0, count = r.below(3) ? top_k : 0;
    const double top_p = r.below(3) ? 0.2 + 0.79 * r.unit() : r.below(2) ? 1.0 : 0.0;
    const double min_p = r.below(3) ? 0.0 : 0.3 * r.unit();
    std::vector<long long> want(n, -7), got(n, -7);
    warps::stuck = false;
    warps::launch(n, 1, 256, 0, [&] { vs_choose_kernel(g.data(), W, n, k, count, key, pos0, top_k, temp, top_p, min_p, want.data()); });
    warps::launch(n, 1, 256, 0, [&] { dsv41_vs_choose_par(g.data(), W, n, k, count, key, pos0, top_k, temp, top_p, min_p, got.data()); });
    for (long long v : want) *host_rows += v == -1;
    return warps::stuck ? 2 : want != got ? 3 : 0;
}
