// Runs shipped int8_gs64 CUDA bodies against an FP64 reference; PTX leaves intra-MMA rounding unspecified.
#include "utq_gs64_fibers.h"

// The PTX m16n8k16 .bf16 fragment, cp.async, and ldmatrix.x4 host replay helpers.
struct int2 { int x, y; };
static inline int2 make_int2(int x, int y) { return {x, y}; }
struct __nv_bfloat162 { __nv_bfloat16 x, y; };
static inline __nv_bfloat162 __floats2bfloat162_rn(float a, float b) {
    return {__float2bfloat16_rn(a), __float2bfloat16_rn(b)};
}
namespace qmm_frag {
static inline int2 tile_of(int b, int M, int N, int BM, int BN, int group) {
    const int rows_t = (M + BM - 1) / BM, cols_t = (N + BN - 1) / BN, band = group * cols_t;
    const int first = b / band * group, in_band = b % band, height = std::min(group, rows_t - first);
    return make_int2((first + in_band % height) * BM, in_band / height * BN);
}
static inline void cp16z(void* dst, const void* src, bool pred) {
    if (pred) memcpy(dst, src, 16);
    else memset(dst, 0, 16);
}
static inline void commit() {}
template <int N>
static inline void wait() {}
static inline void ldmatrix4(uint32_t (&r)[4], const void* p) {
    const uintptr_t addr = reinterpret_cast<uintptr_t>(p);
    const uint32_t mine[2] = {uint32_t(addr), uint32_t(addr >> 32)};
    const unsigned slot = fiber::share(mine, 2);
    threadIdx = {unsigned(fiber::now), 0, 0};
    const int base = fiber::now & ~31, lane = fiber::now & 31;
    const int g = lane >> 2, tg = lane & 3;
    for (int m = 0; m < 4; ++m) {
        const uint32_t* peer = fiber::cells[base + m * 8 + g][slot];
        const uintptr_t peer_addr = uintptr_t(peer[0]) | (uintptr_t(peer[1]) << 32);
        memcpy(&r[m], reinterpret_cast<const uint8_t*>(peer_addr) + tg * 4, 4);
    }
}
static void mma(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    const uint32_t mine[6] = {a[0], a[1], a[2], a[3], b0, b1};
    const unsigned slot = fiber::share(mine, 6);
    threadIdx = {unsigned(fiber::now), 0, 0};
    const int base = fiber::now & ~31, lane = fiber::now & 31;
    const auto half = [](uint32_t reg, int k) { return double(__bfloat162float({uint16_t(k & 1 ? reg >> 16 : reg)})); };
    for (int i = 0; i < 4; ++i) {
        const int row = (lane >> 2) + (i >= 2 ? 8 : 0), col = (lane & 3) * 2 + (i & 1);
        double sum = d[i];
        for (int k = 0; k < 16; ++k) {
            const uint32_t* pa = fiber::cells[base + (row & 7) * 4 + (k & 7) / 2][slot];
            const uint32_t* pb = fiber::cells[base + col * 4 + (k & 7) / 2][slot];
            sum += half(pa[(row >= 8) + (k >= 8) * 2], k) * half(pb[4 + (k >= 8)], k);
        }
        d[i] = float(sum);
    }
}
}  // namespace qmm_frag

#include "utq_gs64.inc"

struct Shape { unsigned n, k; };
struct Data {
    unsigned m, n, k;
    std::vector<uint4> w, x;  // uint4 storage keeps the launch alignment
    std::vector<__half> s;
    std::vector<__nv_bfloat16> y;
    std::vector<float> partial;
    const int8_t* wp;
    const __nv_bfloat16* xp;
};
static Data d;
static unsigned split;
static void run_plain() { utq_int8_gs64_bf16(d.wp, d.s.data(), d.xp, d.y.data(), d.m, d.n, d.k); }
static void run_split() { utq_int8_gs64_splitk(d.wp, d.s.data(), d.xp, d.partial.data(), d.m, d.n, d.k); }
static void run_reduce() { utq_int8_gs64_splitk_reduce(d.partial.data(), d.y.data(), d.m * d.n, split); }
static void run_tile() { utq_int8_gs64_tc_bf16(d.wp, d.s.data(), d.xp, d.y.data(), d.m, d.n, d.k); }

static unsigned up(unsigned a, unsigned b) { return 1 + (a - 1) / b; }
static const uint16_t untouched = 0x7fa5;  // a NaN no kernel writes
static std::mt19937 rng(20140);

// Runs the whole grid, or for a large one its corners and a random sample of blocks.
static void launch(Dim grid, void (*f)(), size_t limit, unsigned threads = 128) {
    gridDim = grid;
    blockDim = {threads, 1, 1};
    const size_t total = size_t(grid.x) * grid.y * grid.z;
    const auto one = [&](size_t i) {
        blockIdx = {unsigned(i % grid.x), unsigned(i / grid.x % grid.y), unsigned(i / grid.x / grid.y)};
        fiber::block(f);
    };
    if (total <= limit) {
        for (size_t i = 0; i < total; ++i) one(i);
        return;
    }
    one(0), one(grid.x - 1), one(total - grid.x), one(total - 1);
    for (size_t i = 4; i < limit; ++i) one(rng() % total);
}

static void fill(unsigned m, unsigned n, unsigned k, unsigned shift) {
    d.m = m, d.n = n, d.k = k;
    d.w.assign(size_t(n) * k / 16 + 1, {});
    d.x.assign(size_t(m) * k / 8 + 1, {});
    d.s.resize(size_t(n) * k / 64);
    d.y.assign(size_t(m) * n, {untouched});
    int8_t* w = reinterpret_cast<int8_t*>(d.w.data()) + shift;
    __nv_bfloat16* x = reinterpret_cast<__nv_bfloat16*>(d.x.data()) + shift;
    d.wp = w, d.xp = x;
    for (size_t i = 0; i < size_t(n) * k; ++i) w[i] = int8_t(rng() >> 24);  // includes -128
    for (auto& s : d.s) {
        const float v = 1.0f + float(rng() & 1023) / 1024.0f;
        s = {bits_as<uint16_t>(_Float16(ldexpf(v, -int(rng() % 6) - 8)))};
    }
    // Activations span 2^-12 to 2^3 with both signs, zeros and full significands.
    for (size_t i = 0; i < size_t(m) * k; ++i) {
        const uint32_t r = rng();
        x[i] = {uint16_t(r % 61 == 0 ? 0 : ((r >> 31) << 15) | ((115 + (r >> 8) % 16) << 7) | (r & 127))};
    }
}

static double exact(size_t m, size_t n, double& magnitude) {
    double sum = 0;
    magnitude = 0;
    for (size_t k = 0; k < d.k; ++k) {
        const double v = double(__bfloat162float(d.xp[m * d.k + k])) * d.wp[n * d.k + k] *
            double(__half2float(d.s[(n * d.k + k) >> 6]));
        sum += v;
        magnitude += fabs(v);
    }
    return sum;
}
static int check(const char* path, bool whole) {
    size_t seen = 0, rounded = 0, bad = 0;
    for (size_t m = 0; m < d.m; ++m) for (size_t n = 0; n < d.n; ++n) {
        const uint16_t got = d.y[m * d.n + n].bits;
        if (got == untouched) { bad += whole; continue; }
        ++seen;
        double magnitude;
        const double want = exact(m, n, magnitude);
        const double value = __bfloat162float({got});
        // Half a BF16 step of the result, plus the FP32 bound for at most K + 32 additions.
        const double step = ldexp(1.0, (want == 0 ? -126 : ilogb(want)) - 7);
        const double bound = 0.5 * step * (1 + 1e-6) + (d.k + 32) * ldexp(1.0, -24) * magnitude;
        bad += !(fabs(value - want) <= bound);
        rounded += got == __float2bfloat16_rn(float(want)).bits;
    }
    printf("%-8s M=%-5u N=%-5u K=%-5u outputs=%zu rounded-FP64=%.3f%% out-of-bound=%zu\n", path, d.m, d.n, d.k, seen,
           100.0 * double(rounded) / double(std::max<size_t>(seen, 1)), bad);
    return seen == 0 || bad;
}

int main() {
    int failed = 0;
    const Shape shapes[] = {{4, 8192}, {256, 8192}, {256, 2048}, {8192, 256}, {2048, 4096},
                            {37, 512}, {5, 320}, {35, 64}, {9, 2112}};
    for (const Shape s : shapes) for (const unsigned m : {1u, 2u, 16u, 17u, 31u, 32u, 65u, 2048u}) {
        const size_t limit = s.k > 512 ? 24 : 96;
        fill(m, s.n, s.k, 0);
        if (m > 16) {
            const Dim grid = {up(s.n, 64), up(m, 64), 1};
            launch(grid, run_tile, limit, 256);
            failed |= check("tile", size_t(grid.x) * grid.y <= limit);
            continue;
        }
        if (s.n <= 32 && s.k >= 2048 && s.k % 256 == 0) {
            split = s.k / 256;
            d.partial.assign(size_t(split) * m * s.n, NAN);
            launch({s.n, m, split}, run_split, SIZE_MAX);
            launch({up(m * s.n, 128), 1, 1}, run_reduce, SIZE_MAX);
            failed |= check("split-K", true);
            // One row alone must match the same row in the batch.
            const std::vector<__nv_bfloat16> batch = d.y;
            const __nv_bfloat16* first = d.xp;
            d.m = 1;
            d.xp = first + size_t(m - 1) * s.k;
            d.partial.assign(size_t(split) * s.n, NAN);
            launch({s.n, 1, split}, run_split, SIZE_MAX);
            launch({up(s.n, 128), 1, 1}, run_reduce, SIZE_MAX);
            for (unsigned n = 0; n < s.n; ++n) failed |= d.y[n].bits != batch[size_t(m - 1) * s.n + n].bits;
            continue;
        }
        const bool blk32 = s.n > 32 && s.n <= 512 && s.k >= 1024;
        const Dim grid = blk32 ? Dim{s.n, m, 1} : Dim{up(s.n, s.k <= 512 ? 16 : 4), m, 1};
        const unsigned threads = blk32 ? 32u : 128u;
        launch(grid, run_plain, limit * 8, threads);
        failed |= check(blk32 ? "dec32" : "decode", size_t(grid.x) * grid.y <= limit * 8);
        if (m > 1 && size_t(grid.x) * grid.y <= limit * 8) {
            const std::vector<__nv_bfloat16> batch = d.y;
            const __nv_bfloat16* first = d.xp;
            d.m = 1;
            d.xp = first + size_t(m - 1) * s.k;
            d.y.assign(s.n, {untouched});
            launch({grid.x, 1, 1}, run_plain, SIZE_MAX, threads);
            for (unsigned n = 0; n < s.n; ++n) failed |= d.y[n].bits != batch[size_t(m - 1) * s.n + n].bits;
        }
    }
    // Unaligned weights and inputs take the element loads and give the same results.
    for (const Shape s : {Shape{35, 256}, Shape{6, 1088}}) for (const unsigned m : {3u, 33u}) {
        fill(m, s.n, s.k, 1);
        if (m > 16) launch({up(s.n, 64), up(m, 64), 1}, run_tile, SIZE_MAX, 256);
        else launch({up(s.n, s.k <= 512 ? 16 : 4), m, 1}, run_plain, SIZE_MAX);
        failed |= check(m > 16 ? "tile+1" : "decode+1", true);
    }
    puts(failed ? "FAILED" : "PASS");
    return failed;
}
