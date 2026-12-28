// Compare complete 32-word records from all eight serving variants, including untouched padding and guards.
#include "deepseek_v41/mhc_pf.cu"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace mh = dsv41_mhc_pf;

static void check(cudaError_t rc) {
    if (rc == cudaSuccess) return;
    std::fprintf(stderr, "CUDA error %s\n", cudaGetErrorString(rc));
    std::exit(2);
}

template<class T> struct Buffer {
    T* p = nullptr;
    explicit Buffer(size_t count) { check(cudaMalloc(&p, count * sizeof(T))); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer() { cudaFree(p); }
};

static float sample(std::mt19937& gen, float*) {
    return (int(gen() % 2049) - 1024) / 8192.0f;
}

static uint16_t sample(std::mt19937& gen, uint16_t*) {
    const float value = sample(gen, static_cast<float*>(nullptr));
    uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    return uint16_t(bits >> 16);
}

template<class T> struct Input : Buffer<T> {
    Input(size_t count, std::mt19937& gen) : Buffer<T>(count) {
        std::vector<T> data(count);
        for (auto& v : data) v = sample(gen, this->p);
        check(cudaMemcpy(this->p, data.data(), count * sizeof(T), cudaMemcpyHostToDevice));
    }
};

int main() {
    constexpr int rows = 512, width = mh::D, n = rows * width;
    std::mt19937 gen(27143);
    Input<uint16_t> x(4 * n, gen), fn16(24 * 4 * width, gen);
    Input<float> g(2 * n, gen), pre(rows * 4, gen), post(rows * 4, gen),
        comb(rows * 16, gen), fn32(24 * 4 * width, gen);
    Buffer<uint16_t> xout(4 * n), c(n), tap(n);
    Buffer<float> partials(rows * 4 * mh::NB * mh::PW + 16);
    mh::Args a{};
    a.x = x.p;
    a.xs = 4 * width;
    a.xout = xout.p;
    a.g = g.p;
    a.world = 2;
    a.post = post.p;
    a.comb = comb.p;
    a.pre = pre.p;
    a.c = c.p;
    a.ts = width;
    int cases = 0;
    for (int r : {1, 15, 16, 17, 127, 128, 257, rows}) {
        a.R = r;
        a.gr = r * width;
        const int words = r * 4 * mh::NB * mh::PW;
        const size_t bytes = (words + 16) * sizeof(float);
        std::vector<uint32_t> scalar(words + 16), candidate(words + 16);
        for (int variant : {0, 1, 2, 3, 4, 6, 8, 10}) {
            const bool wide = (variant & 2) != 0, tapped = (variant & 1) != 0;
            a.fn = wide ? static_cast<const void*>(fn32.p) : static_cast<const void*>(fn16.p);
            a.tap = tapped ? tap.p : nullptr;
            for (int offset : {4, 5, 6, 7}) {
                a.part = partials.p + offset;  // all four float alignments modulo 16 bytes
                for (int enabled : {0, 1}) {
                    check(cudaMemset(partials.p, 0xff, bytes));
                    // Only stream zero owns word 25. Poison catches a store widened into a neighboring field.
                    a.vector_stores = enabled;
                    check(mh::dispatch(a, variant / 4, wide, tapped, nullptr));
                    auto& dst = enabled ? candidate : scalar;
                    check(cudaMemcpy(dst.data(), partials.p, bytes, cudaMemcpyDeviceToHost));
                }
                for (int i = 0; i < words + 16; ++i) {
                    const int w = i - offset;
                    const bool valid = w >= 0 && w < words;
                    const bool norm = valid && (w / mh::PW / mh::NB) % 4 == 0;
                    const bool written = valid && w % mh::PW < (norm ? 26 : 25);
                    if (candidate[i] != scalar[i] || written == (candidate[i] == 0xffffffffu)) {
                        std::fprintf(stderr, "mismatch rows=%d variant=%d offset=%d word=%d\n", r, variant, offset, i);
                        return 1;
                    }
                }
                ++cases;
            }
        }
    }
    std::printf("mHC partial records, padding and guards match in %d cases\n", cases);
}
