// nvcc -std=c++17 -O3 --fmad=false -arch=sm_121 -I"$TF/zig/kernels/cuda" cached_merge.cu -o merge
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

inline void ck(cudaError_t code) {
    if (code != cudaSuccess) {
        std::fprintf(stderr, "CUDA failure: %s\n", cudaGetErrorString(code));
        std::exit(1);
    }
}

template <typename T>
struct Buffer {
    T* p;
    size_t n;
    explicit Buffer(size_t count) : n(count) { ck(cudaMalloc(&p, n * sizeof(T))); }
    explicit Buffer(const std::vector<T>& src) : Buffer(src.size()) {
        ck(cudaMemcpy(p, src.data(), n * sizeof(T), cudaMemcpyHostToDevice));
    }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer() { ck(cudaFree(p)); }

    void clear(int byte = 0) { ck(cudaMemset(p, byte, n * sizeof(T))); }
    std::vector<T> read() const {
        std::vector<T> dst(n);
        ck(cudaMemcpy(dst.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
        return dst;
    }
    void check(const char* label, const std::vector<T>& ref) const {
        const auto got = read();
        if (got.size() != ref.size()) std::abort();
        for (size_t i = 0; i < n; ++i) {
            if (std::memcmp(&ref[i], &got[i], sizeof(T))) {
                std::fprintf(stderr, "Mismatch in %s element %zu, got %.10g expected %.10g\n",
                             label, i, double(got[i]), double(ref[i]));
                std::exit(1);
            }
        }
    }
};

// Per-launch time for a warmed, identical input. Reverse order every pair.
template <typename Fn>
void time_pair(Fn run, int launches) {
    cudaEvent_t start, end;
    ck(cudaEventCreate(&start));
    ck(cudaEventCreate(&end));
    for (int i = 0; i < 8; ++i) run(i % 2);
    ck(cudaGetLastError());
    ck(cudaDeviceSynchronize());
    std::vector<float> us[2];
    for (int i = 0; i < 10; ++i) for (int j = 0; j < 2; ++j) {
        const int mode = j ^ (i & 1);
        ck(cudaEventRecord(start));
        for (int k = 0; k < launches; ++k) run(mode);
        ck(cudaGetLastError());
        ck(cudaEventRecord(end));
        ck(cudaEventSynchronize(end));
        float ms;
        ck(cudaEventElapsedTime(&ms, start, end));
        us[mode].push_back(1000 * ms / launches);
    }
    ck(cudaEventDestroy(end));
    ck(cudaEventDestroy(start));
    for (auto& x : us) std::sort(x.begin(), x.end());
    std::printf(" control_us=%.3f candidate_us=%.3f\n",
                (us[0][4] + us[0][5]) / 2, (us[1][4] + us[1][5]) / 2);
}

#include "deepseek_v41/prefill_glue.cu"
#include "deepseek_v41/kvsplit.cu"
#include <climits>
#include <functional>
#include <random>

using namespace dsv41_pfglue;

static void exercise(int rows, int n, int count, bool split, bool timing) {
    const int ns = split ? n / 512 : 1;
    const bool direct = split && ns >= 2 && ns <= 32;
    const int stride = split ? 2 * n : n + 7;
    std::vector<long long> input(rows * stride, LLONG_MAX); // poison unused keys
    std::vector<int> expected(rows * count, -1);
    std::mt19937 rng(148);
    for (int r = 0; r < rows; ++r) {
        std::vector<long long> keys;
        for (int i = 0; i < n; ++i) {
            const unsigned p = rng() % 1000000;
            const int score = int(rng() % 65536) - 32768;
            long long key = score * (1LL << 32) + (INT_MAX - p);
            if (!timing) switch (r % 6) {
                case 0: key = KEY_NONE; break;
                case 1: key = INT_MAX - i; break; // tied scores
                case 2: key = INT_MAX - (i % 7); break; // identical keys across the cutoff
                case 3: if (i >= n / 5) key = KEY_NONE; break;
                case 4: if (i >= n - 27) key = KEY_NONE; break;
            }
            input[r * stride + i + (split ? (i / 512) * 512 : 0)] = key;
            keys.push_back(key);
        }
        std::partial_sort(keys.begin(), keys.begin() + std::min(n, count), keys.end(), std::greater<long long>());
        auto first = expected.begin() + r * count, end = first;
        for (int i = 0; i < std::min(n, count); ++i) {
            if (keys[i] != KEY_NONE) *end++ = int(INT_MAX - (keys[i] & 0xffffffffLL));
        }
        std::sort(first, end);
    }
    std::vector<uint32_t> even(rows * ns);
    for (size_t i = 0; i < even.size(); ++i) even[i] = 2 * i;
    Buffer<long long> in(input), contiguous(size_t(rows) * n);
    Buffer<uint32_t> indices(even);
    Buffer<int> out(expected.size());
    auto run = [&](int mode) {
        bool strided = mode == 2;
        bool gather = split && ns > 1 && !strided;
        if (gather) {
            int blocks = std::min(4096, 2 * rows * ns);
            dsv41_kvsplit::gather_kernel<<<blocks, 256>>>(
                reinterpret_cast<const uint8_t*>(in.p), 4096, indices.p, rows * ns,
                reinterpret_cast<uint8_t*>(contiguous.p));
        }
        const long long* src = gather ? contiguous.p : in.p;
        long long ld = gather ? n : stride;
        if (mode == 0) top_positions_kernel<<<rows, NT>>>(src, ld, n, count, out.p);
        else tf_dsv41_top_cached<<<rows, NT>>>(src, ld, n, count, out.p, int(strided));
    };
    std::printf("rows=%d keys=%d count=%d split=%d", rows, n, count, split);
    std::fflush(stdout);
    for (int mode = 0; mode <= (direct ? 2 : 1); ++mode) {
        out.clear(0x56);
        run(mode);
        ck(cudaGetLastError());
        out.check(mode == 0 ? "control" : (mode == 1 ? "cached" : "direct"), expected);
    }
    std::puts(" positions=PASS");
    if (!timing) return;
    std::printf("splits=%d old_to_cached", ns);
    time_pair(run, 12);
    if (direct) {
        std::printf("splits=%d cached_to_direct", ns);
        time_pair([&](int m) { run(m + 1); }, 12);
    }
}

int main() {
    for (int n : {1, 511, 512, 513, 2047, 2048, 2049, 4095, 4096, 4097, 8192})
        for (int k : {512, 2048}) exercise(12, n, k, false, false);
    for (int ns = 1; ns <= 33; ++ns) exercise(12, ns * 512, 512, true, false);
    for (int ns : {1, 2, 4, 6, 8, 9, 12, 16, 24, 32, 33}) exercise(512, ns * 512, 512, true, true);
}
