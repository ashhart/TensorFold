// Build from repo root with nvcc -O3 -std=c++20 -arch=sm_121 -Izig/kernels/cuda tools/q4wide_fp8_bench.cu.
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <numeric>
#include <random>
#include <vector>

constexpr int D = 2048, F = 512, E = 256, picks = 8;
static_assert(D % 128 == 0 && F % 128 == 0);
using Ids = std::array<int, picks>;

static void check(bool ok, const char* message) {
    if (!ok) {
        fprintf(stderr, "FAIL %s\n", message);
        exit(1);
    }
}

struct Plan {
    std::vector<int> triples, members;
    int count() const { return int(triples.size()) / 3; }

    Plan(const std::vector<Ids>& routes, int rows, int tile) {
        std::vector<int> bucket[E];
        for (int r = 0; r < rows; ++r) {
            bool seen[E]{};
            for (int i = 0; i < picks; ++i) {
                int expert = routes[r][i];
                check(expert >= 0 && expert < E && !seen[expert], "invalid top eight");
                seen[expert] = true;
                bucket[expert].push_back(r * picks + i);
            }
        }
        for (int e = 0; e < E; ++e) {
            for (int start = 0; start < int(bucket[e].size()); start += tile) {
                const int size = std::min(tile, int(bucket[e].size()) - start);
                triples.insert(triples.end(), {e, int(members.size()), size});
                auto it = bucket[e].begin() + start;
                members.insert(members.end(), it, it + size);
            }
        }
        check(count() <= std::min(rows * picks, E) + rows * picks / tile, "item capacity");
        std::vector<int> visits(rows * picks);
        for (int t = 0; t < count(); ++t) {
            const int* item = triples.data() + 3 * t;
            check(item[2] > 0 && item[2] <= tile, "tile tail");
            for (int j = 0; j < item[2]; ++j) {
                int pair = members.at(item[1] + j);
                check(routes.at(pair / picks).at(pair % picks) == item[0], "pair mapping");
                ++visits.at(pair);
            }
        }
        check(std::count(visits.begin(), visits.end(), 1) == rows * picks, "missing or duplicate slot");
    }
};

#ifndef Q4WIDE_HOST
#include <cuda_runtime.h>
#include "fp8_experts.cu"
#define TF_Q4WIDE_CONTROLS
#include "q4wide_fp8.cu"

static void cu(cudaError_t code) {
    if (code != cudaSuccess) {
        fprintf(stderr, "CUDA %s\n", cudaGetErrorString(code));
        exit(2);
    }
}

template<class T>
struct Device {
    T* p = nullptr;
    explicit Device(size_t n) { cu(cudaMalloc(&p, n * sizeof(T))); }
    explicit Device(const std::vector<T>& v) : Device(v.size()) {
        cu(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    }
    Device(const Device&) = delete;
    ~Device() { cu(cudaFree(p)); }
};

struct GpuPlan {
    Device<int> triples, members, count;
    explicit GpuPlan(const Plan& h) : triples(h.triples), members(h.members), count(std::vector<int>{h.count()}) {}
};

static constexpr int max_pairs = 8192 * picks;
static std::mt19937 rng(54321);

struct Matrix {
    Device<unsigned char> data;
    Device<float> scale;
    explicit Matrix(int planes) : data(size_t(planes) * E * D * F), scale(planes * E * D * F / 16384) {
        std::vector<unsigned char> slab(1 << 22);
        size_t bytes = size_t(planes) * E * D * F;
        for (size_t i = 0; i < bytes; i += slab.size()) {
            for (auto& v : slab) v = (rng() & 128u) | (32u + rng() % 40u);
            cu(cudaMemcpy(data.p + i, slab.data(), slab.size(), cudaMemcpyHostToDevice));
        }
        std::vector<float> s(bytes / 16384);
        for (auto& v : s) v = float(1 + rng() % 1024) / 16384.f;
        cu(cudaMemcpy(scale.p, s.data(), s.size() * sizeof(float), cudaMemcpyHostToDevice));
    }
};

enum class Variant { Decode, Prompt, Candidate, Control };

template<bool Up>
static void run(Variant variant, const Matrix& w, const GpuPlan& plan, const unsigned short* input,
                unsigned short* out, int blocks) {
    constexpr int n = Up ? F : D, k = Up ? D : F;
    const auto* x = reinterpret_cast<const __nv_bfloat16*>(input);
    const auto* weights = reinterpret_cast<const uint4*>(w.data.p);
    using namespace tf_fp8_experts;
#define ARGS x, k, (Up ? 8 : 0), weights, w.scale.p, k/32, n/32, plan.triples.p, plan.count.p, plan.members.p, \
    out, n, 0.f, -1
    switch (variant) {
    case Variant::Decode:
        fp8_expert_kernel<Up ? 2 : 1, Up ? 2 : 3, 4><<<blocks, 128>>>(ARGS);
        break;
    case Variant::Prompt:
        fp8_expert_prompt_kernel<Up ? 2 : 1, Up ? 2 : 3, Up ? 2 : 4, Up ? 2 : 4><<<blocks, 128>>>(ARGS);
        break;
    case Variant::Candidate:
        if constexpr (Up) tf_q4wide_up<<<blocks, 128>>>(ARGS);
        else tf_q4wide_down<<<blocks, 128>>>(ARGS);
        break;
    case Variant::Control:
        if constexpr (Up) tf_q4wide_wrong_up<<<blocks, 128>>>(ARGS);
        else tf_q4wide_wrong_down<<<blocks, 128>>>(ARGS);
        break;
    }
#undef ARGS
    cu(cudaGetLastError());
}

template<bool Up>
static float bench(int rows, const Matrix& w, const GpuPlan& small, const GpuPlan& wide,
                   unsigned short* x, unsigned short* reference, unsigned short* trial, int sms) {
    const size_t count = size_t(rows) * picks * (Up ? F : D);
    std::vector<unsigned short> wanted(count), actual(count);
    float result = 0;
    for (Variant v : {Variant::Decode, Variant::Prompt, Variant::Candidate}) {
        const auto& plan = v == Variant::Decode ? small : wide;
        auto* dst = v == Variant::Decode ? reference : trial;
        int blocks = sms * 2;
        cu(cudaMemset(dst, v == Variant::Decode ? 0x55 : 0xaa, count * 2));
        run<Up>(v, w, plan, x, dst, blocks);
        cu(cudaMemcpy(actual.data(), dst, count * 2, cudaMemcpyDeviceToHost));
        if (v == Variant::Decode) wanted = actual;
        const auto mismatch = std::mismatch(wanted.begin(), wanted.end(), actual.begin()).first;
        const bool same = mismatch == wanted.end();
        if (!same) {
            size_t i = mismatch - wanted.begin();
            fprintf(stderr, "M=%d variant=%d index=%zu reference=%04x got=%04x\n",
                    rows, int(v), i, wanted[i], actual[i]);
            exit(3);
        }
        cudaEvent_t a, b;
        cu(cudaEventCreate(&a));
        cu(cudaEventCreate(&b));
        float ms[5];
        for (float& elapsed : ms) {
            cu(cudaEventRecord(a));
            run<Up>(v, w, plan, x, dst, blocks);
            cu(cudaEventRecord(b));
            cu(cudaEventSynchronize(b));
            cu(cudaEventElapsedTime(&elapsed, a, b));
        }
        cu(cudaEventDestroy(a));
        cu(cudaEventDestroy(b));
        std::sort(ms, ms + 5);
        if (v == Variant::Candidate) result = ms[2];
        printf("M=%d %s %s equal median_ms=%.4f\n", rows, Up ? "up" : "down",
               v == Variant::Decode ? "decode" : v == Variant::Prompt ? "old_prompt" : "q4wide", ms[2]);
    }
    return result;
}

// One exact cancellation makes a reversed K16 order observable after rounding, independent of random fixtures.
template<bool Up>
static void order_control(Matrix& w) {
    constexpr int n = Up ? F : D, k = Up ? D : F, planes = Up ? 2 : 1;
    std::vector<unsigned short> in(k);
    in[0] = 0x4e80;   // 2^30
    in[32] = 0xce80;
    in[48] = 0x3f80;
    std::vector<float> ones(planes * n * k / 16384, 1.f);
    cu(cudaMemset(w.data.p, 0x38, size_t(planes) * n * k));
    cu(cudaMemcpy(w.scale.p, ones.data(), ones.size() * sizeof(float), cudaMemcpyHostToDevice));
    Device<unsigned short> x(in), y(n);
    Plan h({Ids{0,1,2,3,4,5,6,7}}, 1, 64);
    h.triples.resize(3);
    GpuPlan one(h);
    std::vector<unsigned short> ordered;
    for (Variant v : {Variant::Decode, Variant::Candidate, Variant::Control}) {
        cu(cudaMemset(y.p, 0xff, n * 2));
        run<Up>(v, w, one, x.p, y.p, 8);
        std::vector<unsigned short> values(n);
        cu(cudaMemcpy(values.data(), y.p, n * 2, cudaMemcpyDeviceToHost));
        if (v == Variant::Control) {
            for (auto value : values) check(value == 0, "wrong-order control did not cancel to zero");
        } else {
            if (v == Variant::Decode) ordered = values;
            check(ordered == values, "ordered control differs from main");
            for (auto value : values) check(value > 0 && value <= 0x3f80, "ordered signal missing");
        }
    }
    printf("%s K16 order control RED\n", Up ? "up" : "down");
}
#endif

int main(int argc, char** argv) {
    check(argc <= 2, "optional route file contains 8192 rows of eight space-separated expert IDs");
    std::vector<Ids> routes(8192);
    if (argc == 2) {
        std::ifstream stream(argv[1]);
        for (auto& row : routes)
            for (int& v : row) check(bool(stream >> v), "short route file");
    } else {
        std::mt19937 gen(123);
        std::array<int, E> all;
        std::iota(all.begin(), all.end(), 0);
        for (auto& row : routes) {
            std::shuffle(all.begin(), all.end(), gen);
            std::copy_n(all.begin(), picks, row.begin());
        }
    }
    printf("routes=%s, timings exclude plan generation\n", argc == 2 ? "provided" : "synthetic");
#ifndef Q4WIDE_HOST
    int dev = 0, sms = 0;
    cu(cudaGetDevice(&dev));
    cu(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
    Matrix gate(2), down(1);
    std::vector<unsigned short> inputs(8192 * D);
    for (auto& x : inputs) x = 0x3c00u + rng() % 1024u + (rng() & 0x8000u);
    Device<unsigned short> x(inputs), mid(size_t(max_pairs) * F), y(size_t(max_pairs) * D), tmp(size_t(max_pairs) * D);
#endif
    for (int rows : {1, 17, 63, 64, 65, 512, 1024, 2048, 4096, 8192}) {
        Plan narrow(routes, rows, 16), wide(routes, rows, 64);
        check(narrow.members == wide.members, "tiling changed order");
        printf("M=%d items=%d/%d\n", rows, narrow.count(), wide.count());
#ifndef Q4WIDE_HOST
        GpuPlan a(narrow), b(wide);
        float up = bench<true>(rows, gate, a, b, x.p, mid.p, tmp.p, sms);
        float dn = bench<false>(rows, down, a, b, mid.p, y.p, tmp.p, sms);
        printf("M=%d combined_ms=%.4f\n", rows, up + dn);
#endif
    }
#ifndef Q4WIDE_HOST
    order_control<true>(gate);
    order_control<false>(down);
#endif
    puts("PASS");
}
