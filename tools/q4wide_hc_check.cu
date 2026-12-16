// Device parity for Qwen4 HC writeback and normalization. Run the following commands in Bash from the repo root.

// flags=(-O3 -std=c++20 -arch=sm_121 --expt-relaxed-constexpr -Izig/kernels/cuda -DFLASHNEXT_DIMS=2048)

// flags+=(--fmad=false --ftz=false --prec-div=true --prec-sqrt=true -D__CUDA_NO_{HALF,HALF2}_OPERATORS__)

// flags+=(-D__CUDA_NO_{HALF,BFLOAT16}_CONVERSIONS__)

// nvcc "${flags[@]}" tools/q4wide_hc_check.cu zig/kernels/cuda/{qwen4_hc,flashnext_hc,q4wide_dense}.cu -o /tmp/hc_check

// /tmp/hc_check
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>

using Word = unsigned short;
using Bf16 = __nv_bfloat16;

extern "C" __global__ void qwen4_hc_pointwise(const Word*, const Word*, const Word*, Word*,
                                             int, int, int, int, int, int, int, int);
extern "C" __global__ void fn_hc_writeback0(const Bf16*, float*, int, int);
extern "C" __global__ void fn_hc_normalize_cols(const Bf16*, const float*, const float*, Bf16*, float, int, int);
extern "C" __global__ void tf_q4wide_hc_norm(Word*, const Word*, const Word*, const float*, Word*, float, int);

namespace {
constexpr int hidden = 2048, streams = 4, width = streams * hidden, slices = hidden / 256;
constexpr float eps = 1e-6f;
constexpr Word sentinel = 0x7fc5;
static_assert(sizeof(Word) == sizeof(Bf16));

void check(cudaError_t status, int line) {
    if (status == cudaSuccess) return;
    std::fprintf(stderr, "CUDA line %d: %s\n", line, cudaGetErrorString(status));
    std::exit(2);
}
#define CU(call) check((call), __LINE__)

template<class T>
struct Buffer {
    T* p;
    explicit Buffer(size_t n) { CU(cudaMalloc(&p, n * sizeof(T))); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer() { CU(cudaFree(p)); }
    void upload(const std::vector<T>& v) { CU(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice)); }
};

struct Output {
    Buffer<Word> h, norm;
    explicit Output(int n) : h(n + width), norm(n + width) {}
    void reset(const std::vector<Word>& initial) {
        h.upload(initial);
        norm.upload(std::vector<Word>(initial.size(), sentinel));
    }
};

void reference(Output& ref, const Word* branch, const Word* inj, const float* scale, int rows, int mid) {
    Buffer<float> sums(rows * slices * streams);
    for (int first = 0; first < rows; first += 128) {
        const int n = std::min(128, rows - first);
        Word* h = ref.h.p + first * width;
        qwen4_hc_pointwise<<<n * width / 256, 256>>>(h, branch + first * hidden, inj + first * streams,
                                                     h, n, hidden, streams, 0, mid, 0, 0, 0);
        CU(cudaGetLastError());
    }
    for (int first = 0; first < rows; first += 128) {
        const int n = std::min(128, rows - first);
        auto* h = reinterpret_cast<const Bf16*>(ref.h.p + first * width);
        auto* out = reinterpret_cast<Bf16*>(ref.norm.p + first * width);
        float* pss = sums.p + first * slices * streams;
        fn_hc_writeback0<<<dim3(n, slices), 256>>>(h, pss, hidden, streams);
        CU(cudaGetLastError());
        fn_hc_normalize_cols<<<dim3(n, streams, slices), 256>>>(h, pss, scale, out, eps, hidden, streams);
        CU(cudaGetLastError());
    }
    CU(cudaDeviceSynchronize());
}

enum class Fault { none, rounding, scale };

bool compare(const char* name, const Word* ref, const Word* got, int n, Fault fault, bool all_bits) {
    std::vector<Word> a(n + width), b(n + width);
    CU(cudaMemcpy(a.data(), ref, a.size() * sizeof(Word), cudaMemcpyDeviceToHost));
    CU(cudaMemcpy(b.data(), got, b.size() * sizeof(Word), cudaMemcpyDeviceToHost));
    int first = -1, differences = 0;
    for (int i = 0; i < n + width; ++i) {
        const bool changed = a[i] != b[i];
        bool bad = a[i] != sentinel || b[i] != sentinel;
        if (i < n) {
            bad = !all_bits && ((a[i] & 0x7f80) == 0x7f80 || (b[i] & 0x7f80) == 0x7f80);
            switch (fault) {
                case Fault::none: bad |= changed; break;
                case Fault::rounding: bad |= i % width == 0 && !changed; break;
                case Fault::scale: bad |= changed != (i % width == width - 1); break;
            }
        }
        if (bad) {
            std::fprintf(stderr, "FAIL %s[%d] ref=%04x got=%04x\n", name, i, unsigned(a[i]), unsigned(b[i]));
            return false;
        }
        if (changed) {
            if (first < 0) first = i;
            ++differences;
        }
    }
    if (fault == Fault::none) return true;
    if (first < 0) return false;
    std::printf("RED %s %s[%d] ref=%04x got=%04x differences=%d\n",
                fault == Fault::scale ? "scale" : "rounding", name, first, unsigned(a[first]), unsigned(b[first]),
                differences);
    return true;
}

int test(int rows, int mid, bool all_bits = false) {
    int caught = 0;
    const int n = rows * width;
    std::vector<Word> h(n + width, sentinel), branch(rows * hidden), inj(rows * streams);
    std::vector<float> scale(width);
    unsigned seed = 2770;
    auto random = [&]() {
        seed = 1664525u * seed + 1013904223u;
        return seed;
    };
    auto sample = [&]() -> Word {
        const unsigned u = random();
        return ((u >> 16) & 0x8000u) | (0x3c00u + ((u >> 6) & 0x3ffu));
    };
    std::generate_n(h.begin(), n, sample);
    std::generate(branch.begin(), branch.end(), sample);
    for (auto& v : inj) v = Word(0x3e80 + (random() >> 24));
    for (auto& v : scale) v = 0.5f + float(random() >> 8) * 0x1p-24f;
    // (1 + 1/128)^2 - (1 + 2/128) gives 2^-14 natively and zero with BF16 product rounding.
    for (int r = 0; r < rows; ++r) {
        h[r * width] = 0xbf82;
        branch[r * hidden] = inj[r * streams] = 0x3f81;
        h[(r + 1) * width - 1] = branch[(r + 1) * hidden - 1] = inj[(r + 1) * streams - 1] = 0x3f80;
    }
    // Include all BF16 residual patterns and require identical bits even for NaNs.
    if (all_bits) {
        for (int i = 0; i < n; ++i) h[i] = Word(i);
    }
    Buffer<Word> db(branch.size()), di(inj.size());
    Buffer<float> ds(width);
    db.upload(branch);
    di.upload(inj);
    ds.upload(scale);
    Output ref(n), got(n);
    ref.reset(h);
    reference(ref, db.p, di.p, ds.p, rows, mid);
    for (Fault fault : {Fault::none, Fault::rounding, Fault::scale}) {
        if (fault != Fault::none && rows != 129) continue;
        if (fault == Fault::scale) {
            scale.back() = -scale.back();
            ds.upload(scale);
        }
        got.reset(h);
        const int rounding = fault == Fault::rounding ? 1 - mid : mid;
        tf_q4wide_hc_norm<<<dim3(rows, streams), 256>>>(got.h.p, db.p, di.p, ds.p, got.norm.p, eps, rounding);
        CU(cudaGetLastError());
        CU(cudaDeviceSynchronize());
        const Fault h_fault = fault == Fault::scale ? Fault::none : fault;
        bool ok = compare("H", ref.h.p, got.h.p, n, h_fault, all_bits);
        ok &= compare("norm", ref.norm.p, got.norm.p, n, fault, all_bits);
        if (!ok) {
            std::fprintf(stderr, "FAIL rows=%d round_mid=%d fault=%d sweep=%d\n", rows, mid, int(fault), int(all_bits));
            std::exit(1);
        }
        if (fault != Fault::none) ++caught;
    }
    return caught;
}

// Two synthetic layers. Feed the first stream of each result into the following branch.
// Reuse a single norm slot per path and compare the residual and norm at every boundary.
int chain(int rows, int mid) {
    const int n = rows * width;
    std::vector<Word> h(n + width, sentinel), branch(rows * hidden), inj(rows * streams);
    std::vector<float> gamma(width);
    for (int i = 0; i < n; ++i) h[i] = Word(0x3e00 + (i * 13 + i / width) % 512);
    for (int i = 0; i < rows * hidden; ++i) branch[i] = Word(0x3e01 + (i * 7) % 256);
    for (int i = 0; i < rows * streams; ++i) inj[i] = Word(0x3e81 + i % 128);
    for (int i = 0; i < width; ++i) gamma[i] = 0.5f + float(i % 1024) / 1024.f;
    Output ref(n), got(n);
    ref.reset(h);
    got.reset(h);
    Buffer<Word> a(branch.size()), b(branch.size()), gate(inj.size());
    a.upload(branch);
    b.upload(branch);
    gate.upload(inj);
    Buffer<float> mlp(width), attention(width), readout(width);
    gamma.back() = 1.f;
    mlp.upload(gamma);
    gamma.back() = -1.f;
    attention.upload(gamma);
    gamma.back() = 2.f;
    readout.upload(gamma);
    int caught = 0;
    const float* scales[] = {mlp.p, attention.p, mlp.p, readout.p};
    const char* names[] = {"mlp0", "attention1", "mlp1", "readout"};
    for (int i = 0; i < 4; ++i) {
        if (i) {
            auto consume = [&](Output& prev, Word* dst) {
                CU(cudaMemcpy2D(dst, hidden * sizeof(Word), prev.norm.p, width * sizeof(Word),
                                hidden * sizeof(Word), rows, cudaMemcpyDeviceToDevice));
                CU(cudaMemset(prev.norm.p, 0xff, n * sizeof(Word)));
            };
            consume(ref, a.p);
            consume(got, b.p);
        }
        reference(ref, a.p, gate.p, scales[i], rows, mid);
        auto launch = [&](Output& out, const float* scale, Fault fault) {
            tf_q4wide_hc_norm<<<dim3(rows, streams), 256>>>(out.h.p, b.p, gate.p, scale, out.norm.p, eps, mid);
            CU(cudaGetLastError());
            CU(cudaDeviceSynchronize());
            if (!compare("H", ref.h.p, out.h.p, n, Fault::none, false) ||
                !compare(names[i], ref.norm.p, out.norm.p, n, fault, false)) {
                std::fprintf(stderr, "FAIL chain=%s rows=%d round_mid=%d\n", names[i], rows, mid);
                std::exit(1);
            }
        };
        // A stale MLP scale must change exactly the last column of every row at both new boundaries.
        if (rows == 129 && (i == 1 || i == 3)) {
            Output stale(n);
            stale.reset(h);
            CU(cudaMemcpy(stale.h.p, got.h.p, n * sizeof(Word), cudaMemcpyDeviceToDevice));
            launch(stale, mlp.p, Fault::scale);
            ++caught;
        }
        launch(got, scales[i], Fault::none);
    }
    return caught;
}
} // namespace

int main() {
    int cases = 0, caught = 0;
    for (int mid : {0, 1}) {
        caught += test(8, mid, true);
        ++cases;
        for (int rows : {1, 2, 31, 32, 127, 128, 129, 255, 256, 257, 2047, 2048}) {
            caught += test(rows, mid);
            ++cases;
        }
    }
    if (caught != 4) return 1;
    int chains = 0, stale = 0;
    for (int mid : {0, 1})
        for (int rows : {1, 127, 128, 129, 2048}) {
            stale += chain(rows, mid);
            ++chains;
        }
    if (stale != 4) return 1;
    std::printf("PASS chains=%d boundaries=%d stale_scale_red=%d\n", chains, 4 * chains, stale);
    std::printf("PASS cases=%d red=%d exact=H,norm tail=guarded\n", cases, caught);
}
