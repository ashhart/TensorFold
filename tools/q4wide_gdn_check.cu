/*
From the checkout root, set GDN to the generated qwen4_prompt_state.cu containing all four kernels.
nvcc -O3 -std=c++20 -arch=sm_121 --expt-relaxed-constexpr -Izig/kernels/cuda \
  --fmad=false --ftz=false --prec-div=true --prec-sqrt=true \
  -D__CUDA_NO_HALF_OPERATORS__ -D__CUDA_NO_HALF2_OPERATORS__ \
  -D__CUDA_NO_HALF_CONVERSIONS__ -D__CUDA_NO_BFLOAT16_CONVERSIONS__ \
  tools/q4wide_gdn_check.cu "$GDN" -o /tmp/q4wide_gdn_check && /tmp/q4wide_gdn_check
*/
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

using B = __nv_bfloat16;
extern "C" __global__ void qwen4_gdn_prompt(const B*, const B*, const void*, const float*, const float*,
    const float*, const void*, float, int, B*, float*, float*, int, int, int, int);
extern "C" __global__ void qwen4_gdn_prepare(const B*, const B*, const void*, const float*, const float*,
    float*, int, int, int);
extern "C" __global__ void qwen4_gdn_recur(const float*, const float*, float*, B*, int);
extern "C" __global__ void qwen4_gdn_finish(const B*, const void*, B*, float*, float, int, int, int, int);

namespace {
constexpr int NK = 16, NV = 32, D = 128, Y = NV * D, X = Y / 32, S = Y * D;
constexpr int C = 2 * NK * D + Y, PW = C + Y + 2 * NV, chunk = 1024;
constexpr int scratch_row = NK * 2 * D + Y / 2 + NV * 2;
constexpr float eps = 1e-6f;
static_assert(sizeof(B) == 2 && scratch_row == 6208);

void check(cudaError_t result, int line) {
    if (result == cudaSuccess) return;
    std::fprintf(stderr, "CUDA line %d: %s\n", line, cudaGetErrorString(result));
    std::exit(2);
}
#define CU(call) check((call), __LINE__)

template<class T>
__global__ void fill(T* p, int n, unsigned seed, float base, float amplitude) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        unsigned h = unsigned(i) ^ (seed * 0x9e3779b9u);
        h = (h ^ (h >> 16)) * 0x7feb352du;
        h = (h ^ (h >> 15)) * 0x846ca68bu;
        const float x = base + amplitude * ((int(h >> 9) * 2 + 1 - 8388608) * 0x1p-23f);
        if constexpr (sizeof(T) == 2) p[i] = __float2bfloat16_rn(x);
        else p[i] = x;
    }
}

template<class T>
struct Device {
    T* p;
    explicit Device(int n, unsigned seed = 0, float base = 0, float amp = 1) {
        CU(cudaMalloc(&p, size_t(n) * sizeof(T)));
        if (seed) {
            fill<<<512, 256>>>(p, n, seed, base, amp);
            CU(cudaGetLastError());
        }
    }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
    ~Device() { CU(cudaFree(p)); }
};

struct Inputs {
    Device<B> projection{2048 * PW, 1}, history{3 * C, 2}, conv16{4 * C, 3, 0, 0.5f}, norm16{D, 4, 1, 0.4f};
    Device<float> conv32{4 * C, 3, 0, 0.5f}, norm32{D, 4, 1, 0.4f}, prior{S, 5, 0, 0.125f};
    Device<float> log_a{NV, 6, -4, 3}, bias{NV, 7, -1, 1}, scratch{chunk * scratch_row};
};

struct Result {
    Device<B> out;
    Device<float> xs, state;
    explicit Result(int n) : out(n * Y), xs(n * X), state(S) {}
    void poison(int n, int byte) {
        CU(cudaMemset(out.p, byte, n * Y * sizeof(B)));
        CU(cudaMemset(xs.p, byte, n * X * sizeof(float)));
        CU(cudaMemset(state.p, byte, S * sizeof(float)));
    }
};

enum class Fault { none, key, restart };

void wide(const Inputs& in, const void* cw, const void* norm, Result& dst, int n, int flags, int gate, Fault fault) {
    for (int first = 0; first < n; first += chunk) {
        const int rows = std::min(n - first, chunk);
        float* tmp = in.scratch.p;
        B* out = dst.out.p + first * Y;
        CU(cudaMemset(tmp, 0xff, rows * scratch_row * sizeof(float)));
        qwen4_gdn_prepare<<<rows * 9 / 4, 128>>>(in.projection.p, in.history.p, cw, in.log_a.p, in.bias.p,
                                                tmp, rows, flags, first);
        CU(cudaGetLastError());
        if (fault == Fault::key) {
            // Replace K0 with K1 in qk[16][rows][2][128]. Only value heads 0 and 1 should change.
            const size_t pitch = 2 * D * sizeof(float);
            CU(cudaMemcpy2D(tmp + D, pitch, tmp + rows * 2 * D + D, pitch, D * sizeof(float), rows,
                            cudaMemcpyDeviceToDevice));
        }
        const float* state = first && fault != Fault::restart ? dst.state.p : in.prior.p;
        qwen4_gdn_recur<<<512, 64>>>(tmp, state, dst.state.p, out, rows);
        CU(cudaGetLastError());
        qwen4_gdn_finish<<<rows * NV, 128>>>(in.projection.p, norm, out, dst.xs.p + first * X,
                                            eps, rows, gate, flags, first);
        CU(cudaGetLastError());
    }
}

template<class Word, class T>
bool compare(const char* label, const Device<T>& ref, const Device<T>& got, int count,
             int head_stride, int prefix, Fault fault) {
    static_assert(sizeof(Word) == sizeof(T));
    std::vector<Word> a(count), b(count);
    CU(cudaMemcpy(a.data(), ref.p, count * sizeof(T), cudaMemcpyDeviceToHost));
    CU(cudaMemcpy(b.data(), got.p, count * sizeof(T), cudaMemcpyDeviceToHost));
    constexpr unsigned exponent = sizeof(Word) == 2 ? 0x7f80u : 0x7f800000u;
    int first = -1;
    unsigned heads = 0;
    for (int i = 0; i < count; ++i) {
        if ((a[i] & exponent) == exponent || (b[i] & exponent) == exponent) {
            std::fprintf(stderr, "FAIL nonfinite %s[%d] %08x %08x\n", label, i, unsigned(a[i]), unsigned(b[i]));
            return false;
        }
        if (a[i] == b[i]) continue;
        if (first < 0) first = i;
        heads |= 1u << ((i / head_stride) % NV);
    }
    if (fault == Fault::none && first < 0) return true;
    const bool caught = first >= prefix && (fault == Fault::key ? heads == 3u : fault == Fault::restart);
    if (first < 0) std::fprintf(stderr, "FAIL missed red %s\n", label);
    else std::fprintf(stderr, "%s %s[%d] ref=%08x got=%08x heads=%08x\n", caught ? "RED" : "FAIL",
                      label, first, unsigned(a[first]), unsigned(b[first]), heads);
    return caught;
}

int test(const Inputs& in, int n, int flags, int gate, Fault red = Fault::none) {
    const void* cw = flags & 1 ? static_cast<const void*>(in.conv32.p) : in.conv16.p;
    const void* norm = flags & 2 ? static_cast<const void*>(in.norm32.p) : in.norm16.p;
    Result ref(n), got(n);
    ref.poison(n, 0x55);
    qwen4_gdn_prompt<<<NV, 1024>>>(in.projection.p, in.history.p, cw, in.prior.p, in.log_a.p, in.bias.p,
                                 norm, eps, n, ref.out.p, ref.xs.p, ref.state.p, NK, NV, gate, flags);
    CU(cudaGetLastError());
    for (int pass = 0; pass <= int(red != Fault::none); ++pass) {
        const Fault fault = pass ? red : Fault::none;
        if (pass) std::fprintf(stderr, "CONTROL %s rows=%d flags=%d gate=%d\n",
                               fault == Fault::key ? "K0<-K1" : "restart@1024", n, flags, gate);
        got.poison(n, 0xaa);
        wide(in, cw, norm, got, n, flags, gate, fault);
        CU(cudaDeviceSynchronize());
        const int prior_rows = fault == Fault::restart ? chunk : 0;
        bool ok = compare<uint16_t>("out", ref.out, got.out, n * Y, D, prior_rows * Y, fault);
        ok &= compare<uint32_t>("xs", ref.xs, got.xs, n * X, D / 32, prior_rows * X, fault);
        ok &= compare<uint32_t>("state", ref.state, got.state, S, D * D, 0, fault);
        if (!ok) {
            std::fprintf(stderr, "FAIL rows=%d flags=%d gate=%d fault=%d\n", n, flags, gate, int(fault));
            std::exit(1);
        }
    }
    return int(red != Fault::none);
}
} // namespace

int main() {
    Inputs in;
    int cases = 0, caught = 0;
    for (int gate : {0, 1}) {
        for (int flags = 0; flags < 16; ++flags) {
            if ((flags & 4) && !(flags & 2)) continue;
            caught += test(in, 8, flags, gate, flags == 11 && gate == 0 ? Fault::key : Fault::none);
            ++cases;
        }
        for (int n : {16, 24, 32, 64, 128, 512, 1016, 1024, 1032, 2040}) {
            const int flags = n == 1032 ? 11 : (gate ? 7 : 3);
            caught += test(in, n, flags, gate, n == 1032 && gate == 1 ? Fault::restart : Fault::none);
            ++cases;
        }
        for (int flags : {3, 7, 11, 15}) {
            test(in, 2048, flags, gate);
            ++cases;
        }
    }
    if (caught != 2) return 1;
    std::printf("PASS cases=%d red=%d exact=out,xs,state\n", cases, caught);
}
