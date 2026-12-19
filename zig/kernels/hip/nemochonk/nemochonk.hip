// NemoChonk's own kernels: the wide residual's read and write, the clamped ReLU squared, the sigmoid router's pick.
#include "ops/common.hpp"

namespace {
constexpr int kStreams = 3;
constexpr int kRouteThreads = 256;
constexpr int kMostExperts = 1024;
constexpr int kMostPicks = 16;
}  // namespace

// out[r, c] = sum over s of alpha_s * streams[r, s, c] in fp32, stored as `kind`: the reader in front of a norm.
extern "C" __global__ void __launch_bounds__(256)
tf_nc_wide_read(const float* streams, float a0, float a1, float a2, void* out, int kind, int d) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= d) return;
    const long long r = blockIdx.y;
    const float* s = streams + r * kStreams * d + c;
    const float v = s[0] * a0 + s[d] * a1 + s[2 * d] * a2;
    store(out, kind, r * d + c, v);
}

// streams[r, s, c] = g_s * streams[r, s, c] + w_s * u[r, c] (u of `kind`); every g_s zero writes w_s * u alone.
extern "C" __global__ void __launch_bounds__(256)
tf_nc_wide_write(float* streams, const void* u, int kind, float g0, float g1, float g2, float w0, float w1, float w2,
                 int d) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= d) return;
    const long long r = blockIdx.y;
    const float x = load(u, kind, r * d + c);
    float* s = streams + r * kStreams * d + c;
    const float g[kStreams] = {g0, g1, g2};
    const float w[kStreams] = {w0, w1, w2};
#pragma unroll
    for (int i = 0; i < kStreams; ++i) {
        const float keep = g[i] == 0.f ? 0.f : g[i] * s[i * d];
        s[i * d] = keep + w[i] * x;
    }
}

// y = relu(c tanh(x / c)) squared in fp32 from x of `x_kind`, stored as `y_kind`.
extern "C" __global__ void __launch_bounds__(256)
tf_nc_relu2(const void* x, int x_kind, void* y, int y_kind, long long n, float c) {
    const long long i = gid();
    if (i >= n) return;
    const float t = c * tanhf(load(x, x_kind, i) / c);
    const float r = t > 0.f ? t : 0.f;
    store(y, y_kind, i, r * r);
}

// Row r's k experts by sigmoid(logit) + bias, lowest index on ties; their scores over their sum, times `scale`.
extern "C" __global__ void __launch_bounds__(256)
tf_nc_route(const float* logits, const float* bias, int* pick, float* wts, int experts, int k, float scale) {
    __shared__ float sel[kMostExperts];
    __shared__ float score[kMostExperts];
    __shared__ float best_v[kRouteThreads];
    __shared__ int best_i[kRouteThreads];
    __shared__ int chosen[kMostPicks];
    const long long r = blockIdx.x;
    const int t = threadIdx.x;
    for (int e = t; e < experts; e += kRouteThreads) {
        const float s = sigmoid(logits[r * experts + e]);
        score[e] = s;
        sel[e] = s + bias[e];
    }
    __syncthreads();
    for (int j = 0; j < k; ++j) {
        float v = -INFINITY;
        int at = experts;
        for (int e = t; e < experts; e += kRouteThreads)
            if (sel[e] > v) {
                v = sel[e];
                at = e;
            }
        best_v[t] = v;
        best_i[t] = at;
        __syncthreads();
        for (int half = kRouteThreads / 2; half > 0; half /= 2) {
            if (t < half) {
                const float ov = best_v[t + half];
                const int oi = best_i[t + half];
                if (ov > best_v[t] || (ov == best_v[t] && oi < best_i[t])) {
                    best_v[t] = ov;
                    best_i[t] = oi;
                }
            }
            __syncthreads();
        }
        if (t == 0) {
            chosen[j] = best_i[0];
            sel[best_i[0]] = -INFINITY;
        }
        __syncthreads();
    }
    if (t == 0) {
        float sum = 0.f;
        for (int j = 0; j < k; ++j) sum += score[chosen[j]];
        sum = sum > 1e-20f ? sum : 1e-20f;
        for (int j = 0; j < k; ++j) {
            pick[r * k + j] = chosen[j];
            wts[r * k + j] = score[chosen[j]] / sum * scale;
        }
    }
}
