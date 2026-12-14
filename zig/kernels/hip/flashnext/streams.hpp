#pragma once

#include "../ops/common.hpp"

// Flash Next's residual streams: the hyper-connection norm, gates and mix, and the n-gram (PLE) gate and conv.

namespace {

constexpr int kFnThreads = 256;
constexpr int kFnWaves = kFnThreads / 32;
// The widest stream a thread walks in registers: dims / kFnThreads values each.
constexpr int kFnPer = 16;
// The hyper-connection norm's block: a stream's dims over 1024 threads, four values each at most.
constexpr int kNormThreads = 1024;
constexpr int kNormPer = 4;

// A block's sum of a value a thread (`scratch`: a value a wave): each wave by a fixed xor tree, then waves in order.
__device__ float fn_block_sum(float v, float* scratch) {
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) v += __shfl_xor(v, mask, 32);
    const int wave = threadIdx.x >> 5, waves = (blockDim.x + 31) >> 5;
    __syncthreads();
    if ((threadIdx.x & 31) == 0) scratch[wave] = v;
    __syncthreads();
    float total = 0.f;
    for (int w = 0; w < waves; ++w) total += scratch[w];
    return total;
}

// Reproduce the 1024-thread block sum using a wave32 XOR tree across 256 threads with four values each.
__device__ __forceinline__ float fn_norm_sum32(float s0, float s1, float s2, float s3, float* scratch) {
#pragma unroll
    for (int mask = 4; mask > 0; mask >>= 1) {
        s0 += __shfl_xor(s0, mask, 32);
        s1 += __shfl_xor(s1, mask, 32);
        s2 += __shfl_xor(s2, mask, 32);
        s3 += __shfl_xor(s3, mask, 32);
    }
    const float wsum = (s0 + s2) + (s1 + s3);
    if ((threadIdx.x & 7) == 0) scratch[threadIdx.x >> 3] = wsum;
    __syncthreads();
    float total = 0.f;
#pragma unroll
    for (int w = 0; w < 32; ++w) total += scratch[w];
    return total;
}

// Single-rank aligned bf16 hc_norm: one 256-thread block per (stream, row), ushort4 I/O, exact 32-wave sum tree.
template <int MAX_CHUNKS>
__device__ __forceinline__ void
hc_norm_bf16_body(const uint16_t* h, const uint16_t* branch, const uint16_t* inject, uint16_t* h_out, uint16_t* x_out,
                  const float* scale, int streams, int dims, float eps) {
    __shared__ float scratch[32];
    const int s = blockIdx.x;
    const int r = blockIdx.y;
    const int d0 = threadIdx.x * 4;
    const long long base = (static_cast<long long>(r) * streams + s) * dims;
    const float g = branch != nullptr ? bf16_to_float(inject[static_cast<long long>(r) * streams + s]) : 0.f;
    float4 v[MAX_CHUNKS];
    float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
#pragma unroll
    for (int j = 0; j < MAX_CHUNKS; ++j) {
        const int d = d0 + j * 1024;
        if (d >= dims) continue;
        const ushort4 raw = *reinterpret_cast<const ushort4*>(h + base + d);
        float x0 = bf16_to_float(raw.x);
        float x1 = bf16_to_float(raw.y);
        float x2 = bf16_to_float(raw.z);
        float x3 = bf16_to_float(raw.w);
        if (branch != nullptr) {
            const ushort4 br = *reinterpret_cast<const ushort4*>(branch + static_cast<long long>(r) * dims + d);
            x0 = rounded(x0 + rounded(bf16_to_float(br.x) * g, 2), 2);
            x1 = rounded(x1 + rounded(bf16_to_float(br.y) * g, 2), 2);
            x2 = rounded(x2 + rounded(bf16_to_float(br.z) * g, 2), 2);
            x3 = rounded(x3 + rounded(bf16_to_float(br.w) * g, 2), 2);
        }
        v[j] = {x0, x1, x2, x3};
        s0 += x0 * x0;
        s1 += x1 * x1;
        s2 += x2 * x2;
        s3 += x3 * x3;
    }
    const float sum = fn_norm_sum32(s0, s1, s2, s3, scratch);
    const float rinv = rsqrtf(sum / static_cast<float>(dims) + eps);
#pragma unroll
    for (int j = 0; j < MAX_CHUNKS; ++j) {
        const int d = d0 + j * 1024;
        if (d >= dims) continue;
        if (h_out != nullptr) {
            const ushort4 ho = {float_to_bf16(v[j].x), float_to_bf16(v[j].y), float_to_bf16(v[j].z),
                                float_to_bf16(v[j].w)};
            *reinterpret_cast<ushort4*>(h_out + base + d) = ho;
        }
        const float4 sc = *reinterpret_cast<const float4*>(scale + static_cast<long long>(s) * dims + d);
        const ushort4 xo = {float_to_bf16((v[j].x * rinv) * sc.x), float_to_bf16((v[j].y * rinv) * sc.y),
                            float_to_bf16((v[j].z * rinv) * sc.z), float_to_bf16((v[j].w * rinv) * sc.w)};
        *reinterpret_cast<ushort4*>(x_out + base + d) = xo;
    }
}

extern "C" __global__ void __launch_bounds__(kFnThreads)
tf_fn_hc_norm_bf16_2k(const uint16_t* h, const uint16_t* branch, const uint16_t* inject, uint16_t* h_out,
                      uint16_t* x_out, const float* scale, int streams, int dims, float eps) {
    hc_norm_bf16_body<2>(h, branch, inject, h_out, x_out, scale, streams, dims, eps);
}

extern "C" __global__ void __launch_bounds__(kFnThreads)
tf_fn_hc_norm_bf16_4k(const uint16_t* h, const uint16_t* branch, const uint16_t* inject, uint16_t* h_out,
                      uint16_t* x_out, const float* scale, int streams, int dims, float eps) {
    hc_norm_bf16_body<4>(h, branch, inject, h_out, x_out, scale, streams, dims, eps);
}

// Read branch shares once per row; each stream retains its own value mapping and ordered reduction tree.
extern "C" __global__ void __launch_bounds__(kNormThreads)
tf_fn_hc_norm(const void* h, const void* branch, const void* inject, void* h_out, void* x_out, const float* scale,
              int kind, int streams, int dims, float eps, int world, long long stride) {
    __shared__ float scratch[kNormThreads / 32];
    const int r = blockIdx.y;
    // the branch's value at each of a thread's dims, rounded as one add would round it
    float b[kNormPer];
#pragma unroll
    for (int j = 0; j < kNormPer; ++j) {
        const int d = threadIdx.x + j * kNormThreads;
        b[j] = 0.f;
        if (branch == nullptr || d >= dims) continue;
        const long long at = static_cast<long long>(r) * dims + d;
        if (world > 0) {
            float t = 0.f;
            for (int w = 0; w < world; ++w) t += static_cast<const float*>(branch)[w * stride + at];
            b[j] = rounded(t, kind);
        } else {
            b[j] = load(branch, kind, at);
        }
    }
    for (int s = blockIdx.x; s < streams; s += gridDim.x) {
        const long long base = (static_cast<long long>(r) * streams + s) * dims;
        const float g = branch != nullptr ? load(inject, kind, static_cast<long long>(r) * streams + s) : 0.f;
        float v[kNormPer];
        float sum = 0.f;
#pragma unroll
        for (int j = 0; j < kNormPer; ++j) {
            const int d = threadIdx.x + j * kNormThreads;
            v[j] = 0.f;
            if (d >= dims) continue;
            float x = load(h, kind, base + d);
            if (branch != nullptr) x = rounded(x + rounded(b[j] * g, kind), kind);
            v[j] = x;
            sum += x * x;
        }
        sum = fn_block_sum(sum, scratch);
        const float rinv = rsqrtf(sum / static_cast<float>(dims) + eps);
#pragma unroll
        for (int j = 0; j < kNormPer; ++j) {
            const int d = threadIdx.x + j * kNormThreads;
            if (d >= dims) continue;
            if (h_out != nullptr) store(h_out, kind, base + d, v[j]);
            store(x_out, kind, base + d, (v[j] * rinv) * scale[s * dims + d]);
        }
    }
}

// From z [rows, low (+ streams with inject)] / streams: silu for the up projection, 2 sigmoid for the inject gates.
extern "C" __global__ void tf_fn_hc_gates(const float* z, void* act, void* inject, int kind, int rows, int low,
                                          int streams) {
    const long long i = gid();
    const int width = low + (inject != nullptr ? streams : 0);
    if (i >= static_cast<long long>(rows) * width) return;
    const int r = static_cast<int>(i / width), c = static_cast<int>(i % width);
    const float v = rounded(rounded(z[i], kind) / static_cast<float>(streams), kind);
    if (c < low) store(act, kind, static_cast<long long>(r) * low + c, silu(v));
    else store(inject, kind, static_cast<long long>(r) * streams + c - low, 2.f * rounded(sigmoid(v), kind));
}

// Row r of x normed over all its `width` values (fp32 sums: each thread's strided values, then the block's sum).
extern "C" __global__ void __launch_bounds__(kFnThreads)
tf_fn_rms_wide(const void* x, const float* scale, void* y, int kind, int width, float eps) {
    __shared__ float scratch[kFnWaves];
    const long long base = static_cast<long long>(blockIdx.x) * width;
    float sum = 0.f;
    for (int i = threadIdx.x; i < width; i += kFnThreads) {
        const float v = load(x, kind, base + i);
        sum += v * v;
    }
    const float rinv = rsqrtf(fn_block_sum(sum, scratch) / static_cast<float>(width) + eps);
    for (int i = threadIdx.x; i < width; i += kFnThreads) {
        store(y, kind, base + i, (load(x, kind, base + i) * rinv) * scale[i]);
    }
}

// tf_fn_rms_wide at Flash Next's bf16 MTP width in two launches with its bits: each wave's sum, then y over groups.
constexpr int kWideWidth = 10240;
constexpr int kWidePer = kWideWidth / kFnThreads;
constexpr int kWideApply = 64;

// Group (w, r): wave w of tf_fn_rms_wide's block on row r, its threads' strided squares and xor tree as it forms them.
extern "C" __global__ void __launch_bounds__(32) tf_fn_rms_wide_waves(const uint16_t* x, float* waves) {
    const long long base = static_cast<long long>(blockIdx.y) * kWideWidth + blockIdx.x * 32 + threadIdx.x;
    float v[kWidePer];
#pragma unroll
    for (int j = 0; j < kWidePer; ++j) v[j] = bf16_to_float(x[base + j * kFnThreads]);
    float sum = 0.f;
#pragma unroll
    for (int j = 0; j < kWidePer; ++j) sum += v[j] * v[j];
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) sum += __shfl_xor(sum, mask, 32);
    if (threadIdx.x == 0) waves[blockIdx.y * kFnWaves + blockIdx.x] = sum;
}

// Store (x * rinv) * scale with the wide RMS kernel’s ordered wave reduction and thread grouping.
extern "C" __global__ void __launch_bounds__(kWideApply)
tf_fn_rms_wide_apply(const uint16_t* x, const float* waves, const float* scale, uint16_t* y, int width, float eps) {
    const long long i = static_cast<long long>(blockIdx.x) * kWideApply + threadIdx.x;
    const long long r = i / kWideWidth;
    float total = 0.f;
    for (int w = 0; w < kFnWaves; ++w) total += waves[r * kFnWaves + w];
    const float rinv = rsqrtf(total / static_cast<float>(width) + eps);
    y[i] = float_to_bf16((bf16_to_float(x[i]) * rinv) * scale[i % kWideWidth]);
}

// Aligned bf16 hc_mix: 2D grid (column tiles in x, row in y) avoids 64-bit div/mod and vectorizes by 4.
extern "C" __global__ void __launch_bounds__(kFnThreads)
tf_fn_hc_mix_bf16(const float* g, const uint16_t* x, uint16_t* mixed, int rows, int streams, int dims) {
    const int d = (static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x) * 4;
    const long long r = blockIdx.y;
    if (d >= dims || r >= rows) return;
    float t0 = 0.f, t1 = 0.f, t2 = 0.f, t3 = 0.f;
    for (int s = 0; s < streams; ++s) {
        const long long at = (r * streams + s) * dims + d;
        const float4 gv = *reinterpret_cast<const float4*>(g + at);
        const ushort4 xv = *reinterpret_cast<const ushort4*>(x + at);
        t0 += rounded(rounded(sigmoid(rounded(gv.x, 2)), 2) * bf16_to_float(xv.x), 2);
        t1 += rounded(rounded(sigmoid(rounded(gv.y, 2)), 2) * bf16_to_float(xv.y), 2);
        t2 += rounded(rounded(sigmoid(rounded(gv.z, 2)), 2) * bf16_to_float(xv.z), 2);
        t3 += rounded(rounded(sigmoid(rounded(gv.w, 2)), 2) * bf16_to_float(xv.w), 2);
    }
    const float denom = static_cast<float>(streams);
    const ushort4 out = {float_to_bf16(t0 / denom), float_to_bf16(t1 / denom), float_to_bf16(t2 / denom),
                         float_to_bf16(t3 / denom)};
    *reinterpret_cast<ushort4*>(mixed + r * dims + d) = out;
}

// mixed[r, d] = mean over the streams (in order) of round(sigmoid(round(g)) * x): g the up projection's fp32 sums.
extern "C" __global__ void tf_fn_hc_mix(const float* g, const void* x, void* mixed, int kind, int rows, int streams,
                                        int dims) {
    const long long i = gid();
    if (i >= static_cast<long long>(rows) * dims) return;
    const long long r = i / dims;
    const int d = static_cast<int>(i % dims);
    float total = 0.f;
    for (int s = 0; s < streams; ++s) {
        const long long at = (r * streams + s) * dims + d;
        const float gate = rounded(sigmoid(rounded(g[at], kind)), kind);
        total += rounded(gate * load(x, kind, at), kind);
    }
    store(mixed, kind, i, total / static_cast<float>(streams));
}

// Block (s, r): gated = sigmoid(signed sqrt(k . q / sqrt(dims))) v, k and q normed; normed is the conv input.
extern "C" __global__ void __launch_bounds__(kFnThreads)
tf_fn_ple_gate(const void* kv, const void* h, const float* key_scale, const float* query_scale, const float* conv_scale,
               void* gated, void* normed, int kind, int streams, int dims, float eps) {
    __shared__ float scratch[kFnWaves];
    const int s = blockIdx.x, r = blockIdx.y;
    const long long wide = static_cast<long long>(streams) * dims;
    const long long krow = r * (wide + dims), hrow = r * wide;
    float k[kFnPer], q[kFnPer], v[kFnPer];
    float sk = 0.f, sq = 0.f;
#pragma unroll
    for (int j = 0; j < kFnPer; ++j) {
        const int d = threadIdx.x + j * kFnThreads;
        k[j] = q[j] = v[j] = 0.f;
        if (d >= dims) continue;
        k[j] = load(kv, kind, krow + static_cast<long long>(s) * dims + d);
        q[j] = load(h, kind, hrow + static_cast<long long>(s) * dims + d);
        v[j] = load(kv, kind, krow + wide + d);
        sk += k[j] * k[j];
        sq += q[j] * q[j];
    }
    const float rk = rsqrtf(fn_block_sum(sk, scratch) / static_cast<float>(dims) + eps);
    const float rq = rsqrtf(fn_block_sum(sq, scratch) / static_cast<float>(dims) + eps);
    float dot = 0.f;
#pragma unroll
    for (int j = 0; j < kFnPer; ++j) {
        const int d = threadIdx.x + j * kFnThreads;
        if (d >= dims) continue;
        const float kn = rounded((k[j] * rk) * key_scale[s * dims + d], kind);
        const float qn = rounded((q[j] * rq) * query_scale[s * dims + d], kind);
        dot += rounded(kn * qn, kind);
    }
    dot = fn_block_sum(dot, scratch);
    const float g1 = rounded(rounded(dot, kind) / rounded(sqrtf(static_cast<float>(dims)), kind), kind);
    const float root = rounded(sqrtf(fmaxf(fabsf(g1), 1e-6f)), kind);
    const float g2 = rounded(g1 < 0.f ? -root : (g1 > 0.f ? root : 0.f), kind);
    const float gate = rounded(sigmoid(g2), kind);
    float sc = 0.f;
#pragma unroll
    for (int j = 0; j < kFnPer; ++j) {
        v[j] = rounded(gate * v[j], kind);
        sc += v[j] * v[j];
    }
    const float rc = rsqrtf(fn_block_sum(sc, scratch) / static_cast<float>(dims) + eps);
#pragma unroll
    for (int j = 0; j < kFnPer; ++j) {
        const int d = threadIdx.x + j * kFnThreads;
        if (d >= dims) continue;
        const long long at = hrow + static_cast<long long>(s) * dims + d;
        store(gated, kind, at, v[j]);
        store(normed, kind, at, (v[j] * rc) * conv_scale[s * dims + d]);
    }
}

// Channel c of row r: out = h + (gated + silu(conv)), the dilated causal conv over cin, which holds the tail first.
extern "C" __global__ void tf_fn_ple_conv(const void* cin, const float* weight, const void* gated, const void* h,
                                          void* out, int kind, int rows, int width, int taps, int dilation) {
    const long long i = gid();
    if (i >= static_cast<long long>(rows) * width) return;
    const long long r = i / width;
    const int c = static_cast<int>(i % width);
    float y = 0.f;
    for (int j = 0; j < taps; ++j) y = fmaf(weight[c * taps + j], load(cin, kind, (r + dilation * j) * width + c), y);
    const float yb = rounded(y, kind);
    const float act = rounded(yb * rounded(sigmoid(yb), kind), kind);
    store(out, kind, i, load(h, kind, i) + rounded(load(gated, kind, i) + act, kind));
}


// Batched single-token multi-stream BF16 PLE conv + in-place 1-row tail shift (bit-exact to copy + tf_fn_ple_conv).
using PleU32x4 = uint32_t __attribute__((ext_vector_type(4), aligned(16)));

extern "C" __global__ void __launch_bounds__(256)
tf_fn_ple_conv_batch_bf16(uint16_t* const* __restrict__ tails, const uint16_t* __restrict__ cur,
                          const float* __restrict__ weight, const uint16_t* __restrict__ gated,
                          const uint16_t* __restrict__ h, uint16_t* __restrict__ out, int rows, int width, int taps,
                          int dilation) {
    const int r = blockIdx.y;
    const int c8 = blockIdx.x * 256 + threadIdx.x;
    const int w8 = width >> 3;
    if (r >= rows || c8 >= w8) return;
    const int c0 = c8 << 3;
    uint16_t* const tail = tails[r];
    const long long row_off = static_cast<long long>(r) * width;
    const PleU32x4 cur_v = reinterpret_cast<const PleU32x4*>(cur + row_off)[c8];
    float y[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int j = 0; j < taps; ++j) {
        const PleU32x4 cv =
            (j + 1 < taps) ? reinterpret_cast<const PleU32x4*>(tail + static_cast<long long>(dilation * j) * width)[c8]
                           : cur_v;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            y[2 * e] = fmaf(weight[(c0 + 2 * e) * taps + j], bf16_to_float(static_cast<uint16_t>(cv[e] & 0xffffu)), y[2 * e]);
            y[2 * e + 1] =
                fmaf(weight[(c0 + 2 * e + 1) * taps + j], bf16_to_float(static_cast<uint16_t>(cv[e] >> 16)), y[2 * e + 1]);
        }
    }
    const PleU32x4 gv = reinterpret_cast<const PleU32x4*>(gated + row_off)[c8];
    const PleU32x4 hv = reinterpret_cast<const PleU32x4*>(h + row_off)[c8];
    PleU32x4 ov;
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        const float yb0 = rounded(y[2 * e], 2);
        const float a0 = rounded(yb0 * rounded(sigmoid(yb0), 2), 2);
        const float o0 = bf16_to_float(static_cast<uint16_t>(hv[e] & 0xffffu)) +
                         rounded(bf16_to_float(static_cast<uint16_t>(gv[e] & 0xffffu)) + a0, 2);
        const float yb1 = rounded(y[2 * e + 1], 2);
        const float a1 = rounded(yb1 * rounded(sigmoid(yb1), 2), 2);
        const float o1 = bf16_to_float(static_cast<uint16_t>(hv[e] >> 16)) +
                         rounded(bf16_to_float(static_cast<uint16_t>(gv[e] >> 16)) + a1, 2);
        ov[e] = static_cast<unsigned>(float_to_bf16(o0)) | (static_cast<unsigned>(float_to_bf16(o1)) << 16);
    }
    reinterpret_cast<PleU32x4*>(out + row_off)[c8] = ov;
    const int tail_rows = dilation * (taps - 1);
    if (tail_rows > 0) {
        for (int t = 0; t < tail_rows - 1; ++t) {
            reinterpret_cast<PleU32x4*>(tail + static_cast<long long>(t) * width)[c8] =
                reinterpret_cast<const PleU32x4*>(tail + static_cast<long long>(t + 1) * width)[c8];
        }
        reinterpret_cast<PleU32x4*>(tail + static_cast<long long>(tail_rows - 1) * width)[c8] = cur_v;
    }
}


// Batched multi-row anchored BF16 PLE shift + scatter + conv + single-row tail commit (0-ULP bit-exact).
extern "C" __global__ void __launch_bounds__(256)
tf_fn_ple_conv_anchor_batch_bf16(uint16_t* const* __restrict__ cins, uint16_t* const* __restrict__ tails,
                                 const int* __restrict__ first, const int* __restrict__ count,
                                 const int* __restrict__ dev_prev_n, const int* __restrict__ dev_prev_idx,
                                 const uint16_t* __restrict__ cur, const float* __restrict__ weight,
                                 const uint16_t* __restrict__ gated, const uint16_t* __restrict__ h,
                                 uint16_t* __restrict__ out, int slots, int max_window, int width, int taps,
                                 int dilation) {
    const int si = blockIdx.y;
    const int c8 = blockIdx.x * 256 + threadIdx.x;
    const int w8 = width >> 3;
    const int tail_rows = dilation * (taps - 1);
    if (si >= slots || c8 >= w8 || tail_rows > 16) return;
    const int c0 = c8 << 3;
    const int cnt = count[si];
    if (cnt <= 0) return;
    uint16_t* const cin = cins[si];
    uint16_t* const tail = tails[si];
    const int row0 = first[si];

    if (tail_rows > 0) {
        const int prev_n = dev_prev_n[si];
        if (prev_n <= 0) {
            for (int t = 0; t < tail_rows; ++t) {
                reinterpret_cast<PleU32x4*>(cin + static_cast<long long>(t) * width)[c8] =
                    reinterpret_cast<const PleU32x4*>(tail + static_cast<long long>(t) * width)[c8];
            }
        } else {
            const int* pidx = dev_prev_idx + static_cast<size_t>(si) * max_window;
            for (int t = 0; t < tail_rows; ++t) {
                const int at = prev_n - tail_rows + t;
                const int src_row = at < 0 ? (tail_rows + at) : (tail_rows + pidx[at]);
                reinterpret_cast<PleU32x4*>(cin + static_cast<long long>(t) * width)[c8] =
                    reinterpret_cast<const PleU32x4*>(cin + static_cast<long long>(src_row) * width)[c8];
            }
        }
    }

    for (int lr = 0; lr < cnt; ++lr) {
        const long long row_off = static_cast<long long>(row0 + lr) * width;
        const PleU32x4 cur_v = reinterpret_cast<const PleU32x4*>(cur + row_off)[c8];
        reinterpret_cast<PleU32x4*>(cin + static_cast<long long>(tail_rows + lr) * width)[c8] = cur_v;
        float y[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        for (int j = 0; j < taps; ++j) {
            const PleU32x4 cv =
                (j + 1 < taps)
                    ? reinterpret_cast<const PleU32x4*>(cin + static_cast<long long>(lr + dilation * j) * width)[c8]
                    : cur_v;
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                y[2 * e] = fmaf(weight[(c0 + 2 * e) * taps + j], bf16_to_float(static_cast<uint16_t>(cv[e] & 0xffffu)), y[2 * e]);
                y[2 * e + 1] =
                    fmaf(weight[(c0 + 2 * e + 1) * taps + j], bf16_to_float(static_cast<uint16_t>(cv[e] >> 16)), y[2 * e + 1]);
            }
        }
        const PleU32x4 gv = reinterpret_cast<const PleU32x4*>(gated + row_off)[c8];
        const PleU32x4 hv = reinterpret_cast<const PleU32x4*>(h + row_off)[c8];
        PleU32x4 ov;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const float yb0 = rounded(y[2 * e], 2);
            const float a0 = rounded(yb0 * rounded(sigmoid(yb0), 2), 2);
            const float o0 = bf16_to_float(static_cast<uint16_t>(hv[e] & 0xffffu)) +
                             rounded(bf16_to_float(static_cast<uint16_t>(gv[e] & 0xffffu)) + a0, 2);
            const float yb1 = rounded(y[2 * e + 1], 2);
            const float a1 = rounded(yb1 * rounded(sigmoid(yb1), 2), 2);
            const float o1 = bf16_to_float(static_cast<uint16_t>(hv[e] >> 16)) +
                             rounded(bf16_to_float(static_cast<uint16_t>(gv[e] >> 16)) + a1, 2);
            ov[e] = static_cast<unsigned>(float_to_bf16(o0)) | (static_cast<unsigned>(float_to_bf16(o1)) << 16);
        }
        reinterpret_cast<PleU32x4*>(out + row_off)[c8] = ov;
    }

    if (cnt == 1 && tail_rows > 0) {
        for (int t = 0; t < tail_rows; ++t) {
            reinterpret_cast<PleU32x4*>(tail + static_cast<long long>(t) * width)[c8] =
                reinterpret_cast<const PleU32x4*>(cin + static_cast<long long>(1 + t) * width)[c8];
        }
    }
}

}  // namespace
