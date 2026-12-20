// NemoChonk's own kernels: wide residual, clamped ReLU squared, sigmoid router, GDP's prep and out, DSA's attention.
#include "ops/common.hpp"

namespace {
constexpr int kStreams = 3;
constexpr int kRouteThreads = 256;
constexpr int kMostExperts = 1024;
constexpr int kMostPicks = 16;
constexpr int kGdpP = 3;          // Householder steps a token
constexpr int kGdpDk = 128;       // GDP key width
constexpr int kGdpDv = 64;        // GDP value width
constexpr int kHead = 256;        // DSA head width
constexpr int kTopk = 2048;       // most keys a DSA query attends
constexpr int kIdxHeads = 4;      // indexer heads
constexpr int kIdxDim = 128;      // indexer width
constexpr int kNormWidth = 4096;  // widest LayerNorm row
constexpr int kSelThreads = 1024;
constexpr int kKvFp8 = 3;         // KV kind: e4m3 with an fp32 scale a row

// The sum or the max over a block of N threads (a power of two) through `buf`; every thread gets it.
template <int N, bool MAX = false>
__device__ float block_reduce(float v, float* buf) {
    buf[threadIdx.x] = v;
    __syncthreads();
    for (int h = N / 2; h > 0; h >>= 1) {
        if (threadIdx.x < h) {
            const float o = buf[threadIdx.x + h];
            buf[threadIdx.x] = MAX ? fmaxf(buf[threadIdx.x], o) : buf[threadIdx.x] + o;
        }
        __syncthreads();
    }
    const float r = buf[0];
    __syncthreads();
    return r;
}

__device__ float sum32(float x) {
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) x += __shfl_xor(x, mask, 32);
    return x;
}

// OCP e4m3fn, round to nearest even, saturating at 448.
__device__ unsigned e4m3_code(float x) {
    const unsigned sign = x < 0.f ? 0x80u : 0u;
    const float a = fabsf(x);
    if (!(a < 464.f)) return sign | 0x7eu;
    if (a < 0.015625f) return sign | static_cast<unsigned>(rintf(a * 512.f));
    const unsigned u = __float_as_uint(a);
    int e = static_cast<int>(u >> 23) - 127 + 7;
    unsigned m = (u >> 20) & 7u;
    const unsigned rest = u & 0xfffffu;
    if (rest > 0x80000u || (rest == 0x80000u && (m & 1u))) ++m;
    if (m == 8u) {
        m = 0;
        ++e;
    }
    if (e > 15 || (e == 15 && m == 7u)) return sign | 0x7eu;
    return sign | static_cast<unsigned>(e) << 3 | m;
}

__device__ float e4m3_value(unsigned c) {
    const int e = static_cast<int>((c >> 3) & 15u);
    const float m = static_cast<float>(c & 7u);
    const float v = e == 0 ? m * 0.001953125f : ldexpf(1.f + m * 0.125f, e - 7);
    return c & 0x80u ? -v : v;
}

// Value i of cache row `row` (`width` wide): bf16 / fp16 as stored, or e4m3 times the row's scale.
__device__ float kv_load(const void* c, const float* scale, int kind, long long row, int width, int i) {
    if (kind == kKvFp8) return e4m3_value(static_cast<const uint8_t*>(c)[row * width + i]) * scale[row];
    return load(c, kind, row * width + i);
}

// A float's key in unsigned order.
__device__ unsigned order_key(float f) {
    const unsigned u = __float_as_uint(f);
    return u & 0x80000000u ? ~u : u | 0x80000000u;
}
}  // namespace

// out = sum of alpha_s * streams_s, each product rounded to `s_kind` as torch's reader, the sum stored as `kind`.
extern "C" __global__ void __launch_bounds__(256)
tf_nc_wide_read(const void* streams, int s_kind, float a0, float a1, float a2, void* out, int kind, int d) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= d) return;
    const long long r = blockIdx.y;
    const long long at = r * kStreams * d + c;
    const float p0 = rounded(load(streams, s_kind, at) * rounded(a0, s_kind), s_kind);
    const float p1 = rounded(load(streams, s_kind, at + d) * rounded(a1, s_kind), s_kind);
    const float p2 = rounded(load(streams, s_kind, at + 2 * d) * rounded(a2, s_kind), s_kind);
    store(out, kind, r * d + c, p0 + p1 + p2);
}

// rms(tf_nc_wide_read's row) * weight: the read rounded to `kind`, each thread's squares then the waves' in order.
extern "C" __global__ void __launch_bounds__(256)
tf_nc_read_norm(const void* streams, int s_kind, float a0, float a1, float a2, const float* weight, void* out, int kind,
                int d, float eps) {
    __shared__ float row_v[4096];
    __shared__ float part[8];
    const long long r = blockIdx.x;
    const float q0 = rounded(a0, s_kind), q1 = rounded(a1, s_kind), q2 = rounded(a2, s_kind);
    float sum = 0.f;
#pragma unroll 4
    for (int c = threadIdx.x; c < d; c += 256) {
        const long long at = r * kStreams * d + c;
        const float p0 = rounded(load(streams, s_kind, at) * q0, s_kind);
        const float p1 = rounded(load(streams, s_kind, at + d) * q1, s_kind);
        const float p2 = rounded(load(streams, s_kind, at + 2 * d) * q2, s_kind);
        const float v = rounded(p0 + p1 + p2, kind);
        row_v[c] = v;
        sum += v * v;
    }
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) sum += __shfl_xor(sum, mask, 32);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = sum;
    __syncthreads();
    float total = 0.f;
#pragma unroll
    for (int w = 0; w < 8; ++w) total += part[w];
    const float inv = rsqrtf(total / static_cast<float>(d) + eps);
#pragma unroll 4
    for (int c = threadIdx.x; c < d; c += 256) store(out, kind, r * d + c, row_v[c] * inv * weight[c]);
}

// streams_s = g_s * streams_s + w_s * u in fp32, rounded to `s_kind` (u of `kind`); g_s zero writes w_s * u alone.
extern "C" __global__ void __launch_bounds__(256)
tf_nc_wide_write(void* streams, int s_kind, const void* u, int kind, float g0, float g1, float g2, float w0, float w1,
                 float w2, int d) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= d) return;
    const long long r = blockIdx.y;
    const float x = load(u, kind, r * d + c);
    const long long at = r * kStreams * d + c;
    const float g[kStreams] = {g0, g1, g2};
    const float w[kStreams] = {w0, w1, w2};
#pragma unroll
    for (int i = 0; i < kStreams; ++i) {
        const float keep = g[i] == 0.f ? 0.f : g[i] * load(streams, s_kind, at + i * d);
        store(streams, s_kind, at + i * d, keep + w[i] * x);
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

// GDP for tf_gated_delta from the conv's q, k, v: a token as 3 sub-steps, q k l2 normed, q last, the decay first.
extern "C" __global__ void __launch_bounds__(kGdpDk)
tf_nc_gdp_prep(const float* cq, const float* ck, const float* cv, const float* a, const float* b, const float* a_log,
               const float* dt_bias, float* q, float* k, float* v, float* gate, float* beta, int heads, int kind) {
    __shared__ float buf[kGdpDk];
    const int h = blockIdx.x;
    const int i = threadIdx.x;
    const long long t = blockIdx.y;
    const float qv = rounded(cq[(t * heads + h) * kGdpDk + i], kind);
    const float qn = qv * rsqrtf(block_reduce<kGdpDk>(qv * qv, buf) + 1e-6f) * 0.08838834764831845f;
    for (int p = 0; p < kGdpP; ++p) {
        const long long sub = (t * kGdpP + p) * heads + h;
        const long long hp = t * heads * kGdpP + h * kGdpP + p;
        q[sub * kGdpDk + i] = p == kGdpP - 1 ? qn : 0.f;
        const float kv = rounded(ck[hp * kGdpDk + i], kind);
        k[sub * kGdpDk + i] = kv * rsqrtf(block_reduce<kGdpDk>(kv * kv, buf) + 1e-6f);
        if (i < kGdpDv) v[sub * kGdpDv + i] = rounded(cv[hp * kGdpDv + i], kind);
        if (i == 0) {
            beta[sub] = sigmoid(rounded(b[hp], kind));
            const float x = rounded(a[t * heads + h], kind) + dt_bias[h];
            const float soft = x > 20.f ? x : log1pf(expf(x));
            gate[sub] = p == 0 ? expf(-expf(a_log[h]) * soft) : 1.f;
        }
    }
}

// GDP's output: the last sub-step's readout times silu(z), RMS-normed a head, times o_norm, stored as `kind`.
extern "C" __global__ void __launch_bounds__(kGdpDv)
tf_nc_gdp_out(const float* y, const void* z, int z_kind, const float* norm, void* out, int kind, int heads, float eps) {
    __shared__ float buf[kGdpDv];
    const int h = blockIdx.x;
    const int j = threadIdx.x;
    const long long t = blockIdx.y;
    const float o = y[((t * kGdpP + kGdpP - 1) * heads + h) * kGdpDv + j];
    const long long at = (t * heads + h) * kGdpDv + j;
    const float u = o * silu(load(z, z_kind, at));
    const float ms = block_reduce<kGdpDv>(u * u, buf) / static_cast<float>(kGdpDv);
    store(out, kind, at, u * rsqrtf(ms + eps) * norm[h * kGdpDv + j]);
}

// torch's layer_norm in fp32 of a row of `x_kind` (weight and bias fp32), stored as `kind`.
extern "C" __global__ void __launch_bounds__(256)
tf_nc_layernorm(const void* x, int x_kind, const float* w, const float* b, void* out, int kind, int width, float eps) {
    __shared__ float row[kNormWidth];
    __shared__ float buf[256];
    const long long r = blockIdx.x;
    float part = 0.f;
    for (int i = threadIdx.x; i < width; i += 256) {
        row[i] = load(x, x_kind, r * width + i);
        part += row[i];
    }
    const float mean = block_reduce<256>(part, buf) / static_cast<float>(width);
    part = 0.f;
    for (int i = threadIdx.x; i < width; i += 256) part += (row[i] - mean) * (row[i] - mean);
    const float inv = rsqrtf(block_reduce<256>(part, buf) / static_cast<float>(width) + eps);
    for (int i = threadIdx.x; i < width; i += 256) store(out, kind, r * width + i, (row[i] - mean) * inv * w[i] + b[i]);
}

// Cache rows pos0 + r from src rows r (`width` <= 256): bf16 / fp16 as is, or e4m3 over the row's amax / 448.
extern "C" __global__ void __launch_bounds__(256)
tf_nc_kv_put(const void* src, int src_kind, void* cache, float* scale, int kind, int width, long long pos0) {
    __shared__ float buf[256];
    const int i = threadIdx.x;
    const long long r = blockIdx.x;
    const long long row = pos0 + r;
    const float v = i < width ? load(src, src_kind, r * width + i) : 0.f;
    if (kind != kKvFp8) {
        if (i < width) store(cache, kind, row * width + i, v);
        return;
    }
    const float amax = block_reduce<256, true>(fabsf(v), buf);
    const float s = amax > 0.f ? amax / 448.f : 1.f;
    if (i == 0) scale[row] = s;
    if (i < width) static_cast<uint8_t*>(cache)[row * width + i] = static_cast<uint8_t>(e4m3_code(v / s));
}

// Indexer score of key s for row t: sum over heads of relu(q_h . k_s) * w_h * wscale; -inf after pos0 + t.
extern "C" __global__ void __launch_bounds__(256)
tf_nc_index_score(const void* q, int q_kind, const void* w, int w_kind, float wscale, const void* kc, const float* ks,
                  int kv_kind, float* scores, int kv_len, long long pos0) {
    __shared__ float qs[kIdxHeads * kIdxDim];
    __shared__ float ws[kIdxHeads];
    const long long t = blockIdx.y;
    for (int i = threadIdx.x; i < kIdxHeads * kIdxDim; i += 256) qs[i] = load(q, q_kind, t * kIdxHeads * kIdxDim + i);
    if (threadIdx.x < kIdxHeads) ws[threadIdx.x] = load(w, w_kind, t * kIdxHeads + threadIdx.x) * wscale;
    __syncthreads();
    const int lane = threadIdx.x % 32;
    const long long s = static_cast<long long>(blockIdx.x) * 8 + threadIdx.x / 32;
    if (s >= kv_len) return;
    float kv[4];
#pragma unroll
    for (int e = 0; e < 4; ++e) kv[e] = kv_load(kc, ks, kv_kind, s, kIdxDim, lane * 4 + e);
    float total = 0.f;
#pragma unroll
    for (int h = 0; h < kIdxHeads; ++h) {
        float d = 0.f;
#pragma unroll
        for (int e = 0; e < 4; ++e) d += qs[h * kIdxDim + lane * 4 + e] * kv[e];
        d = sum32(d);
        total += fmaxf(d, 0.f) * ws[h];
    }
    if (lane == 0) scores[t * kv_len + s] = s <= pos0 + t ? total : -INFINITY;
}

// Row t's keys in index order: all of 0..pos0 + t if they fit in `topk`, else the best (radix select, low ties).
extern "C" __global__ void __launch_bounds__(kSelThreads)
tf_nc_select(const float* scores, int kv_len, int* list, int* count, int topk, long long pos0) {
    __shared__ unsigned hist[256];
    __shared__ unsigned pick[2];
    __shared__ int scan[2][kSelThreads];
    const int tid = threadIdx.x;
    const long long t = blockIdx.x;
    const int n = static_cast<int>(pos0 + t + 1 < kv_len ? pos0 + t + 1 : kv_len);
    int* out = list + t * topk;
    if (n <= topk) {
        for (int i = tid; i < n; i += kSelThreads) out[i] = i;
        if (tid == 0) count[t] = n;
        return;
    }
    const float* sc = scores + t * kv_len;
    unsigned prefix = 0, mask = 0;
    int want = topk;
    for (int shift = 24; shift >= 0; shift -= 8) {
        if (tid < 256) hist[tid] = 0;
        __syncthreads();
        for (int i = tid; i < n; i += kSelThreads) {
            const unsigned key = order_key(sc[i]);
            if ((key & mask) == prefix) atomicAdd(&hist[(key >> shift) & 255u], 1u);
        }
        __syncthreads();
        if (tid == 0) {
            int cum = 0, bin = 255;
            while (cum + static_cast<int>(hist[bin]) < want) cum += hist[bin--];
            pick[0] = prefix | static_cast<unsigned>(bin) << shift;
            pick[1] = static_cast<unsigned>(want - cum);
        }
        __syncthreads();
        prefix = pick[0];
        want = static_cast<int>(pick[1]);
        mask |= 255u << shift;
        __syncthreads();
    }
    const int chunk = (n + kSelThreads - 1) / kSelThreads;
    const int lo = tid * chunk < n ? tid * chunk : n;
    const int hi = lo + chunk < n ? lo + chunk : n;
    int gt = 0, eq = 0;
    for (int i = lo; i < hi; ++i) {
        const unsigned key = order_key(sc[i]);
        gt += key > prefix;
        eq += key == prefix;
    }
    scan[0][tid] = gt;
    scan[1][tid] = eq;
    __syncthreads();
    for (int off = 1; off < kSelThreads; off <<= 1) {
        const int a = tid >= off ? scan[0][tid - off] : 0;
        const int b = tid >= off ? scan[1][tid - off] : 0;
        __syncthreads();
        scan[0][tid] += a;
        scan[1][tid] += b;
        __syncthreads();
    }
    int g = scan[0][tid] - gt, e = scan[1][tid] - eq;
    for (int i = lo; i < hi; ++i) {
        const unsigned key = order_key(sc[i]);
        if (key > prefix) out[g++ + (e < want ? e : want)] = i;
        else if (key == prefix) {
            if (e < want) out[g + e] = i;
            ++e;
        }
    }
    if (tid == 0) count[t] = topk;
}

// One head of query row t over its listed keys (one KV head): softmax(q . k * scale) . v in fp32, stored as `kind`.
extern "C" __global__ void __launch_bounds__(256)
tf_nc_attend(const void* q, int q_kind, const void* kc, const float* kscale, const void* vc, const float* vscale,
             int kv_kind, const int* list, const int* count, int topk, void* out, int kind, int heads, float scale) {
    __shared__ float qs[kHead];
    __shared__ float p[kTopk];
    __shared__ float buf[256];
    const int tid = threadIdx.x;
    const long long t = blockIdx.y;
    const long long at = (t * heads + blockIdx.x) * kHead + tid;
    qs[tid] = load(q, q_kind, at);
    __syncthreads();
    const int n = count[t];
    const int* li = list + t * topk;
    const int lane = tid % 32;
    for (int j = tid / 32; j < n; j += 8) {
        float d = 0.f;
#pragma unroll
        for (int e = 0; e < 8; ++e) d += qs[lane * 8 + e] * kv_load(kc, kscale, kv_kind, li[j], kHead, lane * 8 + e);
        d = sum32(d);
        if (lane == 0) p[j] = d * scale;
    }
    __syncthreads();
    float m = -INFINITY;
    for (int j = tid; j < n; j += 256) m = fmaxf(m, p[j]);
    m = block_reduce<256, true>(m, buf);
    float part = 0.f;
    for (int j = tid; j < n; j += 256) {
        p[j] = expf(p[j] - m);
        part += p[j];
    }
    const float total = block_reduce<256>(part, buf);
    float acc = 0.f;
    for (int j = 0; j < n; ++j) acc += p[j] * kv_load(vc, vscale, kv_kind, li[j], kHead, tid);
    store(out, kind, at, acc / total);
}

// y [M, n] = x [M, k] . w [n, k] (fp16) for decode rows (M <= 8, k % 256 == 0): a wave a column, 16-byte weight loads.
extern "C" __global__ void __launch_bounds__(256)
tf_nc_gemv(const void* x, int x_kind, const __half* w, void* y, int y_kind, int M, int n, int k) {
    const int col = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (col >= n) return;
    const uint4* wr = reinterpret_cast<const uint4*>(w + (long long)col * k);
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll 2
    for (int v = lane; v < (k >> 3); v += 32) {
        const uint4 q = wr[v];
        const __half* h = reinterpret_cast<const __half*>(&q);
        float wf[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) wf[j] = __half2float(h[j]);
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (r >= M) break;
            const long long at = (long long)r * k + 8 * v;
            float s = acc[r];
#pragma unroll
            for (int j = 0; j < 8; ++j) s = fmaf(load(x, x_kind, at + j), wf[j], s);
            acc[r] = s;
        }
    }
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        if (r >= M) break;
        float s = acc[r];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) s += __shfl_xor(s, off, 32);
        if (lane == 0) store(y, y_kind, (long long)r * n + col, s);
    }
}

#include "nemochonk/exl3_split.hpp"
#include "nemochonk/exl3_grouped.hpp"
#include "nemochonk/exl3_wmma.hpp"
