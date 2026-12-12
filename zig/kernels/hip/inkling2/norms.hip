// Inkling 2's embedding norm and residuals on HIP: HIP-RMS-W32, HIP-RETRIEVE-W32, HIP-NORM-W and HIP-AR-SHARES.
#include "inkling2/w32.hpp"
#include "inkling2/zmath.hpp"

namespace ink2n {

using ink2w::kChunk;
using ink2w::kLanes;
using ink2z::bf;
using ink2z::roundbf;
using ink2z::tobf;

constexpr int kThreads = 256;           // a block takes one row
constexpr int kWaves = kThreads / kLanes;  // wave w takes sources w and w + 8
constexpr int kMaxBlocks = 8;
constexpr int kMaxSources = kMaxBlocks + 1;
constexpr int kMaxQueries = 3;
constexpr float kFixedEps = 1e-6f;  // the eps_fixed control's eps, both checkpoints' rms_norm_eps

// What a control plants; kServed is the named baselines' (hip_norms.zig's Plant order).
enum Plant {
    kServed,
    kRsqrt,
    kSerialRho,
    kSerialDot,
    kButterflyDesc,
    kUnfusedSq,
    kFusedShares,
    kSourcesDesc,
    kExpf,
    kNormBf16,
    kHBf16,
    kSkipSource,
    kNoNorm,
    kEpsFixed
};

// A residual call (hip_norms.zig's Args): the blocks then the partial, each [rows][hidden], against nq queries.
struct Mix {
    const uint16_t* blocks[kMaxBlocks];
    const void* partial;  // bf16 when partial_bf16, else f32
    const float* query;   // f32 [nq][hidden]; null: the partial alone, normed (the mix only)
    const uint16_t* norm[kMaxQueries];
    void* out;  // the raw residual: f32 [nq][rows][hidden]; the mix: bf16 [nq][rows][hidden]
    int n_blocks, partial_bf16, nq, rows, hidden;
    float eps, scale;
    int pad;
};

// One source row, bf16 or f32, read a chunk at a time (or an element at a time by the serial controls).
struct Src {
    const void* p;
    bool f32;

    __device__ __forceinline__ void load(int c, float (&x)[kChunk]) const {
        if (f32)
            ink2w::chunk(static_cast<const float*>(p), c, x);
        else
            ink2w::chunk(static_cast<const uint16_t*>(p), c, x);
    }

    __device__ __forceinline__ float at(int e) const {
        return f32 ? static_cast<const float*>(p)[e] : bf(static_cast<const uint16_t*>(p)[e]);
    }
};

// Source j of a call's row: block j, or the partial after the blocks.
__device__ __forceinline__ Src source(const Mix& a, int j, size_t row) {
    const size_t at = row * a.hidden;
    if (j < a.n_blocks) return {a.blocks[j] + at, false};
    if (a.partial_bf16) return {static_cast<const uint16_t*>(a.partial) + at, false};
    return {static_cast<const float*>(a.partial) + at, true};
}

// HIP-RMS-W32's sum of squares of a row of `chunks` chunks: each lane's chunks ascending by fmaf, then the butterfly.
template <int P, class Load>
__device__ __forceinline__ float squares(Load load, int lane, int chunks) {
    float s = 0.0f;
    if (P == kSerialRho) {  // one serial unfused chain on lane 0, in element order
        if (lane == 0)
            for (int c = 0; c < chunks; ++c) {
                float x[kChunk];
                load(c, x);
#pragma unroll
                for (int j = 0; j < kChunk; ++j) s = s + x[j] * x[j];
            }
        return __shfl(s, 0, 32);
    }
    for (int c = lane; c < chunks; c += kLanes) {
        float x[kChunk];
        load(c, x);
        if (P == kUnfusedSq) {
#pragma unroll
            for (int j = 0; j < kChunk; ++j) s = s + x[j] * x[j];
        } else {
            s = ink2w::squares(x, s);
        }
    }
    return ink2w::butterfly<P == kButterflyDesc>(s);
}

// rho's inverse: HIP-RMS-W32's mean, plus eps, then 1 / sqrt; the controls take rsqrt or a fixed eps.
template <int P>
__device__ __forceinline__ float inverse(float s, int n, float eps) {
    const float e = P == kEpsFixed ? kFixedEps : eps;
    if (P == kRsqrt) return rsqrtf(s / static_cast<float>(n) + e);
    return ink2w::inverse(s, n, e);
}

// e^v as HIP-AR-SHARES takes it: Zig's f32 exp from zmath.hpp; a control takes the device's expf.
template <int P>
__device__ __forceinline__ float ex(float v) {
    return P == kExpf ? expf(v) : ink2z::zexp(v);
}

// A block's LDS: each source's inverse, each query's logits then shares, each mixed row's inverse.
struct Stage {
    float inv[kMaxSources];
    float logit[kMaxQueries][kMaxSources];
    float inv_h[kMaxQueries];
};

// Wave w takes sources w and w + 8: HIP-RMS-W32's inverse, then HIP-RETRIEVE-W32's logit against each query.
template <int P>
__device__ __forceinline__ void retrieve(const Mix& a, size_t row, int n, Stage& st) {
    const int t = threadIdx.x, wave = t / kLanes, lane = t % kLanes, H = a.hidden, chunks = H / kChunk;
    for (int j = wave; j < n; j += kWaves) {
        const Src s = source(a, j, row);
        const float inv = inverse<P>(squares<P>([&](int c, float (&x)[kChunk]) { s.load(c, x); }, lane, chunks), H, a.eps);
        float d[kMaxQueries] = {0.0f, 0.0f, 0.0f};
        if (P == kSerialDot) {  // one serial unfused chain on lane 0, in element order
            if (lane == 0)
                for (int q = 0; q < a.nq; ++q)
                    for (int e = 0; e < H; ++e) d[q] = d[q] + a.query[static_cast<size_t>(q) * H + e] * (s.at(e) * inv);
            for (int q = 0; q < kMaxQueries; ++q) d[q] = __shfl(d[q], 0, 32);
        } else {
            for (int c = lane; c < chunks; c += kLanes) {
                float x[kChunk];
                s.load(c, x);
                for (int q = 0; q < a.nq; ++q) {
                    float qc[kChunk];
                    ink2w::chunk(a.query + static_cast<size_t>(q) * H, c, qc);
                    d[q] = ink2w::dot(qc, x, inv, d[q]);
                }
            }
            for (int q = 0; q < kMaxQueries; ++q) d[q] = ink2w::butterfly<P == kButterflyDesc>(d[q]);
        }
        if (lane == 0) {
            st.inv[j] = inv;
            for (int q = 0; q < a.nq; ++q) st.logit[q][j] = d[q] * a.scale;
        }
    }
}

// Source i of n in the order HIP-AR-SHARES takes them: ascending (a control: descending).
template <int P>
__device__ __forceinline__ int order(int n, int i) {
    return P == kSourcesDesc ? n - 1 - i : i;
}

// HIP-AR-SHARES' weights, a thread a query: the max from -inf, each exp of the difference, the sum from +0, a quotient.
template <int P>
__device__ __forceinline__ void softmax(const Mix& a, int n, Stage& st) {
    const int q = threadIdx.x;
    if (q >= a.nq) return;
    float* l = st.logit[q];
    float top = -__builtin_inff();
    for (int j = 0; j < n; ++j) top = fmaxf(top, l[j]);
    float den = 0.0f;
    for (int i = 0; i < n; ++i) den = den + ex<P>(l[order<P>(n, i)] - top);
    for (int j = 0; j < n; ++j) l[j] = ex<P>(l[j] - top) / den;
}

// Query q's residual at chunk c: h = (+0 + w_0 z_0) + w_1 z_1 ..., z_j = x_j * inv_j, unfused, ascending source order.
template <int P>
__device__ __forceinline__ void shares(const Mix& a, size_t row, int n, int q, int c, const Stage& st, float (&h)[kChunk]) {
#pragma unroll
    for (int e = 0; e < kChunk; ++e) h[e] = 0.0f;
    for (int i = 0; i < n; ++i) {
        const int j = order<P>(n, i);
        if (P == kSkipSource && j == n - 1 && n > 1) continue;
        float x[kChunk];
        source(a, j, row).load(c, x);
        const float w = st.logit[q][j], inv = st.inv[j];
#pragma unroll
        for (int e = 0; e < kChunk; ++e) {
            const float z = x[e] * inv;
            h[e] = P == kFusedShares ? fmaf(w, z, h[e]) : h[e] + w * z;
        }
    }
}

// The raw residual: block (row), each query's f32 row from the call's sources, unrounded.
template <int P>
__device__ __forceinline__ void residual(const Mix& a, Stage& st) {
    const size_t row = blockIdx.x;
    const int n = a.n_blocks + 1, H = a.hidden, chunks = H / kChunk;
    retrieve<P>(a, row, n, st);
    __syncthreads();
    softmax<P>(a, n, st);
    __syncthreads();
    for (int c = threadIdx.x; c < chunks; c += kThreads)
        for (int q = 0; q < a.nq; ++q) {
            float h[kChunk];
            shares<P>(a, row, n, q, c, st, h);
            float4* o = reinterpret_cast<float4*>(static_cast<float*>(a.out) + (static_cast<size_t>(q) * a.rows + row) * H) + 2 * c;
            o[0] = make_float4(h[0], h[1], h[2], h[3]);
            o[1] = make_float4(h[4], h[5], h[6], h[7]);
        }
}

// HIP-NORM-W of a chunk into bf16: w * (h * inv), two f32 multiplies, one round; the controls round or skip the norm.
template <int P>
__device__ __forceinline__ void normW(const uint16_t* w, uint16_t* out, int c, const float (&h)[kChunk], float inv) {
    float wv[kChunk];
    ink2w::chunk(w, c, wv);
    uint16_t y[kChunk];
#pragma unroll
    for (int e = 0; e < kChunk; ++e) {
        const float v = h[e] * inv;
        y[e] = P == kNoNorm ? tobf(h[e]) : tobf(wv[e] * (P == kNormBf16 ? roundbf(v) : v));
    }
    uint4 packed;
    packed.x = y[0] | static_cast<uint32_t>(y[1]) << 16;
    packed.y = y[2] | static_cast<uint32_t>(y[3]) << 16;
    packed.z = y[4] | static_cast<uint32_t>(y[5]) << 16;
    packed.w = y[6] | static_cast<uint32_t>(y[7]) << 16;
    reinterpret_cast<uint4*>(out)[c] = packed;
}

// A mixed row's chunk as its norm reads it; the h_bf16 control rounds it to bf16 first.
template <int P>
__device__ __forceinline__ void mixed(const Mix& a, size_t row, int n, int q, int c, const Stage& st, float (&h)[kChunk]) {
    if (!a.query)
        source(a, n - 1, row).load(c, h);
    else
        shares<P>(a, row, n, q, c, st, h);
    if (P == kHBf16)
#pragma unroll
        for (int e = 0; e < kChunk; ++e) h[e] = roundbf(h[e]);
}

// The mix: block (row), each query's residual (or, with no query, the partial alone), then HIP-RMS-W32 and HIP-NORM-W.
template <int P>
__device__ __forceinline__ void mix(const Mix& a, Stage& st) {
    const size_t row = blockIdx.x;
    const int t = threadIdx.x, wave = t / kLanes, lane = t % kLanes;
    const int n = a.query ? a.n_blocks + 1 : 1, H = a.hidden, chunks = H / kChunk;
    if (a.query) {
        retrieve<P>(a, row, n, st);
        __syncthreads();
        softmax<P>(a, n, st);
        __syncthreads();
    }
    if (wave < a.nq) {
        const auto load = [&](int c, float (&h)[kChunk]) { mixed<P>(a, row, n, wave, c, st, h); };
        const float inv = P == kNoNorm && !a.query ? 1.0f : inverse<P>(squares<P>(load, lane, chunks), H, a.eps);
        if (lane == 0) st.inv_h[wave] = inv;
    }
    __syncthreads();
    for (int c = t; c < chunks; c += kThreads)
        for (int q = 0; q < a.nq; ++q) {
            float h[kChunk];
            mixed<P>(a, row, n, q, c, st, h);
            uint16_t* o = static_cast<uint16_t*>(a.out) + (static_cast<size_t>(q) * a.rows + row) * H;
            if (P == kNoNorm && !a.query) {
                normW<kNoNorm>(a.norm[q], o, c, h, 1.0f);
            } else {
                normW<P == kNoNorm ? kServed : P>(a.norm[q], o, c, h, st.inv_h[q]);
            }
        }
}

// The embedding: block (row), its id's table row through HIP-RMS-W32 and HIP-NORM-W by embed_norm.
template <int P>
__device__ __forceinline__ void embed(const int* ids, const uint16_t* table, const uint16_t* w, uint16_t* out, int H, float eps, float* inv) {
    const size_t row = blockIdx.x;
    const int t = threadIdx.x, chunks = H / kChunk;
    const uint16_t* x = table + static_cast<size_t>(ids[row]) * H;
    if (t < kLanes) {
        const float v = inverse<P>(squares<P>([&](int c, float (&e)[kChunk]) { ink2w::chunk(x, c, e); }, t, chunks), H, eps);
        if (t == 0) *inv = v;
    }
    __syncthreads();
    for (int c = t; c < chunks; c += kThreads) {
        float e[kChunk];
        ink2w::chunk(x, c, e);
        normW<P>(w, out + row * H, c, e, *inv);
    }
}

}  // namespace ink2n

// Grid (rows), blocks of 256: each row's embedding into bf16 [rows][hidden].
#define INK2_EMBED(name, plant)                                                                                    \
    extern "C" __global__ void __launch_bounds__(ink2n::kThreads)                                                  \
        name(const int* __restrict__ ids, const uint16_t* __restrict__ table, const uint16_t* __restrict__ w,      \
             uint16_t* __restrict__ out, int hidden, float eps) {                                                 \
        __shared__ float inv;                                                                                      \
        ink2n::embed<plant>(ids, table, w, out, hidden, eps, &inv);                                                \
    }
// Grid (rows), blocks of 256: the raw residual of each row and query.
#define INK2_AR(name, plant)                                                                                       \
    extern "C" __global__ void __launch_bounds__(ink2n::kThreads) name(const ink2n::Mix a) {                       \
        __shared__ ink2n::Stage st;                                                                                \
        ink2n::residual<plant>(a, st);                                                                             \
    }
// Grid (rows), blocks of 256: the normed mix of each row and query.
#define INK2_MIX(name, plant)                                                                                      \
    extern "C" __global__ void __launch_bounds__(ink2n::kThreads) name(const ink2n::Mix a) {                       \
        __shared__ ink2n::Stage st;                                                                                \
        ink2n::mix<plant>(a, st);                                                                                  \
    }

// Each kernel, then the contract's controls (hip_norms.zig's `plants` order).
INK2_EMBED(tf_ink2_embed, ink2n::kServed)
INK2_EMBED(tf_ink2_embed_ctl_serial_rho, ink2n::kSerialRho)
INK2_EMBED(tf_ink2_embed_ctl_norm_bf16, ink2n::kNormBf16)
INK2_EMBED(tf_ink2_embed_ctl_eps_fixed, ink2n::kEpsFixed)
INK2_AR(tf_ink2_ar, ink2n::kServed)
INK2_AR(tf_ink2_ar_ctl_rsqrt, ink2n::kRsqrt)
INK2_AR(tf_ink2_ar_ctl_serial_rho, ink2n::kSerialRho)
INK2_AR(tf_ink2_ar_ctl_serial_dot, ink2n::kSerialDot)
INK2_AR(tf_ink2_ar_ctl_butterfly_desc, ink2n::kButterflyDesc)
INK2_AR(tf_ink2_ar_ctl_unfused_sq, ink2n::kUnfusedSq)
INK2_AR(tf_ink2_ar_ctl_fused_shares, ink2n::kFusedShares)
INK2_AR(tf_ink2_ar_ctl_sources_desc, ink2n::kSourcesDesc)
INK2_AR(tf_ink2_ar_ctl_expf, ink2n::kExpf)
INK2_AR(tf_ink2_ar_ctl_eps_fixed, ink2n::kEpsFixed)
INK2_MIX(tf_ink2_mix, ink2n::kServed)
INK2_MIX(tf_ink2_mix_ctl_serial_rho, ink2n::kSerialRho)
INK2_MIX(tf_ink2_mix_ctl_butterfly_desc, ink2n::kButterflyDesc)
INK2_MIX(tf_ink2_mix_ctl_h_bf16, ink2n::kHBf16)
INK2_MIX(tf_ink2_mix_ctl_skip_source, ink2n::kSkipSource)
INK2_MIX(tf_ink2_mix_ctl_norm_bf16, ink2n::kNormBf16)
INK2_MIX(tf_ink2_mix_ctl_no_norm, ink2n::kNoNorm)
INK2_MIX(tf_ink2_mix_ctl_eps_fixed, ink2n::kEpsFixed)
