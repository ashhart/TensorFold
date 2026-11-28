// Inkling 2's routed experts on HIP under HIP-DOT-Q4: w13 gate/up with the softcapped SwiGLU, w2 down, the combine.
#include "inkling2/experts.hpp"

#include <type_traits>

namespace ink2e {

// OCP E2M1 (FP4): sign, 2 exponent bits, 1 mantissa bit; code 8 is -0.
__device__ __forceinline__ float e2m1(uint32_t n) {
    const uint32_t s = (n & 8u) ? 0x80000000u : 0u;
    const uint32_t e = (n >> 1) & 3u, m = n & 1u;
    if (e == 0u) return f32(s | (m ? 0x3f000000u : 0u));
    return f32(s | ((e + 126u) << 23) | (m << 22));
}

// OCP E4M3FN, its subnormals exact; 0x7f and 0xff are NaN.
__device__ __forceinline__ float e4m3(uint32_t n) {
    const uint32_t s = (n & 0x80u) ? 0x80000000u : 0u;
    const uint32_t e = (n >> 3) & 15u, m = n & 7u;
    if (e == 15u && m == 7u) return f32(0x7fc00000u);
    if (e == 0u) return f32(s | __float_as_uint(static_cast<float>(m) * 0x1.0p-9f));
    return f32(s | ((e + 120u) << 23) | (m << 20));
}

// NVFP4's outer factor: bf16(amax) / bf16(denominator), one fp32 division.
__device__ __forceinline__ float phiOf(const float* amax, const float* den, int expert) {
    return roundbf(amax[expert]) / roundbf(den[0]);
}

constexpr int kWide = 256;  // threads a gate/up or down block: its 64 outputs, a quad of lanes each
constexpr int kBatch = 4;   // routes of one expert that one pass over its rows serves

// What a contract control plants in the dot; kServed is HIP-DOT-Q4.
enum Plant { kServed, kSerial, kW32, kQuarters, kSeqJoin, kRightJoin, kUnfused };

// Routes a pass serves: a control's passes serve one, so its extra accumulators stay in registers.
template <int P> constexpr int kBatchOf = P == kServed ? kBatch : 1;

// A block's LDS: the decode table (NVFP4 bf16 by scale and 4-bit code, MXFP8 each E4M3 code's value), the routes.
template <bool Nv>
struct Stage {
    std::conditional_t<Nv, uint16_t[256 * 16], float[256]> tab;
    int list[kWide];
    int count;
    int seen;
};

// One lane's chunk of a row: its code words (NVFP4 four, MXFP8 eight) and scale bytes (NVFP4 two, MXFP8 one).
struct Chunk {
    uint32_t q[8];
    uint32_t sc;
};

// A workgroup barrier for LDS alone: global loads stay in flight across it.
__device__ __forceinline__ void ldsBarrier() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}

__device__ __forceinline__ float lo16(uint32_t w) { return __uint_as_float(w << 16); }
__device__ __forceinline__ float hi16(uint32_t w) { return __uint_as_float(w & 0xffff0000u); }

// Chunk c of a row: wide rows load 16-byte words; narrow NVFP4 rows load 8-byte halves, a half past k its first again.
template <bool Nv, bool Wide>
__device__ __forceinline__ void load(const uint8_t* row, const uint8_t* srow, int c, int k, Chunk& ch) {
    if constexpr (!Nv) {
        const uint4* p = reinterpret_cast<const uint4*>(row + kChunk * c);
        const uint4 a = p[0], b = p[1];
        ch.q[0] = a.x, ch.q[1] = a.y, ch.q[2] = a.z, ch.q[3] = a.w;
        ch.q[4] = b.x, ch.q[5] = b.y, ch.q[6] = b.z, ch.q[7] = b.w;
        ch.sc = srow[c];
    } else if constexpr (Wide) {
        const uint4 a = *reinterpret_cast<const uint4*>(row + 16 * c);
        ch.q[0] = a.x, ch.q[1] = a.y, ch.q[2] = a.z, ch.q[3] = a.w;
        ch.sc = *reinterpret_cast<const uint16_t*>(srow + 2 * c);
    } else {
        const int two = kChunk * c + 16 < k;  // the chunk's second half is inside the row
        const uint2 a = *reinterpret_cast<const uint2*>(row + 16 * c);
        const uint2 b = *reinterpret_cast<const uint2*>(row + 16 * c + 8 * two);
        ch.q[0] = a.x, ch.q[1] = a.y, ch.q[2] = b.x, ch.q[3] = b.y;
        ch.sc = srow[2 * c] | static_cast<uint32_t>(srow[2 * c + two]) << 8;
    }
}

// Group g (inputs 8g to 8g + 7) of a chunk decoded to four bf16 pairs, the even input low, as the reference decodes.
template <bool Nv>
__device__ __forceinline__ void decode(const Chunk& ch, int g, const Stage<Nv>& st, uint32_t d[4]) {
    if constexpr (Nv) {
        const uint32_t wd = ch.q[g], base = ((g < 2 ? ch.sc : ch.sc >> 8) & 255u) << 4;
#pragma unroll
        for (int i = 0; i < 4; ++i)
            d[i] = st.tab[base | ((wd >> (8 * i)) & 15u)] |
                   static_cast<uint32_t>(st.tab[base | ((wd >> (8 * i + 4)) & 15u)]) << 16;
    } else {
        const int e = static_cast<int>(ch.sc) - 127;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t wd = ch.q[2 * g + i / 2] >> (16 * (i % 2));
            d[i] = tobf(ldexpf(st.tab[wd & 255u], e)) |
                   static_cast<uint32_t>(tobf(ldexpf(st.tab[(wd >> 8) & 255u], e))) << 16;
        }
    }
}

// One step of a chain: HIP-DOT-Q4's fmaf, or (the serial and unfused controls) the product rounded first.
template <int P>
__device__ __forceinline__ float step(float acc, float w, float x) {
    if constexpr (P == kSerial || P == kUnfused) return acc + w * x;
    else return fmaf(w, x, acc);
}

// Eight steps of one chain, input order: four weight pairs against eight x values.
template <int P>
__device__ __forceinline__ float steps8(float acc, const uint32_t d[4], uint4 xv) {
    const uint32_t xw[4] = {xv.x, xv.y, xv.z, xv.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        acc = step<P>(acc, lo16(d[i]), lo16(xw[i]));
        acc = step<P>(acc, hi16(d[i]), hi16(xw[i]));
    }
    return acc;
}

// The quad's join of its lanes' chains, the same bits in every lane; W32 holds eight lane chains a lane.
template <int P>
__device__ __forceinline__ float join(const float* a) {
    if constexpr (P == kSerial) {
        return a[0];  // every lane ran the whole chain
    } else if constexpr (P == kW32) {
        // virtual lanes 4j + i (a[i]) and 16 + 4j + i (a[4 + i]): xor 1 and 2 here, 4 and 8 across the quad, then 16
        float lo = (a[0] + a[1]) + (a[2] + a[3]), hi = (a[4] + a[5]) + (a[6] + a[7]);
        lo = lo + __shfl_xor(lo, 1);
        hi = hi + __shfl_xor(hi, 1);
        lo = lo + __shfl_xor(lo, 2);
        hi = hi + __shfl_xor(hi, 2);
        return lo + hi;
    } else if constexpr (P == kSeqJoin || P == kRightJoin) {
        const int base = threadIdx.x & ~3;
        const float c0 = __shfl(a[0], base), c1 = __shfl(a[0], base + 1);
        const float c2 = __shfl(a[0], base + 2), c3 = __shfl(a[0], base + 3);
        return P == kSeqJoin ? ((c0 + c1) + c2) + c3 : c0 + (c1 + (c2 + c3));
    } else {
        // (c0 + c1) + (c2 + c3): lane j adds lane j ^ 1, then j ^ 2; addition commutes, so the lanes agree
        float v = a[0] + __shfl_xor(a[0], 1);
        return v + __shfl_xor(v, 2);
    }
}

// The chunks lane j chains: HIP-DOT-Q4's j, j + 4, ...; the serial control's all; the quarters control's j-th quarter.
template <int P>
__device__ __forceinline__ void span(int j, int chunks, int& first, int& end, int& by) {
    first = P == kSerial ? 0 : P == kQuarters ? j * chunks / 4 : j;
    end = P == kSerial ? chunks : P == kQuarters ? (j + 1) * chunks / 4 : chunks;
    by = P == kSerial || P == kQuarters ? 1 : 4;
}

// Accumulators a row and route: W32's control holds eight lane chains a lane, every other order one chain.
template <int P> constexpr int kSlots = P == kW32 ? 8 : 1;

// Chunk c's first `groups` groups of eight inputs for M routes, into slot 4 * Bank + group (W32) or slot 0.
template <bool Nv, bool Gu, int P, int M, int Bank>
__device__ __forceinline__ void chunkSteps(const Chunk& cg, const Chunk& cu, const Stage<Nv>& st,
                                           const uint16_t* const (&xr)[M], int c, int groups, int m,
                                           float (&ag)[M][kSlots<P>], float (&au)[M][kSlots<P>]) {
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        if (q >= groups) break;
        if constexpr (M > 1) __builtin_amdgcn_sched_barrier(0);  // each group's x loads stay inside it
        constexpr int slot0 = P == kW32 ? 4 * Bank : 0;
        uint32_t dg[4], du[4];
        decode<Nv>(cg, q, st, dg);
        if (Gu) decode<Nv>(cu, q, st, du);
#pragma unroll
        for (int b = 0; b < M; ++b) {
            if (b >= m) break;
            const uint4 xv = reinterpret_cast<const uint4*>(xr[b] + kChunk * c)[q];
            const int at = P == kW32 ? slot0 + q : 0;
            ag[b][at] = steps8<P>(ag[b][at], dg, xv);
            if (Gu) au[b][at] = steps8<P>(au[b][at], du, xv);
        }
    }
}

// One pass over a quad's gate (and up) row for M routes; lane j runs its chains, then the quad joins them.
template <bool Nv, bool Gu, int P, bool Wide, int M>
__device__ __forceinline__ void pass(const uint16_t* __restrict__ x, const uint8_t* __restrict__ wg,
                                     const uint8_t* __restrict__ sg, int rb, int rs, const Stage<Nv>& st,
                                     const int* list, int m, int k, int topk, int j, float* g, float* u) {
    constexpr int S = kSlots<P>;
    const int chunks = (k + kChunk - 1) / kChunk;
    float ag[M][S], au[M][S];
    const uint16_t* xr[M];
#pragma unroll
    for (int b = 0; b < M; ++b) {
#pragma unroll
        for (int i = 0; i < S; ++i) ag[b][i] = au[b][i] = 0.0f;
        const int route = list[b < m ? b : 0];
        xr[b] = x + static_cast<size_t>(Gu ? route / topk : route) * k;
    }
    const uint8_t* wu = wg + rb;  // w13's up row follows its gate row
    const uint8_t* su = sg + rs;
    int first, end, by;
    span<P>(j, chunks, first, end, by);
    // the next chunk loads while this one chains (past its last, its last again); served MXFP8 loads at a chunk's top
    Chunk ng, nu;
    if constexpr (Nv || P != kServed) {
        const int c0 = min(first, chunks - 1);
        load<Nv, Wide>(wg, sg, c0, k, ng);
        if (Gu) load<Nv, Wide>(wu, su, c0, k, nu);
    }
    for (int c = first; c < end; c += by) {
        Chunk cg, cu;
        if constexpr (Nv || P != kServed) {
            cg = ng, cu = nu;
            const int cn = c + by < end ? c + by : c;
            load<Nv, Wide>(wg, sg, cn, k, ng);
            if (Gu) load<Nv, Wide>(wu, su, cn, k, nu);
        } else {
            load<Nv, Wide>(wg, sg, c, k, cg);
            if (Gu) load<Nv, Wide>(wu, su, c, k, cu);
        }
        const int groups = Wide || kChunk * c + 16 < k ? 4 : 2;  // a narrow row's last chunk may hold one half
        // W32's lane (e div 8) mod 32 is 4j + q in chunks 8i + j and 16 + 4j + q in chunks 8i + 4 + j
        if (P == kW32 && ((c >> 2) & 1)) chunkSteps<Nv, Gu, P, M, 1>(cg, cu, st, xr, c, groups, m, ag, au);
        else chunkSteps<Nv, Gu, P, M, 0>(cg, cu, st, xr, c, groups, m, ag, au);
    }
#pragma unroll
    for (int b = 0; b < M; ++b) {
        g[b] = join<P>(ag[b]);
        if (Gu) u[b] = join<P>(au[b]);
    }
}

// Block (x, route): 64 outputs, a quad of lanes each, for its expert's routes from this one on (earlier: theirs).
template <bool Nv, bool Gu, int P, bool Wide>
__device__ __forceinline__ void project(const uint16_t* __restrict__ x, const uint8_t* __restrict__ w,
                                        const uint8_t* __restrict__ s, const float* __restrict__ amax,
                                        const float* __restrict__ den, const int* __restrict__ ids,
                                        uint16_t* __restrict__ y, int k, int n, int topk, int experts, Stage<Nv>& st) {
    constexpr int B = Wide ? kBatchOf<P> : 1;  // the narrow fallback serves one route a pass
    const int r = blockIdx.y, routes = gridDim.y, t = threadIdx.x;
    const int j = t & 3, col = blockIdx.x * kThreads + (t >> 2);
    const int e = ids[r];
    if (e < 0 || e >= experts) {
        if (j == 0 && col < n) y[static_cast<size_t>(r) * n + col] = kNan;
        return;
    }
    if (t == 0) st.seen = 0;
    ldsBarrier();
    for (int i = t; i < r; i += kWide)
        if (ids[i] == e) __hip_atomic_store(&st.seen, 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP);  // several threads may set it
    ldsBarrier();
    if (st.seen) return;  // an earlier route's block serves this expert
    // each weight's decode is a function of its code and scale (and the expert's phi): tabulated once a block
    if constexpr (Nv) {
        const float phi = phiOf(amax, den, e);
        for (int i = t; i < 256 * 16; i += kWide)
            st.tab[i] = tobf(e2m1(i & 7) * e4m3(i >> 4) * phi) ^ static_cast<uint16_t>((i & 8) << 12);
    } else {
        st.tab[t] = e4m3(t);
    }
    ldsBarrier();
    const int rb = Nv ? k / 2 : k, rs = k / (Nv ? 16 : 32);  // code and scale bytes a row
    const int cr = col < n ? col : n - 1;                    // a column past n reads the last row and writes nothing
    const size_t row = static_cast<size_t>(e) * (Gu ? 2 * n : n) + static_cast<size_t>(Gu ? 2 * cr : cr);
    const uint8_t* wg = w + row * rb;
    const uint8_t* sg = s + row * rs;
    for (int base = r; base < routes; base += kWide) {
        if (t == 0) st.count = 0;
        ldsBarrier();
        if (base + t < routes && ids[base + t] == e) st.list[atomicAdd(&st.count, 1)] = base + t;
        ldsBarrier();
        const int count = st.count;
        for (int b0 = 0; b0 < count; b0 += B) {
            const int m = min(B, count - b0);
            float g[B], u[B];
            if (m == 1) pass<Nv, Gu, P, Wide, 1>(x, wg, sg, rb, rs, st, st.list + b0, m, k, topk, j, g, u);
            else pass<Nv, Gu, P, Wide, B>(x, wg, sg, rb, rs, st, st.list + b0, m, k, topk, j, g, u);
            if (col < n)
#pragma unroll
                for (int b = 0; b < B; ++b) {
                    if (b >= m) break;
                    if ((b & 3) != j) continue;  // lane b mod 4 of the quad writes route b
                    uint16_t* out = y + static_cast<size_t>(st.list[b0 + b]) * n + col;
                    *out = Gu ? activation(roundbf(g[b]), roundbf(u[b])) : tobf(g[b]);
                }
        }
        ldsBarrier();
    }
}

// NVFP4 rows load 16 bytes a chunk when rows start 16-byte aligned and scales 2-byte aligned (MXFP8's always load 16).
__device__ __forceinline__ bool wide16(const uint8_t* w, const uint8_t* s, int k) {
    return (reinterpret_cast<uintptr_t>(w) & 15) == 0 && (reinterpret_cast<uintptr_t>(s) & 1) == 0 && (k / 2) % 16 == 0;
}

}  // namespace ink2e

using namespace ink2e;

// Served kernels keep 16 waves a SIMD of 1,536 VGPRs (96 each, no spill); gfx1030 and the controls take what they need.
#if defined(__gfx1030__)
#define INK2_WAVES(plant)
#else
#define INK2_WAVES(plant) __attribute__((amdgpu_waves_per_eu(plant == kServed ? 14 : 1)))
#endif

// Gate/up: block (x, route) holds 64 outputs n; w13 row 2n is the gate, 2n + 1 the up; an id past `experts` is NaN.
#define INK2_NVFP4_GU(name, plant)                                                                                   \
    extern "C" __global__ void __launch_bounds__(kWide) INK2_WAVES(plant)                                            \
        name(const uint16_t* __restrict__ x, const uint8_t* __restrict__ w, const uint8_t* __restrict__ s,           \
             const float* __restrict__ amax, const float* __restrict__ den, const int* __restrict__ ids,             \
             uint16_t* __restrict__ y, int k, int n, int topk, int experts) {                                        \
        __shared__ Stage<true> st;                                                                                   \
        if (wide16(w, s, k))                                                                                         \
            project<true, true, plant, true>(x, w, s, amax, den, ids, y, k, n, topk, experts, st);                   \
        else                                                                                                         \
            project<true, true, plant, false>(x, w, s, amax, den, ids, y, k, n, topk, experts, st);                  \
    }

#define INK2_MXFP8_GU(name, plant)                                                                                   \
    extern "C" __global__ void __launch_bounds__(kWide) INK2_WAVES(plant)                                            \
        name(const uint16_t* __restrict__ x, const uint8_t* __restrict__ w, const uint8_t* __restrict__ s,           \
             const int* __restrict__ ids, uint16_t* __restrict__ y, int k, int n, int topk, int experts) {           \
        __shared__ Stage<false> st;                                                                                  \
        project<false, true, plant, true>(x, w, s, nullptr, nullptr, ids, y, k, n, topk, experts, st);               \
    }

// Down: block (x, route) holds 64 outputs of a route's own activation row; one bf16 round each.
#define INK2_NVFP4_DOWN(name, plant)                                                                                 \
    extern "C" __global__ void __launch_bounds__(kWide) INK2_WAVES(plant)                                            \
        name(const uint16_t* __restrict__ x, const uint8_t* __restrict__ w, const uint8_t* __restrict__ s,           \
             const float* __restrict__ amax, const float* __restrict__ den, const int* __restrict__ ids,             \
             uint16_t* __restrict__ y, int k, int n, int experts) {                                                  \
        __shared__ Stage<true> st;                                                                                   \
        if (wide16(w, s, k))                                                                                         \
            project<true, false, plant, true>(x, w, s, amax, den, ids, y, k, n, 1, experts, st);                     \
        else                                                                                                         \
            project<true, false, plant, false>(x, w, s, amax, den, ids, y, k, n, 1, experts, st);                    \
    }

#define INK2_MXFP8_DOWN(name, plant)                                                                                 \
    extern "C" __global__ void __launch_bounds__(kWide) INK2_WAVES(plant)                                            \
        name(const uint16_t* __restrict__ x, const uint8_t* __restrict__ w, const uint8_t* __restrict__ s,           \
             const int* __restrict__ ids, uint16_t* __restrict__ y, int k, int n, int experts) {                     \
        __shared__ Stage<false> st;                                                                                  \
        project<false, false, plant, true>(x, w, s, nullptr, nullptr, ids, y, k, n, 1, experts, st);                 \
    }

// The four projections under one order: HIP-DOT-Q4's, then each control's (tf_ink2_ctl_<order>_<projection>).
#define INK2_EXPERTS(nvfp4_gu, mxfp8_gu, nvfp4_down, mxfp8_down, plant)                                              \
    INK2_NVFP4_GU(nvfp4_gu, plant)                                                                                   \
    INK2_MXFP8_GU(mxfp8_gu, plant)                                                                                   \
    INK2_NVFP4_DOWN(nvfp4_down, plant)                                                                               \
    INK2_MXFP8_DOWN(mxfp8_down, plant)
#define INK2_CONTROLS(order, plant)                                                                                  \
    INK2_EXPERTS(tf_ink2_ctl_##order##_nvfp4_gu, tf_ink2_ctl_##order##_mxfp8_gu,                                     \
                 tf_ink2_ctl_##order##_nvfp4_down, tf_ink2_ctl_##order##_mxfp8_down, plant)

INK2_EXPERTS(tf_ink2_nvfp4_gu, tf_ink2_mxfp8_gu, tf_ink2_nvfp4_down, tf_ink2_mxfp8_down, kServed)
INK2_CONTROLS(serial, kSerial)
INK2_CONTROLS(w32, kW32)
INK2_CONTROLS(quarters, kQuarters)
INK2_CONTROLS(seq_join, kSeqJoin)
INK2_CONTROLS(right_join, kRightJoin)
INK2_CONTROLS(unfused, kUnfused)

// Combine: block (x, token); from fp32 zero, sum + weight * down in ascending (id, slot), ids past `experts` skipped.
extern "C" __global__ void __launch_bounds__(kThreads)
    tf_ink2_combine(const uint16_t* __restrict__ down, const int* __restrict__ ids, const float* __restrict__ weights,
                    uint16_t* __restrict__ y, int n, int topk, int experts) {
    const int token = blockIdx.y, col = blockIdx.x * kThreads + threadIdx.x;
    if (col >= n) return;
    const int* id = ids + static_cast<size_t>(token) * topk;
    float sum = 0.0f;
    int last_id = -1, last_slot = -1;
    for (int step = 0; step < topk; ++step) {
        int best_id = experts, best_slot = -1;
        for (int slot = 0; slot < topk; ++slot) {
            const int e = id[slot];
            if (e < 0 || e >= experts) continue;
            const bool after = e > last_id || (e == last_id && slot > last_slot);
            if (after && (e < best_id || (e == best_id && slot < best_slot))) {
                best_id = e;
                best_slot = slot;
            }
        }
        if (best_slot < 0) break;
        const size_t r = static_cast<size_t>(token) * topk + best_slot;
        sum = sum + weights[r] * bf(down[r * n + col]);
        last_id = best_id;
        last_slot = best_slot;
    }
    y[static_cast<size_t>(token) * n + col] = tobf(sum);
}

// The contract's proof: both activation factors at each given bf16 input; `native` uses the device's tanhf and expf.
extern "C" __global__ void __launch_bounds__(256)
    tf_ink2_act_factors(const uint16_t* __restrict__ in, float* __restrict__ gate, float* __restrict__ up, int count,
                        int native) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= count) return;
    const float v = bf(in[i]);
    if (native) {
        gate[i] = 4.0f * tanhf(v / 4.0f) * (1.0f / (1.0f + expf(-v)));
        up[i] = 25.0f * tanhf(v / 25.0f);
    } else {
        gate[i] = gateFactor(v);
        up[i] = upFactor(v);
    }
}
