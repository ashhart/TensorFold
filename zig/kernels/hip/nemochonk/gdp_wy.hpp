#pragma once

#include "gdp_common.hpp"
#include "../common/wmma.hpp"

#if TF_DEVICE_WMMA_GFX11
namespace tf::nc::gdp {
namespace {
using tf::rocm::bf16x16;
using tf::rocm::f32x8;
using tf::rocm::u32x4;
using tf::rocm::u32x8;
using tf::rocm::WmmaBF16;

// A fragment in each half wave is the same 16 consecutive BF16 values. Accumulator lane l owns column l % 16.
NC_INLINE bf16x16 fragment(const bf* p) {
    return tf::rocm::frag16(reinterpret_cast<const uint32_t*>(p));
}

NC_INLINE uint32_t pair_bf(float x, float y) { return uint32_t(pack(x)) | (uint32_t(pack(y)) << 16); }

// Eight extra BF16 words move adjacent rows to successive 16-byte LDS banks for the fragment loads.
template <unsigned Rows, unsigned Depth>
NC_INLINE void stage(bf* lds, const bf* src, unsigned tid) {
#pragma nounroll
    for (size_t i = tid; i < Rows * Depth / 8; i += 128) {
        const size_t row = i / (Depth / 8), col = i % (Depth / 8);
        reinterpret_cast<u32x4*>(lds)[row * (Depth / 8 + 1) + col] = reinterpret_cast<const u32x4*>(src)[i];
    }
}

// B is packed down K. Consecutive columns occupy consecutive banks, even for the transposed state product.
template <unsigned Depth, unsigned N>
struct Columns {
    uint32_t data[Depth / 2][N];

    NC_INLINE bf16x16 load(unsigned k, unsigned col) const {
        u32x8 words;
#pragma unroll
        for (unsigned i = 0; i < 8; ++i) words[i] = data[k / 2 + i][col];
        return __builtin_bit_cast(bf16x16, words);
    }

    NC_INLINE void put(f32x8 x, unsigned row, unsigned col, unsigned lane) {
#pragma unroll
        for (unsigned i = 0; i < 8; ++i) {
            const unsigned v = pack(x[i]);
            const unsigned other = __shfl_xor(v, 16, 32);
            if (lane < 16) data[row / 2 + i][col] = v | (other << 16);
        }
    }
};

template <unsigned Depth, unsigned N>
NC_INLINE f32x8 product(const bf* a, const Columns<Depth, N>& b, unsigned col, f32x8 acc = {}) {
#pragma unroll 2
    for (unsigned i = 0; i < Depth; i += 16) acc = WmmaBF16::mma(fragment(a + i), b.load(i, col), acc);
    return acc;
}

NC_INLINE f32x8 gram(const bf* a, const bf* b) {
    f32x8 acc{};
#pragma unroll 2
    for (unsigned i = 0; i < dk; i += 16) acc = WmmaBF16::mma(fragment(a + i), fragment(b + i), acc);
    return acc;
}

// Scratch is aliased only across workgroup barriers. The 33-word pitch permits a bank-striped Kd transpose.
union WyStorage {
    struct alignas(16) {
        bf k[steps][dk + 8], q[queries][dk + 8];
    } gram;
    Lower<float> lower;
    struct alignas(16) {
        uint32_t t[steps][36];
        Columns<64, 64> b;
        uint32_t kd[64][33];
    } mul;
};

template <unsigned N>
NC_INLINE void join(Lower<float>& lower, unsigned tid) {
    for (unsigned e = tid; e < 32 * N; e += 128)
        lower.right<N>(e / (N * N), (e / N) % N, e % N);
    __syncthreads();
    for (unsigned e = tid; e < 32 * N; e += 128)
        lower.left<N>(e / (N * N), (e / N) % N, e % N);
    __syncthreads();
}

NC_INLINE void invert(WyStorage& s, unsigned tid, unsigned wave, unsigned lane) {
    const unsigned base = wave * 16;
#pragma nounroll
    for (unsigned i = 1; i < 16; ++i) {
        float value = 0;
        if (lane < i) value = s.lower.diagonal(base, i, lane);
        __syncthreads();
        if (lane < i) s.lower.a[base + i][base + lane] = value;
        __syncthreads();
    }
    join<16>(s.lower, tid);
    join<32>(s.lower, tid);

    uint32_t pairs[16];
#pragma unroll
    for (unsigned i = 0; i < 16; ++i) {
        const float* p = s.lower.a[wave + 4 * i] + lane * 2;
        pairs[i] = pair_bf(p[0], p[1]);
    }
    __syncthreads();
#pragma unroll
    for (unsigned i = 0; i < 16; ++i) s.mul.t[wave + 4 * i][lane] = pairs[i];
}

struct Decay {
    float prefix[steps], beta[steps], exp_g[steps], tail[steps];

    NC_INLINE void init(const Chunk& c, size_t t) {
        if (t < steps) {
            beta[t] = c.bt[t];
            prefix[t] = c.lg[t];
        }
        __syncthreads();
        if (t == 0) {
            float sum = 0;
#pragma nounroll
            for (unsigned i = 0; i < steps; ++i) {
                sum += prefix[i];
                prefix[i] = sum;
            }
            *c.gend = expf(sum);
        }
        __syncthreads();
        if (t < steps) {
            exp_g[t] = expf(prefix[t]);
            tail[t] = expf(prefix[steps - 1] - prefix[t]);
        }
        __syncthreads();
    }
};

NC_INLINE void factors(const Chunk& c, WyStorage& s, const Decay& g, unsigned t, unsigned wave, unsigned lane) {
    const unsigned lo = lane & 15, hi = lane >> 4;
    stage<steps, dk>(&s.gram.k[0][0], c.k, t);
    stage<queries, dk>(&s.gram.q[0][0], c.q, t);
    __syncthreads();

    // A token can only read deltas through its third reflection.
    const unsigned qr = (wave / 2) * 16;
#pragma unroll
    for (unsigned tile = 0; tile < 2; ++tile) {
        const unsigned col = (wave % 2) * 32 + tile * 16 + lo;
        const f32x8 dot = gram(s.gram.q[qr + lo], s.gram.k[col]);
#pragma unroll
        for (unsigned i = 0; i < 8; ++i) {
            const size_t r = qr + 2 * i + hi, last = reflections * r + 2;
            const float m = r < tokens && col <= last ? expf(g.prefix[last] - g.prefix[col]) * dot[i] : 0.f;
            c.m[r * steps + col] = pack(m);
        }
    }
#pragma nounroll
    for (size_t r = 0; r < tokens; ++r)
        c.q[r * dk + t] = pack(unpack(s.gram.q[r][t]) * g.exp_g[reflections * r + 2]);

    f32x8 kk[4];
#pragma unroll
    for (unsigned tile = 0; tile < 4; ++tile)
        kk[tile] = tile <= wave ? gram(s.gram.k[wave * 16 + lo], s.gram.k[tile * 16 + lo]) : f32x8{};
    __syncthreads();
#pragma unroll
    for (unsigned tile = 0; tile < 4; ++tile) {
        const unsigned col = tile * 16 + lo;
#pragma unroll
        for (unsigned i = 0; i < 8; ++i) {
            const unsigned r = wave * 16 + 2 * i + hi;
            float a = col == r ? 1.f : 0.f;
            if (col < r) a = g.beta[r] * expf(g.prefix[r] - g.prefix[col]) * kk[tile][i];
            s.lower.a[r][col] = a;
        }
    }
    __syncthreads();
}

// U = T (beta V), W = T (beta exp(G) K). Each input panel rounds once before the FP32 matrix product.
NC_INLINE void panels(const Chunk& c, WyStorage& s, const Decay& g, unsigned t, unsigned wave, unsigned lane) {
    const unsigned lo = lane & 15, hi = lane >> 4;
#pragma nounroll
    for (unsigned pass = 0; pass < 3; ++pass) {
        const bool key = pass < 2;
        const size_t offset = key ? size_t(pass) * dv : 0;
        const size_t pitch = key ? dk : dv;
        const bf* src = (key ? c.k : c.v) + offset;
        bf* dst = (key ? c.w : c.u) + offset;
#pragma nounroll
        for (size_t e = t; e < steps * dv / 2; e += 128) {
            const size_t r = (e / dv) * 2, col = e % dv;
            const float a = unpack(src[r * pitch + col]), b = unpack(src[(r + 1) * pitch + col]);
            const float sa = key ? g.beta[r] * g.exp_g[r] : g.beta[r];
            const float sb = key ? g.beta[r + 1] * g.exp_g[r + 1] : g.beta[r + 1];
            s.mul.b.data[r / 2][col] = pair_bf(a * sa, b * sb);
            if (key) s.mul.kd[col][r / 2] = pair_bf(a * g.tail[r], b * g.tail[r + 1]);
        }
        __syncthreads();
        if (key) {
            uint32_t* kd = reinterpret_cast<uint32_t*>(c.kdt + offset * steps);
            for (size_t e = t; e < steps * dv / 2; e += 128) kd[e] = s.mul.kd[e / 32][e % 32];
        }
#pragma nounroll
        for (unsigned tile = 0; tile < 4; ++tile) {
            const size_t col = tile * 16 + lo;
            f32x8 acc{};
            for (unsigned i = 0; i <= wave; ++i) {
                const auto a = tf::rocm::frag16(s.mul.t[wave * 16 + lo] + i * 8);
                acc = WmmaBF16::mma(a, s.mul.b.load(i * 16, col), acc);
            }
#pragma unroll
            for (unsigned i = 0; i < 8; ++i) {
                const size_t r = wave * 16 + 2 * i + hi;
                dst[r * pitch + col] = pack(acc[i]);
            }
        }
        __syncthreads();
    }
}
}  // namespace

// Grid (24, ceil(rows/21)), block 128. Preparation is independent for all heads and panels.
extern "C" __global__ void __launch_bounds__(128)
tf_nc_gdp_chunk_wy(uint8_t* scratch, ChunkArgs a) {
    __shared__ WyStorage s;
    __shared__ Decay g;
    const size_t h = blockIdx.x, panel = blockIdx.y;
    if (h >= heads || a.h_num != heads || panel >= a.nc) return;
    const unsigned t = threadIdx.x, wave = tf::subwave_id(t), lane = t & 31;
    const Chunk c(scratch, a, h, panel);
    g.init(c, t);
    factors(c, s, g, t, wave, lane);
    invert(s, t, wave, lane);
    panels(c, s, g, t, wave, lane);
}

namespace {
union RecurrenceStorage {
    float state[32][130];
    struct alignas(16) {
        Columns<128, 32> h;
        Columns<64, 32> net;
        alignas(16) bf a[128 * 72];
    } mul;
};

// Each wave holds 32 key coordinates by 32 value coordinates in FP32, as four 16x16 tiles.
struct Carry {
    f32x8 values[4];

    template <bool Write>
    NC_INLINE void transfer(RecurrenceStorage& lds, float* state, unsigned wave, unsigned lane, unsigned t) {
        if constexpr (!Write) {
            for (size_t r = 0; r < 32; ++r) lds.state[r][t] = state[r * dk + t];
            __syncthreads();
        }
#pragma unroll
        for (unsigned j = 0; j < 4; ++j) {
            const unsigned v = (j % 2) * 16 + (lane & 15);
#pragma unroll
            for (unsigned i = 0; i < 8; ++i) {
                const unsigned k = wave * 32 + (j / 2) * 16 + 2 * i + (lane >> 4);
                if constexpr (Write) lds.state[v][k] = values[j][i];
                else values[j][i] = lds.state[v][k];
            }
        }
        __syncthreads();
        if constexpr (Write) {
            for (size_t r = 0; r < 32; ++r) state[r * dk + t] = lds.state[r][t];
        }
    }

    NC_INLINE void step(const Chunk& c, RecurrenceStorage& lds, const bf* qkvg, float* u, size_t h,
                        size_t v0, size_t begin, size_t rows, unsigned t, unsigned wave, unsigned lane) {
        const unsigned lo = lane & 15, hi = lane >> 4;
        auto& m = lds.mul;
#pragma unroll
        for (unsigned j = 0; j < 4; ++j)
            m.h.put(values[j], wave * 32 + (j / 2) * 16, (j % 2) * 16 + lo, lane);
        stage<steps, dk>(m.a, c.w, t);
        __syncthreads();

        // Subtract W @ BF16(H) before rounding net. The live carry itself never narrows.
#pragma unroll
        for (unsigned j = 0; j < 2; ++j) {
            const unsigned col = j * 16 + lo;
            f32x8 x = product(m.a + (16 * wave + lo) * (dk + 8), m.h, col);
#pragma unroll
            for (unsigned i = 0; i < 8; ++i) {
                const size_t r = 16 * wave + 2 * i + hi;
                x[i] = unpack(c.u[r * dv + v0 + col]) - x[i];
            }
            m.net.put(x, wave * 16, col, lane);
        }
        __syncthreads();
        stage<queries, dk>(m.a, c.q, t);
        __syncthreads();
        const unsigned qr = (wave / 2) * 16, vc = (wave % 2) * 16 + lo;
        f32x8 o = product(m.a + (qr + lo) * (dk + 8), m.h, vc);
        __syncthreads();
        stage<queries, steps>(m.a, c.m, t);
        __syncthreads();
        o = product(m.a + (qr + lo) * (steps + 8), m.net, vc, o);
#pragma unroll
        for (unsigned i = 0; i < 8; ++i) {
            const size_t r = qr + 2 * i + hi, row = begin + r, col = h * dv + v0 + vc;
            if (r < tokens && row < rows)
                u[row * heads * dv + col] = gated(o[i], qkvg[row * stride + gate_start + col]);
        }
        __syncthreads();
        stage<dk, steps>(m.a, c.kdt, t);
        __syncthreads();
        const float decay = *c.gend;
#pragma unroll
        for (unsigned j = 0; j < 4; ++j) {
            const unsigned k = wave * 32 + (j / 2) * 16 + lo;
            const f32x8 add = product(m.a + k * (steps + 8), m.net, (j % 2) * 16 + lo);
#pragma unroll
            for (unsigned i = 0; i < 8; ++i) values[j][i] = fmaf(decay, values[j][i], add[i]);
        }
        __syncthreads();
    }
};
}  // namespace

// Grid (2,24), block 128. Only a single committed segment with no replay and at least 32 rows is eligible.
extern "C" __global__ void __launch_bounds__(128)
tf_nc_gdp_chunk_recur(const bf* qkvg, uint8_t* scratch, float* u, State st, ChunkArgs a) {
    __shared__ RecurrenceStorage lds;
    const unsigned t = threadIdx.x, wave = tf::subwave_id(t), lane = t & 31;
    const size_t h = blockIdx.y, v0 = size_t(blockIdx.x) * 32;
    if (v0 >= dv || h >= heads || a.h_num != heads || a.rows < 32) return;
    const size_t slot = size_t(a.slot) * heads + h;
    float* base = st.S + (slot * dv + v0) * dk;
    Carry carry;
    carry.transfer<false>(lds, base, wave, lane, t);
#pragma nounroll
    for (size_t panel = 0; panel < a.nc; ++panel) {
        const Chunk c(scratch, a, h, panel);
        carry.step(c, lds, qkvg, u, h, v0, panel * tokens, a.rows, t, wave, lane);
    }
    carry.transfer<true>(lds, base, wave, lane, t);

    // All chunks have already read the old window. Only one value tile publishes the last three raw inputs.
    if (v0 == 0) {
        bf* conv = st.conv + slot * 3 * channels;
        for (size_t c = t; c < channels; c += 128)
            for (size_t i = 0; i < 3; ++i)
                conv[i * channels + c] = qkvg[(size_t(a.rows) - 3 + i) * stride + column(h, c)];
    }
}
}  // namespace tf::nc::gdp
#endif
