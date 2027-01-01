#pragma once

#include "gdp_dsa_math.hpp"

namespace tf::nc::gdp {
constexpr unsigned dk = 128, dv = 64, reflections = 3, heads = 24;
constexpr unsigned channels = dk + reflections * (dk + dv);
constexpr unsigned v_start = dk * (1 + reflections);
constexpr unsigned gate_start = heads * channels;
constexpr unsigned decay_start = gate_start + heads * dv;
constexpr unsigned beta_start = decay_start + heads;
constexpr unsigned stride = beta_start + heads * reflections;
constexpr unsigned tokens = 21, steps = 64, queries = 32;
constexpr float q_scale = 0.08838834764831845f;
static_assert(stride == 18528 && channels == 704);

// These by-value launch records follow the single-rank layouts in nemochonk/cuda/kernel_types.zig.
struct Segment {
    uint32_t first, rows, kept, flags, slot, pad;
    uint64_t keep_path, parent_nibbles, save_nibbles;
};

struct State {
    float* S;           // [slot,24,64,128]
    bf* conv;           // [slot,24,3,704], oldest first
    float* log_g;       // [slot,log_rows,24]
    float* log_k;       // [slot,log_rows,24,3,128]
    float* log_u;       // [slot,log_rows,24,3,64]
    bf* log_x;          // [slot,log_rows,24,704]
    float* tree_S;      // [15,24,64,128], exclusive to one tree
    bf* tree_conv;      // [15,24,3,704]
};

struct Weights {
    const bf *conv_q, *conv_k, *conv_v, *a_log, *dt_bias, *o_norm;
};

struct Args {
    uint32_t log_rows;
    float eps;
    uint32_t h_num;
};

struct ChunkArgs {
    uint32_t rows, nc, slot;
    float eps;
    uint32_t h_num, pad_h;
    uint64_t off_q, off_k, off_v, off_w, off_u, off_kdt, off_m, off_lg, off_bt, off_gend;
};

// Byte positions passed by nemochonk/hip/abi.zig.
static_assert(sizeof(Segment) == 48 && alignof(Segment) == 8);
static_assert(offsetof(Segment, first) == 0 && offsetof(Segment, rows) == 4 && offsetof(Segment, kept) == 8 &&
              offsetof(Segment, flags) == 12 && offsetof(Segment, slot) == 16 && offsetof(Segment, pad) == 20 &&
              offsetof(Segment, keep_path) == 24 && offsetof(Segment, parent_nibbles) == 32 &&
              offsetof(Segment, save_nibbles) == 40);
static_assert(sizeof(Args) == 12 && alignof(Args) == 4);
static_assert(offsetof(Args, log_rows) == 0 && offsetof(Args, eps) == 4 && offsetof(Args, h_num) == 8);
static_assert(sizeof(State) == 64 && alignof(State) == 8);
static_assert(offsetof(State, S) == 0 && offsetof(State, conv) == 8 && offsetof(State, log_g) == 16 &&
              offsetof(State, log_k) == 24 && offsetof(State, log_u) == 32 && offsetof(State, log_x) == 40 &&
              offsetof(State, tree_S) == 48 && offsetof(State, tree_conv) == 56);
static_assert(sizeof(Weights) == 48 && alignof(Weights) == 8);
static_assert(offsetof(Weights, conv_q) == 0 && offsetof(Weights, conv_k) == 8 && offsetof(Weights, conv_v) == 16 &&
              offsetof(Weights, a_log) == 24 && offsetof(Weights, dt_bias) == 32 &&
              offsetof(Weights, o_norm) == 40);
static_assert(sizeof(ChunkArgs) == 104 && alignof(ChunkArgs) == 8);
static_assert(offsetof(ChunkArgs, rows) == 0 && offsetof(ChunkArgs, nc) == 4 && offsetof(ChunkArgs, slot) == 8 &&
              offsetof(ChunkArgs, eps) == 12 && offsetof(ChunkArgs, h_num) == 16 &&
              offsetof(ChunkArgs, pad_h) == 20 && offsetof(ChunkArgs, off_q) == 24 &&
              offsetof(ChunkArgs, off_k) == 32 && offsetof(ChunkArgs, off_v) == 40 &&
              offsetof(ChunkArgs, off_w) == 48 && offsetof(ChunkArgs, off_u) == 56 &&
              offsetof(ChunkArgs, off_kdt) == 64 && offsetof(ChunkArgs, off_m) == 72 &&
              offsetof(ChunkArgs, off_lg) == 80 && offsetof(ChunkArgs, off_bt) == 88 &&
              offsetof(ChunkArgs, off_gend) == 96);

struct Chunk {
    bf *q, *k, *v, *w, *u, *kdt, *m;
    float *lg, *bt, *gend;

    // Byte offsets from gdpChunkArgs. The stride between panels is independent of the final live token count.
    NC_INLINE Chunk(uint8_t* scratch, const ChunkArgs& a, size_t h, size_t panel) {
        const size_t id = h * a.nc + panel;
        q = reinterpret_cast<bf*>(scratch + a.off_q) + id * queries * dk;
        k = reinterpret_cast<bf*>(scratch + a.off_k) + id * steps * dk;
        v = reinterpret_cast<bf*>(scratch + a.off_v) + id * steps * dv;
        w = reinterpret_cast<bf*>(scratch + a.off_w) + id * steps * dk;
        u = reinterpret_cast<bf*>(scratch + a.off_u) + id * steps * dv;
        kdt = reinterpret_cast<bf*>(scratch + a.off_kdt) + id * dk * steps;
        m = reinterpret_cast<bf*>(scratch + a.off_m) + id * queries * steps;
        lg = reinterpret_cast<float*>(scratch + a.off_lg) + id * steps;
        bt = reinterpret_cast<float*>(scratch + a.off_bt) + id * steps;
        gend = reinterpret_cast<float*>(scratch + a.off_gend) + id;
    }
};

NC_INLINE unsigned nibble(uint64_t packed, unsigned i) { return (packed >> (4 * i)) & 15u; }

// Packed projection rows are field-major. Convolution history instead keeps all 704 channels of a head together.
NC_INLINE size_t column(size_t h, size_t c) {
    if (c < dk) return h * dk + c;
    if (c < v_start) return heads * dk + h * reflections * dk + c - dk;
    return heads * v_start + h * reflections * dv + c - v_start;
}

NC_INLINE const bf* taps(const Weights& w, size_t h, size_t c) {
    if (c < dk) return w.conv_q + (h * dk + c) * 4;
    if (c < v_start) return w.conv_k + (h * reflections * dk + c - dk) * 4;
    return w.conv_v + (h * reflections * dv + c - v_start) * 4;
}

struct Window {
    bf x[3];

    NC_INLINE void load(const bf* base, size_t c) {
        for (unsigned i = 0; i < 3; ++i) x[i] = base[size_t(i) * channels + c];
    }

    NC_INLINE void store(bf* base, size_t c) const {
        for (unsigned i = 0; i < 3; ++i) base[size_t(i) * channels + c] = x[i];
    }

    NC_INLINE void push(bf raw) {
        x[0] = x[1];
        x[1] = x[2];
        x[2] = raw;
    }

    NC_INLINE float apply(const bf* w, bf raw) {
        float sum = unpack(x[0]) * unpack(w[0]);
        sum = fmaf(unpack(x[1]), unpack(w[1]), sum);
        sum = fmaf(unpack(x[2]), unpack(w[2]), sum);
        sum = fmaf(unpack(raw), unpack(w[3]), sum);
        push(raw);
        return round_bf(activate(sum));
    }
};

NC_INLINE float log_decay(float d, float bias, float a_log) {
    const float x = d + bias;
    return -expf(a_log) * (x <= 20.f ? logf(1.f + expf(x)) : x);
}

NC_INLINE float norm_scale(float ss, float scale) { return inv_sqrt(ss + 1e-6f) * scale; }
NC_INLINE float gated(float output, bf gate) { return round_bf(output) * activate(unpack(gate)); }

NC_INLINE float dot4(const float* x, const float* k) {
    float sum = x[0] * k[0];
    for (unsigned i = 1; i < 4; ++i) sum = fmaf(x[i], k[i], sum);
    return sum;
}

NC_INLINE void update4(float* x, const float* k, float u) {
    for (unsigned i = 0; i < 4; ++i) x[i] = fmaf(u, k[i], x[i]);
}

// Invert four unit-lower 16x16 blocks, then join pairs with -T11 (A10 T00). The caller fences each phase.
// A 16-word pad puts a pair of 16-column rows on distinct banks. The 32-column product uses a whole wave.
template <class F>
struct Lower {
    F a[64][80], tmp[32 * 32];

    NC_INLINE F madd(F x, F y, F z) const {
        if constexpr (sizeof(F) == sizeof(float)) return fmaf(x, y, z);
        else return fma(x, y, z);
    }

    NC_INLINE F diagonal(unsigned b, unsigned i, unsigned j) const {
        F sum = 0;
        for (unsigned k = j; k < i; ++k) sum = madd(a[b + i][b + k], a[b + k][b + j], sum);
        return -sum;
    }

    template <unsigned N>
    NC_INLINE void right(unsigned pair, unsigned i, unsigned j) {
        const unsigned b = 2 * pair * N;
        F sum = 0;
        for (unsigned k = j; k < N; ++k) sum = madd(a[b + N + i][b + k], a[b + k][b + j], sum);
        tmp[(pair * N + i) * N + j] = sum;
    }

    template <unsigned N>
    NC_INLINE void left(unsigned pair, unsigned i, unsigned j) {
        const unsigned b = 2 * pair * N;
        F sum = 0;
        for (unsigned k = 0; k <= i; ++k)
            sum = madd(a[b + N + i][b + N + k], tmp[(pair * N + k) * N + j], sum);
        a[b + N + i][b + j] = -sum;
    }
};
}  // namespace tf::nc::gdp
