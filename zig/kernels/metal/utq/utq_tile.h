// Clean-room utq.v1 TILE_32x8 decode helpers shared by the dense and routed trellis kernels.
#include <metal_stdlib>
#pragma METAL fp contract(off)
using namespace metal;

constant uint UTQ_MUL_CONST = 0x6B859E4Du;
constant float UTQ_INV_128 = 0.0078125f;
constant float UTQ_INV_SQRT_128 = 0.08838834764831844f;

// Specialized libraries define UTQ_X2, UTQ_SHIFT and UTQ_LUT; the generic library reads them from arguments.
struct UtqCode {
    uint bpw_x2;
    uint cb_shift;
    uint lut_off;
};

static inline UtqCode utq_code(uint bpw_x2, uint cb_shift, uint lut_off) {
#ifdef UTQ_X2
    (void)bpw_x2;
    (void)cb_shift;
    (void)lut_off;
    return UtqCode{UTQ_X2, UTQ_SHIFT, UTQ_LUT};
#else
    return UtqCode{bpw_x2, cb_shift, lut_off};
#endif
}

// Word indices and the bit shift of one N lane's 58-bit window inside a tile's tail-biting ring.
struct UtqLane {
    uint i0;
    uint i1;
    uint i2;
    uint shift;
};

static inline uint utq_ring_index(uint idx, uint nw) {
    return idx == 0u ? nw - 1u : min(idx, nw) - 1u;
}

static inline UtqLane utq_lane(uint lane, UtqCode c) {
    const uint nw = c.bpw_x2 * 4u;
    const uint b0 = 16u + 4u * lane * c.bpw_x2 + (c.bpw_x2 >> 1u);
    const uint w = b0 >> 5u;
    return UtqLane{utq_ring_index(w, nw), utq_ring_index(w + 1u, nw), utq_ring_index(w + 2u, nw), b0 & 31u};
}

// The lane's window, right aligned to its first state in two words.
static inline uint2 utq_window(const device uint* tile, UtqLane l) {
    const uint w0 = tile[l.i0];
    const uint w1 = tile[l.i1];
    const uint w2 = tile[l.i2];
    // Two shifts keep a zero offset defined.
    const uint up = 31u - l.shift;
    return uint2((w0 >> l.shift) | ((w1 << 1u) << up), (w1 >> l.shift) | ((w2 << 1u) << up));
}

// The signed codebook level (weight times 128) of tile column `k` (0..7).
static inline float utq_level(uint2 win, uint k, UtqCode c, const device char* lut) {
    const uint sh = (k >> 1u) * c.bpw_x2 + ((k & 1u) != 0u ? (c.bpw_x2 + 1u) >> 1u : 0u);
    uint s;
    if (sh >= 32u) {
        s = win.y >> (sh - 32u);
    } else if (sh <= 16u) {
        s = win.x >> sh;
    } else {
        s = (win.x >> sh) | (win.y << (32u - sh));
    }
    return float(lut[((s & 0xFFFFu) * UTQ_MUL_CONST) >> c.cb_shift]);
}

// Orthonormal Sylvester FWHT-128 over one SIMD group holding elements lane, lane+32, lane+64, lane+96.
static inline float4 utq_fwht128(float4 v, uint lane) {
    for (uint step = 1u; step < 32u; step <<= 1u) {
        const float4 o = simd_shuffle_xor(v, ushort(step));
        v = (lane & step) != 0u ? o - v : v + o;
    }
    v = float4(v.x + v.y, v.x - v.y, v.z + v.w, v.z - v.w);
    v = float4(v.x + v.z, v.y + v.w, v.x - v.z, v.y - v.w);
    return v * UTQ_INV_SQRT_128;
}

// Flips the sign of the four elements where their packed sign bits are set.
static inline float4 utq_signed(float4 v, const device uint* signs, uint blk, uint lane) {
    const device uint* w = signs + blk * 4u;
    const bool4 neg = bool4((uint4(w[0], w[1], w[2], w[3]) >> lane) & 1u);
    return select(v, -v, neg);
}

// Every row count sums K in 16 contiguous chunks, folds chunk c into sum c mod 4, and joins those four.
constant uint UTQ_CHUNKS = 16u;
// Routed and auxiliary groups share 16 rows. Dense throughput groups share 32.
constant uint UTQ_WIDE = 16u;
constant uint UTQ_DENSE = 32u;

static inline uint utq_chunk(uint n_cb) {
    return (n_cb + UTQ_CHUNKS - 1u) / UTQ_CHUNKS;
}

static inline float utq_join(float a, float b, float c, float d) {
    return (a + b) + (c + d);
}

static inline float utq_fold(threadgroup const float (&part)[16][32], uint lane) {
    float4 t = float4(part[0][lane], part[1][lane], part[2][lane], part[3][lane]);
    for (uint c = 4u; c < UTQ_CHUNKS; c += 4u)
        t += float4(part[c][lane], part[c + 1u][lane], part[c + 2u][lane], part[c + 3u][lane]);
    return utq_join(t.x, t.y, t.z, t.w);
}

// Weight loaders give output lane `lane` its eight weights of column block `cb`.
struct UtqTrellis {
    const device uint* tiles;
    const device char* lut;
    UtqCode code;
    UtqLane at;

    UtqTrellis(const device uint* row, const device char* luts, UtqCode c, uint lane) thread {
        tiles = row;
        lut = luts + c.lut_off;
        code = c;
        at = utq_lane(lane, c);
    }

    void load(uint cb, thread float (&w)[8]) const thread {
        const uint2 win = utq_window(tiles + cb * (code.bpw_x2 * 4u), at);
        for (uint k = 0u; k < 8u; ++k) w[k] = utq_level(win, k, code, lut);
    }
};

// Eight chained FMAs in column order; indexing the vectors in a loop halves the wide kernels' speed.
static inline float utq_dot8(thread const float (&w)[8], float4 a, float4 b, float acc) {
    acc = fma(w[0], a.x, acc);
    acc = fma(w[1], a.y, acc);
    acc = fma(w[2], a.z, acc);
    acc = fma(w[3], a.w, acc);
    acc = fma(w[4], b.x, acc);
    acc = fma(w[5], b.y, acc);
    acc = fma(w[6], b.z, acc);
    return fma(w[7], b.w, acc);
}

static inline float4 utq_x4(const device bfloat* x) {
    return float4(bfloat4(*(const device packed_bfloat4*)x));
}

static inline float4 utq_x4(threadgroup const bfloat* x) {
    return float4(bfloat4(*(threadgroup const packed_bfloat4*)x));
}

// int8_gs64: signed bytes times one IEEE-half scale per 64 columns.
struct UtqInt8 {
    const device char* w;
    const device half* s;

    UtqInt8(const device char* weight, const device half* scale, uint n, uint k) thread
        : w(weight + ulong(n) * k), s(scale + ulong(n) * (k >> 6u)) {}

    void load(uint cb, thread float (&out)[8]) const thread {
        const float g = float(s[cb >> 3u]);
        const float4 a = float4(char4(*(const device packed_char4*)(w + cb * 8u))) * g;
        const float4 b = float4(char4(*(const device packed_char4*)(w + cb * 8u + 4u))) * g;
        for (uint k = 0u; k < 4u; ++k) {
            out[k] = a[k];
            out[k + 4u] = b[k];
        }
    }
};

// Unquantized BF16 weights.
struct UtqBf16 {
    const device bfloat* w;

    UtqBf16(const device bfloat* weight, const device half* scale, uint n, uint k) thread : w(weight + ulong(n) * k) {
        (void)scale;
    }

    void load(uint cb, thread float (&out)[8]) const thread {
        const float4 a = utq_x4(w + cb * 8u);
        const float4 b = utq_x4(w + cb * 8u + 4u);
        for (uint k = 0u; k < 4u; ++k) {
            out[k] = a[k];
            out[k + 4u] = b[k];
        }
    }
};

// One SIMD group's rotated FWHT-128 block of a row; columns past `width` are zero padding.
static inline float4 utq_rotate_block(
    const device bfloat* row, const device uint* signs, uint width, uint blk, uint lane, thread uint4& at
) {
    const uint k = blk * 128u + lane;
    at = uint4(k, k + 32u, k + 64u, k + 96u);
    float4 v;
    for (uint j = 0u; j < 4u; ++j) v[j] = at[j] < width ? float(row[at[j]]) : 0.0f;
    return utq_fwht128(utq_signed(v, signs, blk, lane), lane);
}

// Rotates one BF16 row into `out`, sixteen SIMD groups sharing its blocks.
static inline void utq_rotate_row(
    const device bfloat* row, const device uint* signs, threadgroup bfloat* out,
    uint width, uint k_pad, uint lane, uint sg
) {
    for (uint blk = sg; blk < (k_pad >> 7u); blk += UTQ_CHUNKS) {
        uint4 at;
        const float4 v = utq_rotate_block(row, signs, width, blk, lane, at);
        for (uint j = 0u; j < 4u; ++j) out[at[j]] = bfloat(v[j]);
    }
}

// One row: the lane's sum over chunk `c`.
template <typename W, typename X>
static inline float utq_chunk_sum(thread const W& weights, uint n_cb, X x, uint c) {
    const uint per = utq_chunk(n_cb);
    const uint end = min((c + 1u) * per, n_cb);
    float acc = 0.0f;
    for (uint cb = c * per; cb < end; ++cb) {
        float w[8];
        weights.load(cb, w);
        acc = utq_dot8(w, utq_x4(x + cb * 8u), utq_x4(x + cb * 8u + 4u), acc);
    }
    return acc;
}

// A wide group's shape: 4 SIMD groups for throughput, 16 for latency.
struct UtqGroup {
    uint sgs;
    uint sg;
    uint lane;
    uint width = UTQ_WIDE;
};

static inline uint utq_group_rows(UtqGroup g) {
    return g.sgs == UTQ_CHUNKS ? 8u : g.width;
}

// Each SIMD group owns a separate BF16 tile. One lane supplies each row at the same column block.
template <uint R, bool Dual, typename W, typename P>
static inline void utq_fold_rows(
    thread const W& weights, uint n_cb, thread const P& rows, threadgroup float* sum, UtqGroup g,
    threadgroup bfloat* stage, thread const W& other, threadgroup float* second
) {
    const uint per = utq_chunk(n_cb);
    constexpr bool staged = R > 8u;
    // The staging lane owns just one offset, even for a 32-row group.
    uint offsets[staged ? 1 : R];
    if (staged) offsets[0] = rows[g.lane % R];
    else for (uint r = 0u; r < R; ++r) offsets[r] = rows[r];
    threadgroup bfloat* tile = staged ? stage + g.sg * R * 8u : nullptr;
    const uint base = g.sg * utq_group_rows(g) * 32u + g.lane;
    for (uint c = g.sg; c < UTQ_CHUNKS; c += g.sgs) {
        const uint end = min((c + 1u) * per, n_cb);
        float acc[R], up[R];
        for (uint r = 0u; r < R; ++r) {
            acc[r] = 0.0f;
            if (Dual) up[r] = 0.0f;
        }
        for (uint cb = c * per; cb < end; ++cb) {
            float w[8], u[8];
            weights.load(cb, w);
            if (Dual) other.load(cb, u);
            const device bfloat* x = rows.x + cb * 8u;
            if (staged) {
                simdgroup_barrier(mem_flags::mem_threadgroup);
                if (g.lane < R) {
                    threadgroup bfloat* dst = tile + 8u * g.lane;
                    *(threadgroup packed_bfloat4*)dst = *(const device packed_bfloat4*)(x + offsets[0]);
                    *(threadgroup packed_bfloat4*)(dst + 4u) = *(const device packed_bfloat4*)(x + offsets[0] + 4u);
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
            for (uint r = 0u; r < R; ++r) {
                const uint offset = offsets[staged ? 0u : r];
                const float4 a = staged ? utq_x4(tile + r * 8u) : utq_x4(x + offset);
                const float4 b = staged ? utq_x4(tile + r * 8u + 4u) : utq_x4(x + offset + 4u);
                acc[r] = utq_dot8(w, a, b, acc[r]);
                if (Dual) up[r] = utq_dot8(u, a, b, up[r]);
            }
        }
        for (uint r = 0u; r < R; ++r) {
            const uint i = base + r * 32u;
            sum[i] = c == g.sg ? acc[r] : sum[i] + acc[r];
            if (Dual) second[i] = c == g.sg ? up[r] : second[i] + up[r];
        }
    }
}

template <typename W, typename P>
static inline void utq_fold_live(
    thread const W& weights, uint n_cb, thread const P& rows, uint live, threadgroup float* sum, UtqGroup g,
    threadgroup bfloat* stage = nullptr
) {
    if (live <= 4u)
        utq_fold_rows<4, false>(weights, n_cb, rows, sum, g, stage, weights, sum);
    else if (live <= 8u || stage == nullptr)
        utq_fold_rows<8, false>(weights, n_cb, rows, sum, g, stage, weights, sum);
    else
        utq_fold_rows<16, false>(weights, n_cb, rows, sum, g, stage, weights, sum);
}

static inline float utq_folded(threadgroup const float* sum, uint row, UtqGroup g) {
    const uint step = utq_group_rows(g) * 32u;
    threadgroup const float* at = sum + row * 32u + g.lane;
    float4 t = float4(at[0], at[step], at[2u * step], at[3u * step]);
    for (uint c = 4u; c < g.sgs; c += 4u)
        t += float4(at[c * step], at[(c + 1u) * step], at[(c + 2u) * step], at[(c + 3u) * step]);
    return utq_join(t.x, t.y, t.z, t.w);
}

// Contiguous input rows; positions past the live ones repeat the first and are never written out.
struct UtqRows {
    const device bfloat* x;
    uint stride;
    uint live;

    uint operator[](uint r) const thread { return (r < live ? r : 0u) * stride; }
};
