// Clef-2's chunked Gated DeltaNet. One command sequence processes one tile.
// Work is head-major except the packed projections and returned activations.
#include <metal_stdlib>
#pragma clang fp contract(off)
using namespace metal;

constant constexpr uint rows = 64, heads = 32, dim = 128, channels = 8192, stride = 12352;
constant constexpr uint cells = heads * rows * dim, pairs = heads * rows * rows;
struct Tile {
    float cum[heads * rows];
    float beta[heads * rows];
    float q[cells], k[cells];           // normalized, then BF16 decayed
    float u[cells], read[cells];        // two RHS, then corrected U and BF16 read
    float system[pairs];
    bfloat local[pairs], past[cells];
};
static_assert(sizeof(Tile) <= 6 * 1024 * 1024, "delta scratch exceeds admission");

inline float bf(float x) { return float(bfloat(x)); }
inline ushort bits16(float x) { return as_type<ushort>(bfloat(x)); }
inline float sig(float x) { return 1.0f / (1.0f + clef_expf(-x)); }
inline float sum32(float s) {
    for (ushort d = 16; d; d >>= 1) s += simd_shuffle_down(s, d);
    return simd_broadcast(s, 0u);
}
inline float squares(float4 v) {
    float s = 0;
    for (uint i = 0; i < 4; ++i) s = fma(v[i], v[i], s);
    return sum32(s);
}
// Positive log1p for the softplus in Clef's decay. Match the CUDA
// range reduction at powers of two (round the initial addition down).
inline float plus_log(float x) {
    float u = 1.0f + x;
    float err = x >= 1.0f ? (u-x)-1.0f : (u-1.0f)-x;
    uint bits = as_type<uint>(u) - uint(err > 0.0f);
    uint shift = (bits - 0x3f400000u) & 0xff800000u;
    float r = fma(as_type<float>(0x40800000u-shift),0.25f,-1.0f) + as_type<float>(as_type<uint>(x)-shift);
    float p = fma(r,as_type<float>(0xbd39bf78u),as_type<float>(0x3dd80012u));
    p = fma(p,r,as_type<float>(0xbe0778e0u));
    p = fma(p,r,as_type<float>(0x3e146475u));
    p = fma(p,r,as_type<float>(0xbe2a68ddu));
    p = fma(p,r,as_type<float>(0x3e4caf9eu));
    p = fma(p,r,as_type<float>(0xbe800042u));
    p = fma(p,r,as_type<float>(0x3eaaaae6u));
    p = fma(p,r,-0.5f);
    return fma(float(shift >> 23),as_type<float>(0x3f317218u),fma(r*p,r,r));
}

// args.x = actual rows in this tile. args.y = total rows in the request.
// The long-record scan carries the first half into the start of the second.
kernel void clef_gdn_decay(device Tile &t [[buffer(0)]], constant uint2 &args [[buffer(1)]],
                          device const bfloat *p [[buffer(2)]], device const float *dt [[buffer(3)]],
                          device const float *rate [[buffer(4)]], uint h [[threadgroup_position_in_grid]],
                          uint i [[thread_index_in_threadgroup]]) {
    threadgroup float g[rows];
    float decay = 0.0f;
    if (i < args.x) {
        const float x = float(p[i * stride + 12320 + h]) + dt[h];
        decay = -clef_expf(rate[h]) * (x > 20.0f ? x : plus_log(clef_expf(x)));
        t.beta[h * rows + i] = bf(sig(float(p[i * stride + 12288 + h])));
    }
    g[i] = decay;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint width = args.y <= rows ? rows : 32;
    for (uint base = 0; base < rows; base += width) {
        if (base && i == base) g[i] += g[base - 1];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint step = 1; step < width; step *= 2) {
            if (i >= base && i < base + width && (i & step)) g[i] += g[(i & (0u - step)) - 1];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    t.cum[h * rows + i] = g[i];
}

inline float history(device const bfloat *p, device const bfloat *tail, uint r, uint c) {
    return r < 3 ? float(tail[r * channels + c]) : float(p[(r - 3) * stride + c]);
}
inline float conv(device const bfloat *p, device const bfloat *tail, device const float *cw, uint i, uint c) {
    float s = 0;
    for (uint j = 0; j < 4; ++j) s = fma(history(p, tail, i + j, c), cw[4 * c + j], s);
    const float u = bf(s);
    return bf(u / (1.0f + clef_expf(-u)));
}

kernel void clef_gdn_prepare(device Tile &t [[buffer(0)]], constant uint2 &args [[buffer(1)]],
                            device const bfloat *p [[buffer(2)]], device const float *cw [[buffer(3)]],
                            device const bfloat *tail [[buffer(4)]], device bfloat *next [[buffer(5)]],
                            uint group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    const uint h = group / args.x, i = group % args.x, r = h * rows + i;
    float4 q, k, v;
    for (uint j = 0; j < 4; ++j) {
        const uint d = lane * 4 + j;
        const uint qcol = (h / 2) * dim + d, vcol = 4096 + h * dim + d;
        q[j] = conv(p, tail, cw, i, qcol);
        k[j] = conv(p, tail, cw, i, 2048 + qcol);
        v[j] = conv(p, tail, cw, i, vcol);
        if (i == 0) {
            // Each thread owns two of the 8192 tail channels, even with shared Q and K.
            const uint ch = h * dim + d;
            for (uint z = 0; z < 3; ++z) {
                next[z * channels + ch] = bfloat(history(p, tail, args.x + z, ch));
                next[z * channels + vcol] = bfloat(history(p, tail, args.x + z, vcol));
            }
        }
    }
    const float iq = clef_rsqrt(squares(q) + 1e-6f), ik = clef_rsqrt(squares(k) + 1e-6f);
    for (uint j = 0; j < 4; ++j) {
        const uint at = r * dim + lane * 4 + j;
        t.q[at] = q[j] * iq * 0.08838834764831845f;
        t.k[at] = k[j] * ik;
        t.u[at] = v[j] * t.beta[r];
    }
}

// The first product rounds beta*K before contraction. Both round before decay.
kernel void clef_gdn_pairs(device Tile &t [[buffer(0)]], constant uint2 &args [[buffer(1)]],
                          uint pair [[thread_position_in_grid]]) {
    const uint col = pair % args.x, row = pair / args.x;
    const uint h = row / args.x, i = row % args.x;
    if (h >= heads || col > i) return;
    const uint r = h * rows + i, c = h * rows + col;
    float gram = 0.0f, local = 0.0f;
    for (uint d = 0; d < dim; d += 16) {
        ushort kb[16], key[16], query[16];
        for (uint j = 0; j < 16; ++j) {
            key[j] = bits16(t.k[c * dim + d + j]);
            kb[j] = bits16(t.k[r * dim + d + j] * t.beta[r]);
            query[j] = bits16(t.q[r * dim + d + j]);
        }
        gram = mma16(gram, kb, key);
        local = mma16(local, query, key);
    }
    const float scale = clef_expf(t.cum[r] - t.cum[c]);
    t.system[r * rows + col] = bf(gram) * scale;
    t.local[r * rows + col] = bfloat(bf(local) * scale);
}

// Forward substitution on both FP32 right-hand sides of the same unit-lower matrix.
// Each thread owns a column. K and Q can now be replaced by their BF16 decayed values.
kernel void clef_gdn_solve(device Tile &t [[buffer(0)]], constant uint2 &args [[buffer(1)]],
                          uint h [[threadgroup_position_in_grid]], uint d [[thread_index_in_threadgroup]]) {
    const uint base = h * rows;
    const float end = t.cum[base + rows - 1];
    float2 solved[rows];
    for (uint i = 0; i < args.x; ++i) {
        const uint r = base + i, at = r * dim + d;
        const float left = clef_expf(t.cum[r]), right = clef_expf(end - t.cum[r]);
        float2 rhs(t.u[at], t.k[at] * t.beta[r] * left);
        // cuBLAS StrsmBatched subtracts each completed 8-row product once, then solves the diagonal block.
        const uint diagonal = i & ~7u;
        for (uint base_col = 0; base_col < diagonal; base_col += 8) {
            float2 product(0.0f);
            for (uint j = base_col; j < base_col + 8; ++j)
                product = fma(float2(t.system[r * rows + j]), solved[j], product);
            rhs -= product;
        }
        for (uint j = diagonal; j < i; ++j) rhs = fma(float2(-t.system[r * rows + j]), solved[j], rhs);
        solved[i] = rhs;
        t.u[at] = rhs.x;
        t.read[at] = bf(rhs.y);
        t.q[at] = bf(t.q[at] * left);
        t.k[at] = bf(t.k[at] * right);
    }
}

// The carried FP32 state is [head, value, key]. Both reads see the same BF16 snapshot.
kernel void clef_gdn_correct(device Tile &t [[buffer(0)]], constant uint2 &args [[buffer(1)]],
                            device const float *s [[buffer(2)]],
                            uint idx [[thread_position_in_grid]]) {
    const uint v = idx % dim, row = idx / dim;
    const uint h = row / args.x, r = h * rows + row % args.x;
    float past = 0.0f, change = 0.0f;
    for (uint d = 0; d < dim; d += 16) {
        ushort read[16], query[16], state[16];
        for (uint j = 0; j < 16; ++j) {
            state[j] = bits16(s[(h * dim + v) * dim + d + j]);
            read[j] = bits16(t.read[r * dim + d + j]);
            query[j] = bits16(t.q[r * dim + d + j]);
        }
        change = mma16(change, read, state);
        past = mma16(past, query, state);
    }
    const uint at = r * dim + v;
    t.past[at] = bfloat(past);
    t.u[at] = bf(t.u[at] - bf(change));
}

kernel void clef_gdn_finish(device Tile &t [[buffer(0)]], constant uint2 &args [[buffer(1)]],
                           device const bfloat *p [[buffer(2)]], device const float *gamma [[buffer(3)]],
                           device bfloat *out [[buffer(4)]], uint group [[threadgroup_position_in_grid]],
                           uint lane [[thread_index_in_simdgroup]]) {
    const uint h = group / args.x, i = group % args.x, r = h * rows + i;
    float4 y(0.0f);
    for (uint j = 0; j <= i; j += 16) {
        ushort a[16], b[16];
        for (uint p = 0; p < 16; ++p) {
            a[p] = j + p <= i ? as_type<ushort>(t.local[r * rows + j + p]) : 0;
        }
        for (uint k = 0; k < 4; ++k) {
            for (uint p = 0; p < 16; ++p) {
                b[p] = j + p <= i ? bits16(t.u[(h * rows + j + p) * dim + lane * 4 + k]) : 0;
            }
            y[k] = mma16(y[k], a, b);
        }
    }
    for (uint k = 0; k < 4; ++k) y[k] = bf(float(t.past[r * dim + lane * 4 + k]) + bf(y[k]));
    const float inv = clef_rsqrt(squares(y) / float(dim) + 1e-6f);
    for (uint k = 0; k < 4; ++k) {
        const uint d = lane * 4 + k, col = h * dim + d;
        const float weighted = bf(gamma[d] * bf(y[k] * inv));
        out[i * 4096 + col] = bfloat(weighted * sig(float(p[i * stride + channels + col])));
    }
}

kernel void clef_gdn_carry(device Tile &t [[buffer(0)]], constant uint2 &args [[buffer(1)]],
                          device const float *s [[buffer(2)]], device float *next [[buffer(3)]],
                          uint group [[threadgroup_position_in_grid]], uint v [[thread_index_in_threadgroup]]) {
    const uint h = group / dim, d = group % dim;
    const uint at = (h * dim + v) * dim + d;
    float change = 0;
    for (uint i = 0; i < args.x; i += 16) {
        ushort a[16], b[16];
        for (uint j = 0; j < 16; ++j) {
            const uint r = (h * rows + i + j) * dim;
            a[j] = i + j < args.x ? bits16(t.k[r + d]) : 0;
            b[j] = i + j < args.x ? bits16(t.u[r + v]) : 0;
        }
        change = mma16(change, a, b);
    }
    const float faded = s[at] * clef_expf(t.cum[(h + 1) * rows - 1]);
    next[at] = faded + bf(change);
}
