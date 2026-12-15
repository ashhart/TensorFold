// Clef-2's chunked Gated DeltaNet. One command sequence processes one tile.
// Work is head-major except the packed projections and returned activations.
#include <metal_stdlib>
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
inline float sig(float x) { return 1.0f / (1.0f + precise::exp(-x)); }
inline float sum32(float s) {
    for (ushort d = 16; d; d >>= 1) s += simd_shuffle_down(s, d);
    return simd_broadcast(s, 0u);
}
inline float squares(float4 v) {
    float s = 0;
    for (uint i = 0; i < 4; ++i) s = fma(v[i], v[i], s);
    return sum32(s);
}
inline float plus_log(float x) {
    float u = 1.0f + x;
    return u == 1.0f ? x : x * (precise::log(u) / (u - 1.0f));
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
        decay = -precise::exp(rate[h]) * (x > 20.0f ? x : plus_log(precise::exp(x)));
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
    return bf(u / (1.0f + precise::exp(-u)));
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
    const float iq = precise::rsqrt(squares(q) + 1e-6f), ik = precise::rsqrt(squares(k) + 1e-6f);
    for (uint j = 0; j < 4; ++j) {
        const uint at = r * dim + lane * 4 + j;
        t.q[at] = q[j] * iq * 0.08838834764831845f;
        t.k[at] = k[j] * ik;
        t.u[at] = v[j] * t.beta[r];
    }
}

// The first product rounds beta*K before contraction. Both round before decay.
kernel void clef_gdn_pairs(device Tile &t [[buffer(0)]], constant uint2 &args [[buffer(1)]],
                          uint tid [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    const uint pair = tid / 32, col = pair % args.x, row = pair / args.x;
    const uint h = row / args.x, i = row % args.x;
    if (col > i) return;
    const uint r = h * rows + i, c = h * rows + col;
    float gram = 0.0f, local = 0.0f;
    for (uint j = 0; j < 4; ++j) {
        const uint d = lane * 4 + j;
        const float key = bf(t.k[c * dim + d]);
        gram = fma(bf(t.k[r * dim + d] * t.beta[r]), key, gram);
        local = fma(bf(t.q[r * dim + d]), key, local);
    }
    gram = sum32(gram);
    local = sum32(local);
    if (!lane) {
        const float scale = precise::exp(t.cum[r] - t.cum[c]);
        t.system[r * rows + col] = bf(gram) * scale;
        t.local[r * rows + col] = bfloat(bf(local) * scale);
    }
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
        const float left = precise::exp(t.cum[r]), right = precise::exp(end - t.cum[r]);
        float2 rhs(t.u[at], t.k[at] * t.beta[r] * left);
        for (uint j = 0; j < i; ++j) rhs = fma(float2(-t.system[r * rows + j]), solved[j], rhs);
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
                            uint tid [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    const uint idx = tid / 32, v = idx % dim, row = idx / dim;
    const uint h = row / args.x, r = h * rows + row % args.x;
    float past = 0.0f, change = 0.0f;
    for (uint j = 0; j < 4; ++j) {
        const uint d = lane * 4 + j;
        const float state = bf(s[(h * dim + v) * dim + d]);
        change = fma(t.read[r * dim + d], state, change);
        past = fma(t.q[r * dim + d], state, past);
    }
    change = sum32(change);
    past = sum32(past);
    if (!lane) {
        const uint at = r * dim + v;
        t.past[at] = bfloat(past);
        t.u[at] = bf(t.u[at] - bf(change));
    }
}

kernel void clef_gdn_finish(device Tile &t [[buffer(0)]], constant uint2 &args [[buffer(1)]],
                           device const bfloat *p [[buffer(2)]], device const float *gamma [[buffer(3)]],
                           device bfloat *out [[buffer(4)]], uint group [[threadgroup_position_in_grid]],
                           uint lane [[thread_index_in_simdgroup]]) {
    const uint h = group / args.x, i = group % args.x, r = h * rows + i;
    float4 y(0.0f);
    for (uint j = 0; j <= i; ++j) {
        const float a = float(t.local[r * rows + j]);
        for (uint k = 0; k < 4; ++k) y[k] = fma(a, t.u[(h * rows + j) * dim + lane * 4 + k], y[k]);
    }
    for (uint k = 0; k < 4; ++k) y[k] = bf(float(t.past[r * dim + lane * 4 + k]) + bf(y[k]));
    const float inv = precise::rsqrt(squares(y) / float(dim) + 1e-6f);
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
    for (uint i = 0; i < args.x; ++i) {
        const uint r = (h * rows + i) * dim;
        change = fma(t.k[r + d], t.u[r + v], change);
    }
    const float faded = s[at] * precise::exp(t.cum[(h + 1) * rows - 1]);
    next[at] = faded + bf(change);
}
