// Clef-2's BF16 Qwen-VL tower. Projections already include their bias before
// rounding. Keep the same BF16 boundaries and reduction order as qwen_vision.cu.
#include <metal_stdlib>
using namespace metal;
// The CUDA tower compiles with --fmad=false. Only the approximations of
// libdevice functions below use fused operations explicitly.
#pragma clang fp contract(off)

kernel void clef_vision_embed(device const bfloat *patch [[buffer(0)]],
                              device const bfloat *table [[buffer(1)]],
                              device const uint *taps [[buffer(2)]],
                              device const float *weights [[buffer(3)]],
                              device bfloat *x [[buffer(4)]],
                              uint2 at [[thread_position_in_grid]]) {
    float pos = 0.0f;
    for (uint i = at.y * 4; i < at.y * 4 + 4; ++i)
        pos += float(table[taps[i] * 1152 + at.x]) * weights[i];
    uint idx = at.y * 1152 + at.x;
    x[idx] = bfloat(float(patch[idx]) + float(bfloat(pos)));
}

// Each of eight 32-lane SIMD groups reduces its own strided partials first.
// The final eight additions are serial in increasing group order.
inline float clef_vision_sum(float v, uint tid, threadgroup float *partial) {
    for (ushort offset = 16; offset; offset >>= 1) v += simd_shuffle_xor(v, offset);
    if ((tid & 31) == 0) partial[tid >> 5] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    for (uint i = 0; i < 8; ++i) total += partial[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return total;
}

kernel void clef_vision_norm(device const bfloat *x [[buffer(0)]],
                             device const bfloat *w [[buffer(1)]],
                             device const bfloat *b [[buffer(2)]],
                             device bfloat *y [[buffer(3)]],
                             uint row [[threadgroup_position_in_grid]],
                             uint tid [[thread_position_in_threadgroup]]) {
    threadgroup float partial[8];
    uint start = row * 1152;
    float sum = 0.0f;
    for (uint i = tid; i < 1152; i += 256) sum += float(x[start + i]);
    float mean = precise::divide(clef_vision_sum(sum, tid, partial), 1152.0f);
    float var = 0.0f;
    for (uint i = tid; i < 1152; i += 256) {
        float d = float(x[start + i]) - mean;
        var += d * d;
    }
    float r = clef_rsqrt(precise::divide(clef_vision_sum(var, tid, partial), 1152.0f) + 1.0e-6f);
    for (uint i = tid; i < 1152; i += 256)
        y[start + i] = bfloat((float(x[start + i]) - mean) * r * float(w[i]) + float(b[i]));
}

// Input [rows,3,16,72], outputs [16,rows,72]. The 2x2 merge visits
// all four patches in a block before advancing to the next column.
kernel void clef_vision_qkv(device const bfloat *x [[buffer(0)]],
                            device bfloat *q [[buffer(1)]],
                            device bfloat *k [[buffer(2)]],
                            device bfloat *v [[buffer(3)]],
                            constant float *inv [[buffer(4)]],
                            constant uint &width [[buffer(5)]],
                            constant uint &rows [[buffer(6)]],
                            uint3 at [[thread_position_in_grid]]) {
    uint d = at.x, h = at.y, row = at.z;
    uint i = row * 3456 + h * 72 + d;
    uint partner = d < 36 ? i + 36 : i - 36;
    uint o = (h * rows + row) * 72 + d;
    uint across = width / 2;
    uint y = (row / 4 / across) * 2 + ((row >> 1) & 1);
    uint col = (row / 4 % across) * 2 + (row & 1);
    float2 pair = rotary_pair(float(d % 36 < 18 ? y : col) * inv[d % 18]);
    float c = pair.x;
    float s = pair.y * (d < 36 ? -1.0f : 1.0f);
    q[o] = bfloat(float(x[i]) * c + float(x[partner]) * s);
    k[o] = bfloat(float(x[i + 1152]) * c + float(x[partner + 1152]) * s);
    v[o] = x[i + 2304];
}

// Full, non-causal attention on one frame pair. A thread owns one query and
// walks the keys in order, updating the online softmax for every single key.
[[max_total_threads_per_threadgroup(64)]]
kernel void clef_vision_attention(device const bfloat *q [[buffer(0)]],
                                  device const bfloat *k [[buffer(1)]],
                                  device const bfloat *v [[buffer(2)]],
                                  device bfloat *out [[buffer(3)]],
                                  constant uint &rows [[buffer(4)]],
                                  constant float &scale [[buffer(5)]],
                                  uint2 group [[threadgroup_position_in_grid]],
                                  uint tid [[thread_index_in_threadgroup]]) {
    uint row = group.x * 64 + tid;
    uint base = group.y * rows * 72;
    bool live = row < rows;
    threadgroup bfloat keys[64 * 72], values[64 * 72];
    float query[72], acc[72];
    float top = -INFINITY, total = 0.0f;
    if (live) {
        for (uint d = 0; d < 72; ++d) {
            query[d] = float(q[base + row * 72 + d]) * scale;
            acc[d] = 0.0f;
        }
    }
    for (uint start = 0; start < rows; start += 64) {
        uint n = min(64u, rows - start);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < n * 72; i += 64) {
            keys[i] = k[base + start * 72 + i];
            values[i] = v[base + start * 72 + i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (!live) continue;
        for (uint r = 0; r < n; ++r) {
            float score = 0.0f;
            #pragma clang loop unroll(full)
            for (uint d = 0; d < 72; ++d)
                score += query[d] * float(keys[r * 72 + d]);
            float next = max(top, score);
            float corr = clef_ex2((top - next) * 1.44269504f);
            float p = clef_ex2((score - next) * 1.44269504f);
            total = total * corr + p;
            #pragma clang loop unroll(full)
            for (uint d = 0; d < 72; ++d)
                acc[d] = acc[d] * corr + p * float(values[r * 72 + d]);
            top = next;
        }
    }
    if (live) {
        float inv = precise::divide(1.0f, total);
        for (uint d = 0; d < 72; ++d)
            out[row * 1152 + group.y * 72 + d] = bfloat(acc[d] * inv);
    }
}

// GB10 FP32 GELU approximations. For the merger, evaluate erf as an odd
// polynomial near zero and via log2(erfc(abs(x))) in the tail. At large
// negative inputs even a one-ULP change in erf can shift several BF16 steps.
inline float clef_vision_erf(float x) {
    const float a = fabs(x);
    if (a > 5.0f) return copysign(1.0f, x);
    const bool tail = a >= 1.00296f;
    float t = tail ? a : x * x;
    float p = as_type<float>(tail ? 0x38eb4c3au : 0x38b1e96au);
    p = fma(t, p, as_type<float>(tail ? 0xbaae005bu : 0xba574d20u));
    p = fma(t, p, as_type<float>(tail ? 0x3c09919fu : 0x3baad5eau));
    p = fma(t, p, as_type<float>(tail ? 0xbd24d99au : 0xbcdc1be7u));
    p = fma(t, p, as_type<float>(tail ? 0x3e235519u : 0x3de718afu));
    p = fma(t, p, as_type<float>(tail ? 0x3f69b4f9u : 0xbec093acu));
    p = fma(t, p, as_type<float>(tail ? 0x3f210a14u : 0x3e0375d3u));
    return tail ? copysign(1.0f - clef_ex2(fma(-a, p, -a)), x) : fma(p, x, x);
}

inline float clef_vision_tanh(float x) {
    const float a = fabs(x);
    if (a >= 9.010914f) return copysign(1.0f, x);
    if (a >= 0.6f) {
        float inv = precise::divide(1.0f, 1.0f + clef_ex2(a * 2.88539004f));
        return copysign(fma(-2.0f, inv, 1.0f), x);
    }
    float t = x * x;
    float p = fma(t, as_type<float>(0x3c80f082u), as_type<float>(0xbd563caeu));
    p = fma(t, p, as_type<float>(0x3e085941u));
    p = fma(t, p, as_type<float>(0xbeaaa9edu));
    return fma(x, t * p, x);
}

kernel void clef_vision_gelu(device bfloat *y [[buffer(0)]],
                             constant uint &exact [[buffer(1)]],
                             uint i [[thread_position_in_grid]]) {
    float x = float(y[i]);
    float inner = exact ? clef_vision_erf(x * 0.70710678f)
                        : clef_vision_tanh(0.79788456f * (x + 0.044715f * x * x * x));
    y[i] = bfloat(0.5f * x * (1.0f + inner));
}

kernel void clef_vision_residual(device bfloat *x [[buffer(0)]],
                                 device const bfloat *y [[buffer(1)]],
                                 uint i [[thread_position_in_grid]]) {
    x[i] = bfloat(float(x[i]) + float(y[i]));
}
