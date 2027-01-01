#pragma METAL fp contract(off)
// FITQ format constants: Morrowmake, https://github.com/Morrowmake/fitq (CC BY 4.0), adapted for oQh v2.
#include <metal_stdlib>
using namespace metal;

struct OqhArgs {
    uint k, n, width, rot, topk, broadcast, shared_sign, fp32;
};

// Locate a logical group word in the four-word planes of a possibly short 512-column stripe.
inline uint oq_word(device const uint *tile, uint stride, uint width, uint group, uint i) {
    uint pos = i < 4 ? group * 4 + i : 16 + group * (width / 4 - 4) + i - 4;
    return tile[(pos / 4) * stride + pos % 4];
}

constant uint oq_sy[4] = {0x229c08b7, 0x1721c301, 0x1cbe79b1, 0xef93fded};
constant uint oq_a[4] = {0xa4b0a0d3, 0x56a38bfb, 0x67bc822d, 0xed744423};
constant uint oq_b[4] = {0xca260199, 0xe0a3bae7, 0x30541ca5, 0x6764aa37};

inline float4 oq_quad(device const uint *tile, uint stride, uint width, uint row, uint col) {
    uint group = row / 4, q = (row % 4) * 4 + col;
    bool split = width == 48;
    uint end = (q + 1) * (split ? 8 : width / 2);
    uint first = split ? 8 : 0, slot = first + end / 32;
    uint window = end < 32 ? oq_word(tile, stride, width, (group + 3) % 4, width / 4 - 1)
                           : oq_word(tile, stride, width, group, slot - 1);
    uint shift = end % 32;
    if (shift) window = (window << shift) | (oq_word(tile, stride, width, group, slot) >> (32 - shift));
    uint packed;
    if (split) {
        uint fine = (oq_word(tile, stride, width, group, q / 2) >> (4 * (q % 2))) & 0x0f0f0f0fu;
        uint a = window * oq_a[col], b = window * oq_b[col];
        uint coarse = (a & 0x0f0f0f0fu) + ((a >> 4) & 0x0f0f0f0fu) + (b & 0x0f0f0f0fu);
        packed = 4 * coarse + 3 * fine;
    } else {
        uint v = window * oq_sy[col];
        packed = v + 17u * (v & 0x87878787u);
    }
    return float4(as_type<uchar4>(packed));
}

inline float oq_signed(float x, device const uint *bits, uint i) {
    return ((bits[i / 32] >> (i % 32)) & 1) ? -x : x;
}

inline void oq_transform(threadgroup float *v, uint n, uint tid) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint h = 1; h < n; h *= 2) {
        for (uint j = tid; j < n / 2; j += 128) {
            uint a = j + (j & ~(h - 1));
            float lo = v[a], hi = v[a + h];
            v[a] = lo + hi;
            v[a + h] = lo - hi;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Each group owns one output rotation, so all row counts use the same accumulation order.
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_dsv41_oqh(device const bfloat *x [[buffer(0)]], device const uint *words [[buffer(1)]],
                        device const float *scale [[buffer(2)]], device const uint *isign [[buffer(3)]],
                        device const uint *osign [[buffer(4)]], device const uint *ids [[buffer(5)]],
                        device bfloat *out [[buffer(6)]], constant OqhArgs &a [[buffer(7)]],
                        device const float *scores [[buffer(8)]], uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float v[4096];
    uint pair = group.y, row = group.x * 128 + tid;
    uint expert = a.topk ? ids[pair] : 0;
    uint index = expert * a.n + row;
    bool down = a.topk && !a.broadcast;
    ulong input_base = ulong(a.broadcast ? pair / a.topk : pair) * a.k;
    isign += a.shared_sign ? 0 : expert * (a.k / 32);
    words += ulong(index / 16) * (a.k / 16) * a.width;
    float sum = 0, dc = 0;
    for (uint base = 0; base < a.k; base += a.rot) {
        for (uint j = tid; j < a.rot; j += 128) {
            ulong i = input_base + base + j;
            float value = down ? ((device const float *)x)[i] : float(x[i]);
            v[j] = oq_signed(value, isign, base + j);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        dc += v[0] * float(a.rot);
        oq_transform(v, a.rot, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint j = 0; j < a.rot; j += 16) {
            uint col = base + j, stripe = col & ~511u;
            uint stride = min(512u, a.k - stripe) / 4;
            device const uint *tile = words + (stripe / 16) * a.width + (col % 512) / 4;
            for (uint q = 0; q < 4; ++q) {
                float4 w = oq_quad(tile, stride, a.width, row % 16, q);
                for (uint z = 0; z < 4; ++z) sum = fma(w[z], v[j + q * 4 + z], sum);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    sum -= dc * (a.width == 48 ? 112.5f : 32347.0f / 256.0f);
    v[tid] = sum * (scale[index] * precise::rsqrt(float(a.rot * 128)));
    oq_transform(v, 128, tid);
    float value = oq_signed(v[tid], osign, index);
    if (down) value *= float(bfloat(scores[pair]));
    ulong dst = ulong(pair) * a.n + row;
    if (a.fp32) ((device float *)out)[dst] = value;
    else out[dst] = bfloat(value);
}

[[kernel, max_total_threads_per_threadgroup(128)]] void tf_dsv41_oqh_act(device const float *gu [[buffer(0)]], device float *act [[buffer(1)]],
                            constant uint &n [[buffer(2)]], constant float &limit [[buffer(3)]],
                            uint2 pos [[thread_position_in_grid]]) {
    ulong i = 2ul * n * pos.y + pos.x;
    float g = float(gu[i]), u = float(gu[i + n]);
    if (limit > 0) {
        g = min(g, limit);
        u = clamp(u, -limit, limit);
    }
    act[ulong(pos.y) * n + pos.x] = precise::divide(g, 1 + precise::exp(-g)) * u;
}

[[kernel, max_total_threads_per_threadgroup(128)]] void tf_dsv41_oqh_sum(device const bfloat *down [[buffer(0)]],
                            device float *out [[buffer(2)]], constant uint &n [[buffer(3)]],
                            constant uint &topk [[buffer(4)]], uint2 pos [[thread_position_in_grid]]) {
    float sum = 0;
    for (uint slot = 0; slot < topk; ++slot) {
        ulong i = ulong(pos.y) * topk + slot;
        sum += float(down[i * n + pos.x]);
    }
    out[ulong(pos.y) * n + pos.x] = sum;
}

// Group-major BF16 wo_a input to token-major output, or a single MXFP8 Engram projection.
[[kernel, max_total_threads_per_threadgroup(32)]] void tf_dsv41_oqh_aux(device const bfloat *x [[buffer(0)]], device const uchar *w [[buffer(1)]],
                            device const uchar *scales [[buffer(2)]], device bfloat *out [[buffer(3)]],
                            constant uint &k [[buffer(4)]], constant uint &n [[buffer(5)]],
                            constant uint &rows [[buffer(6)]], constant uint &groups [[buffer(7)]],
                            uint3 pos [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {
    ulong row = ulong(pos.z) * n + pos.x;
    x += (ulong(pos.z) * rows + pos.y) * k;
    float sum = 0;
    bool invalid = false;
    for (uint i = lane; i < k; i += 32) {
        ulong j = row * k + i;
        float y;
        if (groups) y = float(((device const bfloat *)w)[j]);
        else {
            uint code = w[j], exp = (code >> 3) & 15;
            int power = int(scales[j / 32]) - 127 + int(max(1u, exp)) - 10;
            float mag = ldexp(float((code & 7) + (exp ? 8 : 0)), power);
            y = (code & 128) ? -mag : mag;
            invalid |= ((code & 0x7fu) == 0x7fu || scales[j / 32] == 0xffu);
        }
        sum = fma(float(x[i]), y, sum);
    }
    sum = simd_sum(sum);
    if (simd_any(invalid)) {
        if (lane == 0) *reinterpret_cast<device ushort*>(&out[ulong(pos.y) * max(groups, 1u) * n + row]) = 0x7fc0;
    } else if (lane == 0) out[ulong(pos.y) * max(groups, 1u) * n + row] = bfloat(sum);
}
