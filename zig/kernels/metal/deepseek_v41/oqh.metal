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
inline uint oq_lane(uint tid) {
    return (tid < 128u) ? ((tid % 32u) * 4u + tid / 32u)
                        : ((tid % 32u) * 4u + (tid - 128u) / 32u + 128u);
}
inline void oq_transform(threadgroup float *v, uint n, uint tid, uint threads) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint h = 1; h < n; h *= 2) {
        for (uint j = tid; j < n / 2; j += threads) {
            uint a = j + (j & ~(h - 1));
            float lo = v[a], hi = v[a + h];
            v[a] = lo + hi;
            v[a + h] = lo - hi;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
inline void oq_output(threadgroup float *v, uint tid) {
    threadgroup float *slice = v + (tid / 128u) * 128u;
    oq_transform(slice, 128u, tid % 128u, 128u);
}
// A SIMD group shares the row within each quartet, fixing the bit windows for every stripe.
template<uint W, uint R>
inline float oq_dot(device const uint *words, threadgroup const float *v, uint base,
                    uint k, uint rot, uint row, float sum) {
    for (uint j = 0; j < rot; j += 16) {
        uint col = base + j, stripe = col & ~511u;
        uint stride = min(512u, k - stripe) / 4;
        device const uint *tile = words + (stripe / 16) * W + (col % 512) / 4;
        #pragma unroll
        for (uint q = 0; q < 4; ++q) {
            float4 w = oq_quad(tile, stride, W, (row & 12u) + R, q);
            #pragma unroll
            for (uint z = 0; z < 4; ++z) sum = fma(w[z], v[j + q * 4 + z], sum);
        }
    }
    return sum;
}
template<uint W>
inline float oq_rows(device const uint *words, threadgroup const float *v, uint base,
                     constant OqhArgs &a, uint row, float sum) {
    switch (row & 3u) {
        case 0: return oq_dot<W, 0>(words, v, base, a.k, a.rot, row, sum);
        case 1: return oq_dot<W, 1>(words, v, base, a.k, a.rot, row, sum);
        case 2: return oq_dot<W, 2>(words, v, base, a.k, a.rot, row, sum);
        default: return oq_dot<W, 3>(words, v, base, a.k, a.rot, row, sum);
    }
}
// One input transform feeds one or two independent 128-row output rotations.
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_dsv41_oqh(device const bfloat *x [[buffer(0)]], device const uint *words [[buffer(1)]],
                        device const float *scale [[buffer(2)]], device const uint *isign [[buffer(3)]],
                        device const uint *osign [[buffer(4)]], device const uint *ids [[buffer(5)]],
                        device bfloat *out [[buffer(6)]], constant OqhArgs &a [[buffer(7)]],
                        device const float *scores [[buffer(8)]], uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint2 shape [[threads_per_threadgroup]]) {
    uint threads = shape.x;
    threadgroup float v[4096];
    uint pair = group.y, lane = oq_lane(tid), row = group.x * threads + lane;
    uint expert = a.topk ? ids[pair] : 0;
    uint index = expert * a.n + row;
    bool down = a.topk && !a.broadcast;
    ulong input_base = ulong(a.broadcast ? pair / a.topk : pair) * a.k;
    isign += a.shared_sign ? 0 : expert * (a.k / 32);
    words += ulong(index / 16) * (a.k / 16) * a.width;
    bool cached = a.broadcast == 2;
    uint cache_base = a.topk ? (pair / a.topk) * (a.k + 1) : 0;
    float sum = 0, dc = cached ? ((device const float *)x)[cache_base + a.k] : 0;
    for (uint base = 0; base < a.k; base += a.rot) {
        if (cached) {
            for (uint j = tid; j < a.rot; j += threads) v[j] = ((device const float *)x)[cache_base + base + j];
        } else {
            for (uint j = tid; j < a.rot; j += threads) {
                ulong i = input_base + base + j;
                float value = down ? ((device const float *)x)[i] : float(x[i]);
                v[j] = oq_signed(value, isign, base + j);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            dc += v[0] * float(a.rot);
            oq_transform(v, a.rot, tid, threads);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        switch (a.width) {
            case 16: sum = oq_rows<16>(words, v, base, a, row, sum); break;
            case 20: sum = oq_rows<20>(words, v, base, a, row, sum); break;
            case 24: sum = oq_rows<24>(words, v, base, a, row, sum); break;
            case 48: sum = oq_rows<48>(words, v, base, a, row, sum); break;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    sum -= dc * (a.width == 48 ? 112.5f : 32347.0f / 256.0f);
    v[lane] = sum * (scale[index] * precise::rsqrt(float(a.rot * 128)));
    oq_output(v, tid);
    float value = oq_signed(v[lane], osign, index);
    if (down) value *= float(bfloat(scores[pair]));
    ulong dst = ulong(pair) * a.n + row;
    if (a.fp32) ((device float *)out)[dst] = value;
    else out[dst] = bfloat(value);
}
template<uint W, uint R>
inline float2 oq_dot2(device const uint *words, threadgroup const float *v, threadgroup const float *v1, uint base,
                      uint k, uint rot, uint row, float2 sum) {
    for (uint j = 0; j < rot; j += 16) {
        uint col = base + j, stripe = col & ~511u;
        uint stride = min(512u, k - stripe) / 4;
        device const uint *tile = words + (stripe / 16) * W + (col % 512) / 4;
        #pragma unroll
        for (uint q = 0; q < 4; ++q) {
            float4 w = oq_quad(tile, stride, W, (row & 12u) + R, q);
            #pragma unroll
            for (uint z = 0; z < 4; ++z) {
                sum.x = fma(w[z], v[j + q * 4 + z], sum.x);
                sum.y = fma(w[z], v1[j + q * 4 + z], sum.y);
            }
        }
    }
    return sum;
}
template<uint W>
inline float2 oq_rows2(device const uint *words, threadgroup const float *v, threadgroup const float *v1, uint base,
                       constant OqhArgs &a, uint row, float2 sum) {
    switch (row & 3u) {
        case 0: return oq_dot2<W, 0>(words, v, v1, base, a.k, a.rot, row, sum);
        case 1: return oq_dot2<W, 1>(words, v, v1, base, a.k, a.rot, row, sum);
        case 2: return oq_dot2<W, 2>(words, v, v1, base, a.k, a.rot, row, sum);
        default: return oq_dot2<W, 3>(words, v, v1, base, a.k, a.rot, row, sum);
    }
}
// Dense neighbors share packed weights. The last odd row is read twice and written once.
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_dsv41_oqh_pair(device const bfloat *x [[buffer(0)]], device const uint *words [[buffer(1)]],
                              device const float *scale [[buffer(2)]], device const uint *isign [[buffer(3)]],
                              device const uint *osign [[buffer(4)]], device bfloat *out [[buffer(6)]],
                              constant OqhArgs &a [[buffer(7)]], constant uint &rows [[buffer(9)]],
                              uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint2 shape [[threads_per_threadgroup]]) {
    uint threads = shape.x;
    threadgroup float v[4096], v1[4096];
    uint first = 2 * group.y, second = min(first + 1, rows - 1);
    uint lane = oq_lane(tid), row = group.x * threads + lane;
    words += ulong(row / 16) * (a.k / 16) * a.width;
    float2 sum = 0, dc = 0;
    for (uint base = 0; base < a.k; base += a.rot) {
        for (uint j = tid; j < a.rot; j += threads) {
            uint i = base + j;
            v[j] = oq_signed(float(x[ulong(first) * a.k + i]), isign, i);
            v1[j] = oq_signed(float(x[ulong(second) * a.k + i]), isign, i);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        dc += float2(v[0], v1[0]) * float(a.rot);
        oq_transform(v, a.rot, tid, threads);
        oq_transform(v1, a.rot, tid, threads);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        switch (a.width) {
            case 16: sum = oq_rows2<16>(words, v, v1, base, a, row, sum); break;
            case 20: sum = oq_rows2<20>(words, v, v1, base, a, row, sum); break;
            case 24: sum = oq_rows2<24>(words, v, v1, base, a, row, sum); break;
            case 48: sum = oq_rows2<48>(words, v, v1, base, a, row, sum); break;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    sum -= dc * (a.width == 48 ? 112.5f : 32347.0f / 256.0f);
    sum *= scale[row] * precise::rsqrt(float(a.rot * 128));
    v[lane] = sum.x;
    v1[lane] = sum.y;
    oq_output(v, tid);
    oq_output(v1, tid);
    float y0 = oq_signed(v[lane], osign, row), y1 = oq_signed(v1[lane], osign, row);
    ulong dst = ulong(first) * a.n + row;
    if (a.fp32) {
        ((device float *)out)[dst] = y0;
        if (second != first) ((device float *)out)[dst + a.n] = y1;
    } else {
        out[dst] = bfloat(y0);
        if (second != first) out[dst + a.n] = bfloat(y1);
    }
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
inline void oq_transform4(threadgroup float4 *v, uint n, uint tid, uint threads) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint h = 1; h < n; h *= 2) {
        for (uint j = tid; j < n / 2; j += threads) {
            uint a = j + (j & ~(h - 1));
            float4 lo = v[a], hi = v[a + h];
            v[a] = float4(lo.x + hi.x, lo.y + hi.y, lo.z + hi.z, lo.w + hi.w);
            v[a + h] = float4(lo.x - hi.x, lo.y - hi.y, lo.z - hi.z, lo.w - hi.w);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
template<uint W, uint R>
inline float4 oq_dot4(device const uint *words, threadgroup const float4 *v, uint base,
                      uint k, uint rot, uint row, float4 sum) {
    for (uint j = 0; j < rot; j += 16) {
        uint col = base + j, stripe = col & ~511u;
        uint stride = min(512u, k - stripe) / 4;
        device const uint *tile = words + (stripe / 16) * W + (col % 512) / 4;
        #pragma unroll
        for (uint q = 0; q < 4; ++q) {
            float4 w = oq_quad(tile, stride, W, (row & 12u) + R, q);
            #pragma unroll
            for (uint z = 0; z < 4; ++z) {
                sum = fma(float4(w[z]), v[j + q * 4 + z], sum);
            }
        }
    }
    return sum;
}
template<uint W>
inline float4 oq_rows4(device const uint *words, threadgroup const float4 *v, uint base,
                       constant OqhArgs &a, uint row, float4 sum) {
    switch (row & 3u) {
        case 0: return oq_dot4<W, 0>(words, v, base, a.k, a.rot, row, sum);
        case 1: return oq_dot4<W, 1>(words, v, base, a.k, a.rot, row, sum);
        case 2: return oq_dot4<W, 2>(words, v, base, a.k, a.rot, row, sum);
        default: return oq_dot4<W, 3>(words, v, base, a.k, a.rot, row, sum);
    }
}
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_dsv41_oqh_quad(device const bfloat *x [[buffer(0)]], device const uint *words [[buffer(1)]],
                              device const float *scale [[buffer(2)]], device const uint *isign [[buffer(3)]],
                              device const uint *osign [[buffer(4)]], device bfloat *out [[buffer(6)]],
                              constant OqhArgs &a [[buffer(7)]], constant uint &rows [[buffer(9)]],
                              uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint2 shape [[threads_per_threadgroup]]) {
    uint threads = shape.x;
    threadgroup float4 v[1024];
    uint first = 4 * group.y;
    uint lane = oq_lane(tid), row = group.x * threads + lane;
    words += ulong(row / 16) * (a.k / 16) * a.width;
    float4 sum = 0, dc = 0;
    for (uint base = 0; base < a.k; base += a.rot) {
        for (uint j = tid; j < a.rot; j += threads) {
            uint i = base + j;
            float4 u;
            #pragma unroll
            for (uint s = 0; s < 4; ++s) u[s] = oq_signed(float(x[ulong(min(first + s, rows - 1)) * a.k + i]), isign, i);
            v[j] = u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        dc += v[0] * float(a.rot);
        oq_transform4(v, a.rot, tid, threads);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        switch (a.width) {
            case 16: sum = oq_rows4<16>(words, v, base, a, row, sum); break;
            case 20: sum = oq_rows4<20>(words, v, base, a, row, sum); break;
            case 24: sum = oq_rows4<24>(words, v, base, a, row, sum); break;
            case 48: sum = oq_rows4<48>(words, v, base, a, row, sum); break;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    sum -= dc * (a.width == 48 ? 112.5f : 32347.0f / 256.0f);
    sum *= scale[row] * precise::rsqrt(float(a.rot * 128));
    v[lane] = sum;
    oq_transform4(v + (tid / 128u) * 128u, 128u, tid % 128u, 128u);
    float4 y = v[lane];
    for (uint s = 0; s < 4 && first + s < rows; ++s) {
        float value = oq_signed(y[s], osign, row);
        ulong dst = ulong(first + s) * a.n + row;
        if (a.fp32) ((device float *)out)[dst] = value;
        else out[dst] = bfloat(value);
    }
}
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_dsv41_oqh_rotate(
    device const bfloat *x [[buffer(0)]],
    device const uint *isign [[buffer(1)]],
    device float *cache [[buffer(2)]],
    constant OqhArgs &a [[buffer(3)]],
    uint group_x [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const uint threads = 256;
    const ulong input_base = ulong(group_x) * a.k;
    const ulong row_base = ulong(group_x) * (a.k + 1);
    threadgroup float v[1024];
    float dc = 0;
    for (uint base = 0; base < a.k; base += a.rot) {
        for (uint j = tid; j < a.rot; j += threads) {
            ulong i = input_base + base + j;
            float value = float(x[i]);
            v[j] = oq_signed(value, isign, base + j);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        dc += v[0] * float(a.rot);
        oq_transform(v, a.rot, tid, threads);
        for (uint j = tid; j < a.rot; j += threads) {
            cache[row_base + base + j] = v[j];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) {
        cache[row_base + a.k] = dc;
    }
}
[[kernel, max_total_threads_per_threadgroup(512)]] void tf_dsv41_oqh_tiles(
    device const uint *ids [[buffer(0)]],
    device uint *plan [[buffer(1)]],
    constant uint &count [[buffer(2)]], constant uint &span [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup atomic_uint counts[384];
    threadgroup atomic_uint cursor, wide;
    threadgroup uint3 ranges[384];
    // At most three pad slots per expert; each wide tile carries at least 13 routes.
    uint split = span == 16 ? 16 * min(count / 13u, (count + 1152u) / 16u) : 0;
    uint tail = (count + 1155u) & ~3u;
    uint padded = split + (span == 16 ? min(tail, 4608u) : tail);
    for (uint i = tid; i < padded; i += 512u) {
        plan[i] = count;
    }
    if (tid == 0u) {
        atomic_store_explicit(&wide, 0u, memory_order_relaxed);
        atomic_store_explicit(&cursor, split, memory_order_relaxed);
    }
    if (tid < 384u) {
        atomic_store_explicit(&counts[tid], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < count; i += 512u) {
        uint id = ids[i];
        if (id < 384u) atomic_fetch_add_explicit(&counts[id], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 384u) {
        uint n = atomic_load_explicit(&counts[tid], memory_order_relaxed);
        uint slots = span == 16 ? (n + 3u) & ~15u : 0;
        uint full = min(n, slots);
        uint len = (n - full + 3) & ~3u;
        uint off = atomic_fetch_add_explicit(&cursor, len, memory_order_relaxed);
        ranges[tid] = uint3(full, atomic_fetch_add_explicit(&wide, slots, memory_order_relaxed), off);
        atomic_store_explicit(&counts[tid], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    for (uint i = tid; i < count; i += 512u) {
        uint id = ids[i];
        if (id >= 384u) continue;
        uint pos = atomic_fetch_add_explicit(&counts[id], 1u, memory_order_relaxed);
        uint3 r = ranges[id];
        plan[pos < r.x ? r.y + pos : r.z + pos - r.x] = i;
    }
}
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_dsv41_oqh_tile(device const bfloat *x [[buffer(0)]], device const uint *words [[buffer(1)]],
                              device const float *scale [[buffer(2)]], device const uint *isign [[buffer(3)]],
                              device const uint *osign [[buffer(4)]], device bfloat *out [[buffer(6)]],
                              constant OqhArgs &a [[buffer(7)]], device const uint *ids [[buffer(5)]], device const float *scores [[buffer(8)]],
                              device const uint4 *plan [[buffer(10)]], constant uint &rows [[buffer(9)]],
                              uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint2 shape [[threads_per_threadgroup]]) {
    uint threads = shape.x;
    threadgroup float4 v[1024];
    uint4 picks = plan[group.y];
    if (picks.x >= rows) return;
    uint expert = ids[picks.x];
    uint lane = oq_lane(tid), row = group.x * threads + lane;
    uint index = expert * a.n + row;
    words += ulong(index / 16) * (a.k / 16) * a.width;
    isign += a.shared_sign ? 0 : expert * (a.k / 32);
    uint4 src = min(picks, uint4(rows - 1));
    bool gate = a.broadcast == 2;
    src = gate ? (src / a.topk) * (a.k + 1) : src * a.k;
    device const float *input = (device const float *)x;
    float4 sum = 0, dc = 0;
    if (gate) {
        for (uint j = 0; j < 4; ++j) dc[j] = input[src[j] + a.k];
    }
    for (uint base = 0; base < a.k; base += a.rot) {
        for (uint j = tid; j < a.rot; j += threads) {
            uint i = base + j;
            float4 u;
            #pragma unroll
            for (uint s = 0; s < 4; ++s) {
                float value = input[src[s] + i];
                u[s] = gate ? value : oq_signed(value, isign, i);
            }
            v[j] = u;
        }
        if (!gate) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            dc += v[0] * float(a.rot);
            oq_transform4(v, a.rot, tid, threads);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        switch (a.width) {
            case 16: sum = oq_rows4<16>(words, v, base, a, row, sum); break;
            case 20: sum = oq_rows4<20>(words, v, base, a, row, sum); break;
            case 24: sum = oq_rows4<24>(words, v, base, a, row, sum); break;
            case 48: sum = oq_rows4<48>(words, v, base, a, row, sum); break;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    sum -= dc * (a.width == 48 ? 112.5f : 32347.0f / 256.0f);
    sum *= scale[index] * precise::rsqrt(float(a.rot * 128));
    v[lane] = sum;
    oq_transform4(v + (tid / 128u) * 128u, 128u, tid % 128u, 128u);
    float4 y = v[lane];
    for (uint s = 0; s < 4; ++s) {
        uint pair = picks[s];
        if (pair >= rows) continue;
        float value = oq_signed(y[s], osign, index);
        ulong dst = ulong(pair) * a.n + row;
        if (gate) ((device float *)out)[dst] = value;
        else out[dst] = bfloat(value * float(bfloat(scores[pair])));
    }
}
template<uint W, uint R, uint V>
inline void oq_dot_wide(device const uint *words, threadgroup const float4 *v, uint base,
                        uint k, uint rot, uint row, thread float4 *sum) {
    for (uint j = 0; j < rot; j += 16) {
        uint col = base + j, stripe = col & ~511u;
        uint stride = min(512u, k - stripe) / 4;
        device const uint *tile = words + (stripe / 16) * W + (col % 512) / 4;
        #pragma unroll
        for (uint q = 0; q < 4; ++q) {
            float4 w = oq_quad(tile, stride, W, (row & 12u) + R, q);
            #pragma unroll
            for (uint z = 0; z < 4; ++z) {
                #pragma unroll
                for (uint p = 0; p < V; ++p) {
                    sum[p] = fma(float4(w[z]), v[p * 256 + j + q * 4 + z], sum[p]);
                }
            }
        }
    }
}
template<uint W, uint V>
inline void oq_rows_wide(device const uint *words, threadgroup const float4 *v, uint base, uint k, uint row, thread float4 *sum) {
    switch (row & 3u) {
        case 0: return oq_dot_wide<W, 0, V>(words, v, base, k, 256, row, sum);
        case 1: return oq_dot_wide<W, 1, V>(words, v, base, k, 256, row, sum);
        case 2: return oq_dot_wide<W, 2, V>(words, v, base, k, 256, row, sum);
        default: return oq_dot_wide<W, 3, V>(words, v, base, k, 256, row, sum);
    }
}
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_dsv41_oqh_wide(device const bfloat *x [[buffer(0)]], device const uint *words [[buffer(1)]],
                              device const float *scale [[buffer(2)]], device const uint *isign [[buffer(3)]],
                              device const uint *osign [[buffer(4)]], device bfloat *out [[buffer(6)]],
                              constant OqhArgs &a [[buffer(7)]], device const uint *ids [[buffer(5)]], device const float *scores [[buffer(8)]],
                              device const uint4 *plan [[buffer(10)]], constant uint &rows [[buffer(9)]],
                              uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint2 shape [[threads_per_threadgroup]]) {
    constexpr uint V = 4;
    threadgroup float4 v[V * 256];
    plan += group.y * V;
    if (plan[0].x >= rows) return;
    uint lane = oq_lane(tid), row = group.x * shape.x + lane, expert = ids[plan[0].x];
    uint index = expert * a.n + row;
    words += ulong(index / 16) * (a.k / 16) * a.width;
    isign += a.shared_sign ? 0 : expert * (a.k / 32);
    bool gate = a.broadcast == 2;
    device const float *input = (device const float *)x;
    uint4 src[V];
    float4 sum[V], dc[V];
    for (uint p = 0; p < V; ++p) {
        uint4 ids4 = min(plan[p], uint4(rows - 1));
        src[p] = gate ? (ids4 / a.topk) * (a.k + 1) : ids4 * a.k;
        sum[p] = 0; dc[p] = 0;
        if (gate) for (uint j = 0; j < 4; ++j) dc[p][j] = input[src[p][j] + a.k];
    }
    // Gate rotations are complete in scratch. Only down uses a 256-element transform.
    for (uint base = 0; base < a.k; base += 256) {
        for (uint p = 0; p < V; ++p) {
            float4 u;
            for (uint j = 0; j < 4; ++j) {
                float f = input[src[p][j] + base + tid];
                u[j] = gate ? f : oq_signed(f, isign, base + tid);
            }
            v[p * 256 + tid] = u;
        }
        if (!gate) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint p = 0; p < V; ++p) {
                threadgroup float4 *block = v + p * 256;
                dc[p] += block[0] * 256.0f;
                oq_transform4(block, 256, tid, 256);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        switch (a.width) {
            case 16: oq_rows_wide<16, V>(words, v, base, a.k, row, sum); break;
            case 20: oq_rows_wide<20, V>(words, v, base, a.k, row, sum); break;
            case 24: oq_rows_wide<24, V>(words, v, base, a.k, row, sum); break;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint p = 0; p < V; ++p) {
        threadgroup float4 *block = v + 256 * p;
        block[lane] = (sum[p] - dc[p] * (32347.0f / 256.0f)) * (scale[index] * precise::rsqrt(float(a.rot * 128)));
        oq_transform4(block + (tid / 128u) * 128u, 128u, tid % 128u, 128u);
        float4 y = block[lane];
        for (uint j = 0; j < 4; ++j) {
            uint pair = plan[p][j];
            if (pair >= rows) continue;
            float value = oq_signed(y[j], osign, index);
            ulong dst = ulong(pair) * a.n + row;
            if (gate) ((device float *)out)[dst] = value;
            else out[dst] = bfloat(value * float(bfloat(scores[pair])));
        }
    }
}
