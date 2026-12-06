#include <metal_stdlib>
using namespace metal;
#ifndef Q4_MOE_FAULT
#define Q4_MOE_FAULT 0
#endif
#if Q4_MOE_FAULT == 2
#define Q4_REPEAT_ARG constant uint &repeat [[buffer(17)]],
#else
#define Q4_REPEAT_ARG
#endif
constant int q4_top = Q4_MOE_TOP;
struct Route { uint width, top, rows, logits, picks, weights; };
struct Mix { uint width, rows, experts, weights, shared, gate, out; };

// Exact router total order: NaNs first, then larger value, then lower id for ties (+0/-0, Inf, NaN).
inline bool q4_beats(float a, uint ia, float b, uint ib) {
    if (isnan(a)) return !isnan(b) || ia < ib;
    if (isnan(b)) return false;
    if (a > b) return true;
    if (a < b) return false;
    return ia < ib;
}

// Bijective sortable uint16 key for bfloat: -0 folds onto +0, NaN maps to 0xffff, 0x0000 is below -INFINITY.
inline uint q4_pack_bf16(bfloat v, uint id) {
    ushort b = as_type<ushort>(v);
    ushort k;
    if ((b & 0x7fffu) > 0x7f80u) {
        k = 0xffffu;
    } else {
        if ((b & 0x7fffu) == 0u) b = 0u;
        k = (b & 0x8000u) ? ushort(~b) : ushort(b | 0x8000u);
    }
    return (uint(k) << 16) | (0xffffu - id);
}

// Exact inverse of q4_pack_bf16 key for every non-NaN bfloat; NaN key returns one canonical NaN.
inline float q4_unkey_bf16(uint k) {
    if (k == 0xffffu) return numeric_limits<float>::quiet_NaN();
    ushort b = (k & 0x8000u) ? ushort(k & 0x7fffu) : ushort(~k);
    return float(as_type<bfloat>(b));
}

#define Q4_CSWAP(a, b) do { uint hi_ = max((a), (b)); (b) = min((a), (b)); (a) = hi_; } while (0)

// 32-lane group per row: branchless 32-bit packed top-8 sort, then 8 hardware simd_max rounds.
[[kernel, max_total_threads_per_threadgroup(32)]] void q4_route(device const bfloat *logits [[buffer(0)]], device int *picks [[buffer(1)]],
                     device bfloat *weights [[buffer(2)]], constant Route &g [[buffer(3)]], Q4_REPEAT_ARG uint3 position [[thread_position_in_grid]], uint3 grid [[threads_per_grid]]) {
    const uint lane = position.x & 31u;
    const uint row = position.x >> 5;
    const ulong slots = ulong(g.rows) * q4_top;
    if (g.rows > 0x07ffffffu || grid.x != g.rows * 32u || grid.y != 1 || grid.z != 1 || g.top != q4_top || g.width < g.top || g.width > 0x7fffffffu ||
        ulong(g.width) * g.rows != g.logits || slots != g.picks || slots != g.weights) return;
    device const bfloat *src = logits + ulong(row) * g.width;
    float mine_v = 0;
    uint mine_id = 0;
    if (g.width <= 256) {
        uint p0 = 0u, p1 = 0u, p2 = 0u, p3 = 0u, p4 = 0u, p5 = 0u, p6 = 0u, p7 = 0u;
        if (g.width == 256) {
            p0 = q4_pack_bf16(src[lane], lane);
            p1 = q4_pack_bf16(src[lane + 32], lane + 32);
            p2 = q4_pack_bf16(src[lane + 64], lane + 64);
            p3 = q4_pack_bf16(src[lane + 96], lane + 96);
            p4 = q4_pack_bf16(src[lane + 128], lane + 128);
            p5 = q4_pack_bf16(src[lane + 160], lane + 160);
            p6 = q4_pack_bf16(src[lane + 192], lane + 192);
            p7 = q4_pack_bf16(src[lane + 224], lane + 224);
        } else {
            if (lane < g.width) p0 = q4_pack_bf16(src[lane], lane);
            if (lane + 32 < g.width) p1 = q4_pack_bf16(src[lane + 32], lane + 32);
            if (lane + 64 < g.width) p2 = q4_pack_bf16(src[lane + 64], lane + 64);
            if (lane + 96 < g.width) p3 = q4_pack_bf16(src[lane + 96], lane + 96);
            if (lane + 128 < g.width) p4 = q4_pack_bf16(src[lane + 128], lane + 128);
            if (lane + 160 < g.width) p5 = q4_pack_bf16(src[lane + 160], lane + 160);
            if (lane + 192 < g.width) p6 = q4_pack_bf16(src[lane + 192], lane + 192);
            if (lane + 224 < g.width) p7 = q4_pack_bf16(src[lane + 224], lane + 224);
        }
        // Branchless 19-comparator Batcher odd-even merge network descending on packed (bf16_key, ~id).
        Q4_CSWAP(p0, p1); Q4_CSWAP(p2, p3); Q4_CSWAP(p4, p5); Q4_CSWAP(p6, p7);
        Q4_CSWAP(p0, p2); Q4_CSWAP(p1, p3); Q4_CSWAP(p4, p6); Q4_CSWAP(p5, p7);
        Q4_CSWAP(p1, p2); Q4_CSWAP(p5, p6);
        Q4_CSWAP(p0, p4); Q4_CSWAP(p1, p5); Q4_CSWAP(p2, p6); Q4_CSWAP(p3, p7);
        Q4_CSWAP(p2, p4); Q4_CSWAP(p3, p5);
        Q4_CSWAP(p1, p2); Q4_CSWAP(p3, p4); Q4_CSWAP(p5, p6);
        for (uint j = 0; j < q4_top; ++j) {
            uint best = simd_max(p0);
            if (j == lane) {
                mine_v = q4_unkey_bf16(best >> 16);
                mine_id = 0xffffu - (best & 0xffffu);
            }
            if (p0 == best) {
                p0 = p1; p1 = p2; p2 = p3; p3 = p4;
                p4 = p5; p5 = p6; p6 = p7; p7 = 0u;
            }
        }
    } else {
        float vals[q4_top];
        uint ids[q4_top];
        uint cnt = 0;
        uint head = 0;
        for (uint i = lane; i < g.width; i += 32) {
            float v = float(src[i]);
            uint k = 0;
            while (k < cnt && !q4_beats(v, i, vals[k], ids[k])) ++k;
            if (k == q4_top) continue;
            for (uint j = q4_top - 1; j > k; --j) {
                vals[j] = vals[j - 1];
                ids[j] = ids[j - 1];
            }
            vals[k] = v;
            ids[k] = i;
            if (cnt < q4_top) ++cnt;
        }
        for (uint j = 0; j < q4_top; ++j) {
            float v = head < cnt ? vals[head] : -INFINITY;
            uint id = head < cnt ? ids[head] : 0x7fffffffu;
            for (uint off = 16; off > 0; off >>= 1) {
                float ov = simd_shuffle_xor(v, off);
                uint oid = simd_shuffle_xor(id, off);
                if (q4_beats(ov, oid, v, id)) {
                    v = ov;
                    id = oid;
                }
            }
            if (j == lane) {
                mine_v = v;
                mine_id = id;
            }
            if (head < cnt && ids[head] == id) ++head;
        }
    }
    // Lanes 0..7 hold the ranked winners; each exp runs in parallel and lane sums stay in exact j order.
    const float hi = simd_shuffle(mine_v, 0);
    float e = lane < q4_top ? precise::exp(mine_v - hi) : 0;
    float sum = 0;
    for (uint j = 0; j < q4_top; ++j) {
        sum += simd_shuffle(e, j);
        if (Q4_MOE_FAULT == 4) sum = float(bfloat(sum));
    }
    if (lane < q4_top && !(Q4_MOE_FAULT == 3 && lane == q4_top - 1)) {
        picks[ulong(row) * q4_top + lane] = int(mine_id);
#if Q4_MOE_FAULT == 2
        picks[ulong(row) * q4_top + lane] += repeat;
#endif
        weights[ulong(row) * q4_top + lane] = bfloat(Q4_MOE_FAULT == 1 && !isfinite(sum) ? 0.0f : e / sum);
    }
}
#undef Q4_CSWAP
[[kernel, max_total_threads_per_threadgroup(128)]] void q4_mix(device const bfloat *experts [[buffer(0)]], device const bfloat *weights [[buffer(1)]],
                   device const bfloat *shared [[buffer(2)]], device const bfloat *gate [[buffer(3)]],
                   device bfloat *out [[buffer(4)]], constant Mix &dims [[buffer(5)]],
                   Q4_REPEAT_ARG uint3 p [[thread_position_in_grid]], uint3 grid [[threads_per_grid]]) {
    const uint d = dims.width;
    const ulong cells = ulong(dims.rows) * d;
    if (grid.x != d || grid.y != dims.rows || grid.z != 1 || p.x >= d || p.y >= dims.rows ||
        cells != dims.out || cells != dims.shared ||
        dims.rows != dims.gate || ulong(dims.rows) * q4_top != dims.weights || cells * q4_top != dims.experts) return;
    if (Q4_MOE_FAULT == 3 && p.x == d - 1) return;
    // Each weighted product is rounded to BF16 before the FP32 sum.
    float sum = 0;
    for (uint j = 0; j < q4_top; ++j) {
        ulong slot = ulong(p.y) * q4_top + j;
        sum += float(bfloat(float(experts[slot * d + p.x]) * float(weights[slot])));
        if (Q4_MOE_FAULT == 4) sum = float(bfloat(sum));
    }
    ulong i = ulong(p.y) * d + p.x;
    const bfloat g = bfloat(1.0f / (1.0f + precise::exp(-float(gate[p.y]))));
    const bfloat gated = bfloat(float(shared[i]) * float(g));
    float value = float(bfloat(sum)) + float(gated);
    if (Q4_MOE_FAULT == 1 && !isfinite(value)) value = 0;
#if Q4_MOE_FAULT == 2
    value += repeat;
#endif
    out[i] = bfloat(value);
}