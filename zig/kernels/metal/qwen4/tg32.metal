// Qwen4 projections on threadgroups of one simdgroup (TF_QWEN4_TG32).
#include <metal_stdlib>
using namespace metal;
#define TF_INLINE inline
#define TF_DATA device
#define TF_INDEX ulong
#define TF_FROM_BITS as_type<float>
#define TF_TO_BITS as_type<uint>
#define TF_LDEXP ldexp
#define TF_FMA fma
#define TF_HALF(bits) float(as_type<half>(ushort(bits)))
// TF_WEIGHT_ONLY_HEADER

[[max_total_threads_per_threadgroup(32)]] [[kernel]] void qwen4_mlx8_gemv_tg32(
    device const ushort* x [[buffer(0)]], device const uchar* w [[buffer(1)]],
    device const ushort* sc [[buffer(2)]], device const ushort* bi [[buffer(3)]],
    device ushort* out [[buffer(4)]], constant TfWeightOnly& p [[buffer(5)]],
    uint lane [[thread_index_in_threadgroup]], uint2 group [[threadgroup_position_in_grid]]) {
    const uint N = uint(p.n), K = uint(p.k), G = K / 64;
    const uint col0 = group.x * 4, row = group.y;
    if (col0 >= N || row >= uint(p.rows)) return;
    const device ushort* xr = x + ulong(row) * ulong(K);
    float t[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint g = 0; g < G; ++g) {
        const uint k0 = g * 64 + lane, k1 = k0 + 32;
        const float a0 = tf_wo_bf(xr[k0]), a1 = tf_wo_bf(xr[k1]);
        float part[4];
        for (uint j = 0; j < 4; ++j) {
            const device uchar* wc = w + ulong(col0 + j) * ulong(K);
            const ulong gi = ulong(col0 + j) * ulong(G) + ulong(g);
            const float scale = tf_wo_bf(sc[gi]), bias = tf_wo_bf(bi[gi]);
            const float w0 = fma(float(wc[k0]), scale, bias), w1 = fma(float(wc[k1]), scale, bias);
            part[j] = fma(a1, w1, fma(a0, w0, 0.0f));
        }
        for (ushort off = 16; off > 0; off >>= 1)
            for (uint j = 0; j < 4; ++j) part[j] += simd_shuffle_xor(part[j], off);
        for (uint j = 0; j < 4; ++j) t[j] += part[j];
    }
    if (lane == 0) {
        device ushort* dst = out + ulong(row) * ulong(N) + ulong(col0);
        for (uint j = 0; j < 4; ++j) dst[j] = tf_wo_round(t[j]);
    }
}

[[max_total_threads_per_threadgroup(32)]] [[kernel]] void qwen4_mlx8_gemv_tg32_r2(
    device const ushort* x [[buffer(0)]], device const uchar* w [[buffer(1)]],
    device const ushort* sc [[buffer(2)]], device const ushort* bi [[buffer(3)]],
    device ushort* out [[buffer(4)]], constant TfWeightOnly& p [[buffer(5)]],
    uint lane [[thread_index_in_threadgroup]], uint2 group [[threadgroup_position_in_grid]]) {
    const uint N = uint(p.n), K = uint(p.k), G = K / 64;
    const uint col0 = group.x * 4;
    if (col0 >= N) return;
    const device ushort* xa = x;
    const device ushort* xb = x + ulong(K);
    float ta[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float tb[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint g = 0; g < G; ++g) {
        const uint k0 = g * 64 + lane, k1 = k0 + 32;
        const float a0 = tf_wo_bf(xa[k0]), a1 = tf_wo_bf(xa[k1]);
        const float b0 = tf_wo_bf(xb[k0]), b1 = tf_wo_bf(xb[k1]);
        float pa[4], pb[4];
        for (uint j = 0; j < 4; ++j) {
            const device uchar* wc = w + ulong(col0 + j) * ulong(K);
            const ulong gi = ulong(col0 + j) * ulong(G) + ulong(g);
            const float scale = tf_wo_bf(sc[gi]), bias = tf_wo_bf(bi[gi]);
            const float w0 = fma(float(wc[k0]), scale, bias), w1 = fma(float(wc[k1]), scale, bias);
            pa[j] = fma(a1, w1, fma(a0, w0, 0.0f));
            pb[j] = fma(b1, w1, fma(b0, w0, 0.0f));
        }
        for (ushort off = 16; off > 0; off >>= 1)
            for (uint j = 0; j < 4; ++j) {
                pa[j] += simd_shuffle_xor(pa[j], off);
                pb[j] += simd_shuffle_xor(pb[j], off);
            }
        for (uint j = 0; j < 4; ++j) {
            ta[j] += pa[j];
            tb[j] += pb[j];
        }
    }
    if (lane == 0) {
        device ushort* da = out + ulong(col0);
        device ushort* db = out + ulong(N) + ulong(col0);
        for (uint j = 0; j < 4; ++j) {
            da[j] = tf_wo_round(ta[j]);
            db[j] = tf_wo_round(tb[j]);
        }
    }
}

// The same two kernels for 4-bit codes (mlx4, TF_QWEN4_RESIDENT_Q4): two codes a byte, the first in the low half.
[[max_total_threads_per_threadgroup(32)]] [[kernel]] void qwen4_mlx4_gemv_tg32(
    device const ushort* x [[buffer(0)]], device const uchar* w [[buffer(1)]],
    device const ushort* sc [[buffer(2)]], device const ushort* bi [[buffer(3)]],
    device ushort* out [[buffer(4)]], constant TfWeightOnly& p [[buffer(5)]],
    uint lane [[thread_index_in_threadgroup]], uint2 group [[threadgroup_position_in_grid]]) {
    const uint N = uint(p.n), K = uint(p.k), G = K / 64;
    const uint col0 = group.x * 4, row = group.y;
    if (col0 >= N || row >= uint(p.rows)) return;
    const device ushort* xr = x + ulong(row) * ulong(K);
    float t[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint g = 0; g < G; ++g) {
        const uint k0 = g * 64 + lane, k1 = k0 + 32;
        const float a0 = tf_wo_bf(xr[k0]), a1 = tf_wo_bf(xr[k1]);
        float part[4];
        for (uint j = 0; j < 4; ++j) {
            const device uchar* wc = w + ulong(col0 + j) * ulong(K / 2);
            const ulong gi = ulong(col0 + j) * ulong(G) + ulong(g);
            const float scale = tf_wo_bf(sc[gi]), bias = tf_wo_bf(bi[gi]);
            const float w0 = fma(float((wc[k0 >> 1] >> ((k0 & 1u) * 4u)) & 15u), scale, bias), w1 = fma(float((wc[k1 >> 1] >> ((k1 & 1u) * 4u)) & 15u), scale, bias);
            part[j] = fma(a1, w1, fma(a0, w0, 0.0f));
        }
        for (ushort off = 16; off > 0; off >>= 1)
            for (uint j = 0; j < 4; ++j) part[j] += simd_shuffle_xor(part[j], off);
        for (uint j = 0; j < 4; ++j) t[j] += part[j];
    }
    if (lane == 0) {
        device ushort* dst = out + ulong(row) * ulong(N) + ulong(col0);
        for (uint j = 0; j < 4; ++j) dst[j] = tf_wo_round(t[j]);
    }
}

[[max_total_threads_per_threadgroup(32)]] [[kernel]] void qwen4_mlx4_gemv_tg32_r2(
    device const ushort* x [[buffer(0)]], device const uchar* w [[buffer(1)]],
    device const ushort* sc [[buffer(2)]], device const ushort* bi [[buffer(3)]],
    device ushort* out [[buffer(4)]], constant TfWeightOnly& p [[buffer(5)]],
    uint lane [[thread_index_in_threadgroup]], uint2 group [[threadgroup_position_in_grid]]) {
    const uint N = uint(p.n), K = uint(p.k), G = K / 64;
    const uint col0 = group.x * 4;
    if (col0 >= N) return;
    const device ushort* xa = x;
    const device ushort* xb = x + ulong(K);
    float ta[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float tb[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint g = 0; g < G; ++g) {
        const uint k0 = g * 64 + lane, k1 = k0 + 32;
        const float a0 = tf_wo_bf(xa[k0]), a1 = tf_wo_bf(xa[k1]);
        const float b0 = tf_wo_bf(xb[k0]), b1 = tf_wo_bf(xb[k1]);
        float pa[4], pb[4];
        for (uint j = 0; j < 4; ++j) {
            const device uchar* wc = w + ulong(col0 + j) * ulong(K / 2);
            const ulong gi = ulong(col0 + j) * ulong(G) + ulong(g);
            const float scale = tf_wo_bf(sc[gi]), bias = tf_wo_bf(bi[gi]);
            const float w0 = fma(float((wc[k0 >> 1] >> ((k0 & 1u) * 4u)) & 15u), scale, bias), w1 = fma(float((wc[k1 >> 1] >> ((k1 & 1u) * 4u)) & 15u), scale, bias);
            pa[j] = fma(a1, w1, fma(a0, w0, 0.0f));
            pb[j] = fma(b1, w1, fma(b0, w0, 0.0f));
        }
        for (ushort off = 16; off > 0; off >>= 1)
            for (uint j = 0; j < 4; ++j) {
                pa[j] += simd_shuffle_xor(pa[j], off);
                pb[j] += simd_shuffle_xor(pb[j], off);
            }
        for (uint j = 0; j < 4; ++j) {
            ta[j] += pa[j];
            tb[j] += pb[j];
        }
    }
    if (lane == 0) {
        device ushort* da = out + ulong(col0);
        device ushort* db = out + ulong(N) + ulong(col0);
        for (uint j = 0; j < 4; ++j) {
            da[j] = tf_wo_round(ta[j]);
            db[j] = tf_wo_round(tb[j]);
        }
    }
}

// qwen4_mlx4_gemv_lanes4 / _lanes8 / _lanes32 (TF_QWEN4_GEMV4_LANES).
template <uint L>
inline void qwen4_mlx4_lanes(device const ushort* x, device const uchar* w, device const ushort* sc,
                             device const ushort* bi, device ushort* out, constant TfWeightOnly& p, uint tid,
                             uint2 group) {
    const uint N = uint(p.n), K = uint(p.k), G = K / 64;
    const uint lane = tid & 31u, sub = lane % L;
    const uint col = group.x * (128u / L) + tid / L;
    if (col >= N) return;
    const device uint4* wc = (const device uint4*)(w + ulong(col) * ulong(K / 2));
    const device ushort* sr = sc + ulong(col) * ulong(G);
    const device ushort* br = bi + ulong(col) * ulong(G);
    const device uint4* xv = (const device uint4*)x;
    float total = 0.0f;
    for (uint base = 0; base < G; base += L) {
        const uint g = base + sub;
        const float scale = tf_wo_bf(sr[g]), bias = tf_wo_bf(br[g]);
        // codes 0 .. 31 (k = 64 g + 0 .. 31) and 32 .. 63; a byte holds two, the first in the low half
        const uint4 c0 = wc[2u * g], c1 = wc[2u * g + 1u];
        const uint lo[4] = {c0.x, c0.y, c0.z, c0.w};
        const uint hi[4] = {c1.x, c1.y, c1.z, c1.w};
        float m[32];
        for (uint q = 0; q < 4u; ++q) {
            const uint4 xa = xv[(g * 64u + q * 8u) / 8u], xb = xv[(g * 64u + 32u + q * 8u) / 8u];
            const uint xa_[4] = {xa.x, xa.y, xa.z, xa.w};
            const uint xb_[4] = {xb.x, xb.y, xb.z, xb.w};
            for (uint i = 0; i < 8u; ++i) {
                const uint l = q * 8u + i;
                const float a0 = as_type<float>((xa_[i >> 1] << (16u * (1u - (i & 1u)))) & 0xffff0000u);
                const float a1 = as_type<float>((xb_[i >> 1] << (16u * (1u - (i & 1u)))) & 0xffff0000u);
                const float w0 = fma(float((lo[q] >> (4u * i)) & 15u), scale, bias);
                const float w1 = fma(float((hi[q] >> (4u * i)) & 15u), scale, bias);
                m[l] = fma(a1, w1, fma(a0, w0, 0.0f));
            }
        }
        for (uint i = 0; i < 16u; ++i) m[i] = m[i] + m[i ^ 16u];
        for (uint i = 0; i < 8u; ++i) m[i] = m[i] + m[i ^ 8u];
        for (uint i = 0; i < 4u; ++i) m[i] = m[i] + m[i ^ 4u];
        for (uint i = 0; i < 2u; ++i) m[i] = m[i] + m[i ^ 2u];
        const float v = m[0] + m[1];
        const uint first = lane - sub;
        for (uint j = 0; j < L; ++j) total += simd_shuffle(v, ushort(first + j));
    }
    if (sub == 0u) out[col] = tf_wo_round(total);
}

[[max_total_threads_per_threadgroup(128)]] [[kernel]] void qwen4_mlx4_gemv_lanes8(
    device const ushort* x [[buffer(0)]], device const uchar* w [[buffer(1)]],
    device const ushort* sc [[buffer(2)]], device const ushort* bi [[buffer(3)]],
    device ushort* out [[buffer(4)]], constant TfWeightOnly& p [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]], uint2 group [[threadgroup_position_in_grid]]) {
    qwen4_mlx4_lanes<8>(x, w, sc, bi, out, p, tid, group);
}

[[max_total_threads_per_threadgroup(128)]] [[kernel]] void qwen4_mlx4_gemv_lanes32(
    device const ushort* x [[buffer(0)]], device const uchar* w [[buffer(1)]],
    device const ushort* sc [[buffer(2)]], device const ushort* bi [[buffer(3)]],
    device ushort* out [[buffer(4)]], constant TfWeightOnly& p [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]], uint2 group [[threadgroup_position_in_grid]]) {
    qwen4_mlx4_lanes<32>(x, w, sc, bi, out, p, tid, group);
}

[[max_total_threads_per_threadgroup(128)]] [[kernel]] void qwen4_mlx4_gemv_lanes4(
    device const ushort* x [[buffer(0)]], device const uchar* w [[buffer(1)]],
    device const ushort* sc [[buffer(2)]], device const ushort* bi [[buffer(3)]],
    device ushort* out [[buffer(4)]], constant TfWeightOnly& p [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]], uint2 group [[threadgroup_position_in_grid]]) {
    qwen4_mlx4_lanes<4>(x, w, sc, bi, out, p, tid, group);
}
