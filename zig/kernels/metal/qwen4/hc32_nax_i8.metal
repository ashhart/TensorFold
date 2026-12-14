// Opt-in Metal 4 NAX H128-INT8 hyper-connection prefill kernels (hidden=2048, streams=4, low=256).
#include <metal_stdlib>
#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif
using namespace metal;

struct Q4HcI8Args {
    uint rows;
    uint streams;
    uint hidden;
    uint low;
    uint inject;
    uint per;
    uint round_mid;
    float eps;
};

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)

inline float q4n_silu(float x) {
    const float e = metal::precise::exp(-metal::abs(x));
    return (x < 0.0f ? x * e : x) / (1.0f + e);
}

inline float q4n_sigmoid(float x) {
    const float e = metal::precise::exp(-metal::abs(x));
    return (x < 0.0f ? e : 1.0f) / (1.0f + e);
}

inline float4 q4n_sig4(float4 x) {
    return float4(q4n_sigmoid(x.x), q4n_sigmoid(x.y), q4n_sigmoid(x.z), q4n_sigmoid(x.w));
}

inline bfloat4 q4n_hc_branch4(bfloat4 h, bfloat4 br, float g, uint round_mid) {
    const float4 hf = float4(h), bf = float4(br);
    return (round_mid != 0u) ? bfloat4(hf + float4(bfloat4(bf * g))) : bfloat4(fma(bf, float4(g), hf));
}

// Contiguous 4-element Walsh-Hadamard H_128 for HC32 INT8 NAX (dot(H128(u), H128(v)) = 128 * dot(u, v)).
inline void q4n_had128(thread float (&v)[4], uint lane) {
    const float a = v[0], b = v[1], c = v[2], d = v[3];
    v[0] = a + b; v[1] = a - b; v[2] = c + d; v[3] = c - d;
    const float e = v[0], f = v[1], g = v[2], h = v[3];
    v[0] = e + g; v[1] = f + h; v[2] = e - g; v[3] = f - h;
    #pragma unroll
    for (uint s = 1u; s < 32u; s <<= 1u) {
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            const float peer = simd_shuffle_xor(v[j], ushort(s));
            v[j] = (lane & s) ? peer - v[j] : v[j] + peer;
        }
    }
}

inline char4 q4n_quant4(thread const float (&r)[4], float inv) {
    return char4(int8_t(clamp(rint(r[0] * inv), -127.0f, 127.0f)),
                 int8_t(clamp(rint(r[1] * inv), -127.0f, 127.0f)),
                 int8_t(clamp(rint(r[2] * inv), -127.0f, 127.0f)),
                 int8_t(clamp(rint(r[3] * inv), -127.0f, 127.0f)));
}

// 1-barrier contiguous 1x8192 H128-INT8 pre-norm + optional branch writeback into HQ[rows, 8192], RINV, XS.
[[kernel, max_total_threads_per_threadgroup(256)]] void q4n_hpre_rinv_i8(
    device bfloat* H [[buffer(0)]],
    device float* RINV [[buffer(1)]],
    device float* XS [[buffer(2)]],
    device int8_t* HQ [[buffer(3)]],
    constant Q4HcI8Args& a [[buffer(4)]],
    const device bfloat* BRANCH [[buffer(5)]],
    const device bfloat* INJ [[buffer(6)]],
    uint r [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (r >= a.rows) return;
    threadgroup float part[4][8], smax[4][8];
    threadgroup uint bad_sg[8];
    const uint k0 = sg * 128u + lane * 4u, k1 = k0 + 1024u;
    bfloat4 br0 = bfloat4(bfloat(0.0f)), br1 = bfloat4(bfloat(0.0f));
    float4 inj4 = float4(0.0f);
    bool lane_bad = false;
    if (a.per != 0u) {
        const bfloat4 ib = *(const device bfloat4*)(INJ + ulong(r) * 4u);
        inj4 = float4(ib);
        const ulong bbase = ulong(r) * 2048u;
        br0 = *(const device bfloat4*)(BRANCH + bbase + k0);
        br1 = *(const device bfloat4*)(BRANCH + bbase + k1);
    }
    float v0[4][4], v1[4][4];
    #pragma unroll
    for (uint s = 0u; s < 4u; ++s) {
        const ulong base = (ulong(r) * 4u + s) * 2048u;
        bfloat4 hb0 = *(const device bfloat4*)(H + base + k0);
        bfloat4 hb1 = *(const device bfloat4*)(H + base + k1);
        if (a.per != 0u) {
            hb0 = q4n_hc_branch4(hb0, br0, inj4[s], a.round_mid);
            hb1 = q4n_hc_branch4(hb1, br1, inj4[s], a.round_mid);
            *(device bfloat4*)(H + base + k0) = hb0;
            *(device bfloat4*)(H + base + k1) = hb1;
        }
        const float4 u0 = float4(hb0), u1 = float4(hb1);
        const float ss = simd_sum(fma(u0.x, u0.x, fma(u0.y, u0.y, fma(u0.z, u0.z, fma(u0.w, u0.w,
                                  fma(u1.x, u1.x, fma(u1.y, u1.y, fma(u1.z, u1.z, u1.w * u1.w))))))));
        v0[s][0] = u0.x; v0[s][1] = u0.y; v0[s][2] = u0.z; v0[s][3] = u0.w;
        v1[s][0] = u1.x; v1[s][1] = u1.y; v1[s][2] = u1.z; v1[s][3] = u1.w;
        q4n_had128(v0[s], lane);
        q4n_had128(v1[s], lane);
        float lm = 0.0f;
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            if (!isfinite(v0[s][j]) || !isfinite(v1[s][j])) lane_bad = true;
            lm = max(lm, max(abs(v0[s][j]), abs(v1[s][j])));
        }
        lm = simd_max(lm);
        if (lane == 0u) {
            part[s][sg] = ss;
            smax[s][sg] = lm;
        }
    }
    const bool sg_bad = simd_any(lane_bad);
    if (lane == 0u) bad_sg[sg] = sg_bad ? 1u : 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    bool row_bad = false;
    #pragma unroll
    for (uint g = 0u; g < 8u; ++g) if (bad_sg[g] != 0u) row_bad = true;
    float rinv[4], rmax_all = 0.0f;
    #pragma unroll
    for (uint s = 0u; s < 4u; ++s) {
        float total = 0.0f, rmax_s = 0.0f;
        #pragma unroll
        for (uint g = 0u; g < 8u; ++g) {
            total += part[s][g];
            rmax_s = max(rmax_s, smax[s][g]);
        }
        rinv[s] = rsqrt(total / 2048.0f + a.eps);
        if (!isfinite(rinv[s])) row_bad = true;
        rmax_all = max(rmax_all, rmax_s * rinv[s]);
    }
    if (!isfinite(rmax_all)) row_bad = true;
    device int8_t* hq_r = HQ + ulong(r) * 8192ul;
    if (sg == 0u && lane == 0u) {
        *(device float4*)(RINV + ulong(r) * 4u) = float4(rinv[0], rinv[1], rinv[2], rinv[3]);
        XS[r] = row_bad ? NAN : (rmax_all / 127.0f) * (1.0f / 128.0f);
    }
    if (row_bad) {
        #pragma unroll
        for (uint s = 0u; s < 4u; ++s) {
            *(device char4*)(hq_r + s * 2048u + k0) = char4(1);
            *(device char4*)(hq_r + s * 2048u + k1) = char4(1);
        }
        return;
    }
    const float inv_base = rmax_all > 0.0f ? (127.0f / rmax_all) : 0.0f;
    #pragma unroll
    for (uint s = 0u; s < 4u; ++s) {
        const float inv = inv_base * rinv[s];
        *(device char4*)(hq_r + s * 2048u + k0) = q4n_quant4(v0[s], inv);
        *(device char4*)(hq_r + s * 2048u + k1) = q4n_quant4(v1[s], inv);
    }
}

// Pre-scale W * (DOWN/INJECT) with H128 + per-output int8 quant into WQ_WS = [WS[272] (6144B) | WQ[272, 8192]].
[[kernel, max_total_threads_per_threadgroup(256)]] void q4n_wscale_i8(
    const device float* W [[buffer(0)]],
    const device bfloat* DOWN [[buffer(1)]],
    const device bfloat* INJECT [[buffer(2)]],
    device uchar* WQ_WS [[buffer(3)]],
    constant Q4HcI8Args& a [[buffer(4)]],
    uint n [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float smax[8];
    threadgroup uint bad_sg[8];
    const uint outs = a.low + a.inject;
    const uint k0 = sg * 128u + lane * 4u, k1 = k0 + 1024u;
    device float* ws_out = reinterpret_cast<device float*>(WQ_WS);
    device int8_t* wq_n = reinterpret_cast<device int8_t*>(WQ_WS + 6144ul) + ulong(n) * 8192ul;
    if (n >= outs) {
        #pragma unroll
        for (uint s = 0u; s < 4u; ++s) {
            *(device char4*)(wq_n + s * 2048u + k0) = char4(0);
            *(device char4*)(wq_n + s * 2048u + k1) = char4(0);
        }
        if (sg == 0u && lane == 0u) ws_out[n] = 0.0f;
        return;
    }
    const uint wide = a.streams * 2048u;
    const device bfloat* row_src = n < a.low ? DOWN + ulong(n) * wide : INJECT + ulong(n - a.low) * wide;
    float v0[4][4], v1[4][4];
    float lm = 0.0f;
    bool lane_bad = false;
    #pragma unroll
    for (uint s = 0u; s < 4u; ++s) {
        const device bfloat* src = row_src + s * 2048u;
        const float4 d0 = (a.round_mid & 2u) != 0u ? float4(*(const device half4*)(src + k0)) : float4(*(const device bfloat4*)(src + k0));
        const float4 d1 = (a.round_mid & 2u) != 0u ? float4(*(const device half4*)(src + k1)) : float4(*(const device bfloat4*)(src + k1));
        const float4 p0 = (*(const device float4*)(W + s * 2048u + k0)) * d0;
        const float4 p1 = (*(const device float4*)(W + s * 2048u + k1)) * d1;
        v0[s][0] = p0.x; v0[s][1] = p0.y; v0[s][2] = p0.z; v0[s][3] = p0.w;
        v1[s][0] = p1.x; v1[s][1] = p1.y; v1[s][2] = p1.z; v1[s][3] = p1.w;
        q4n_had128(v0[s], lane);
        q4n_had128(v1[s], lane);
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            if (!isfinite(v0[s][j]) || !isfinite(v1[s][j])) lane_bad = true;
            lm = max(lm, max(abs(v0[s][j]), abs(v1[s][j])));
        }
    }
    lm = simd_max(lm);
    const bool sg_bad = simd_any(lane_bad);
    if (lane == 0u) {
        smax[sg] = lm;
        bad_sg[sg] = sg_bad ? 1u : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float rmax = 0.0f;
    bool row_bad = false;
    #pragma unroll
    for (uint g = 0u; g < 8u; ++g) {
        rmax = max(rmax, smax[g]);
        if (bad_sg[g] != 0u) row_bad = true;
    }
    if (!isfinite(rmax)) row_bad = true;
    if (row_bad) {
        #pragma unroll
        for (uint s = 0u; s < 4u; ++s) {
            *(device char4*)(wq_n + s * 2048u + k0) = char4(1);
            *(device char4*)(wq_n + s * 2048u + k1) = char4(1);
        }
        if (sg == 0u && lane == 0u) ws_out[n] = NAN;
        return;
    }
    const float inv = rmax > 0.0f ? (127.0f / rmax) : 0.0f;
    #pragma unroll
    for (uint s = 0u; s < 4u; ++s) {
        *(device char4*)(wq_n + s * 2048u + k0) = q4n_quant4(v0[s], inv);
        *(device char4*)(wq_n + s * 2048u + k1) = q4n_quant4(v1[s], inv);
    }
    if (sg == 0u && lane == 0u) ws_out[n] = rmax / 127.0f;
}

// Single-pass 1x8192 INT8 NAX MODE0(64, 256, dynamic_length, 8 sg) HC32 down for all 256 ACT cols (1x HQ read).
[[kernel, max_total_threads_per_threadgroup(256)]] void q4n_hdown_i8(
    const device int8_t* HQ [[buffer(0)]],
    const device float* XS [[buffer(1)]],
    device bfloat* ACT [[buffer(2)]],
    constant Q4HcI8Args& a [[buffer(3)]],
    const device uchar* WQ_WS [[buffer(4)]],
    uint tg_x [[threadgroup_position_in_grid]]
) {
    using namespace mpp::tensor_ops;
    const uint r0 = tg_x * 64u;
    if (r0 >= a.rows) return;
    const int cnt = int(min(64u, a.rows - r0));
    const device float* ws = reinterpret_cast<const device float*>(WQ_WS);
    const device int8_t* wq = reinterpret_cast<const device int8_t*>(WQ_WS + 6144ul);
    constexpr auto dm = matmul2d_descriptor(
        64, 256, dynamic_length_v<int>, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<dm, execution_simdgroups<8>> op;
    tensor<device int8_t, dextents<int, 2>, tensor_inline> tH(
        const_cast<device int8_t*>(HQ) + ulong(r0) * 8192ul, dextents<int, 2>(8192, cnt));
    tensor<device int8_t, dextents<int, 2>, tensor_inline> tW(
        const_cast<device int8_t*>(wq), dextents<int, 2>(8192, 256));
    auto acc = op.template get_destination_cooperative_tensor<decltype(tH), decltype(tW), int>();
    op.run(tH, tW, acc);
    const float scale = 1.0f / float(a.streams);
    const uint ng = acc.get_capacity() / 4u;
    #pragma clang loop unroll(full)
    for (uint g = 0u; g < ng; ++g) {
        if (!acc.is_valid_element(4u * g)) continue;
        const auto at = acc.get_multidimensional_index(4u * g);
        const uint lc = uint(at[0]), lr = uint(at[1]);
        if (lr >= uint(cnt)) continue;
        const float xsc = XS[r0 + lr] * scale;
        const float4 w4 = (*(const device float4*)(ws + lc)) * xsc;
        const float4 v = float4(float(acc[4u * g + 0u]), float(acc[4u * g + 1u]),
                                float(acc[4u * g + 2u]), float(acc[4u * g + 3u])) * w4;
        *(device bfloat4*)(ACT + ulong(r0 + lr) * a.low + lc) =
            bfloat4(bfloat(q4n_silu(v.x)), bfloat(q4n_silu(v.y)), bfloat(q4n_silu(v.z)), bfloat(q4n_silu(v.w)));
    }
}

// Single-call 1x8192 INT8 NAX MODE0(64, 16, dynamic_length, 4 sg) HC32 down for INJ cols 256..259.
[[kernel, max_total_threads_per_threadgroup(128)]] void q4n_hdown_i8_inj(
    const device int8_t* HQ [[buffer(0)]],
    const device float* XS [[buffer(1)]],
    device bfloat* INJ [[buffer(2)]],
    constant Q4HcI8Args& a [[buffer(3)]],
    const device uchar* WQ_WS [[buffer(4)]],
    uint tg_x [[threadgroup_position_in_grid]]
) {
    using namespace mpp::tensor_ops;
    const uint r0 = tg_x * 64u;
    if (r0 >= a.rows) return;
    const int cnt = int(min(64u, a.rows - r0));
    const device float* ws = reinterpret_cast<const device float*>(WQ_WS) + a.low;
    const device int8_t* wq = reinterpret_cast<const device int8_t*>(WQ_WS + 6144ul);
    constexpr auto dm = matmul2d_descriptor(
        64, 16, dynamic_length_v<int>, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<dm, execution_simdgroups<4>> op;
    tensor<device int8_t, dextents<int, 2>, tensor_inline> tH(
        const_cast<device int8_t*>(HQ) + ulong(r0) * 8192ul, dextents<int, 2>(8192, cnt));
    tensor<device int8_t, dextents<int, 2>, tensor_inline> tW(
        const_cast<device int8_t*>(wq) + ulong(a.low) * 8192ul, dextents<int, 2>(8192, 16));
    auto acc = op.template get_destination_cooperative_tensor<decltype(tH), decltype(tW), int>();
    op.run(tH, tW, acc);
    const float scale = 1.0f / float(a.streams);
    const uint cap = acc.get_capacity();
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < cap; ++i) {
        if (!acc.is_valid_element(i)) continue;
        const auto at = acc.get_multidimensional_index(i);
        const uint lc = uint(at[0]), lr = uint(at[1]);
        if (lc < a.inject && lr < uint(cnt)) {
            INJ[ulong(r0 + lr) * a.inject + lc] =
                bfloat(2.0f * q4n_sigmoid(float(acc[i]) * ws[lc] * XS[r0 + lr] * scale));
        }
    }
}

// H128-INT8 quantize UP[8192, 256] bfloat -> UQ_US = [UQ[8192, 256] | US[8192]] (0 barriers, cached across chunks).
[[kernel, max_total_threads_per_threadgroup(128)]] void q4n_upscale_i8(
    const device bfloat* UP [[buffer(0)]],
    device uchar* UQ_US [[buffer(1)]],
    constant Q4HcI8Args& a [[buffer(2)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint r = tg * 4u + sg;
    if (r >= a.streams * a.hidden) return;
    const ulong base = ulong(r) * 256ul;
    const float4 h0 = (a.round_mid & 2u) != 0u ? float4(*(const device half4*)(UP + base + lane * 4u)) : float4(*(const device bfloat4*)(UP + base + lane * 4u));
    const float4 h1 = (a.round_mid & 2u) != 0u ? float4(*(const device half4*)(UP + base + 128u + lane * 4u)) : float4(*(const device bfloat4*)(UP + base + 128u + lane * 4u));
    float v0[4] = {h0[0], h0[1], h0[2], h0[3]};
    float v1[4] = {h1[0], h1[1], h1[2], h1[3]};
    q4n_had128(v0, lane);
    q4n_had128(v1, lane);
    float lm = 0.0f;
    bool lane_bad = false;
    #pragma unroll
    for (uint j = 0u; j < 4u; ++j) {
        if (!isfinite(v0[j]) || !isfinite(v1[j])) lane_bad = true;
        lm = max(lm, max(abs(v0[j]), abs(v1[j])));
    }
    const float rmax = simd_max(lm);
    const bool row_bad = simd_any(lane_bad) || !isfinite(rmax);
    device int8_t* uq = reinterpret_cast<device int8_t*>(UQ_US) + base;
    device float* us = reinterpret_cast<device float*>(UQ_US + 2097152ul);
    if (row_bad) {
        *(device char4*)(uq + lane * 4u) = char4(1);
        *(device char4*)(uq + 128u + lane * 4u) = char4(1);
        if (lane == 0u) us[r] = NAN;
        return;
    }
    const float inv = rmax > 0.0f ? (127.0f / rmax) : 0.0f;
    *(device char4*)(uq + lane * 4u) = q4n_quant4(v0, inv);
    *(device char4*)(uq + 128u + lane * 4u) = q4n_quant4(v1, inv);
    if (lane == 0u) us[r] = rmax / 127.0f;
}

// H128-INT8 quantize ACT[rows, 256] bfloat -> AQ[rows, 256] int8 + AS[rows] (0 barriers).
[[kernel, max_total_threads_per_threadgroup(128)]] void q4n_act_q8(
    const device bfloat* ACT [[buffer(0)]],
    device int8_t* AQ [[buffer(1)]],
    device float* AS [[buffer(2)]],
    constant Q4HcI8Args& a [[buffer(3)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint r = tg * 4u + sg;
    if (r >= a.rows) return;
    const ulong base = ulong(r) * 256ul;
    const bfloat4 h0 = *(const device bfloat4*)(ACT + base + lane * 4u);
    const bfloat4 h1 = *(const device bfloat4*)(ACT + base + 128u + lane * 4u);
    float v0[4] = {float(h0[0]), float(h0[1]), float(h0[2]), float(h0[3])};
    float v1[4] = {float(h1[0]), float(h1[1]), float(h1[2]), float(h1[3])};
    q4n_had128(v0, lane);
    q4n_had128(v1, lane);
    float lm = 0.0f;
    bool lane_bad = false;
    #pragma unroll
    for (uint j = 0u; j < 4u; ++j) {
        if (!isfinite(v0[j]) || !isfinite(v1[j])) lane_bad = true;
        lm = max(lm, max(abs(v0[j]), abs(v1[j])));
    }
    const float rmax = simd_max(lm);
    const bool row_bad = simd_any(lane_bad) || !isfinite(rmax);
    device int8_t* aq = AQ + base;
    if (row_bad) {
        *(device char4*)(aq + lane * 4u) = char4(1);
        *(device char4*)(aq + 128u + lane * 4u) = char4(1);
        if (lane == 0u) AS[r] = NAN;
        return;
    }
    const float inv = rmax > 0.0f ? (127.0f / rmax) : 0.0f;
    *(device char4*)(aq + lane * 4u) = q4n_quant4(v0, inv);
    *(device char4*)(aq + 128u + lane * 4u) = q4n_quant4(v1, inv);
    if (lane == 0u) AS[r] = (rmax / 127.0f) * (1.0f / 128.0f);
}

// Group (64 rows, 64 dims), 4 sgs: INT8 MODE0 matmul2d(64, 64, dynamic_length) HC32 mix with cached UQ_US.
[[kernel, max_total_threads_per_threadgroup(128)]] void q4n_hmix_i8(
    const device int8_t* AQ [[buffer(0)]],
    const device float* AS [[buffer(1)]],
    const device bfloat* H [[buffer(2)]],
    device bfloat* MIXED [[buffer(3)]],
    constant Q4HcI8Args& a [[buffer(4)]],
    const device float* W [[buffer(5)]],
    const device float* RINV [[buffer(6)]],
    const device uchar* UQ_US [[buffer(7)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float rinv_s[64][4];
    threadgroup float nw_s[4][64];
    threadgroup float us_s[4][64];
    threadgroup float as_s[64];
    const uint wide = a.streams * a.hidden, d0 = tg.x * 64u, r0 = tg.y * 64u;
    if (r0 >= a.rows) return;
    const int cnt = int(min(64u, a.rows - r0));
    const device int8_t* uq = reinterpret_cast<const device int8_t*>(UQ_US);
    const device float* us = reinterpret_cast<const device float*>(UQ_US + 2097152ul);
    for (uint i = tid; i < 256u; i += 128u) {
        const uint lr = i >> 2u, ls = i & 3u;
        rinv_s[lr][ls] = (r0 + lr < a.rows) ? RINV[ulong(r0 + lr) * 4u + ls] : 0.0f;
        const uint ws = i >> 6u, wd = i & 63u;
        nw_s[ws][wd] = (d0 + wd < a.hidden) ? W[ws * a.hidden + d0 + wd] : 0.0f;
        us_s[ws][wd] = (d0 + wd < a.hidden) ? us[ws * a.hidden + d0 + wd] : 0.0f;
    }
    if (tid < 64u) as_s[tid] = (r0 + tid < a.rows) ? AS[r0 + tid] : 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    using namespace mpp::tensor_ops;
    tensor<device int8_t, dextents<int, 2>, tensor_inline> tA(
        const_cast<device int8_t*>(AQ) + ulong(r0) * 256ul, dextents<int, 2>(256, cnt));
    tensor<device int8_t, dextents<int, 2>, tensor_inline> tU0(
        const_cast<device int8_t*>(uq) + ulong(d0) * 256ul, dextents<int, 2>(256, 64));
    constexpr auto dm = matmul2d_descriptor(
        64, 64, dynamic_length_v<int>, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<dm, execution_simdgroups<4>> op;
    auto acc = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tU0), int>();
    float tot[32];
    uchar lr_g[8], ld_g[8];
    const uint ng = acc.get_capacity() / 4u;
    #pragma clang loop unroll(full)
    for (uint g = 0u; g < ng; ++g) {
        if (acc.is_valid_element(4u * g)) {
            const auto at = acc.get_multidimensional_index(4u * g);
            ld_g[g] = uchar(at[0]);
            lr_g[g] = uchar(at[1]);
        } else {
            lr_g[g] = 255u;
        }
        tot[4u * g + 0u] = 0.0f;
        tot[4u * g + 1u] = 0.0f;
        tot[4u * g + 2u] = 0.0f;
        tot[4u * g + 3u] = 0.0f;
    }
    for (uint s = 0u; s < 4u; ++s) {
        tensor<device int8_t, dextents<int, 2>, tensor_inline> tUs(
            const_cast<device int8_t*>(uq) + ulong(s * a.hidden + d0) * 256ul, dextents<int, 2>(256, 64));
        op.run(tA, tUs, acc);
        #pragma clang loop unroll(full)
        for (uint g = 0u; g < ng; ++g) {
            const uint lr = lr_g[g];
            if (lr < uint(cnt)) {
                const uint ld = ld_g[g], gr = r0 + lr, gd = d0 + ld;
                if (gd + 3u < a.hidden) {
                    const float rr = rinv_s[lr][s];
                    const float4 nw = *(const threadgroup float4*)(&nw_s[s][ld]);
                    const float4 us4 = (*(const threadgroup float4*)(&us_s[s][ld])) * as_s[lr];
                    const float4 h4 = float4(*(const device bfloat4*)(H + ulong(gr) * wide + s * a.hidden + gd));
                    const float4 n4 = (h4 * rr) * nw;
                    const float4 sg4 = q4n_sig4(float4(float(acc[4u * g + 0u]), float(acc[4u * g + 1u]),
                                                       float(acc[4u * g + 2u]), float(acc[4u * g + 3u])) * us4);
                    tot[4u * g + 0u] = fma(sg4.x, n4.x, tot[4u * g + 0u]);
                    tot[4u * g + 1u] = fma(sg4.y, n4.y, tot[4u * g + 1u]);
                    tot[4u * g + 2u] = fma(sg4.z, n4.z, tot[4u * g + 2u]);
                    tot[4u * g + 3u] = fma(sg4.w, n4.w, tot[4u * g + 3u]);
                }
            }
        }
    }
    const float scale = 1.0f / float(a.streams);
    #pragma clang loop unroll(full)
    for (uint g = 0u; g < ng; ++g) {
        const uint lr = lr_g[g];
        if (lr >= uint(cnt)) continue;
        const uint gr = r0 + lr, gd = d0 + uint(ld_g[g]);
        if (gd + 3u < a.hidden) {
            const ulong out_at = ulong(gr) * a.hidden + gd;
            const float4 m = float4(tot[4u * g + 0u], tot[4u * g + 1u], tot[4u * g + 2u], tot[4u * g + 3u]) * scale;
            *(device bfloat4*)(MIXED + out_at) = bfloat4(m);
        }
    }
}

#endif
