// Opt-in Metal 4 NAX INT8 EXL3 dense/MoE prefill (mul1 4/6/8 bpw; independent native Metal 4 implementation).
#include <metal_stdlib>
#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif
using namespace metal;

constant constexpr float Q4I_WSCALE = 0.023733046f;
constant constexpr float Q4I_HSCALE = 0.08838834764831845f;

struct Q4IDenseArgs {
    uint k, n, rows, halves;
    uint su_signs, sv_signs, has_bias, out_f32;
    ulong tile_k_stride, tile_n_stride;
};

struct Q4IMoeI8Args {
    uint rows, hidden, num_experts, top_k, moe_inter, pad0;
};

struct Q4IMoeExpert {
    const device uchar* trellis;
    const device ushort* su;
    const device ushort* sv;
    const device half* bias;
    ulong tile_k_stride;
    ulong tile_n_stride;
    uint halves;
    uint codebook;
    uint su_signs;
    uint sv_signs;
    uint has_bias;
    uint reserved;
};

struct Q4IMoeBucket {
    uint expert;
    uint offset;
    uint count;
    uint pad;
};

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)

inline short2 q4i_frag_home(ushort l) {
    return short2(short((l & 8) + ((l & 1) << 2)), short(((l & 16) >> 2) | ((l >> 1) & 3)));
}

// Contiguous 4-element Walsh-Hadamard H_128 (lane l holds [4l..4l+3], identical to tf_exl3_hadamard).
inline void q4i_had128(thread float (&v)[4], uint lane) {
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

inline half4 q4i_scale4(const device ushort* p, uint n0, uint signs) {
    if (!signs) return *(const device half4*)(p + n0);
    const uint bits = (p[n0 >> 4] >> (n0 & 15u)) & 15u;
    return half4((bits & 1u) ? -1.0h : 1.0h, (bits & 2u) ? -1.0h : 1.0h,
                 (bits & 4u) ? -1.0h : 1.0h, (bits & 8u) ? -1.0h : 1.0h);
}

inline char4 q4i_quant4(thread const float (&r)[4], float inv) {
    return char4(int8_t(clamp(rint(r[0] * inv), -127.0f, 127.0f)),
                 int8_t(clamp(rint(r[1] * inv), -127.0f, 127.0f)),
                 int8_t(clamp(rint(r[2] * inv), -127.0f, 127.0f)),
                 int8_t(clamp(rint(r[3] * inv), -127.0f, 127.0f)));
}

// Linear map from EXL3 mul1 sum h in [0..1020] to signed int8 [-127..127] with global scale Q4I_WSCALE.
inline int8_t q4i_mul1(ushort state) {
    const uint x = uint(state) * 0x83DCD12Du;
    const uint t = (x & 0x00FF00FFu) + ((x >> 8) & 0x00FF00FFu);
    const ushort2 p = as_type<ushort2>(t);
    const int h = int(p.x) + int(p.y);
    return int8_t(clamp((h * 73 - 37122) >> 8, -127, 127));
}

template <uint B>
constexpr uint q4i_nw() {
    return (47u + 13u * B + 31u) / 32u;
}

template <uint B>
struct Q4ILane {
    uint at[q4i_nw<B>()];
    uint rem;
};

template <uint B>
inline Q4ILane<B> q4i_lane(ushort lane) {
    const short2 home = q4i_frag_home(lane);
    const uint ring = 256u * B, nw = 8u * B;
    const uint p0 = 32u * uint(home.y) + 16u * (uint(lane) & 1u) + 2u * ((uint(lane) >> 3) & 1u);
    const uint start = ((p0 + 1u) * B + ring - 16u) % ring;
    Q4ILane<B> l;
    for (uint i = 0u; i < q4i_nw<B>(); ++i) l.at[i] = (start / 32u + i) % nw;
    l.rem = start % 32u;
    return l;
}

template <uint B>
inline void q4i_decode_frag(const device uint* p, thread const Q4ILane<B>& l, thread int8_t (&b)[8]) {
    constexpr uint NW = q4i_nw<B>();
    uint w[NW], a[NW - 1];
    #pragma unroll
    for (uint i = 0u; i < NW; ++i) w[i] = p[l.at[i]];
    #pragma unroll
    for (uint i = 0u; i + 1u < NW; ++i) a[i] = (w[i] << l.rem) | ((w[i + 1u] >> 1u) >> (31u - l.rem));
    #pragma unroll
    for (uint e = 0u; e < 8u; ++e) {
        const uint s = ((e & 1u) + 8u * ((e >> 1u) & 1u) + 4u * (e >> 2u)) * B, j = s / 32u, sh = s % 32u;
        const uint hi = a[j], lo = j + 1u < NW - 1u ? a[j + 1u] : 0u;
        const uint state = sh <= 16u ? (hi >> (16u - sh)) : ((hi << (sh - 16u)) | (lo >> (48u - sh)));
        b[e] = q4i_mul1(ushort(state));
    }
}

inline void q4i_decode_frag4(const device uint* p, thread const Q4ILane<4u>& l, thread int8_t (&b)[8]) {
    const uint w0 = p[l.at[0]], w1 = p[l.at[1]], w2 = p[l.at[2]];
    const uint r = l.rem, r31 = 31u - r;
    const uint a0 = (w0 << r) | ((w1 >> 1u) >> r31);
    const uint a1 = (w1 << r) | ((w2 >> 1u) >> r31);
    const uint top4 = (w2 << r) >> 28u;
    const ushort2 u0 = as_type<ushort2>(a0), u1 = as_type<ushort2>(a1);
    b[0] = q4i_mul1(u0.y);
    b[1] = q4i_mul1(ushort(a0 >> 12u));
    b[2] = q4i_mul1(u1.y);
    b[3] = q4i_mul1(ushort(a1 >> 12u));
    b[4] = q4i_mul1(u0.x);
    b[5] = q4i_mul1(ushort((a0 << 4u) | (a1 >> 28u)));
    b[6] = q4i_mul1(u1.x);
    b[7] = q4i_mul1(ushort((a1 << 4u) | top4));
}

template <uint B>
inline void q4i_decode_tiles(
    const device uchar* trellis, ulong ks, ulong ns, device int8_t* W8, uint K, uint2 tg, uint sg, uint lane
) {
    const uint chunks = K / 64u, c0 = 4u * tg.y;
    const Q4ILane<B> win = q4i_lane<B>(ushort(lane));
    const short2 home = q4i_frag_home(ushort(lane));
    const uint n_tile0 = 4u * tg.x + 2u * (sg % 2u);
    const uint k_base0 = (4u * c0 + sg / 2u) * 16u + uint(home.x);
    const device uchar* t0 = trellis + ulong(4u * c0 + sg / 2u) * ks + ulong(n_tile0) * ns;
    device int8_t* o0 = W8 + ulong(n_tile0 * 16u + uint(home.y)) * K + k_base0;
    device int8_t* o1 = o0 + 16ul * K;
    for (uint c = c0; c < min(c0 + 4u, chunks); ++c) {
        int8_t b0[8], b1[8];
        if constexpr (B == 4u) {
            q4i_decode_frag4(reinterpret_cast<const device uint*>(t0), win, b0);
            q4i_decode_frag4(reinterpret_cast<const device uint*>(t0 + ns), win, b1);
        } else {
            q4i_decode_frag<B>(reinterpret_cast<const device uint*>(t0), win, b0);
            q4i_decode_frag<B>(reinterpret_cast<const device uint*>(t0 + ns), win, b1);
        }
        *(device char4*)(o0) = char4(b0[0], b0[1], b0[2], b0[3]);
        *(device char4*)(o0 + 8ul * K) = char4(b0[4], b0[5], b0[6], b0[7]);
        *(device char4*)(o1) = char4(b1[0], b1[1], b1[2], b1[3]);
        *(device char4*)(o1 + 8ul * K) = char4(b1[4], b1[5], b1[6], b1[7]);
        t0 += 4ul * ks;
        o0 += 64u;
        o1 += 64u;
    }
}

// Decode 64 columns x 4 K-chunks of K-major EXL3 mul1 trellis into transient row-major int8 W8[N, K].
[[kernel, max_total_threads_per_threadgroup(256)]] void q4i_decode_w8(
    const device uchar* TRELLIS [[buffer(0)]],
    device int8_t* W8 [[buffer(1)]],
    constant Q4IDenseArgs& a [[buffer(2)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (tg.x * 64u >= a.n) return;
    if (a.halves == 8u) q4i_decode_tiles<4u>(TRELLIS, a.tile_k_stride, a.tile_n_stride, W8, a.k, tg, sg, lane);
    else if (a.halves == 12u) q4i_decode_tiles<6u>(TRELLIS, a.tile_k_stride, a.tile_n_stride, W8, a.k, tg, sg, lane);
    else q4i_decode_tiles<8u>(TRELLIS, a.tile_k_stride, a.tile_n_stride, W8, a.k, tg, sg, lane);
}

template <uint NB>
inline void q4i_rot_quant_nb(
    const device bfloat* X, const device ushort* SU, device int8_t* XQ, device float* XS,
    constant Q4IDenseArgs& a, uint sg, uint lane, uint row, threadgroup float* sm, threadgroup uint* bad_sg
) {
    if (row >= a.rows) return;
    const ulong src = ulong(row) * a.k;
    float reg[NB][4];
    float m = 0.0f;
    bool lane_bad = false;
    #pragma unroll
    for (uint b = 0u; b < NB; ++b) {
        const uint k0 = (b * 8u + sg) * 128u + lane * 4u;
        const float4 xv = float4(*(const device bfloat4*)(X + src + k0));
        const float4 p4 = xv * float4(q4i_scale4(SU, k0, a.su_signs));
        float v[4] = {p4.x, p4.y, p4.z, p4.w};
        q4i_had128(v, lane);
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            if (!isfinite(v[i])) lane_bad = true;
            reg[b][i] = v[i];
            m = max(m, abs(v[i]));
        }
    }
    m = simd_max(m);
    const bool sg_bad = simd_any(lane_bad);
    if (lane == 0u) { sm[sg] = m; bad_sg[sg] = sg_bad ? 1u : 0u; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float row_max = 0.0f;
    bool row_bad = false;
    #pragma unroll
    for (uint s = 0u; s < 8u; ++s) {
        row_max = max(row_max, sm[s]);
        if (bad_sg[s] != 0u) row_bad = true;
    }
    if (!isfinite(row_max)) row_bad = true;
    device int8_t* xq = XQ + ulong(row) * a.k;
    if (row_bad) {
        #pragma unroll
        for (uint b = 0u; b < NB; ++b) *(device char4*)(xq + (b * 8u + sg) * 128u + lane * 4u) = char4(1);
        if (sg == 0u && lane == 0u) XS[row] = NAN;
        return;
    }
    const float inv = row_max > 0.0f ? (127.0f / row_max) : 0.0f;
    #pragma unroll
    for (uint b = 0u; b < NB; ++b) {
        const uint k0 = (b * 8u + sg) * 128u + lane * 4u;
        *(device char4*)(xq + k0) = q4i_quant4(reg[b], inv);
    }
    if (sg == 0u && lane == 0u) XS[row] = (row_max / 127.0f) * (Q4I_HSCALE * Q4I_WSCALE);
}

// Single-read dense EXL3 H128 rotation + per-row INT8 quantization (K in {1024, 2048, 3072, 4096}).
[[kernel, max_total_threads_per_threadgroup(256)]] void q4i_rot_quant(
    const device bfloat* X [[buffer(0)]],
    const device ushort* SU [[buffer(1)]],
    device int8_t* XQ [[buffer(2)]],
    device float* XS [[buffer(3)]],
    constant Q4IDenseArgs& a [[buffer(4)]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tg [[threadgroup_position_in_grid]]
) {
    threadgroup float sm[8];
    threadgroup uint bad_sg[8];
    const uint nb = a.k / 1024u;
    if (nb == 2u) q4i_rot_quant_nb<2u>(X, SU, XQ, XS, a, sg, lane, tg, sm, bad_sg);
    else if (nb == 4u) q4i_rot_quant_nb<4u>(X, SU, XQ, XS, a, sg, lane, tg, sm, bad_sg);
    else if (nb == 1u) q4i_rot_quant_nb<1u>(X, SU, XQ, XS, a, sg, lane, tg, sm, bad_sg);
    else q4i_rot_quant_nb<3u>(X, SU, XQ, XS, a, sg, lane, tg, sm, bad_sg);
}

// Metal 4 NAX INT8 matmul2d(64, 128, dynamic_length, 4 sg) with tile swizzle and 2-pass fused H128 rot_out.
[[kernel, max_total_threads_per_threadgroup(128)]] void q4i_mm64(
    const device int8_t* XQ [[buffer(0)]],
    const device float* XS [[buffer(1)]],
    const device int8_t* W8 [[buffer(2)]],
    const device ushort* SV [[buffer(3)]],
    const device half* BIAS [[buffer(4)]],
    device bfloat* OUT [[buffer(5)]],
    constant Q4IDenseArgs& a [[buffer(6)]],
    uint tg_x [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    using namespace mpp::tensor_ops;
    threadgroup float S[32 * 128];
    const uint tm_n = (a.rows + 63u) / 64u, tn_n = a.n / 128u;
    const uint grp = min(8u, tm_n);
    const uint gi = tg_x / (grp * tn_n), rr = tg_x % (grp * tn_n);
    const uint tm = gi * grp + rr % grp, tn = rr / grp;
    if (tm >= tm_n || tn >= tn_n) return;
    const int r0 = int(tm) * 64, c0 = int(tn) * 128;
    const int cnt = min(64, int(a.rows) - r0);
    tensor<device int8_t, dextents<int, 2>, tensor_inline> tA(
        const_cast<device int8_t*>(XQ) + ulong(r0) * a.k, dextents<int, 2>(int(a.k), cnt));
    tensor<device int8_t, dextents<int, 2>, tensor_inline> tB(
        const_cast<device int8_t*>(W8) + ulong(c0) * a.k, dextents<int, 2>(int(a.k), 128));
    constexpr auto desc = matmul2d_descriptor(
        64, 128, dynamic_length_v<int>, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto acc = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), int>();
    op.run(tA, tB, acc);
    for (uint rb = 0u; rb < 64u; rb += 32u) {
        if (uint(r0) + rb >= a.rows) break;
        #pragma clang loop unroll(full)
        for (uint16_t g = 0; g < acc.get_capacity() / 4; ++g) {
            if (!acc.is_valid_element(4 * g)) continue;
            const auto at = acc.get_multidimensional_index(4 * g);
            const uint lr = uint(at[1]);
            if (lr >= rb && lr < rb + 32u) {
                *(threadgroup float4*)(S + (lr - rb) * 128u + uint(at[0])) =
                    float4(float(acc[4 * g]), float(acc[4 * g + 1]), float(acc[4 * g + 2]), float(acc[4 * g + 3]));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint ri = sg; ri < 32u; ri += 4u) {
            const uint row = uint(r0) + rb + ri;
            if (row >= a.rows) continue;
            const float sc = XS[row];
            const uint col = lane * 4u, n = uint(c0) + col;
            const float4 s4 = (*(const threadgroup float4*)(S + ri * 128u + col)) * sc;
            float v[4] = {s4.x, s4.y, s4.z, s4.w};
            q4i_had128(v, lane);
            const float4 sv = float4(q4i_scale4(SV, n, a.sv_signs));
            float4 o = (float4(v[0], v[1], v[2], v[3]) * Q4I_HSCALE) * sv;
            if (a.has_bias != 0u) o += float4(*(const device half4*)(BIAS + n));
            *(device bfloat4*)(OUT + ulong(row) * a.n + n) = bfloat4(bfloat(o.x), bfloat(o.y), bfloat(o.z), bfloat(o.w));
        }
        if (rb == 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Sorted-bucket MoE input H128 rotation + INT8 quantization for gate and up in one read of BF16 X.
[[kernel, max_total_threads_per_threadgroup(128)]] void q4im_rot_gu_i8(
    const device bfloat* X [[buffer(0)]],
    const device Q4IMoeExpert* DG [[buffer(1)]],
    const device Q4IMoeExpert* DU [[buffer(2)]],
    const device int* PICKS [[buffer(3)]],
    const device uint* BPAIRS [[buffer(4)]],
    device int8_t* XRG [[buffer(5)]],
    device int8_t* XRU [[buffer(6)]],
    device float* XSG [[buffer(7)]],
    device float* XSU [[buffer(8)]],
    constant Q4IMoeI8Args& a [[buffer(9)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float smg[4], smu[4];
    threadgroup uint badg[4], badu[4];
    const uint pairs = a.rows * a.top_k;
    if (tg >= pairs) return;
    const uint pair = BPAIRS[tg], row = pair / a.top_k;
    const int eid = PICKS[pair];
    if (eid < 0 || uint(eid) >= a.num_experts) {
        if (sg == 0u && lane == 0u) { XSG[tg] = 0.0f; XSU[tg] = 0.0f; }
        for (uint k0 = sg * 128u + lane * 4u; k0 < a.hidden; k0 += 512u) {
            *(device char4*)(XRG + ulong(tg) * a.hidden + k0) = char4(0);
            *(device char4*)(XRU + ulong(tg) * a.hidden + k0) = char4(0);
        }
        return;
    }
    const device Q4IMoeExpert& dg = DG[uint(eid)];
    const device Q4IMoeExpert& du = DU[uint(eid)];
    const uint nb = a.hidden / 512u;
    const ulong src = ulong(row) * a.hidden;
    float rg[8][4], ru[8][4];
    float mg = 0.0f, mu = 0.0f;
    bool bg = false, bu = false;
    for (uint b = 0u; b < nb; ++b) {
        const uint k0 = (b * 4u + sg) * 128u + lane * 4u;
        const float4 xv = float4(*(const device bfloat4*)(X + src + k0));
        const float4 gs = xv * float4(q4i_scale4(dg.su, k0, dg.su_signs));
        const float4 us = xv * float4(q4i_scale4(du.su, k0, du.su_signs));
        float vg[4] = {gs.x, gs.y, gs.z, gs.w}, vu[4] = {us.x, us.y, us.z, us.w};
        q4i_had128(vg, lane);
        q4i_had128(vu, lane);
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            if (!isfinite(vg[i])) bg = true;
            if (!isfinite(vu[i])) bu = true;
            rg[b][i] = vg[i]; ru[b][i] = vu[i];
            mg = max(mg, abs(vg[i])); mu = max(mu, abs(vu[i]));
        }
    }
    mg = simd_max(mg); mu = simd_max(mu);
    const bool sbg = simd_any(bg), sbu = simd_any(bu);
    if (lane == 0u) { smg[sg] = mg; smu[sg] = mu; badg[sg] = sbg ? 1u : 0u; badu[sg] = sbu ? 1u : 0u; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float rmg = max(max(smg[0], smg[1]), max(smg[2], smg[3]));
    const float rmu = max(max(smu[0], smu[1]), max(smu[2], smu[3]));
    const bool rbg = (badg[0] | badg[1] | badg[2] | badg[3]) != 0u || !isfinite(rmg);
    const bool rbu = (badu[0] | badu[1] | badu[2] | badu[3]) != 0u || !isfinite(rmu);
    device int8_t* pg = XRG + ulong(tg) * a.hidden;
    device int8_t* pu = XRU + ulong(tg) * a.hidden;
    const float invg = (!rbg && rmg > 0.0f) ? (127.0f / rmg) : 0.0f;
    const float invu = (!rbu && rmu > 0.0f) ? (127.0f / rmu) : 0.0f;
    for (uint b = 0u; b < nb; ++b) {
        const uint k0 = (b * 4u + sg) * 128u + lane * 4u;
        *(device char4*)(pg + k0) = rbg ? char4(1) : q4i_quant4(rg[b], invg);
        *(device char4*)(pu + k0) = rbu ? char4(1) : q4i_quant4(ru[b], invu);
    }
    if (sg == 0u && lane == 0u) {
        XSG[tg] = rbg ? NAN : (rmg / 127.0f) * (Q4I_HSCALE * Q4I_WSCALE);
        XSU[tg] = rbu ? NAN : (rmu / 127.0f) * (Q4I_HSCALE * Q4I_WSCALE);
    }
}

// Decode pair-repacked mul1 trellis (64 N x 128 K) into 8 KiB threadgroup int8_t W[64, 128].
template <uint B>
inline void q4im_load_w64_pair(
    const device Q4IMoeExpert& d, uint n_tile0, uint k0, thread const Q4ILane<B>& win,
    short2 home, uint sg, threadgroup int8_t* W
) {
    const uint n_tile = n_tile0 + sg;
    const uint np = n_tile >> 1u, sub = n_tile & 1u;
    const ulong tile_b = d.tile_k_stride >> 1u;
    const device uchar* tp = d.trellis + ulong(np) * d.tile_n_stride + ulong(k0 / 16u) * d.tile_k_stride + ulong(sub) * tile_b;
    threadgroup int8_t* wp = W + sg * 16u * 128u;
    for (uint kt = 0u; kt < 8u; ++kt) {
        int8_t b[8];
        const device uint* p = reinterpret_cast<const device uint*>(tp + ulong(kt) * d.tile_k_stride);
        if constexpr (B == 4u) q4i_decode_frag4(p, win, b);
        else q4i_decode_frag<B>(p, win, b);
        *(threadgroup char4*)(wp + uint(home.y) * 128u + kt * 16u + uint(home.x)) = char4(b[0], b[1], b[2], b[3]);
        *(threadgroup char4*)(wp + uint(home.y + 8) * 128u + kt * 16u + uint(home.x)) = char4(b[4], b[5], b[6], b[7]);
    }
}

template <uint B, int BM, typename TW>
inline void q4im_mm_bucket_body(
    const device int8_t* XQ, const device float* XS, const device Q4IMoeExpert& d, device float* SUMS,
    uint K, uint N, uint b_off, uint count, uint n_tile0, uint sg, uint lane, threadgroup int8_t* W, thread TW& tW
) {
    using namespace mpp::tensor_ops;
    const short2 home = q4i_frag_home(ushort(lane));
    const Q4ILane<B> win = q4i_lane<B>(ushort(lane));
    tensor<device int8_t, dextents<int, 2>, tensor_inline> tA(
        const_cast<device int8_t*>(XQ) + ulong(b_off) * K, dextents<int, 2>(int(K), int(count)));
    constexpr auto desc = matmul2d_descriptor(
        BM, 64, 128, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto ta0 = tA.slice<128, BM>(0, 0);
    auto acc = op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(ta0)>, metal::remove_addrspace_t<TW>, int>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) acc[i] = 0;
    for (uint k0 = 0u; k0 < K; k0 += 128u) {
        q4im_load_w64_pair<B>(d, n_tile0, k0, win, home, sg, W);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto ta = tA.slice<128, BM>(int(k0), 0);
        op.run(ta, tW, acc);
        if (k0 + 128u < K) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint c0 = n_tile0 * 16u;
    #pragma clang loop unroll(full)
    for (uint16_t g = 0; g < acc.get_capacity() / 4; ++g) {
        if (!acc.is_valid_element(4 * g)) continue;
        const auto at = acc.get_multidimensional_index(4 * g);
        const uint c = c0 + uint(at[0]), r = uint(at[1]);
        if (r < count && c < N) {
            const float sc = XS[b_off + r];
            *(device float4*)(SUMS + ulong(b_off + r) * N + c) =
                float4(float(acc[4 * g]), float(acc[4 * g + 1]), float(acc[4 * g + 2]), float(acc[4 * g + 3])) * sc;
        }
    }
}

template <uint B, typename TW>
inline void q4im_mm_bucket(
    const device int8_t* XQ, const device float* XS, const device Q4IMoeExpert* DESC,
    const device Q4IMoeBucket* BUCKETS, const device uint* BCOUNT, device float* SUMS,
    uint K, uint N, uint tg_x, uint tg_y, uint sg, uint lane, threadgroup int8_t* W, thread TW& tW
) {
    if (tg_y >= BCOUNT[0]) return;
    const Q4IMoeBucket b = BUCKETS[tg_y];
    if (b.count == 0u || tg_x * 64u >= N) return;
    const device Q4IMoeExpert& d = DESC[b.expert];
    if (b.count <= 32u) q4im_mm_bucket_body<B, 32>(XQ, XS, d, SUMS, K, N, b.offset, b.count, tg_x * 4u, sg, lane, W, tW);
    else q4im_mm_bucket_body<B, 64>(XQ, XS, d, SUMS, K, N, b.offset, b.count, tg_x * 4u, sg, lane, W, tW);
}

#define Q4IM_GU_I8_KERNEL(NAME, B) \
[[kernel, max_total_threads_per_threadgroup(128)]] void NAME( \
    const device int8_t* XRG [[buffer(0)]], const device int8_t* XRU [[buffer(1)]], \
    const device float* XSG [[buffer(2)]], const device float* XSU [[buffer(3)]], \
    const device Q4IMoeExpert* DG [[buffer(4)]], const device Q4IMoeExpert* DU [[buffer(5)]], \
    const device Q4IMoeBucket* BUCKETS [[buffer(6)]], const device uint* BCOUNT [[buffer(7)]], \
    device float* SUMS_G [[buffer(8)]], device float* SUMS_U [[buffer(9)]], \
    constant Q4IMoeI8Args& a [[buffer(10)]], uint3 tg [[threadgroup_position_in_grid]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) { \
    threadgroup int8_t W[64 * 128]; \
    tensor<threadgroup int8_t, extents<int, 128, 64>, tensor_inline> tW(W, extents<int, 128, 64>()); \
    if (tg.z == 0u) q4im_mm_bucket<B>(XRG, XSG, DG, BUCKETS, BCOUNT, SUMS_G, a.hidden, a.moe_inter, tg.x, tg.y, sg, lane, W, tW); \
    else q4im_mm_bucket<B>(XRU, XSU, DU, BUCKETS, BCOUNT, SUMS_U, a.hidden, a.moe_inter, tg.x, tg.y, sg, lane, W, tW); \
}

#define Q4IM_DOWN_I8_KERNEL(NAME, B) \
[[kernel, max_total_threads_per_threadgroup(128)]] void NAME( \
    const device int8_t* ACT [[buffer(0)]], const device float* XSD [[buffer(1)]], \
    const device Q4IMoeExpert* DD [[buffer(2)]], const device Q4IMoeBucket* BUCKETS [[buffer(3)]], \
    const device uint* BCOUNT [[buffer(4)]], device float* SUMS_D [[buffer(5)]], \
    constant Q4IMoeI8Args& a [[buffer(6)]], uint2 tg [[threadgroup_position_in_grid]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) { \
    threadgroup int8_t W[64 * 128]; \
    tensor<threadgroup int8_t, extents<int, 128, 64>, tensor_inline> tW(W, extents<int, 128, 64>()); \
    q4im_mm_bucket<B>(ACT, XSD, DD, BUCKETS, BCOUNT, SUMS_D, a.moe_inter, a.hidden, tg.x, tg.y, sg, lane, W, tW); \
}

Q4IM_GU_I8_KERNEL(q4im_gu_i8_mul1, 4u)
Q4IM_GU_I8_KERNEL(q4im_gu_i8_mul1_8bpw, 8u)
Q4IM_DOWN_I8_KERNEL(q4im_down_i8_mul1, 4u)
Q4IM_DOWN_I8_KERNEL(q4im_down_i8_mul1_8bpw, 8u)

// Single-pass MoE SwiGLU + down H128 rotation + INT8 quantization in sorted bucket order.
[[kernel, max_total_threads_per_threadgroup(128)]] void q4im_swiglu_i8(
    const device float* SUMS_G [[buffer(0)]],
    const device float* SUMS_U [[buffer(1)]],
    const device Q4IMoeExpert* DG [[buffer(2)]],
    const device Q4IMoeExpert* DU [[buffer(3)]],
    const device Q4IMoeExpert* DD [[buffer(4)]],
    const device int* PICKS [[buffer(5)]],
    const device uint* BPAIRS [[buffer(6)]],
    device int8_t* ACT [[buffer(7)]],
    device float* XSD [[buffer(8)]],
    constant Q4IMoeI8Args& a [[buffer(9)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sm[4];
    threadgroup uint bad_sg[4];
    const uint pairs = a.rows * a.top_k;
    if (tg >= pairs) return;
    const int eid = PICKS[BPAIRS[tg]];
    if (eid < 0 || uint(eid) >= a.num_experts) {
        if (sg == 0u && lane == 0u) XSD[tg] = 0.0f;
        for (uint n0 = sg * 128u + lane * 4u; n0 < a.moe_inter; n0 += 512u)
            *(device char4*)(ACT + ulong(tg) * a.moe_inter + n0) = char4(0);
        return;
    }
    const device Q4IMoeExpert& dg = DG[uint(eid)];
    const device Q4IMoeExpert& du = DU[uint(eid)];
    const device Q4IMoeExpert& dd = DD[uint(eid)];
    const uint nb = a.moe_inter / 512u;
    float reg[8][4];
    float m = 0.0f;
    bool lane_bad = false;
    for (uint b = 0u; b < nb; ++b) {
        const uint n0 = (b * 4u + sg) * 128u + lane * 4u;
        const float4 sg4 = *(const device float4*)(SUMS_G + ulong(tg) * a.moe_inter + n0);
        const float4 su4 = *(const device float4*)(SUMS_U + ulong(tg) * a.moe_inter + n0);
        float gv[4] = {sg4.x, sg4.y, sg4.z, sg4.w};
        float uv[4] = {su4.x, su4.y, su4.z, su4.w};
        q4i_had128(gv, lane);
        q4i_had128(uv, lane);
        const float4 svg = float4(q4i_scale4(dg.sv, n0, dg.sv_signs));
        const float4 svu = float4(q4i_scale4(du.sv, n0, du.sv_signs));
        const float4 sud = float4(q4i_scale4(dd.su, n0, dd.su_signs));
        const float4 bg = dg.has_bias ? float4(*(const device half4*)(dg.bias + n0)) : float4(0.0f);
        const float4 bu = du.has_bias ? float4(*(const device half4*)(du.bias + n0)) : float4(0.0f);
        float x[4];
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            const float go = (gv[j] * Q4I_HSCALE) * svg[j] + bg[j];
            const float uo = (uv[j] * Q4I_HSCALE) * svu[j] + bu[j];
            const float ex = metal::precise::exp(-metal::abs(go));
            x[j] = (((go < 0.0f ? go * ex : go) / (1.0f + ex)) * uo) * sud[j];
        }
        q4i_had128(x, lane);
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            if (!isfinite(x[j])) lane_bad = true;
            reg[b][j] = x[j];
            m = max(m, abs(x[j]));
        }
    }
    m = simd_max(m);
    const bool sg_bad = simd_any(lane_bad);
    if (lane == 0u) { sm[sg] = m; bad_sg[sg] = sg_bad ? 1u : 0u; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float rmax = max(max(sm[0], sm[1]), max(sm[2], sm[3]));
    const bool rbad = (bad_sg[0] | bad_sg[1] | bad_sg[2] | bad_sg[3]) != 0u || !isfinite(rmax);
    const float inv = (!rbad && rmax > 0.0f) ? (127.0f / rmax) : 0.0f;
    device int8_t* pd = ACT + ulong(tg) * a.moe_inter;
    for (uint b = 0u; b < nb; ++b) {
        const uint n0 = (b * 4u + sg) * 128u + lane * 4u;
        *(device char4*)(pd + n0) = rbad ? char4(1) : q4i_quant4(reg[b], inv);
    }
    if (sg == 0u && lane == 0u) XSD[tg] = rbad ? NAN : (rmax / 127.0f) * (Q4I_HSCALE * Q4I_WSCALE);
}

#endif
