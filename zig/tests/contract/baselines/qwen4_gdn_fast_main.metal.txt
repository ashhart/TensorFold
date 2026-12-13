// Split-head parallel Metal GDN recurrence (8 TGs/head x 128 threads) + 1-SG RMSNorm/gate epilogue.
#include <metal_stdlib>
using namespace metal;

struct Qwen4GdnFastArgs {
    uint nk;
    uint nv;
    uint rows;
    uint is_sigmoid;
    uint norm_round;
    uint conv_round;
    float eps;
    uint last_only;
    ulong state_stride;
};

inline float q4_gdn_bsig(float x) {
    const float e = metal::exp(-metal::abs(x));
    return float(bfloat((x < 0.0f ? e : 1.0f) / (1.0f + e)));
}

inline float q4_gdn_bsilu(float x) {
    const float e = metal::exp(-metal::abs(x));
    return float(bfloat((x < 0.0f ? x * e : x) / (1.0f + e)));
}

inline float q4_gdn_fsig(float x) {
    const float e = metal::exp(-metal::abs(x));
    return (x < 0.0f ? e : 1.0f) / (1.0f + e);
}

inline float q4_gdn_fsilu(float x) {
    const float e = metal::exp(-metal::abs(x));
    return (x < 0.0f ? x * e : x) / (1.0f + e);
}

inline float q4_gdn_log1p(float x) {
    const float u = 1.0f + x;
    return u == 1.0f ? x : x * (metal::log(u) / (u - 1.0f));
}

inline float q4_gdn_softplus(float x) {
    return x > 20.0f ? x : q4_gdn_log1p(metal::exp(x));
}

// 4 threadgroups per value head (128 TGs for NV=32), 256 threads (8 SGs x 4 state rows = 32 rows/TG).
[[kernel, max_total_threads_per_threadgroup(256)]] void qwen4_gdn_step_split(
    const device bfloat* P [[buffer(0)]],
    const device bfloat* CS [[buffer(1)]],
    const device float* S [[buffer(2)]],
    const device float* CW [[buffer(3)]],
    const device float* ALOG [[buffer(4)]],
    const device float* DT [[buffer(5)]],
    device bfloat* OUT [[buffer(6)]],
    device bfloat* CSO [[buffer(7)]],
    device float* SO [[buffer(8)]],
    constant Qwen4GdnFastArgs& a [[buffer(9)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tid [[thread_index_in_threadgroup]]
) {
    constexpr uint DK = 128u, DV = 128u, TAPS = 4u, RPS = 4u, RPT = 32u;
    const uint hv = tg.x, sub = tg.y;
    if (hv >= a.nv || sub >= 4u || a.rows == 0u || (a.last_only == 0u && a.rows > 16u)) return;
    const uint NK = a.nk, NV = a.nv, R = a.rows;
    const uint ratio = NV / NK;
    const uint hk = hv / ratio;
    const uint C = (2u * NK + NV) * DK;
    const uint PW = C + NV * DV + 2u * NV;
    const uint v0 = sub * RPT;
    const uint row_base = v0 + sg * RPS;
    const bool writes_qk = (sub == 0u) && ((hv % ratio) == 0u);
    const ulong cso_stride = a.state_stride != 0u ? ulong(a.state_stride / 2u) : ulong((TAPS - 1u) * C);
    const ulong so4_stride = a.state_stride != 0u ? ulong(a.state_stride / 16u) : ulong(NV * DV * DK / 4u);

    float state[RPS][4];
    const device float4* S4 = reinterpret_cast<const device float4*>(S);
    #pragma unroll
    for (uint j = 0u; j < RPS; ++j) {
        const float4 v = S4[((ulong(hv) * DV + row_base + j) * DK) / 4u + lane];
        state[j][0] = v.x; state[j][1] = v.y; state[j][2] = v.z; state[j][3] = v.w;
    }

    threadgroup bfloat xq[16][DK];
    threadgroup bfloat xk[16][DK];
    threadgroup bfloat xv[16][RPT];
    threadgroup float inv[16][2];
    threadgroup float gates[16][2];
    device float4* SO4 = reinterpret_cast<device float4*>(SO);

    const uint c_qk = (tid < DK) ? (hk * DK + tid) : (NK * DK + hk * DK + (tid - DK));
    const float4 cw_qk = *(const device float4*)(CW + ulong(c_qk) * TAPS);
    const uint c_v = 2u * NK * DK + hv * DV + v0 + min(tid, RPT - 1u);
    const float4 cw_v = (tid < RPT) ? *(const device float4*)(CW + ulong(c_v) * TAPS) : float4(0.0f);

    for (uint base = 0u; base < R; base += 16u) {
        const uint chunk = min(16u, R - base);
        if (base != 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < chunk) {
            const uint gr = base + tid;
            const float b = float(P[ulong(gr) * PW + C + NV * DV + hv]);
            const float av = float(P[ulong(gr) * PW + C + NV * DV + NV + hv]);
            gates[tid][0] = metal::exp(-metal::exp(ALOG[hv]) * q4_gdn_softplus(av + DT[hv]));
            gates[tid][1] = q4_gdn_bsig(b);
        }

        // Q and K channels (256 per row - exact 1 thread per channel, float4 conv weights loaded once per channel).
        for (uint r = 0u; r < chunk; ++r) {
            const uint gr = base + r;
            const float x0 = (gr + 0u < 3u) ? float(CS[ulong(gr) * C + c_qk]) : float(P[ulong(gr - 3u) * PW + c_qk]);
            const float x1 = (gr + 1u < 3u) ? float(CS[ulong(gr + 1u) * C + c_qk]) : float(P[ulong(gr - 2u) * PW + c_qk]);
            const float x2 = (gr + 2u < 3u) ? float(CS[ulong(gr + 2u) * C + c_qk]) : float(P[ulong(gr - 1u) * PW + c_qk]);
            const float x3 = float(P[ulong(gr) * PW + c_qk]);
            float conv = fma(cw_qk.x, x0, 0.0f);
            conv = fma(cw_qk.y, x1, conv);
            conv = fma(cw_qk.z, x2, conv);
            conv = fma(cw_qk.w, x3, conv);
            const bfloat act = bfloat(q4_gdn_bsilu(a.conv_round != 0u ? float(bfloat(conv)) : conv));
            if (tid < DK) xq[r][tid] = act;
            else xk[r][tid - DK] = act;
            if (writes_qk && (a.last_only == 0u || gr + 1u == R)) {
                const ulong dst_c = (a.last_only != 0u) ? 0ul : ulong(gr) * cso_stride;
                CSO[dst_c + 0u * C + c_qk] = (gr + 1u < 3u) ? CS[ulong(gr + 1u) * C + c_qk] : P[ulong(gr - 2u) * PW + c_qk];
                CSO[dst_c + 1u * C + c_qk] = (gr + 2u < 3u) ? CS[ulong(gr + 2u) * C + c_qk] : P[ulong(gr - 1u) * PW + c_qk];
                CSO[dst_c + 2u * C + c_qk] = P[ulong(gr) * PW + c_qk];
            }
        }

        // V channels owned by this slice (32 per row, 1 thread per channel).
        if (tid < RPT) {
            for (uint r = 0u; r < chunk; ++r) {
                const uint gr = base + r;
                const float x0 = (gr + 0u < 3u) ? float(CS[ulong(gr) * C + c_v]) : float(P[ulong(gr - 3u) * PW + c_v]);
                const float x1 = (gr + 1u < 3u) ? float(CS[ulong(gr + 1u) * C + c_v]) : float(P[ulong(gr - 2u) * PW + c_v]);
                const float x2 = (gr + 2u < 3u) ? float(CS[ulong(gr + 2u) * C + c_v]) : float(P[ulong(gr - 1u) * PW + c_v]);
                const float x3 = float(P[ulong(gr) * PW + c_v]);
                float conv = fma(cw_v.x, x0, 0.0f);
                conv = fma(cw_v.y, x1, conv);
                conv = fma(cw_v.z, x2, conv);
                conv = fma(cw_v.w, x3, conv);
                xv[r][tid] = bfloat(q4_gdn_bsilu(a.conv_round != 0u ? float(bfloat(conv)) : conv));
                if (a.last_only == 0u || gr + 1u == R) {
                    const ulong dst_c = (a.last_only != 0u) ? 0ul : ulong(gr) * cso_stride;
                    CSO[dst_c + 0u * C + c_v] = (gr + 1u < 3u) ? CS[ulong(gr + 1u) * C + c_v] : P[ulong(gr - 2u) * PW + c_v];
                    CSO[dst_c + 1u * C + c_v] = (gr + 2u < 3u) ? CS[ulong(gr + 2u) * C + c_v] : P[ulong(gr - 1u) * PW + c_v];
                    CSO[dst_c + 2u * C + c_v] = P[ulong(gr) * PW + c_v];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint s = sg; s < 2u * chunk; s += 8u) {
            const uint r = s >> 1;
            const bool isq = (s & 1u) == 0u;
            threadgroup bfloat* x = isq ? xq[r] : xk[r];
            float ss = 0.0f;
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) {
                const float v = float(x[lane * 4u + i]);
                ss = fma(v, v, ss);
            }
            ss = simd_sum(ss);
            if (lane == 0u) inv[r][isq ? 0u : 1u] = metal::rsqrt(ss + 1e-6f) * (isq ? metal::rsqrt(float(DK)) : 1.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint r = 0u; r < chunk; ++r) {
            const uint gr = base + r;
            const float g = gates[r][0], beta = gates[r][1], iq = inv[r][0], ik = inv[r][1];
            float kk[4], qq[4], kv[RPS], out[RPS];
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) {
                kk[i] = float(xk[r][lane * 4u + i]) * ik;
                qq[i] = float(xq[r][lane * 4u + i]) * iq;
            }
            #pragma unroll
            for (uint j = 0u; j < RPS; ++j) {
                kv[j] = 0.0f;
                #pragma unroll
                for (uint i = 0u; i < 4u; ++i) {
                    state[j][i] = state[j][i] * g;
                    kv[j] += state[j][i] * kk[i];
                }
            }
            #pragma unroll
            for (uint j = 0u; j < RPS; ++j) kv[j] = simd_sum(kv[j]);
            #pragma unroll
            for (uint j = 0u; j < RPS; ++j) {
                const float delta = (float(xv[r][sg * RPS + j]) - kv[j]) * beta;
                out[j] = 0.0f;
                #pragma unroll
                for (uint i = 0u; i < 4u; ++i) {
                    state[j][i] = state[j][i] + kk[i] * delta;
                    out[j] += state[j][i] * qq[i];
                }
            }
            #pragma unroll
            for (uint j = 0u; j < RPS; ++j) out[j] = simd_sum(out[j]);
            if (lane == 0u) {
                #pragma unroll
                for (uint j = 0u; j < RPS; ++j) {
                    OUT[(ulong(gr) * NV + hv) * DV + row_base + j] = bfloat(out[j]);
                }
            }
            if (a.last_only == 0u || gr + 1u == R) {
                const ulong dst_r = (a.last_only != 0u) ? 0ul : ulong(gr) * so4_stride;
                #pragma unroll
                for (uint j = 0u; j < RPS; ++j) {
                    SO4[dst_r + ((ulong(hv) * DV + row_base + j) * DK) / 4u + lane] =
                        float4(state[j][0], state[j][1], state[j][2], state[j][3]);
                }
            }
        }
    }
}

// 1-simdgroup per (head, row) RMSNorm + output gate epilogue (zero threadgroup barriers).
[[kernel, max_total_threads_per_threadgroup(32)]] void qwen4_gdn_norm_gate(
    const device bfloat* P [[buffer(0)]],
    const device float* NW [[buffer(1)]],
    device bfloat* OUT [[buffer(2)]],
    constant Qwen4GdnFastArgs& a [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    constexpr uint DK = 128u, DV = 128u;
    const uint hv = tg.x, r = tg.y;
    if (hv >= a.nv || r >= a.rows) return;
    const uint C = (2u * a.nk + a.nv) * DK;
    const uint PW = C + a.nv * DV + 2u * a.nv;
    device bfloat* row_out = OUT + (ulong(r) * a.nv + hv) * DV;
    const float4 yv = float4(*(const device bfloat4*)(row_out + lane * 4u));
    const float red = metal::rsqrt(simd_sum(dot(yv, yv)) / float(DV) + a.eps);
    const device bfloat* zp = P + ulong(r) * PW + C + ulong(hv) * DV;
    const float4 nw = *(const device float4*)(NW + lane * 4u);
    const float4 zv = float4(*(const device bfloat4*)(zp + lane * 4u));
    float4 out4;
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        const float weighted = nw[i] * float(bfloat(yv[i] * red));
        const float y = (a.norm_round != 0u) ? float(bfloat(weighted)) : weighted;
        out4[i] = y * (a.is_sigmoid != 0u ? q4_gdn_fsig(zv[i]) : q4_gdn_fsilu(zv[i]));
    }
    *(device bfloat4*)(row_out + lane * 4u) = bfloat4(out4);
}

// 4-row/TG (4 simdgroups, 128 threads) prefill RMSNorm + output gate epilogue (4x fewer TG launches, bit-identical).
[[kernel, max_total_threads_per_threadgroup(128)]] void qwen4_gdn_norm_gate_b4(
    const device bfloat* P [[buffer(0)]],
    const device float* NW [[buffer(1)]],
    device bfloat* OUT [[buffer(2)]],
    constant Qwen4GdnFastArgs& a [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    constexpr uint DK = 128u, DV = 128u;
    const uint hv = tg.x, r = tg.y * 4u + sg;
    if (hv >= a.nv || r >= a.rows) return;
    const uint C = (2u * a.nk + a.nv) * DK;
    const uint PW = C + a.nv * DV + 2u * a.nv;
    device bfloat* row_out = OUT + (ulong(r) * a.nv + hv) * DV;
    const float4 yv = float4(*(const device bfloat4*)(row_out + lane * 4u));
    const float red = metal::rsqrt(simd_sum(dot(yv, yv)) / float(DV) + a.eps);
    const device bfloat* zp = P + ulong(r) * PW + C + ulong(hv) * DV;
    const float4 nw = *(const device float4*)(NW + lane * 4u);
    const float4 zv = float4(*(const device bfloat4*)(zp + lane * 4u));
    float4 out4;
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        const float weighted = nw[i] * float(bfloat(yv[i] * red));
        const float y = (a.norm_round != 0u) ? float(bfloat(weighted)) : weighted;
        out4[i] = y * (a.is_sigmoid != 0u ? q4_gdn_fsig(zv[i]) : q4_gdn_fsilu(zv[i]));
    }
    *(device bfloat4*)(row_out + lane * 4u) = bfloat4(out4);
}

// Single-dispatch rows=1 GDN recurrence: 1 KB TG memory (vs 16 KB) and compile-time R=1.
[[kernel, max_total_threads_per_threadgroup(1024)]] void qwen4_gdn_step_r1(
    const device bfloat* P [[buffer(0)]],
    const device bfloat* CS [[buffer(1)]],
    const device float* S [[buffer(2)]],
    const device float* CW [[buffer(3)]],
    const device float* ALOG [[buffer(4)]],
    const device float* DT [[buffer(5)]],
    const device float* NW [[buffer(6)]],
    device bfloat* OUT [[buffer(7)]],
    device bfloat* CSO [[buffer(8)]],
    device float* SO [[buffer(9)]],
    constant Qwen4GdnFastArgs& a [[buffer(10)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tid [[thread_index_in_threadgroup]]
) {
    constexpr uint DK = 128u, DV = 128u, TAPS = 4u, RPS = 4u;
    const uint hv = tg;
    if (hv >= a.nv) return;
    const uint NK = a.nk, NV = a.nv;
    const uint ratio = NV / NK;
    const uint hk = hv / ratio;
    const uint C = (2u * NK + NV) * DK;
    const bool writes_qk = (hv % ratio) == 0u;

    float state[RPS][4];
    const device float4* S4 = reinterpret_cast<const device float4*>(S);
    #pragma unroll
    for (uint j = 0u; j < RPS; ++j) {
        const float4 v = S4[((ulong(hv) * DV + sg * RPS + j) * DK) / 4u + lane];
        state[j][0] = v.x; state[j][1] = v.y; state[j][2] = v.z; state[j][3] = v.w;
    }

    threadgroup bfloat xq[DK], xk[DK], xv[DV], ys[DV];
    threadgroup float sc[5]; // [g, beta, iq, ik, red]

    if (tid == 384u) {
        const float b = float(P[C + NV * DV + hv]);
        const float av = float(P[C + NV * DV + NV + hv]);
        sc[0] = metal::exp(-metal::exp(ALOG[hv]) * q4_gdn_softplus(av + DT[hv]));
        sc[1] = q4_gdn_bsig(b);
    }
    if (tid < 384u) {
        const uint j = tid;
        const uint c = (j < DK) ? (hk * DK + j) : (j < 2u * DK) ? (NK * DK + hk * DK + j - DK) : (2u * NK * DK + hv * DV + j - 2u * DK);
        float conv = fma(CW[ulong(c) * TAPS + 0u], float(CS[0u * C + c]), 0.0f);
        conv = fma(CW[ulong(c) * TAPS + 1u], float(CS[1u * C + c]), conv);
        conv = fma(CW[ulong(c) * TAPS + 2u], float(CS[2u * C + c]), conv);
        conv = fma(CW[ulong(c) * TAPS + 3u], float(P[c]), conv);
        const bfloat act = bfloat(q4_gdn_bsilu(a.conv_round != 0u ? float(bfloat(conv)) : conv));
        if (j < DK) xq[j] = act;
        else if (j < 2u * DK) xk[j - DK] = act;
        else xv[j - 2u * DK] = act;
        if (j >= 2u * DK || writes_qk) {
            CSO[0u * C + c] = CS[1u * C + c];
            CSO[1u * C + c] = CS[2u * C + c];
            CSO[2u * C + c] = P[c];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg < 2u) {
        threadgroup bfloat* x = (sg == 0u) ? xq : xk;
        float ss = 0.0f;
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            const float v = float(x[lane * 4u + i]);
            ss = fma(v, v, ss);
        }
        ss = simd_sum(ss);
        if (lane == 0u) sc[2u + sg] = metal::rsqrt(ss + 1e-6f) * ((sg == 0u) ? metal::rsqrt(float(DK)) : 1.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float g = sc[0], beta = sc[1], iq = sc[2], ik = sc[3];
    float kk[4], qq[4], kv[RPS], out[RPS];
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        kk[i] = float(xk[lane * 4u + i]) * ik;
        qq[i] = float(xq[lane * 4u + i]) * iq;
    }
    #pragma unroll
    for (uint j = 0u; j < RPS; ++j) {
        kv[j] = 0.0f;
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            state[j][i] = state[j][i] * g;
            kv[j] += state[j][i] * kk[i];
        }
    }
    #pragma unroll
    for (uint j = 0u; j < RPS; ++j) kv[j] = simd_sum(kv[j]);
    #pragma unroll
    for (uint j = 0u; j < RPS; ++j) {
        const float delta = (float(xv[sg * RPS + j]) - kv[j]) * beta;
        out[j] = 0.0f;
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            state[j][i] = state[j][i] + kk[i] * delta;
            out[j] += state[j][i] * qq[i];
        }
    }
    #pragma unroll
    for (uint j = 0u; j < RPS; ++j) out[j] = simd_sum(out[j]);
    if (lane == 0u) {
        #pragma unroll
        for (uint j = 0u; j < RPS; ++j) ys[sg * RPS + j] = bfloat(out[j]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float yv[4];
        float ss = 0.0f;
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            yv[i] = float(ys[lane * 4u + i]);
            ss = fma(yv[i], yv[i], ss);
        }
        const float red = metal::rsqrt(simd_sum(ss) / float(DV) + a.eps);
        const device bfloat* zp = P + C + ulong(hv) * DV;
        device bfloat* row_out = OUT + ulong(hv) * DV;
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            const uint d = lane * 4u + i;
            const float weighted = NW[d] * float(bfloat(yv[i] * red));
            const float y = (a.norm_round != 0u) ? float(bfloat(weighted)) : weighted;
            const float z = float(zp[d]);
            row_out[d] = bfloat(y * (a.is_sigmoid != 0u ? q4_gdn_fsig(z) : q4_gdn_fsilu(z)));
        }
    }
    device float4* SO4 = reinterpret_cast<device float4*>(SO);
    #pragma unroll
    for (uint j = 0u; j < RPS; ++j) {
        SO4[((ulong(hv) * DV + sg * RPS + j) * DK) / 4u + lane] =
            float4(state[j][0], state[j][1], state[j][2], state[j][3]);
    }
}

// 4-TG/head rows=1 GDN recurrence (128 TGs x 256 threads = 8 SGs x 4 rows): saturates all 80 M5 Ultra cores.
[[kernel, max_total_threads_per_threadgroup(256)]] void qwen4_gdn_step_r1_split(
    const device bfloat* P [[buffer(0)]],
    const device bfloat* CS [[buffer(1)]],
    const device float* S [[buffer(2)]],
    const device float* CW [[buffer(3)]],
    const device float* ALOG [[buffer(4)]],
    const device float* DT [[buffer(5)]],
    device bfloat* OUT [[buffer(6)]],
    device bfloat* CSO [[buffer(7)]],
    device float* SO [[buffer(8)]],
    constant Qwen4GdnFastArgs& a [[buffer(9)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tid [[thread_index_in_threadgroup]]
) {
    constexpr uint DK = 128u, DV = 128u, TAPS = 4u, RPS = 4u, RPT = 32u;
    const uint hv = tg.x, sub = tg.y;
    if (hv >= a.nv || sub >= 4u) return;
    const uint NK = a.nk, NV = a.nv;
    const uint ratio = NV / NK;
    const uint hk = hv / ratio;
    const uint C = (2u * NK + NV) * DK;
    const uint v0 = sub * RPT;
    const uint row_base = v0 + sg * RPS;
    const bool writes_qk = (sub == 0u) && ((hv % ratio) == 0u);

    float state[RPS][4];
    const device float4* S4 = reinterpret_cast<const device float4*>(S);
    #pragma unroll
    for (uint j = 0u; j < RPS; ++j) {
        const float4 v = S4[((ulong(hv) * DV + row_base + j) * DK) / 4u + lane];
        state[j][0] = v.x; state[j][1] = v.y; state[j][2] = v.z; state[j][3] = v.w;
    }

    threadgroup bfloat xq[DK], xk[DK], xv[RPT];
    threadgroup float sc[4];

    if (tid == 32u) {
        const float b = float(P[C + NV * DV + hv]);
        const float av = float(P[C + NV * DV + NV + hv]);
        sc[0] = metal::exp(-metal::exp(ALOG[hv]) * q4_gdn_softplus(av + DT[hv]));
        sc[1] = q4_gdn_bsig(b);
    }
    {
        const uint c = (tid < DK) ? (hk * DK + tid) : (NK * DK + hk * DK + (tid - DK));
        const float4 cw = *(const device float4*)(CW + ulong(c) * TAPS);
        float conv = fma(cw.x, float(CS[0u * C + c]), 0.0f);
        conv = fma(cw.y, float(CS[1u * C + c]), conv);
        conv = fma(cw.z, float(CS[2u * C + c]), conv);
        conv = fma(cw.w, float(P[c]), conv);
        const bfloat act = bfloat(q4_gdn_bsilu(a.conv_round != 0u ? float(bfloat(conv)) : conv));
        if (tid < DK) xq[tid] = act;
        else xk[tid - DK] = act;
        if (writes_qk) {
            CSO[0u * C + c] = CS[1u * C + c];
            CSO[1u * C + c] = CS[2u * C + c];
            CSO[2u * C + c] = P[c];
        }
    }
    if (tid < RPT) {
        const uint c = 2u * NK * DK + hv * DV + v0 + tid;
        const float4 cw = *(const device float4*)(CW + ulong(c) * TAPS);
        float conv = fma(cw.x, float(CS[0u * C + c]), 0.0f);
        conv = fma(cw.y, float(CS[1u * C + c]), conv);
        conv = fma(cw.z, float(CS[2u * C + c]), conv);
        conv = fma(cw.w, float(P[c]), conv);
        xv[tid] = bfloat(q4_gdn_bsilu(a.conv_round != 0u ? float(bfloat(conv)) : conv));
        CSO[0u * C + c] = CS[1u * C + c];
        CSO[1u * C + c] = CS[2u * C + c];
        CSO[2u * C + c] = P[c];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg < 2u) {
        threadgroup bfloat* x = (sg == 0u) ? xq : xk;
        float ss = 0.0f;
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            const float v = float(x[lane * 4u + i]);
            ss = fma(v, v, ss);
        }
        ss = simd_sum(ss);
        if (lane == 0u) sc[2u + sg] = metal::rsqrt(ss + 1e-6f) * ((sg == 0u) ? metal::rsqrt(float(DK)) : 1.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float g = sc[0], beta = sc[1], iq = sc[2], ik = sc[3];
    float kk[4], qq[4], kv[RPS], out[RPS];
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        kk[i] = float(xk[lane * 4u + i]) * ik;
        qq[i] = float(xq[lane * 4u + i]) * iq;
    }
    #pragma unroll
    for (uint j = 0u; j < RPS; ++j) {
        kv[j] = 0.0f;
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            state[j][i] = state[j][i] * g;
            kv[j] += state[j][i] * kk[i];
        }
    }
    #pragma unroll
    for (uint j = 0u; j < RPS; ++j) kv[j] = simd_sum(kv[j]);
    #pragma unroll
    for (uint j = 0u; j < RPS; ++j) {
        const float delta = (float(xv[sg * RPS + j]) - kv[j]) * beta;
        out[j] = 0.0f;
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            state[j][i] = state[j][i] + kk[i] * delta;
            out[j] += state[j][i] * qq[i];
        }
    }
    #pragma unroll
    for (uint j = 0u; j < RPS; ++j) out[j] = simd_sum(out[j]);
    if (lane == 0u) {
        #pragma unroll
        for (uint j = 0u; j < RPS; ++j) OUT[ulong(hv) * DV + row_base + j] = bfloat(out[j]);
    }
    device float4* SO4 = reinterpret_cast<device float4*>(SO);
    #pragma unroll
    for (uint j = 0u; j < RPS; ++j) {
        SO4[((ulong(hv) * DV + row_base + j) * DK) / 4u + lane] =
            float4(state[j][0], state[j][1], state[j][2], state[j][3]);
    }
}
