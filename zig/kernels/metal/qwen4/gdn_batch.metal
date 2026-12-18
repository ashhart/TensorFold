
// Batched multi-stream Metal GDN recurrence (2..64 streams in 1 recurrence + 1 norm-gate dispatch, 0-ULP exact).
struct Qwen4GdnBatchSlot {
    const device bfloat* cs;
    const device float* s;
    device bfloat* cso;
    device float* so;
    uint row0;
    uint rows;
};

// 4-TG/head batched 1-row/stream GDN (grid=(NV, 4, B), 512 thr = 16 SGs x 2 rows): 0-ULP exact to step_r1_split.
[[kernel, max_total_threads_per_threadgroup(512)]] void qwen4_gdn_batch_r1_split(
    const device bfloat* P_ALL [[buffer(0)]],
    const device float* CW [[buffer(1)]],
    const device float* ALOG [[buffer(2)]],
    const device float* DT [[buffer(3)]],
    device bfloat* OUT_ALL [[buffer(4)]],
    constant Qwen4GdnBatchSlot* SLOTS [[buffer(5)]],
    constant Qwen4GdnFastArgs& a [[buffer(6)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tid [[thread_index_in_threadgroup]]
) {
    constexpr uint DK = 128u, DV = 128u, TAPS = 4u, RPS = 2u, RPT = 32u;
    const uint hv = tg.x, sub = tg.y, b_idx = tg.z;
    if (hv >= a.nv || sub >= 4u) return;
    const Qwen4GdnBatchSlot slot = SLOTS[b_idx];
    const uint NK = a.nk, NV = a.nv;
    const uint ratio = NV / NK;
    const uint hk = hv / ratio;
    const uint C = (2u * NK + NV) * DK;
    const uint PW = C + NV * DV + 2u * NV;
    const uint v0 = sub * RPT;
    const uint row_base = v0 + sg * RPS;
    const bool writes_qk = (sub == 0u) && ((hv % ratio) == 0u);
    const device bfloat* P = P_ALL + ulong(slot.row0) * PW;
    const device bfloat* CS = slot.cs;
    device bfloat* OUT = OUT_ALL + ulong(slot.row0) * (NV * DV);
    device bfloat* CSO = slot.cso;

    float state[RPS][4];
    const device float4* S4 = reinterpret_cast<const device float4*>(slot.s);
    #pragma unroll
    for (uint j = 0u; j < RPS; ++j) {
        const float4 v = S4[((ulong(hv) * DV + row_base + j) * DK) / 4u + lane];
        state[j][0] = v.x; state[j][1] = v.y; state[j][2] = v.z; state[j][3] = v.w;
    }

    threadgroup bfloat xq[DK], xk[DK], xv[RPT];
    threadgroup float sc[4];

    if (tid == 512u - 16u) {
        const float b = float(P[C + NV * DV + hv]);
        const float av = float(P[C + NV * DV + NV + hv]);
        sc[0] = metal::exp(-metal::exp(ALOG[hv]) * q4_gdn_softplus(av + DT[hv]));
        sc[1] = q4_gdn_bsig(b);
    }
    if (tid < 2u * DK + RPT) {
        const uint c = (tid < DK) ? (hk * DK + tid)
                     : (tid < 2u * DK) ? (NK * DK + hk * DK + (tid - DK))
                     : (2u * NK * DK + hv * DV + v0 + (tid - 2u * DK));
        const float4 cw = *(const device float4*)(CW + ulong(c) * TAPS);
        float conv = fma(cw.x, float(CS[0u * C + c]), 0.0f);
        conv = fma(cw.y, float(CS[1u * C + c]), conv);
        conv = fma(cw.z, float(CS[2u * C + c]), conv);
        conv = fma(cw.w, float(P[c]), conv);
        const bfloat act = bfloat(q4_gdn_bsilu(a.conv_round != 0u ? float(bfloat(conv)) : conv));
        if (tid < DK) xq[tid] = act;
        else if (tid < 2u * DK) xk[tid - DK] = act;
        else xv[tid - 2u * DK] = act;
        if (tid >= 2u * DK || writes_qk) {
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
        for (uint j = 0u; j < RPS; ++j) OUT[ulong(hv) * DV + row_base + j] = bfloat(out[j]);
    }
    device float4* SO4 = reinterpret_cast<device float4*>(slot.so);
    #pragma unroll
    for (uint j = 0u; j < RPS; ++j) {
        SO4[((ulong(hv) * DV + row_base + j) * DK) / 4u + lane] =
            float4(state[j][0], state[j][1], state[j][2], state[j][3]);
    }
}

// 4-TG/head batched multi-row (1..16 rows/stream) GDN (grid=(NV, 4, B), 256 thr): 0-ULP exact to step_split.
[[kernel, max_total_threads_per_threadgroup(256)]] void qwen4_gdn_step_batch(
    const device bfloat* P_ALL [[buffer(0)]],
    const device float* CW [[buffer(1)]],
    const device float* ALOG [[buffer(2)]],
    const device float* DT [[buffer(3)]],
    device bfloat* OUT_ALL [[buffer(4)]],
    constant Qwen4GdnBatchSlot* SLOTS [[buffer(5)]],
    constant Qwen4GdnFastArgs& a [[buffer(6)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tid [[thread_index_in_threadgroup]]
) {
    constexpr uint DK = 128u, DV = 128u, TAPS = 4u, RPS = 4u, RPT = 32u;
    const uint hv = tg.x, sub = tg.y, b_idx = tg.z;
    if (hv >= a.nv || sub >= 4u) return;
    const Qwen4GdnBatchSlot slot = SLOTS[b_idx];
    const uint R = slot.rows;
    if (R == 0u || R > 16u) return;
    const uint NK = a.nk, NV = a.nv;
    const uint ratio = NV / NK;
    const uint hk = hv / ratio;
    const uint C = (2u * NK + NV) * DK;
    const uint PW = C + NV * DV + 2u * NV;
    const uint v0 = sub * RPT;
    const uint row_base = v0 + sg * RPS;
    const bool writes_qk = (sub == 0u) && ((hv % ratio) == 0u);
    const ulong cso_stride = a.state_stride != 0u ? ulong(a.state_stride / 2u) : ulong((TAPS - 1u) * C);
    const ulong so4_stride = a.state_stride != 0u ? ulong(a.state_stride / 16u) : ulong(NV * DV * DK / 4u);
    const device bfloat* P = P_ALL + ulong(slot.row0) * PW;
    const device bfloat* CS = slot.cs;
    device bfloat* OUT = OUT_ALL + ulong(slot.row0) * (NV * DV);
    device bfloat* CSO = slot.cso;
    device float4* SO4 = reinterpret_cast<device float4*>(slot.so);

    float state[RPS][4];
    const device float4* S4 = reinterpret_cast<const device float4*>(slot.s);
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

    const uint c_qk = (tid < DK) ? (hk * DK + tid) : (NK * DK + hk * DK + (tid - DK));
    const float4 cw_qk = *(const device float4*)(CW + ulong(c_qk) * TAPS);
    const uint c_v = 2u * NK * DK + hv * DV + v0 + min(tid, RPT - 1u);
    const float4 cw_v = (tid < RPT) ? *(const device float4*)(CW + ulong(c_v) * TAPS) : float4(0.0f);

    if (tid < R) {
        const float b = float(P[ulong(tid) * PW + C + NV * DV + hv]);
        const float av = float(P[ulong(tid) * PW + C + NV * DV + NV + hv]);
        gates[tid][0] = metal::exp(-metal::exp(ALOG[hv]) * q4_gdn_softplus(av + DT[hv]));
        gates[tid][1] = q4_gdn_bsig(b);
    }
    for (uint r = 0u; r < R; ++r) {
        const float x0 = (r + 0u < 3u) ? float(CS[ulong(r) * C + c_qk]) : float(P[ulong(r - 3u) * PW + c_qk]);
        const float x1 = (r + 1u < 3u) ? float(CS[ulong(r + 1u) * C + c_qk]) : float(P[ulong(r - 2u) * PW + c_qk]);
        const float x2 = (r + 2u < 3u) ? float(CS[ulong(r + 2u) * C + c_qk]) : float(P[ulong(r - 1u) * PW + c_qk]);
        const float x3 = float(P[ulong(r) * PW + c_qk]);
        float conv = fma(cw_qk.x, x0, 0.0f);
        conv = fma(cw_qk.y, x1, conv);
        conv = fma(cw_qk.z, x2, conv);
        conv = fma(cw_qk.w, x3, conv);
        const bfloat act = bfloat(q4_gdn_bsilu(a.conv_round != 0u ? float(bfloat(conv)) : conv));
        if (tid < DK) xq[r][tid] = act;
        else xk[r][tid - DK] = act;
        if (writes_qk) {
            const ulong dst_c = ulong(r) * cso_stride;
            CSO[dst_c + 0u * C + c_qk] = (r + 1u < 3u) ? CS[ulong(r + 1u) * C + c_qk] : P[ulong(r - 2u) * PW + c_qk];
            CSO[dst_c + 1u * C + c_qk] = (r + 2u < 3u) ? CS[ulong(r + 2u) * C + c_qk] : P[ulong(r - 1u) * PW + c_qk];
            CSO[dst_c + 2u * C + c_qk] = P[ulong(r) * PW + c_qk];
        }
    }
    if (tid < RPT) {
        for (uint r = 0u; r < R; ++r) {
            const float x0 = (r + 0u < 3u) ? float(CS[ulong(r) * C + c_v]) : float(P[ulong(r - 3u) * PW + c_v]);
            const float x1 = (r + 1u < 3u) ? float(CS[ulong(r + 1u) * C + c_v]) : float(P[ulong(r - 2u) * PW + c_v]);
            const float x2 = (r + 2u < 3u) ? float(CS[ulong(r + 2u) * C + c_v]) : float(P[ulong(r - 1u) * PW + c_v]);
            const float x3 = float(P[ulong(r) * PW + c_v]);
            float conv = fma(cw_v.x, x0, 0.0f);
            conv = fma(cw_v.y, x1, conv);
            conv = fma(cw_v.z, x2, conv);
            conv = fma(cw_v.w, x3, conv);
            xv[r][tid] = bfloat(q4_gdn_bsilu(a.conv_round != 0u ? float(bfloat(conv)) : conv));
            const ulong dst_c = ulong(r) * cso_stride;
            CSO[dst_c + 0u * C + c_v] = (r + 1u < 3u) ? CS[ulong(r + 1u) * C + c_v] : P[ulong(r - 2u) * PW + c_v];
            CSO[dst_c + 1u * C + c_v] = (r + 2u < 3u) ? CS[ulong(r + 2u) * C + c_v] : P[ulong(r - 1u) * PW + c_v];
            CSO[dst_c + 2u * C + c_v] = P[ulong(r) * PW + c_v];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = sg; s < 2u * R; s += 8u) {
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

    for (uint r = 0u; r < R; ++r) {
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
            for (uint j = 0u; j < RPS; ++j) OUT[(ulong(r) * NV + hv) * DV + row_base + j] = bfloat(out[j]);
        }
        const ulong dst_r = ulong(r) * so4_stride;
        #pragma unroll
        for (uint j = 0u; j < RPS; ++j) {
            SO4[dst_r + ((ulong(hv) * DV + row_base + j) * DK) / 4u + lane] =
                float4(state[j][0], state[j][1], state[j][2], state[j][3]);
        }
    }
}
