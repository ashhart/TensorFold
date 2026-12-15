// Deferred DeltaNet verify (records each row's k, v and gates, no state snapshots) and replay of the kept rows.

// Bytes a recorded row takes: k [NK][DK] bf16 at 0, v [NV][DV] bf16 at 4096, {1/|k|, g, beta, 0} [NV] f32 at 12288.
constant constexpr uint q4_gdn_rec_row = 16384u;
constant constexpr uint q4_gdn_rec_v = 4096u;
constant constexpr uint q4_gdn_rec_gate = 12288u;
constant constexpr uint q4_gdn_rec_rows = 16u;
constant constexpr uint q4_gdn_rec_layers = 32u;

struct Qwen4GdnReplayArgs {
    ulong src;
    ulong dst;
    uint layer_off[q4_gdn_rec_layers];
    uint layers;
    uint rows;
    uint nk;
    uint nv;
};

// qwen4_gdn_step_split for 1-16 rows with every row's arithmetic unchanged; no per-row state snapshot is stored.
[[kernel, max_total_threads_per_threadgroup(256)]] void qwen4_gdn_step_split_deferred(
    const device bfloat* P [[buffer(0)]],
    const device bfloat* CS [[buffer(1)]],
    const device float* S [[buffer(2)]],
    const device float* CW [[buffer(3)]],
    const device float* ALOG [[buffer(4)]],
    const device float* DT [[buffer(5)]],
    device bfloat* OUT [[buffer(6)]],
    device bfloat* CSO [[buffer(7)]],
    device uchar* REC [[buffer(8)]],
    constant Qwen4GdnFastArgs& a [[buffer(9)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tid [[thread_index_in_threadgroup]]
) {
    constexpr uint DK = 128u, DV = 128u, TAPS = 4u, RPS = 4u, RPT = 32u;
    const uint hv = tg.x, sub = tg.y;
    if (hv >= a.nv || sub >= 4u || a.rows == 0u || a.rows > q4_gdn_rec_rows || a.last_only != 0u) return;
    const uint NK = a.nk, NV = a.nv, R = a.rows;
    const uint ratio = NV / NK;
    const uint hk = hv / ratio;
    const uint C = (2u * NK + NV) * DK;
    const uint PW = C + NV * DV + 2u * NV;
    const uint v0 = sub * RPT;
    const uint row_base = v0 + sg * RPS;
    const bool writes_qk = (sub == 0u) && ((hv % ratio) == 0u);
    const ulong cso_stride = a.state_stride != 0u ? ulong(a.state_stride / 2u) : ulong((TAPS - 1u) * C);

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

    const uint c_qk = (tid < DK) ? (hk * DK + tid) : (NK * DK + hk * DK + (tid - DK));
    const float4 cw_qk = *(const device float4*)(CW + ulong(c_qk) * TAPS);
    const uint c_v = 2u * NK * DK + hv * DV + v0 + min(tid, RPT - 1u);
    const float4 cw_v = (tid < RPT) ? *(const device float4*)(CW + ulong(c_v) * TAPS) : float4(0.0f);

    if (tid < R) {
        const float b = float(P[ulong(tid) * PW + C + NV * DV + hv]);
        const float av = float(P[ulong(tid) * PW + C + NV * DV + NV + hv]);
        gates[tid][0] = metal::exp(-metal::exp(ALOG[hv]) * q4_gdn_softplus(av + DT[hv]));
        gates[tid][1] = q4_gdn_bsig(b);
        if (sub == 0u) {
            device float* rg = reinterpret_cast<device float*>(REC + ulong(tid) * q4_gdn_rec_row + q4_gdn_rec_gate);
            rg[hv * 4u + 1u] = gates[tid][0];
            rg[hv * 4u + 2u] = gates[tid][1];
        }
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
            if (tid >= DK) reinterpret_cast<device bfloat*>(REC + ulong(r) * q4_gdn_rec_row)[hk * DK + (tid - DK)] = act;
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
            const bfloat act = bfloat(q4_gdn_bsilu(a.conv_round != 0u ? float(bfloat(conv)) : conv));
            xv[r][tid] = act;
            reinterpret_cast<device bfloat*>(REC + ulong(r) * q4_gdn_rec_row + q4_gdn_rec_v)[hv * DV + v0 + tid] = act;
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
        if (lane == 0u) {
            const float scale = metal::rsqrt(ss + 1e-6f) * (isq ? metal::rsqrt(float(DK)) : 1.0f);
            inv[r][isq ? 0u : 1u] = scale;
            if (!isq && sub == 0u) reinterpret_cast<device float*>(REC + ulong(r) * q4_gdn_rec_row + q4_gdn_rec_gate)[hv * 4u] = scale;
        }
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
            for (uint j = 0u; j < RPS; ++j) {
                OUT[(ulong(r) * NV + hv) * DV + row_base + j] = bfloat(out[j]);
            }
        }
    }
}

// Replays the kept rows of each recorded layer from frame `src` into `dst` (may be `src`); grid (head, quarter, layer).
[[kernel, max_total_threads_per_threadgroup(256)]] void qwen4_gdn_replay_rows(
    device uchar* FR [[buffer(0)]],
    const device uchar* REC [[buffer(1)]],
    constant Qwen4GdnReplayArgs& a [[buffer(2)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tid [[thread_index_in_threadgroup]]
) {
    constexpr uint DK = 128u, DV = 128u, RPS = 4u, RPT = 32u;
    const uint hv = tg.x, sub = tg.y, layer = tg.z;
    if (hv >= a.nv || sub >= 4u || layer >= a.layers || layer >= q4_gdn_rec_layers || a.rows == 0u || a.rows > q4_gdn_rec_rows) return;
    const uint R = a.rows;
    const uint hk = hv / (a.nv / a.nk);
    const uint v0 = sub * RPT;
    const ulong at = ((ulong(hv) * DV + v0 + sg * RPS) * DK) / 4u + lane;
    const device float4* S4 = reinterpret_cast<const device float4*>(FR + a.src + a.layer_off[layer]);
    device float4* SO4 = reinterpret_cast<device float4*>(FR + a.dst + a.layer_off[layer]);
    const device uchar* rec = REC + ulong(layer) * q4_gdn_rec_rows * q4_gdn_rec_row;

    threadgroup bfloat rk[16][DK];
    threadgroup bfloat rv[16][RPT];
    threadgroup float rg[16][3];
    for (uint r = 0u; r < R; ++r) {
        const device uchar* row = rec + ulong(r) * q4_gdn_rec_row;
        if (tid < DK) rk[r][tid] = reinterpret_cast<const device bfloat*>(row)[hk * DK + tid];
        else if (tid < DK + RPT) rv[r][tid - DK] = reinterpret_cast<const device bfloat*>(row + q4_gdn_rec_v)[hv * DV + v0 + tid - DK];
        else if (tid < DK + RPT + 3u) rg[r][tid - DK - RPT] = reinterpret_cast<const device float*>(row + q4_gdn_rec_gate)[hv * 4u + tid - DK - RPT];
    }

    float state[RPS][4];
    #pragma unroll
    for (uint j = 0u; j < RPS; ++j) {
        const float4 v = S4[at + ulong(j) * (DK / 4u)];
        state[j][0] = v.x; state[j][1] = v.y; state[j][2] = v.z; state[j][3] = v.w;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint r = 0u; r < R; ++r) {
        const float ik = rg[r][0], g = rg[r][1], beta = rg[r][2];
        float kk[4], kv[RPS];
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) kk[i] = float(rk[r][lane * 4u + i]) * ik;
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
            const float delta = (float(rv[r][sg * RPS + j]) - kv[j]) * beta;
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) state[j][i] = state[j][i] + kk[i] * delta;
        }
    }
    #pragma unroll
    for (uint j = 0u; j < RPS; ++j) SO4[at + ulong(j) * (DK / 4u)] = float4(state[j][0], state[j][1], state[j][2], state[j][3]);
}
